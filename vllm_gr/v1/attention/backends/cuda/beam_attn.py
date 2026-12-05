# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# Adapted from https://github.com/vllm-project/vllm
"""CUDA Beam backend and implementation; shared routing stays hardware neutral."""

from functools import cached_property
from typing import Any

import torch
from vllm import envs
from vllm.config.cache import CacheDType
from vllm.logger import init_logger
from vllm.platforms.interface import DeviceCapability
from vllm.utils.torch_utils import is_quantized_kv_cache
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_gr.v1.attention.backends.beam_attn import (
    BeamAttentionBackend,
    BeamAttentionImpl,
)
from vllm_gr.v1.attention.backends.cuda.metadata import _get_fp8_dtype_for_flashattn

logger = init_logger(__name__)


def _resolve_dense_prefill_mode() -> str | None:
    """Opt-in dense CUDA Prefill mode, or None to keep the paged path.

    Captured Prefill graphs hold fresh prompts only when prefix caching,
    chunked Prefill and KV connectors are all off; otherwise a request can carry
    context that only the paged cache holds, so the mode is ignored. Each call
    still checks its CPU lengths (eager batches and non-Beam decode rows also
    reach the Prefill entry).
    """
    if envs.VLLM_BATCH_INVARIANT:
        # The paged path pins num_splits=1; cuDNN-vs-FA2 selection by request
        # count would make results depend on batch composition.
        return None
    from vllm_gr.platforms.cuda.config import dense_prefill_mode

    return dense_prefill_mode()


def _dense_prefill_kwargs(
    impl: Any, key: torch.Tensor | None, value: torch.Tensor | None
) -> dict[str, Any]:
    """Fresh K/V for the dense Prefill, or nothing to keep the paged path.

    Uses getattr defaults because tests and wrappers drive ``prefill_forward``
    with partially constructed implementations.
    """
    mode = getattr(impl, "_dense_prefill_mode", None)
    if (
        mode is None
        # The paged path attends over quantized K/V; keep its numerics.
        or is_quantized_kv_cache(getattr(impl, "kv_cache_dtype", "auto"))
        or key is None
        or value is None
        or getattr(impl, "kv_sharing_target_layer_name", None) is not None
    ):
        return {}
    return {"dense_key": key, "dense_value": value, "dense_mode": mode}


class CudaBeamAttentionImpl(BeamAttentionImpl):
    decode_mode = "cuda.cascade"

    @cached_property
    def _ops(self):
        from vllm_gr.v1.attention.backends import beam_attn_gpu

        return beam_attn_gpu

    def _validate_options(self, *, sliding_window, alibi_slopes, logits_soft_cap, sinks):
        if not self._ops.is_available():
            raise RuntimeError("CUDA Beam attention requires FlashAttention varlen support")
        if sinks is not None and not self._ops.supports_sinks():
            raise NotImplementedError(
                "The selected attention implementation does not support sinks"
            )

    def _kv_cache_views(
        self, kv_cache: torch.Tensor | tuple[torch.Tensor, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if isinstance(kv_cache, tuple):
            return kv_cache
        # vLLM 0.30 allocates a logical [B, H, N, K+V] view, with
        # layout-dependent strides. The kernels consume [B, N, H, D]
        # views into that same allocation, including interleaved layers.
        key_cache, value_cache = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)
        return key_cache, value_cache

    def _validate_kv_cache_dtype(self):
        if not CudaBeamAttentionBackend.supports_kv_cache_dtype(self.kv_cache_dtype):
            raise NotImplementedError(
                f"CUDA BeamAttention does not support kv-cache dtype {self.kv_cache_dtype!r} "
                "on this device."
            )

    def _initialize_backend(self, config):
        version = self._ops.get_flash_attn_version(
            requires_alibi=self.alibi_slopes is not None, head_size=self.head_size
        )
        if version is None:
            raise RuntimeError("CUDA Beam attention could not select a FlashAttention version")
        self.vllm_flash_attn_version = version
        self.batch_invariant_enabled = envs.VLLM_BATCH_INVARIANT
        self._dense_prefill_mode = _resolve_dense_prefill_mode()
        num_heads, num_kv_heads, head_size = self.num_heads, self.num_kv_heads, self.head_size
        kv_cache_dtype = self.kv_cache_dtype
        short_suffix_attention = (
            config.beam_max_width is not None and config.enable_short_suffix_attention
        )
        if short_suffix_attention:
            self._ops.validate_short_suffix_attention(
                num_heads,
                num_kv_heads,
                head_size,
                self.vllm_flash_attn_version,
                self.sliding_window,
                self.logits_soft_cap,
                self.alibi_slopes,
                self.sinks,
            )
            logger.info_once(
                "Beam prefix uses FlashAttention %s with canonical out/LSE; "
                "short-suffix fusion is enabled independently.",
                self.vllm_flash_attn_version,
            )
        # Separate prefill from the version that defines decode prefix/LSE
        # semantics. Resolve before capture; never change the global config.
        self.prefill_flash_attn_version = self.vllm_flash_attn_version
        if config.prefill_flash_attn_version is not None:
            self.prefill_flash_attn_version = self._ops.resolve_prefill_flash_attn_version(
                config.prefill_flash_attn_version,
                self.vllm_flash_attn_version,
                head_size=head_size,
                kv_cache_dtype=kv_cache_dtype,
                requires_alibi=self.alibi_slopes is not None,
                has_sinks=self.sinks is not None,
                batch_invariant=self.batch_invariant_enabled,
            )
            logger.info_once(
                "Beam attention: requested prefill=%s, effective prefill FA%s, decode FA%s",
                config.prefill_flash_attn_version,
                self.prefill_flash_attn_version,
                self.vllm_flash_attn_version,
            )
        # The fused suffix consumes model-dtype queries, not quantized Q.
        self.supports_quant_query_input = not short_suffix_attention

    def _run_cascade_attention(
        self, output, query, key_cache, value_cache, attn_metadata, *, beam_pool=None
    ) -> None:
        kwargs = {}
        version = self.prefill_flash_attn_version
        if version is not None and version != self.vllm_flash_attn_version:
            kwargs["prefill_flash_attn_version"] = version
        self._ops.cascade_attention(
            output=output,
            query=query,
            key_cache=key_cache,
            value_cache=value_cache,
            attn_metadata=attn_metadata,
            sliding_window_size=list(self.sliding_window)
            if self.sliding_window is not None
            else None,
            scale=self.scale,
            logits_soft_cap=self.logits_soft_cap,
            vllm_flash_attn_version=self.vllm_flash_attn_version,
            s_aux=self.sinks,
            alibi_slopes=self.alibi_slopes,
            beam_pool=beam_pool,
            **kwargs,
        )

    def _cache_kv(self, layer, key, value, key_cache, value_cache, metadata):
        if self.kv_sharing_target_layer_name is None and key is not None and value is not None:
            self._ops.reshape_and_cache(
                key,
                value,
                key_cache,
                value_cache,
                metadata.slot_mapping,
                self.kv_cache_dtype,
                getattr(layer, "_k_scale", None),
                getattr(layer, "_v_scale", None),
            )

    def _view_kv_cache(self, key_cache, value_cache):
        if self.kv_cache_dtype.startswith("fp8"):
            dtype = _get_fp8_dtype_for_flashattn(self.kv_cache_dtype)
            return key_cache.view(dtype), value_cache.view(dtype)
        return key_cache, value_cache

    def _cache_beam_kv(self, pool, key, value, session, metadata):
        decode_step_buf = getattr(session.context, "decode_step_buf", None)
        if decode_step_buf is None or not decode_step_buf.is_cuda:
            return self._ops.cache_unshared_kv(
                pool.unshared_key,
                pool.unshared_value,
                key,
                value,
                session.slot,
                session.decode_step,
                beam_session=session,
            )
        from vllm_gr.ops.cuda.beam_kv_cache import cache_unshared_kv_graph

        cache_unshared_kv_graph(
            pool.unshared_key,
            pool.unshared_value,
            key,
            value,
            session.slot,
            decode_step_buf,
            active_mask=getattr(metadata, "beam_active_mask", None),
        )

    def _run_prefill_attention(
        self, output, query, key_cache, value_cache, attn_metadata, *, key, value
    ) -> None:
        self._ops.prefill_attention(
            output=output,
            query=query,
            key_cache=key_cache,
            value_cache=value_cache,
            attn_metadata=attn_metadata,
            sliding_window_size=list(self.sliding_window)
            if self.sliding_window is not None
            else None,
            scale=self.scale,
            logits_soft_cap=self.logits_soft_cap,
            vllm_flash_attn_version=self.prefill_flash_attn_version,
            s_aux=self.sinks,
            alibi_slopes=self.alibi_slopes,
            **_dense_prefill_kwargs(self, key, value),
        )


class CudaBeamAttentionBackend(BeamAttentionBackend):
    @staticmethod
    def get_impl_cls():
        return CudaBeamAttentionImpl

    @staticmethod
    def get_builder_cls():
        from .metadata import CudaBeamAttentionMetadataBuilder

        return CudaBeamAttentionMetadataBuilder

    @classmethod
    def supports_batch_invariance(cls) -> bool:
        return True

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...]:
        # Cache writes and paged prefix FlashAttention consume strides.
        # Prefer token-major storage, matching the former NHD default.
        return (
            KVCacheLayout.LBNHC,
            KVCacheLayout.LBHNC,
            KVCacheLayout.BLNHC,
            KVCacheLayout.BLHNC,
            KVCacheLayout.BHLNC,
            KVCacheLayout.LHBNC,
        )

    @staticmethod
    def get_fp8_dtype_for_flashattn(kv_cache_dtype: str) -> torch.dtype:
        return _get_fp8_dtype_for_flashattn(kv_cache_dtype)

    @classmethod
    def supports_kv_cache_dtype(cls, kv_cache_dtype: CacheDType | None) -> bool:
        if kv_cache_dtype is None:
            return True
        if kv_cache_dtype in ("fp8", "fp8_e4m3"):
            from vllm.platforms import current_platform

            from vllm_gr.v1.attention.backends import beam_attn_gpu

            return (
                beam_attn_gpu.get_flash_attn_version() == 3
                and current_platform.is_device_capability_family(90)
            )
        return kv_cache_dtype in ["auto", "float16", "bfloat16"]

    @classmethod
    def supports_sink(cls) -> bool:
        from vllm_gr.v1.attention.backends import beam_attn_gpu

        return beam_attn_gpu.is_available() and beam_attn_gpu.supports_sinks()

    @classmethod
    def supports_compute_capability(cls, capability: DeviceCapability) -> bool:
        return capability >= DeviceCapability(8, 0)

    @classmethod
    def supports_combination(cls, *args, **kwargs):
        from vllm_gr.v1.attention.backends import beam_attn_gpu

        if not beam_attn_gpu.is_available():
            return "No FlashAttention varlen support."
        return super().supports_combination(*args, **kwargs)
