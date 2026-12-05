# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# Adapted from https://github.com/vllm-project/vllm
"""Ascend Beam backend and implementation, including FIA graph integration."""

from importlib import import_module
from typing import cast

import torch
from vllm.v1.attention.backend import AttentionType as AttentionType

from vllm_gr.v1.attention.backends.ascend.metadata import AscendBeamAttentionMetadata
from vllm_gr.v1.attention.backends.beam_attn import (
    BeamAttentionBackend,
    BeamAttentionImpl,
)
from vllm_gr.v1.attention.backends.beam_attn_metadata import BeamAttentionMetadata


class AscendBeamAttentionImpl(BeamAttentionImpl):
    def _validate_options(self, *, sliding_window, alibi_slopes, logits_soft_cap, sinks):
        unsupported = []
        if sliding_window is not None:
            unsupported.append("sliding_window")
        if alibi_slopes is not None:
            unsupported.append("alibi_slopes")
        if logits_soft_cap not in (None, 0.0):
            unsupported.append("logits_soft_cap")
        if sinks is not None:
            unsupported.append("sinks")
        if unsupported:
            raise NotImplementedError(
                "NPU CUSTOM Beam Attention does not support "
                + ", ".join(unsupported)
                + "; neither the cascade nor xllm execution path implements these settings."
            )

    def _validate_kv_cache_dtype(self):
        if self.kv_cache_dtype.startswith("fp8"):
            raise NotImplementedError("BeamAttention does not support fp8 kv-cache on NPU.")
        super()._validate_kv_cache_dtype()

    def _initialize_backend(self, config):
        super()._initialize_backend(config)
        if config.prefill_flash_attn_version not in (None, "auto"):
            raise ValueError("beam.prefill_flash_attn_version is CUDA-only")
        from vllm.config import get_current_vllm_config_or_none

        from vllm_gr.platforms.ascend.decode import engine_mode

        self.decode_mode = engine_mode(get_current_vllm_config_or_none())
        module = "vllm_gr.v1.attention.backends.beam_attn_npu"
        if self.decode_mode == "xllm":
            module += "_xllm"
        self._ops = import_module(module)
        if not self._ops.is_available():
            raise RuntimeError("Ascend Beam attention implementation is unavailable")

    def _cache_kv(self, layer, key, value, key_cache, value_cache, metadata):
        if self.kv_sharing_target_layer_name is None and key is not None and value is not None:
            self._ops.reshape_and_cache(
                key,
                value,
                key_cache,
                value_cache,
                metadata.slot_mapping,
                self.kv_cache_dtype,
                None,
                None,
            )

    def _cache_beam_kv(self, pool, key, value, session, metadata):
        self._ops.cache_unshared_kv(
            pool.unshared_key,
            pool.unshared_value,
            key,
            value,
            session.slot,
            session.decode_step,
            beam_session=session,
        )

    def _kv_cache_views(self, kv_cache):
        if isinstance(kv_cache, tuple):
            return kv_cache
        return kv_cache.unbind(0)

    def _select_beam_rows(self, tensor, metadata):
        select_rows = getattr(self._ops, "select_beam_rows", None)
        if select_rows is not None:
            return select_rows(tensor, metadata)
        return super()._select_beam_rows(tensor, metadata)

    def _run_cascade_attention(
        self, output, query, key_cache, value_cache, attn_metadata, *, beam_pool=None
    ) -> None:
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
            s_aux=self.sinks,
            alibi_slopes=self.alibi_slopes,
            beam_pool=beam_pool,
        )

    @staticmethod
    def update_graph_params(
        update_stream,
        forward_context,
        num_tokens,
        vllm_config,
        speculative_config=None,
        num_dcp_pcp_tokens=None,
        draft_attn_metadatas=None,
    ):
        """Refresh ordinary FIA tasks; Beam uses persistent device buffers.

        Beam decode refreshes persistent fixed-address device buffers before
        replay. NPU prefill updates its native attention task groups directly
        in ``NPUPrefillGraphRunner`` and does not use this shared hook.
        """
        from vllm_gr.v1.beam import BEAM_DATA_VAR

        info = BEAM_DATA_VAR.get()
        if not isinstance(info, dict) or info.get("beam_session") is None:
            from vllm_gr.v1.attention.backends.npu_standard_graph import (
                update_standard_graph_params,
            )

            update_standard_graph_params(update_stream, forward_context, num_tokens)

    def prefill_forward(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: BeamAttentionMetadata,
        output: torch.Tensor,
    ) -> torch.Tensor:
        """Streamlined fast-path for pure prefill execution in Full Graph mode."""
        attn_metadata = cast(AscendBeamAttentionMetadata, attn_metadata)
        ops = self._ops

        # Validate the captured layout before submitting even the cache write.
        # A BSND dummy has no block table and cannot fall through to paged TND.
        use_bsnd = getattr(attn_metadata, "prefill_fia_layout", "TND") == "BSND"
        if use_bsnd:
            batch_size = attn_metadata.num_reqs
            lengths = attn_metadata.seq_lens_cpu
            tokens = query.shape[0]
            if (
                batch_size <= 0
                or tokens <= 0
                or tokens % batch_size
                or lengths is None
                or len(lengths) != batch_size
                or any(length != tokens // batch_size for length in lengths)
            ):
                raise ValueError(
                    "BSND prefill requires fixed [P]*B metadata; cannot fall back to TND"
                )
            if key is None or value is None or self.kv_sharing_target_layer_name is not None:
                raise ValueError("BSND prefill requires this layer's key/value without KV sharing")
            if key.shape[0] != tokens or value.shape[0] != tokens:
                raise ValueError("BSND prefill Q/K/V token counts must match")
            if not attn_metadata.causal or attn_metadata.npu_causal_atten_mask is None:
                raise ValueError("BSND padded prefill requires the static causal mask")
            if (
                self.sliding_window not in (None, (-1, -1))
                or self.logits_soft_cap
                or self.sinks is not None
                or self.alibi_slopes is not None
                or self.kv_cache_dtype.startswith("fp8")
            ):
                raise ValueError("BSND prefill does not support this attention configuration")

        key_cache, value_cache = self._kv_cache_views(kv_cache)

        self._cache_kv(layer, key, value, key_cache, value_cache, attn_metadata)

        # Both warmup and capture use current-layer K/V; replay runs this graph.
        if use_bsnd:
            ops.prefill_attention_bsnd(
                output=output,
                query=query,
                key=key,
                value=value,
                attn_metadata=attn_metadata,
                scale=self.scale,
            )
            return output

        sliding_window_size = list(self.sliding_window) if self.sliding_window is not None else None

        capture_state = getattr(ops, "_GRAPH_CAPTURE_STATE", None)
        if capture_state is not None:
            from vllm.config import CUDAGraphMode
            from vllm.forward_context import get_forward_context

            from vllm_gr.v1.beam import BEAM_DATA_VAR

            context = get_forward_context()
            beam_info = BEAM_DATA_VAR.get()
            if (
                context.cudagraph_runtime_mode == CUDAGraphMode.FULL
                and context.capturing
                and not capture_state["capturing"]
                and (not isinstance(beam_info, dict) or beam_info.get("beam_session") is None)
            ):
                from vllm_gr.v1.attention.backends.npu_standard_graph import (
                    capture_standard_fia,
                )

                capture_standard_fia(
                    output,
                    query,
                    key_cache,
                    value_cache,
                    attn_metadata,
                    self.scale,
                    layer.layer_name,
                    context.model_instance.vllm_config.model_config.max_model_len,
                )
                return output

        ops.prefill_attention(
            output=output,
            query=query,
            key_cache=key_cache,
            value_cache=value_cache,
            attn_metadata=attn_metadata,
            sliding_window_size=sliding_window_size,
            scale=self.scale,
            logits_soft_cap=self.logits_soft_cap,
            s_aux=self.sinks,
            alibi_slopes=self.alibi_slopes,
        )

        return output


class AscendBeamAttentionBackend(BeamAttentionBackend):
    @staticmethod
    def get_impl_cls():
        return AscendBeamAttentionImpl

    @staticmethod
    def get_builder_cls():
        from .metadata import AscendBeamAttentionMetadataBuilder

        return AscendBeamAttentionMetadataBuilder

    @classmethod
    def get_preferred_block_size(cls, default_block_size: int) -> int:
        # Preserve the Ascend-compatible block size that
        # the Ascend config service applies to the running config (128).
        # vLLM 0.30's platform hook otherwise resolves an unspecified size back
        # to a 16-multiple geometry that the Ascend kernels and prefix-caching
        # block tables cannot represent.
        from vllm.config.vllm import get_current_vllm_config_or_none

        current = get_current_vllm_config_or_none()
        if current is not None and cls.supports_block_size(current.cache_config.block_size):
            return current.cache_config.block_size
        return super().get_preferred_block_size(default_block_size)

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_dtype_str: str = "",
    ) -> tuple[int, ...]:
        # vLLM 0.30 dropped this from the base class; vllm-ascend's NPU runner
        # calls it on the selected backend to size the pooled K/V cache, so the
        # shape must match what the Ascend kernels and this module's gather
        # helpers expect: a leading "2" that splits K from V, then a
        # token-major block view. Mirror vllm-ascend's own layout switch so an
        # explicit VLLM_KV_CACHE_LAYOUT=LBHNC/HND stays consistent with it.
        from vllm import envs as vllm_envs

        if vllm_envs.VLLM_KV_CACHE_LAYOUT in ("LBHNC", "HND"):
            return (2, num_blocks, num_kv_heads, block_size, head_size)
        return (2, num_blocks, block_size, num_kv_heads, head_size)
