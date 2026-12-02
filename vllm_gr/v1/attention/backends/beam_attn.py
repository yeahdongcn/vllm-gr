# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# Adapted from https://github.com/vllm-project/vllm

"""Beam attention over a shared paged prefix and persistent per-beam suffix KV."""

from functools import cached_property
from typing import Any, ClassVar

import torch
from vllm.config.cache import CacheDType
from vllm.model_executor.models.utils import extract_layer_index
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionImpl,
    AttentionType,
    MultipleOf,
)

from vllm_gr.v1.attention.backends.beam_attn_metadata import (
    BeamAttentionMetadata,
    BeamAttentionMetadataBuilder,
    require_beam_decode_session,
)


def _get_platform_execution_module() -> Any:
    from vllm_gr.platforms import get_current_gr_platform

    return get_current_gr_platform().get_attention_execution()


class BeamAttentionImpl(AttentionImpl):
    """Shared Beam routing; subclasses own device layout, validation and graph work."""

    can_return_lse_for_decode: bool = True
    required_execution_methods: ClassVar[tuple[str, ...]] = (
        "reshape_and_cache",
        "cache_unshared_kv",
    )

    @cached_property
    def execution(self) -> Any:
        """Bootstrap implementation until this layer's runner publishes its binding."""
        return _get_platform_execution_module()

    def bind_gr_attention_execution(self, execution: Any) -> None:
        self.execution = execution

    def release_gr_attention_execution(self, execution: Any) -> None:
        if vars(self).get("execution") is execution:
            del self.execution

    def validate_execution(self, execution: Any) -> None:
        """Verify the loaded layer can use this executor before publishing it."""
        for primitive in self.required_execution_methods:
            if not callable(getattr(execution, primitive, None)):
                raise RuntimeError(f"Beam attention executor is missing {primitive}()")
        if self.sinks is not None and not callable(getattr(execution, "supports_sinks", None)):
            raise RuntimeError("Beam attention executor is missing supports_sinks()")
        if execution is self.execution:
            return
        if self.sinks is not None and not execution.supports_sinks():
            raise RuntimeError("Bound attention executor does not support the loaded layer's sinks")

    def _kv_cache_views(
        self, kv_cache: torch.Tensor | tuple[torch.Tensor, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if isinstance(kv_cache, tuple):
            return kv_cache
        raise NotImplementedError("The attention implementation must define its KV cache layout")

    def _validate_options(self, *, sliding_window, alibi_slopes, logits_soft_cap, sinks):
        """Validate device-specific features before allocating layer state."""

    def _initialize_backend(self, config: Any) -> None:
        self.batch_invariant_enabled = False
        self.supports_quant_query_input = True

    def _validate_kv_cache_dtype(self) -> None:
        if self.kv_cache_dtype not in ("auto", "float16", "bfloat16"):
            raise NotImplementedError("BeamAttention does not support this kv-cache dtype")

    def _run_cascade_attention(
        self, output, query, key_cache, value_cache, attn_metadata, *, beam_pool=None
    ) -> None:
        raise NotImplementedError("The attention implementation must define its cascade call")

    def _cache_scales(self, layer):
        return None, None

    def _view_kv_cache(self, key_cache, value_cache):
        return key_cache, value_cache

    def _cache_beam_kv(self, pool, key, value, session, metadata):
        self.execution.cache_unshared_kv(
            pool.unshared_key,
            pool.unshared_value,
            key,
            value,
            session.slot,
            session.decode_step,
            beam_session=session,
        )

    def _select_beam_rows(
        self, tensor: torch.Tensor, metadata: BeamAttentionMetadata
    ) -> torch.Tensor:
        return tensor[metadata.prefix_indices]

    def _cache_kv(self, layer, key, value, key_cache, value_cache, metadata):
        if self.kv_sharing_target_layer_name is None and key is not None and value is not None:
            k_scale, v_scale = self._cache_scales(layer)
            self.execution.reshape_and_cache(
                key,
                value,
                key_cache,
                value_cache,
                metadata.slot_mapping,
                self.kv_cache_dtype,
                k_scale,
                v_scale,
            )

    def _run_prefill_attention(
        self, output, query, key_cache, value_cache, attn_metadata, *, key, value
    ) -> None:
        raise NotImplementedError("The attention implementation must define its prefill call")

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        alibi_slopes: list[float] | None,
        sliding_window: int | None,
        kv_cache_dtype: str,
        logits_soft_cap: float | None = None,
        attn_type: AttentionType = AttentionType.DECODER,
        kv_sharing_target_layer_name: str | None = None,
        sinks: torch.Tensor | None = None,
    ) -> None:
        self._validate_options(
            sliding_window=sliding_window,
            alibi_slopes=alibi_slopes,
            logits_soft_cap=logits_soft_cap,
            sinks=sinks,
        )

        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = float(scale)
        self.num_kv_heads = num_kv_heads
        if alibi_slopes is not None:
            alibi_slopes = torch.tensor(alibi_slopes, dtype=torch.float32)
        self.alibi_slopes = alibi_slopes
        if sliding_window is None:
            self.sliding_window = (-1, -1)
        elif attn_type == AttentionType.ENCODER_ONLY:
            self.sliding_window = (sliding_window - 1, sliding_window - 1)
        else:
            self.sliding_window = (sliding_window - 1, 0)
        self.kv_cache_dtype = kv_cache_dtype
        if logits_soft_cap is None:
            logits_soft_cap = 0
        self.logits_soft_cap = logits_soft_cap
        self.kv_sharing_target_layer_name = kv_sharing_target_layer_name

        self.num_queries_per_kv = self.num_heads // self.num_kv_heads
        self.attn_type = attn_type
        platform_execution = self.execution
        self._validate_kv_cache_dtype()

        self.sinks = sinks
        if self.sinks is not None:
            if not callable(getattr(platform_execution, "supports_sinks", None)):
                raise RuntimeError("Beam attention executor is missing supports_sinks()")
            if not platform_execution.supports_sinks():
                raise NotImplementedError("The selected attention executor does not support sinks")
            if self.sinks.shape[0] != num_heads:
                raise ValueError(
                    "Sinks must have the same number of heads as the number of heads in the layer"
                )
        from vllm.config import get_current_vllm_config_or_none

        from vllm_gr.config import GRConfig

        config = GRConfig.from_vllm_config(get_current_vllm_config_or_none())
        self._initialize_backend(config)
        self.use_cascade = True

    def forward(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: BeamAttentionMetadata,
        output: torch.Tensor | None = None,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert output is not None, "Output tensor must be provided."

        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError(
                "fused output quantization is not yet supported for BeamAttentionImpl"
            )
        if attn_metadata is None:
            return output.fill_(0)

        if getattr(attn_metadata, "is_prefill_graph_exec", False):
            return self.prefill_forward(
                layer=layer,
                query=query,
                key=key,
                value=value,
                kv_cache=kv_cache,
                attn_metadata=attn_metadata,
                output=output,
            )

        key_cache, value_cache = self._kv_cache_views(kv_cache)

        # --- Incremental decode path for beam decode ---
        # Beam decode requires a live session: append current KV to its pool
        # and run cascade attention over the paged prefix and pooled suffix.
        beam_session = getattr(attn_metadata, "beam_session", None)
        is_beam_decode = getattr(attn_metadata, "is_beam_decode", False)

        if is_beam_decode or getattr(attn_metadata, "prefix_indices", None) is not None:
            beam_session = require_beam_decode_session(attn_metadata)
            # Cache only the layer index. The pool object is session-specific:
            # multi-request GPU execution replaces each physical [B, W, ...]
            # pool with a request-major [1, B*W, ...] view. Reusing the pool
            # cached by the startup B=1 capture would bypass that view and make
            # later kernels address neighbouring request slots by logically
            # indexing past W.
            layer_idx = getattr(layer, "_beam_pool_index", None)
            if layer_idx is None:
                layer_name = getattr(layer, "layer_name", "")
                layer_idx = extract_layer_index(layer_name)
                layer._beam_pool_index = layer_idx
            pools = getattr(beam_session, "pools", ())
            if not 0 <= layer_idx < len(pools) or pools[layer_idx] is None:
                raise RuntimeError("Beam decode requires a KV pool for the attention layer")
            pool = pools[layer_idx]

            # Extract the beam tokens' KV from the key/value tensors (they
            # contain all scheduled tokens).  The gather runs inside the
            # captured graph: fancy indexing allocates from the graph pool
            # (address-stable across replays) and re-gathers from the
            # fixed-address prefix_indices buffer each replay.
            if attn_metadata.prefix_indices is not None:
                # Beam tokens at prefix_indices positions (always set on the
                # incremental decode path, mixed or pure batch alike).
                beam_key = self._select_beam_rows(key, attn_metadata)
                beam_value = self._select_beam_rows(value, attn_metadata)
            else:
                # Fallback kept for callers that do not set prefix_indices;
                # the incremental path always sets it (see beam_attn_metadata).
                beam_key = key
                beam_value = value

            self._cache_beam_kv(pool, beam_key, beam_value, beam_session, attn_metadata)

            self._run_cascade_attention(
                output=output,
                query=query,
                key_cache=key_cache,
                value_cache=value_cache,
                attn_metadata=attn_metadata,
                beam_pool=pool,
            )

            return output

        # --- Standard path (non-beam or prefill) ---
        self._cache_kv(layer, key, value, key_cache, value_cache, attn_metadata)
        key_cache, value_cache = self._view_kv_cache(key_cache, value_cache)

        self._run_cascade_attention(
            output=output,
            query=query,
            key_cache=key_cache,
            value_cache=value_cache,
            attn_metadata=attn_metadata,
        )

        return output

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
        key_cache, value_cache = self._kv_cache_views(kv_cache)

        self._cache_kv(layer, key, value, key_cache, value_cache, attn_metadata)
        key_cache, value_cache = self._view_kv_cache(key_cache, value_cache)
        self._run_prefill_attention(
            output=output,
            query=query,
            key_cache=key_cache,
            value_cache=value_cache,
            attn_metadata=attn_metadata,
            key=key,
            value=value,
        )

        return output


class BeamAttentionBackend(AttentionBackend):
    """Common Beam backend contract, independent of a hardware identity."""

    accept_output_buffer = True
    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.float16, torch.bfloat16]

    @staticmethod
    def get_supported_kernel_block_sizes(spec=None) -> list[int | MultipleOf]:
        return [MultipleOf(16)]

    @staticmethod
    def get_name() -> str:
        return "CUSTOM"

    @classmethod
    def supports_attn_type(cls, attn_type: str) -> bool:
        return attn_type == AttentionType.DECODER

    @staticmethod
    def get_impl_cls() -> type["BeamAttentionImpl"]:
        return BeamAttentionImpl

    @staticmethod
    def get_builder_cls() -> type["BeamAttentionMetadataBuilder"]:
        return BeamAttentionMetadataBuilder

    @classmethod
    def supports_head_size(cls, head_size: int) -> bool:
        return 0 < head_size <= 256 and head_size % 8 == 0

    @classmethod
    def supports_batch_invariance(cls) -> bool:
        return False

    @classmethod
    def supports_kv_cache_dtype(cls, kv_cache_dtype: CacheDType | None) -> bool:
        return kv_cache_dtype in (None, "auto", "float16", "bfloat16")

    @classmethod
    def supports_sink(cls) -> bool:
        return False

    @classmethod
    def supports_compute_capability(cls, capability) -> bool:
        return True

    @classmethod
    def supports_combination(
        cls,
        head_size,
        dtype,
        kv_cache_dtype,
        block_size,
        use_mla,
        has_sink,
        use_sparse,
        use_mm_prefix,
        device_capability,
    ) -> str | None:
        if dtype not in cls.supported_dtypes:
            return f"Unsupported dtype {dtype}."
        if not cls.supports_head_size(head_size):
            return f"Unsupported head_size={head_size}."
        if not cls.supports_kv_cache_dtype(kv_cache_dtype):
            return f"Unsupported kv_cache_dtype={kv_cache_dtype}."
        if not cls.supports_block_size(block_size):
            return f"Unsupported block_size={block_size}."
        if not cls.supports_compute_capability(device_capability):
            return "Unsupported device capability."
        if has_sink and not cls.supports_sink():
            return "No attention sink support."
        if use_mla:
            return "No MLA support."
        if use_sparse:
            return "No sparse support."
        if use_mm_prefix:
            return "No multimodal prefix support."
        return None
