# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
from __future__ import annotations

import torch

from vllm_gr.v1.attention.backends.beam_attn import (
    BeamAttentionBackend,
    BeamAttentionImpl,
)
from vllm_gr.v1.attention.backends.beam_attn_metadata import (
    BeamAttentionMetadataBuilder,
)


class MUSABeamAttentionMetadataBuilder(BeamAttentionMetadataBuilder):
    fixed_buffer_metadata = True
    device_seqlens = True


class MUSABeamAttentionImpl(BeamAttentionImpl):
    def _kv_cache_views(
        self, kv_cache: torch.Tensor | tuple[torch.Tensor, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if isinstance(kv_cache, tuple):
            return kv_cache
        key_cache, value_cache = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)
        return key_cache, value_cache

    def _cache_scales(self, layer):
        return layer._k_scale, layer._v_scale

    def _cache_beam_kv(self, pool, key, value, session, metadata) -> None:
        decode_step_buf = getattr(session.context, "decode_step_buf", None)
        if decode_step_buf is None or decode_step_buf.device.type != "musa":
            super()._cache_beam_kv(pool, key, value, session, metadata)
            return

        from vllm_gr.ops.cuda.beam_kv_cache import cache_unshared_kv_graph

        # The persistent runner advances the device step in eager and graph mode.
        cache_unshared_kv_graph(
            pool.unshared_key,
            pool.unshared_value,
            key,
            value,
            session.slot,
            decode_step_buf,
            active_mask=metadata.beam_active_mask,
        )

    def _validate_options(self, *, sliding_window, alibi_slopes, logits_soft_cap, sinks):
        if (
            sliding_window is not None
            or alibi_slopes is not None
            or logits_soft_cap
            or sinks is not None
        ):
            raise NotImplementedError("MUSA Beam requires plain causal attention")

    required_execution_methods = (
        *BeamAttentionImpl.required_execution_methods,
        "cascade_attention",
        "prefill_attention",
    )

    def _run_cascade_attention(
        self, output, query, key_cache, value_cache, attn_metadata, *, beam_pool=None
    ) -> None:
        self.execution.cascade_attention(
            output=output,
            query=query,
            key_cache=key_cache,
            value_cache=value_cache,
            attn_metadata=attn_metadata,
            sliding_window_size=self.sliding_window,
            scale=self.scale,
            logits_soft_cap=self.logits_soft_cap,
            vllm_flash_attn_version=None,
            beam_pool=beam_pool,
        )

    def _run_prefill_attention(
        self, output, query, key_cache, value_cache, attn_metadata, *, key, value
    ) -> None:
        self.execution.prefill_attention(
            output=output,
            query=query,
            key_cache=key_cache,
            value_cache=value_cache,
            attn_metadata=attn_metadata,
            sliding_window_size=self.sliding_window,
            scale=self.scale,
            logits_soft_cap=self.logits_soft_cap,
            vllm_flash_attn_version=None,
        )


class MUSABeamAttentionBackend(BeamAttentionBackend):
    @staticmethod
    def get_impl_cls() -> type[MUSABeamAttentionImpl]:
        return MUSABeamAttentionImpl

    @staticmethod
    def get_builder_cls() -> type[MUSABeamAttentionMetadataBuilder]:
        return MUSABeamAttentionMetadataBuilder
