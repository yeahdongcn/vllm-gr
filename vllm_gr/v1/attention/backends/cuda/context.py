# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""CUDA attention context policy and persistent reorder resources."""

from typing import Any

import torch

from vllm_gr.v1.beam.attention_context import BeamAttentionContext


class CudaBeamAttentionContext(BeamAttentionContext):
    def __init__(
        self,
        max_batch: int,
        max_beams: int,
        num_kv_heads: int,
        max_decode_steps: int,
        head_dim: int,
        num_layers: int,
        device: torch.device,
        dtype: torch.dtype,
        *,
        enable_short_suffix_attention: bool = False,
    ):
        if enable_short_suffix_attention:
            if device.type != "cuda":
                raise ValueError("Short suffix attention requires CUDA")
            if max_decode_steps < 1:
                raise ValueError("Short suffix attention requires positive pool capacity")
            from vllm_gr.v1.attention.backends.beam_attn_gpu import (
                short_suffix_head_size_supported,
            )

            if not short_suffix_head_size_supported(head_dim) or dtype not in (
                torch.float16,
                torch.bfloat16,
                torch.float32,
            ):
                raise ValueError(
                    "Short suffix attention requires a FlashAttention-compatible "
                    "head size (multiple of 8, at most 256) and FP16/BF16/FP32"
                )
        super().__init__(
            max_batch,
            max_beams,
            num_kv_heads,
            max_decode_steps,
            head_dim,
            num_layers,
            device,
            dtype,
        )
        self.enable_short_suffix_attention = enable_short_suffix_attention
        # Construct once, before capture, for the fused all-layer KV reorder.
        self.pool_key_ptrs = torch.tensor(
            [pool.unshared_key.data_ptr() for pool in self.pools], dtype=torch.int64, device=device
        )
        self.pool_value_ptrs = torch.tensor(
            [pool.unshared_value.data_ptr() for pool in self.pools],
            dtype=torch.int64,
            device=device,
        )


def create_beam_context(runner: Any, gr_cfg: Any, max_batch: int = 1) -> BeamAttentionContext:
    from vllm_gr.v1.worker.gr_context import _create_beam_context

    return _create_beam_context(
        runner,
        gr_cfg,
        max_batch=max_batch,
        context_cls=CudaBeamAttentionContext,
        enable_short_suffix_attention=gr_cfg.enable_short_suffix_attention,
    )
