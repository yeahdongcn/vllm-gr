# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Persistent Beam Decode metadata over reusable GPU buffers."""

from __future__ import annotations

from copy import copy
from typing import TYPE_CHECKING, Any, TypeVar

from vllm_gr.v1.attention.backends.beam_attn_metadata import BeamAttentionMetadata

if TYPE_CHECKING:
    import torch

    from vllm_gr.v1.beam.session import BeamSearchSession

_Metadata = TypeVar("_Metadata", bound=BeamAttentionMetadata)


class GPUBeamAttentionBatch:
    """Zero-copy request-major attention view over contiguous Beam slots."""

    def __init__(
        self, sessions: tuple[BeamSearchSession, ...], *, width: int | None = None
    ) -> None:
        if not sessions:
            raise ValueError("GPU Beam attention batch must not be empty")
        first = sessions[0]
        self.sessions = sessions
        self.context = first.context
        self.slot = 0
        self.batch_size = len(sessions)
        self.request_width = first.beam_width if width is None else width
        self.beam_width = self.batch_size * self.request_width
        self.session_id = first.session_id
        if tuple(session.slot for session in sessions) != tuple(range(self.batch_size)):
            raise RuntimeError("GPU Beam batch requires contiguous ordered KV slots")
        if any(session.context is not self.context for session in sessions):
            raise RuntimeError("GPU Beam batch sessions must share one context")
        geometry = (first.beam_width, first.decode_step)
        if any((session.beam_width, session.decode_step) != geometry for session in sessions):
            raise RuntimeError("GPU Beam batch members changed width or Decode step")
        if not 1 <= self.request_width <= self.context.max_beams:
            raise RuntimeError("GPU Beam batch requires the configured exact Beam width")

        self.pools = []
        from vllm_gr.v1.beam.dynamic_width import get_stage_pools

        for source in get_stage_pools(self.context, self.request_width):
            pool = copy(source)
            storage_rows = self.batch_size * self.request_width
            pool.max_batch = 1
            pool.max_beams = storage_rows
            pool.unshared_key = source.unshared_key[: self.batch_size].reshape(
                1, storage_rows, *source.unshared_key.shape[2:]
            )
            pool.unshared_value = source.unshared_value[: self.batch_size].reshape(
                1, storage_rows, *source.unshared_value.shape[2:]
            )
            self.pools.append(pool)

    @property
    def is_active(self) -> bool:
        return all(session.is_active for session in self.sessions)

    @property
    def decode_step(self) -> int:
        return int(self.sessions[0].decode_step)

    @property
    def suffix_k_buf(self) -> torch.Tensor:
        rows = self.beam_width * self.context.max_decode_steps
        return self.context.suffix_k_buf[:rows]

    @property
    def suffix_v_buf(self) -> torch.Tensor:
        rows = self.beam_width * self.context.max_decode_steps
        return self.context.suffix_v_buf[:rows]


def build_async_metadata(
    *,
    metadata_cls: type[_Metadata],
    layout: dict[str, list[int]],
    views: dict[str, torch.Tensor],
    session: Any,
    mask: torch.Tensor,
    slots: torch.Tensor,
    block_size: int,
    max_model_len: int,
    num_heads: int,
    num_kv_heads: int,
    prefix_max_seq_len: int = 0,
    **metadata_options: Any,
) -> _Metadata:
    """Bind fresh Host geometry to fixed-address device input views."""
    if session is None or not session.is_active:
        raise RuntimeError("Beam decode requires an active beam session and KV pool")
    rows = len(layout["positions"])
    batch = len(layout["prefix_lengths"])
    width = rows // batch
    blocks = views["blocks"].view(batch, -1)
    return metadata_cls(
        num_actual_tokens=rows,
        num_reqs=batch,
        max_query_len=width,
        query_start_loc=views["query"],
        query_start_loc_cpu=list(layout["query"]),
        max_seq_len=max_model_len,
        seq_lens=views["sequence"],
        seq_lens_cpu=list(layout["sequence"]),
        block_table=blocks,
        slot_mapping=slots,
        is_beam_decode=True,
        beam_session=session,
        beam_active_mask=mask,
        prefix_indices=views["logits"],
        num_prefix_indices=rows,
        prefix_cu_seqlens_q_device=views["query"],
        prefix_seqlens_kv_device=views["prefix_lengths"],
        prefix_max_q_len=width,
        prefix_max_seq_len=prefix_max_seq_len
        or ((max_model_len + block_size - 1) // block_size) * block_size,
        prefix_block_table=blocks,
        prefix_seqlens_q_cpu=[width] * batch,
        prefix_cu_seqlens_q_cpu=list(layout["query"]),
        prefix_seqlens_kv_cpu=list(layout["prefix_lengths"]),
        suffix_cu_seqlens_q_device=views["suffix_query"],
        suffix_cu_seqlens_k_device=views["suffix_offsets"],
        suffix_seqlens_kv_device=views["suffix_lengths"],
        suffix_max_q_len=1,
        suffix_max_seq_len=session.context.max_decode_steps,
        suffix_seqlens_q_cpu=[1] * rows,
        suffix_cu_seqlens_q_cpu=list(layout["suffix_query"]),
        suffix_seqlens_kv_cpu=list(layout["suffix_lengths"]),
        suffix_cu_seqlens_kv_cpu=list(layout["suffix_offsets"]),
        incremental_suffix_kv_len=layout["suffix_lengths"][0],
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        block_size=block_size,
        **metadata_options,
    )
