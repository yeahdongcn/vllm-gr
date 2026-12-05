# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Stream a CUDA LM head into canonical candidate logits and full-window LSE."""

from typing import Any

import torch

from vllm_gr.config.models import deployment_for
from vllm_gr.constraints.backend import ConstraintMetadata
from vllm_gr.constraints.cuda_backend import CUDAConstraintBackend
from vllm_gr.ops.cuda.rec_constrained_topk import CONSTRAINED_SLICE_ALIGNMENT
from vllm_gr.ops.sliced_logits import get_vocab_slice
from vllm_gr.v1.worker.cuda.head_projection import (
    HEAD_SLICE_MIN_COLS,
    SLICE_AUTO,
    ProjectionSliceWorkspace,
    eligible_head,
    head_slice_plan,
    project_slices,
    projection_accepts,
    worker_slice_workspace,
)


class StreamingConstrainedHead:
    """One sampling plan over a concrete table, borrowing projection scratch."""

    def __init__(
        self,
        weight: torch.Tensor,
        backend: CUDAConstraintBackend,
        top_k: int,
        cols: int,
        workspace: ProjectionSliceWorkspace,
        max_bytes: int = 0,
    ) -> None:
        self.weight, self.backend = weight, backend
        self.top_k, self.cols, self.workspace = top_k, cols, workspace
        self.candidate_columns = backend.candidate_capacity(top_k)
        self.max_bytes = max_bytes

    @classmethod
    def for_worker(
        cls, worker: Any, backend: Any, rows: int, top_k: int, *, prewarm: bool = False
    ) -> "StreamingConstrainedHead | None":
        if not isinstance(backend, CUDAConstraintBackend):
            return None
        settings = deployment_for(getattr(worker, "vllm_config", None))
        request = SLICE_AUTO if settings.head_slice == "auto" else int(settings.head_slice)
        if not request or (
            request == SLICE_AUTO and not prewarm and rows < settings.head_slice_min_rows
        ):
            return None
        projection = eligible_head(worker)
        if projection is None:
            return None
        weight, processor = projection
        offset, size = backend.projected_vocab_window
        native_window = get_vocab_slice(processor) or (0, processor.org_vocab_size)
        if (
            (offset, size) != native_window
            or offset < 0
            or offset + size > processor.org_vocab_size
        ):
            return None
        itemsize = weight.element_size()
        max_bytes = int(settings.head_slice_max_mb * 2**20)
        sliced, cols = head_slice_plan(
            rows,
            size,
            itemsize,
            request,
            0 if prewarm else settings.head_slice_min_rows,
            max_bytes,
            alignment=CONSTRAINED_SLICE_ALIGNMENT,
            min_cols=HEAD_SLICE_MIN_COLS if request == SLICE_AUTO else CONSTRAINED_SLICE_ALIGNMENT,
            extra_bytes_per_row=backend.candidate_capacity(top_k) * itemsize + 8,
        )
        if not sliced:
            return None
        workspace = (
            ProjectionSliceWorkspace(weight.device)
            if prewarm
            else worker_slice_workspace(worker, weight.device)
        )
        return cls(weight[offset : offset + size], backend, top_k, cols, workspace, max_bytes)

    def supports(self, hidden: torch.Tensor) -> bool:
        return projection_accepts(hidden, self.weight.T)

    def select(
        self,
        hidden: torch.Tensor,
        prefixes: torch.Tensor,
        temperatures: torch.Tensor,
        outputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        counts: torch.Tensor,
        device_step: torch.Tensor | None,
        current_step: int = 0,
        trie_ids: torch.Tensor | None = None,
    ) -> None:
        rows = hidden.shape[0]
        if not self.supports(hidden):
            raise ValueError("streaming head requires matching contiguous hidden states")
        if any(tuple(output.shape) != (rows, self.top_k) for output in outputs):
            raise ValueError("streaming head candidate output geometry changed")
        tile, candidates, stats = self.workspace.acquire_constrained(
            rows, self.cols, self.candidate_columns, self.weight.dtype, self.max_bytes
        )
        self.backend.select_slices_out_unchecked(
            project_slices(hidden, self.weight.T, tile),
            ConstraintMetadata(prefixes, temperatures, current_step, self.top_k, trie_ids=trie_ids),
            (*outputs, counts),
            candidate_logits=candidates,
            denominator_stats=stats,
            device_step=device_step,
        )


@torch.inference_mode()
def prewarm_streaming_constrained_head(worker: Any, backend: Any, top_k: int) -> None:
    """Prepare the Decode Triton variants before publishing a compatible Trie."""
    head = StreamingConstrainedHead.for_worker(worker, backend, 1, top_k, prewarm=True)
    if head is None:
        return

    # Grid size and counts do not specialize either kernel. Use the production
    # prefix stride and a device step; multi-Trie dispatch also has selectors.
    # The device step value is read by the kernel and is not a specialization.
    device = head.weight.device
    hidden = torch.zeros((1, head.weight.shape[1]), dtype=head.weight.dtype, device=device)
    prefix = torch.full((1, 3), -1, dtype=torch.int32, device=device)
    temperature = torch.ones(1, dtype=torch.float32, device=device)
    step = torch.zeros(1, dtype=torch.int32, device=device)
    trie_ids = torch.zeros_like(step) if backend.info.table_metadata.trie_count > 1 else None
    outputs = (
        torch.empty((1, top_k), dtype=torch.int32, device=device),
        torch.empty((1, top_k), dtype=torch.float32, device=device),
        torch.empty((1, top_k), dtype=torch.bool, device=device),
    )
    counts = torch.empty(1, dtype=torch.int32, device=device)
    head.select(hidden, prefix, temperature, outputs, counts, step, trie_ids=trie_ids)
    torch.accelerator.synchronize(device)
