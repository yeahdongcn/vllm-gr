# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Shared eligibility, slicing policy and projection scratch for CUDA Beam Decode."""

from collections.abc import Iterator
from typing import Any, cast

import torch

from vllm_gr.ops.cuda.unconstrained_topk_mcap import LOCAL_TILE_SIZE

SLICE_AUTO = -1
HEAD_SLICE_MIN_COLS = 16384
HEAD_SLICE_MAX_COLS = 32768


def eligible_head(worker: Any) -> tuple[torch.Tensor, Any] | None:
    """Return a plain local weight only when direct GEMM preserves native semantics."""
    from vllm import envs
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        UnquantizedEmbeddingMethod,
        VocabParallelEmbedding,
    )

    parallel = getattr(worker, "parallel_config", None)
    if (
        envs.VLLM_BATCH_INVARIANT
        or parallel is None
        or parallel.tensor_parallel_size != 1
        or parallel.pipeline_parallel_size != 1
        or getattr(worker, "lora_config", None) is not None
        or getattr(worker.model_config, "quantization", None) is not None
    ):
        return None
    model = getattr(worker, "model", None)
    head = getattr(model, "lm_head", None)
    processor = getattr(model, "logits_processor", None)
    if (
        not isinstance(head, VocabParallelEmbedding)
        or type(head.quant_method) is not UnquantizedEmbeddingMethod
        or type(processor) is not LogitsProcessor
        or processor.logits_as_input
        or processor.soft_cap is not None
        or processor.scale != 1.0
        or getattr(head, "bias", None) is not None
    ):
        return None
    weight = head.weight
    if (
        weight.device.type != "cuda"
        or not weight.is_contiguous()
        or weight.ndim != 2
        or weight.dtype not in (torch.bfloat16, torch.float16)
        # Direct GEMM writes in the weight dtype, not the configured override.
        or processor.head_dtype not in (None, weight.dtype)
        or weight.shape[0] < processor.org_vocab_size
    ):
        return None
    return weight, processor


def projection_accepts(hidden: torch.Tensor, weight_t: torch.Tensor) -> bool:
    return (
        hidden.ndim == 2
        and hidden.shape[0] > 0
        and hidden.shape[1] == weight_t.shape[0]
        and hidden.dtype == weight_t.dtype
        and hidden.device == weight_t.device
        and hidden.is_contiguous()
    )


def head_slice_plan(
    rows: int,
    vocab_size: int,
    itemsize: int,
    cols: int,
    min_rows: int,
    max_bytes: int,
    *,
    alignment: int = LOCAL_TILE_SIZE,
    min_cols: int = HEAD_SLICE_MIN_COLS,
    extra_bytes_per_row: int = 0,
) -> tuple[bool, int]:
    """Plan a slice; constrained reductions also budget their per-row storage."""
    if cols == 0 or rows <= 0 or vocab_size <= 0:
        return False, 0
    forced = cols != SLICE_AUTO
    if not forced:
        cols = -(-(vocab_size // 6) // alignment) * alignment
    cols = min(max(cols - cols % alignment, min_cols), HEAD_SLICE_MAX_COLS)
    while max_bytes > 0 and cols > min_cols:
        if rows * (cols * itemsize + extra_bytes_per_row) <= max_bytes:
            break
        cols = max(cols // 2, min_cols)
    cols -= cols % alignment
    bytes_per_row = cols * itemsize + extra_bytes_per_row
    if bytes_per_row >= vocab_size * itemsize:
        return False, 0
    # Preserve #565's soft tile floor for the existing unconstrained deployment.
    if extra_bytes_per_row and max_bytes > 0 and rows * bytes_per_row > max_bytes:
        return False, 0
    return forced or rows >= min_rows, cols


def project_slices(
    hidden: torch.Tensor, weight_t: torch.Tensor, tile: torch.Tensor
) -> Iterator[tuple[int, torch.Tensor]]:
    """Project a compact block, then let its reducer finish before reusing it."""
    rows, cols = tile.shape
    vocab_size = weight_t.shape[1]
    for start in range(0, vocab_size, cols):
        width = min(cols, vocab_size - start)
        target = tile.view(-1)[: rows * width].view(rows, width)
        torch.mm(hidden, weight_t[:, start : start + width], out=target)
        yield start, target


class ProjectionSliceWorkspace:
    """One slice allocation per ModelRunner, never captured by Forward graphs."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.tile: torch.Tensor | None = None
        self.candidates: torch.Tensor | None = None
        self.stats: torch.Tensor | None = None
        self._stream: torch.cuda.Stream | None = None

    def _enter_stream(self) -> None:
        if self.device.type != "cuda":
            return
        stream = torch.cuda.current_stream(self.device)
        if self._stream is not None and self._stream != stream:
            stream.wait_stream(self._stream)
        self._stream = stream

    def _record(self, tensor: torch.Tensor) -> None:
        if self._stream is not None:
            tensor.record_stream(self._stream)

    def acquire_tile(self, rows: int, cols: int, dtype: torch.dtype) -> torch.Tensor:
        self._enter_stream()
        tile = self.tile
        if tile is None or tile.dtype != dtype or tile.shape[0] < rows or tile.shape[1] != cols:
            self.tile = None
            tile = None
            tile = self.tile = torch.empty((rows, cols), dtype=dtype, device=self.device)
        self._record(tile)
        return tile[:rows]

    def acquire_constrained(
        self, rows: int, cols: int, candidate_cols: int, dtype: torch.dtype, max_bytes: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Reuse compatible row capacity without exceeding the slice budget."""
        capacity = rows
        tile = self.tile
        if tile is not None and tile.shape[1] == cols and tile.dtype == dtype:
            retained_rows = tile.shape[0]
            retained_bytes = retained_rows * ((cols + candidate_cols) * tile.element_size() + 8)
            if not max_bytes or retained_bytes <= max_bytes:
                capacity = max(rows, retained_rows)
            else:
                # A new Trie can increase candidate storage while the live
                # batch is smaller than the previous high-water allocation.
                self.tile = None
        del tile

        if self.candidates is not None and (
            self.candidates.shape != (capacity, candidate_cols) or self.candidates.dtype != dtype
        ):
            self.candidates = None
        if self.stats is not None and self.stats.shape[0] != capacity:
            self.stats = None
        logits = self.acquire_tile(capacity, cols, dtype)
        candidates = self.candidates
        if candidates is None:
            candidates = self.candidates = torch.empty(
                (capacity, candidate_cols), dtype=dtype, device=self.device
            )
        stats = self.stats
        if stats is None:
            stats = self.stats = torch.empty((capacity, 2), dtype=torch.float32, device=self.device)
        self._record(candidates)
        self._record(stats)
        return logits[:rows], candidates[:rows], stats[:rows]

    def release(self) -> None:
        self.tile = self.candidates = self.stats = None
        self._stream = None

    @property
    def workspace_bytes(self) -> int:
        return sum(
            t.numel() * t.element_size()
            for t in (self.tile, self.candidates, self.stats)
            if t is not None
        )


def worker_slice_workspace(worker: Any, device: torch.device) -> ProjectionSliceWorkspace:
    workspace = getattr(worker, "_gr_head_slice_workspace", None)
    if workspace is None:
        workspace = worker._gr_head_slice_workspace = ProjectionSliceWorkspace(device)
    return cast(ProjectionSliceWorkspace, workspace)


def close_head_slice_workspace(runner: Any) -> None:
    """Release projection storage on full ModelRunner reload or shutdown."""
    workspace = getattr(runner, "_gr_head_slice_workspace", None)
    if workspace is not None:
        delattr(runner, "_gr_head_slice_workspace")
        workspace.release()
