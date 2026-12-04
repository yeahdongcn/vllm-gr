# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""CUDA graph adapter and compatibility imports for V1 Prefill."""

from contextlib import AbstractContextManager

import torch

from vllm_gr.utils.npu_adapter import is_cuda_available
from vllm_gr.v1.worker.gpu_prefill_graph_runner import (
    BaseGPUPrefillGraphRunner,
    _capture_dummy_positions,
)
from vllm_gr.v1.worker.prefill_capture_plan import (
    _capture_eligible_request_counts,
    _capture_query_len,
    _capture_request_counts,
    _capture_request_lengths,
    plan_prefill_capture,
)

__all__ = [
    "GPUPrefillGraphRunner",
    "_capture_dummy_positions",
    "_capture_eligible_request_counts",
    "_capture_query_len",
    "_capture_request_counts",
    "_capture_request_lengths",
    "plan_prefill_capture",
]


class GPUPrefillGraphRunner(BaseGPUPrefillGraphRunner):
    """Capture V1 Prefill CUDA graphs on the worker stream."""

    graph_backend = "CUDA"

    def _capture_available(self) -> bool:
        return is_cuda_available()

    @staticmethod
    def _new_graph() -> torch.cuda.CUDAGraph:
        return torch.cuda.CUDAGraph()

    @staticmethod
    def _graph_context(
        graph: torch.cuda.CUDAGraph, pool: tuple[int, int] | None
    ) -> AbstractContextManager[None]:
        return torch.cuda.graph(graph, pool=pool, stream=torch.cuda.current_stream())
