# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""MUSA graph adapter for V1 Prefill."""

from __future__ import annotations

from contextlib import AbstractContextManager

import torch

from vllm_gr.v1.worker.gpu_prefill_graph_runner import BaseGPUPrefillGraphRunner


class MUSAPrefillGraphRunner(BaseGPUPrefillGraphRunner):
    """Capture V1 Prefill MUSA graphs on the worker stream."""

    graph_backend = "MUSA"

    @staticmethod
    def _new_graph() -> torch.musa.MUSAGraph:
        return torch.musa.MUSAGraph()

    @staticmethod
    def _graph_context(
        graph: torch.musa.MUSAGraph, pool: tuple[int, int] | None
    ) -> AbstractContextManager[None]:
        return torch.musa.graph(graph, pool=pool, stream=torch.musa.current_stream())
