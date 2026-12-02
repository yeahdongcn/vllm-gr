# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
from __future__ import annotations

from typing import TYPE_CHECKING

from vllm_musa.platform import MUSAPlatform as NativeMUSAPlatform

from ..compat import require_runtime_version
from ..interface import BeamAttentionExecution, GRPlatform

if TYPE_CHECKING:
    from vllm_gr.v1.worker.prefill_graph_common import BasePrefillGraphRunner


class MUSAPlatform(GRPlatform, NativeMUSAPlatform):
    backend_id = "musa"
    native_platform_type = NativeMUSAPlatform
    default_use_v2_model_runner = False

    def get_gr_worker_cls(self) -> str:
        return "vllm_gr.v1.worker.musa.worker.MUSAGRWorker"

    def check_environment(self) -> dict[str, str]:
        return {"vllm": require_runtime_version("vllm", "0.32.0")}

    supports_unconstrained = True

    def get_attention_execution(self) -> BeamAttentionExecution:
        from .attention import EagerBeamAttention

        return EagerBeamAttention()

    def get_prefill_graph_runner_class(self) -> type[BasePrefillGraphRunner]:
        from vllm_gr.v1.worker.cuda.v1.gpu_prefill_graph_runner import (
            GPUPrefillGraphRunner,
        )

        return GPUPrefillGraphRunner
