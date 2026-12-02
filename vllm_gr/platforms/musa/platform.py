# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Any

from vllm_musa.platform import MUSAPlatform as NativeMUSAPlatform

from ..compat import require_runtime_version
from ..interface import BeamAttentionExecution, GRPlatform

if TYPE_CHECKING:
    from vllm_gr.config import GRConfig
    from vllm_gr.v1.beam.attention_context import BeamAttentionContext
    from vllm_gr.v1.worker.prefill_graph_common import BasePrefillGraphRunner

    from ..interface import BeamDecodeMetadataBuilder


class MUSAPlatform(GRPlatform, NativeMUSAPlatform):
    backend_id = "musa"
    canonical_constraint_backend = "cuda"
    native_platform_type = NativeMUSAPlatform
    default_use_v2_model_runner = False
    default_worker_decision = True

    def get_gr_worker_cls(self) -> str:
        return "vllm_gr.v1.worker.musa.worker.MUSAGRWorker"

    def check_environment(self) -> dict[str, str]:
        return {"vllm": require_runtime_version("vllm", "0.32.0")}

    supports_unconstrained = True

    beam_attention_backend_cls = (
        "vllm_gr.v1.attention.backends.musa.beam_attn.MUSABeamAttentionBackend"
    )

    def create_beam_context(
        self, runner: Any, gr_cfg: GRConfig, *, max_batch: int = 1
    ) -> BeamAttentionContext:
        from vllm_gr.v1.beam.attention_context import BeamAttentionContext
        from vllm_gr.v1.worker.gr_context import _create_beam_context

        return _create_beam_context(
            runner, gr_cfg, max_batch=max_batch, context_cls=BeamAttentionContext
        )

    def get_beam_decode_metadata_builder(self, runner: Any) -> BeamDecodeMetadataBuilder:
        from vllm_gr.v1.attention.backends.beam_attn_metadata import (
            BeamAttentionMetadata,
        )
        from vllm_gr.v1.attention.backends.beam_attn_metadata_async import (
            build_async_metadata,
        )

        return partial(build_async_metadata, metadata_cls=BeamAttentionMetadata)

    def get_attention_execution(self) -> BeamAttentionExecution:
        from .attention import EagerBeamAttention

        return EagerBeamAttention()

    def get_prefill_graph_runner_class(self) -> type[BasePrefillGraphRunner]:
        from vllm_gr.v1.worker.cuda.v1.gpu_prefill_graph_runner import (
            GPUPrefillGraphRunner,
        )

        return GPUPrefillGraphRunner
