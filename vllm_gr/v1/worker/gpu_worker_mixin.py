# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

from vllm.config import VllmConfig

from vllm_gr.v1.worker.gr_context import get_beam_graph_runtime_stats
from vllm_gr.v1.worker.gr_gc import freeze_gc_after_warmup
from vllm_gr.v1.worker.hot_update import reload_trie


class GRGPUWorkerMixin:
    vllm_config: VllmConfig
    use_v2_model_runner: bool

    get_gr_beam_graph_runtime_stats = get_beam_graph_runtime_stats
    gr_freeze_gc_after_warmup = freeze_gc_after_warmup
    reload_trie = reload_trie

    def _install_gr_platform(self) -> None:
        from vllm_gr.platforms import install_gr_platform_on_worker

        # Install GR before the device setup builds a model runner.
        install_gr_platform_on_worker(self.vllm_config)

    def get_model_runner_cls(self):
        if self.use_v2_model_runner:
            from .cuda.v2.model_runner import CudaGRModelRunnerV2

            return CudaGRModelRunnerV2
        from .cuda.v1.model_runner import CudaGRModelRunnerV1

        return CudaGRModelRunnerV1
