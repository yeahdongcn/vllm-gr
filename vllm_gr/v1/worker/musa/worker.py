# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

from vllm_musa.worker import MTGPUWorker

from ..cuda.numpy_staging import install_numpy_staging
from ..gpu_worker_mixin import GRGPUWorkerMixin


class MUSAGRWorker(GRGPUWorkerMixin, MTGPUWorker):
    """Run native MUSA device setup with the GR model runner."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._install_gr_platform()

    def init_device(self) -> None:
        install_numpy_staging()
        super().init_device()

    def _make_model_runner(self):
        return self.get_model_runner_cls()(self.vllm_config, self.device)
