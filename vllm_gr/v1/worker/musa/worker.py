# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

from vllm.v1.worker.workspace import init_workspace_manager
from vllm_musa.native_arch import check_device_arch
from vllm_musa.worker import MTGPUWorker

from ..cuda.worker import CudaGRWorker


class MUSAGRWorker(CudaGRWorker, MTGPUWorker):
    """Select the GR model runner through the vLLM-MUSA worker."""

    gr_device_type = "musa"

    def _check_device_arch(self) -> None:
        check_device_arch(self.device)

    def init_gr_workspace(self, num_ubatches: int) -> None:
        init_workspace_manager(self.device, num_ubatches)
