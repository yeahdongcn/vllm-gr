# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Ascend attention context with fixed-address xllm inputs."""

from typing import Any

import torch

from vllm_gr.v1.beam.attention_context import BeamAttentionContext


class AscendBeamAttentionContext(BeamAttentionContext):
    def __init__(self, *args: Any, decode_mode: str = "cascade", **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.decode_mode = decode_mode
        # Both Ascend runner modes refresh these buffers outside model forward.
        # xllm kernels capture their addresses and read new values on replay.
        self.decode_step_1based_buf = torch.zeros(1, dtype=torch.int32, device=self.device)
        self.xllm_block_table_buf = torch.zeros(
            self.max_batch, dtype=torch.int32, device=self.device
        )
