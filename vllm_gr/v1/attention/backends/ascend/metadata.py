# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Ascend metadata storage and FIA causal mask ownership."""

from dataclasses import dataclass, field

import torch

from vllm_gr.v1.attention.backends.beam_attn_metadata import (
    BeamAttentionMetadata,
    BeamAttentionMetadataBuilder,
)


@dataclass
class AscendBeamAttentionMetadata(BeamAttentionMetadata):
    npu_causal_atten_mask: torch.Tensor | None = None
    # Only dedicated padded captures use BSND; live/native metadata stays TND.
    prefill_fia_layout: str = "TND"
    # Graph-owned scratch, never shared across independent model runners.
    bsnd_resources: dict = field(default_factory=dict)


class AscendBeamAttentionMetadataBuilder(BeamAttentionMetadataBuilder):
    metadata_cls = AscendBeamAttentionMetadata
    fixed_buffer_metadata = True
    non_blocking_uploads = True
    slice_identity_block_rows = True

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self.npu_causal_atten_mask = (
            torch.triu(torch.ones(2048, 2048), diagonal=1).to(torch.int8).to(self.device)
        )

    def _make_metadata(self, **kwargs) -> BeamAttentionMetadata:
        kwargs["npu_causal_atten_mask"] = self.npu_causal_atten_mask
        return super()._make_metadata(**kwargs)
