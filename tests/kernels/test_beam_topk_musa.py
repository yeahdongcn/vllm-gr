# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

import pytest
import torch

from vllm_gr.platforms.musa.topk import full_vocabulary_topk_out

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


def test_full_vocabulary_topk_handles_ties_and_invalid_rows() -> None:
    logits = torch.tensor(
        [[2.0, 2.0, 1.0, torch.nan], [torch.inf, torch.nan, -torch.inf, torch.nan]]
    )
    token_ids = torch.empty((2, 3), dtype=torch.int32)
    logprobs = torch.empty((2, 3))
    valid_mask = torch.empty((2, 3), dtype=torch.bool)
    valid_counts = torch.empty(2, dtype=torch.int32)

    full_vocabulary_topk_out(
        logits, torch.tensor([0.0, 2.0]), token_ids, logprobs, valid_mask, valid_counts
    )

    assert token_ids.tolist() == [[0, 1, 2], [-1, -1, -1]]
    assert valid_counts.tolist() == [3, 0]
    assert valid_mask.tolist() == [[True, True, True], [False, False, False]]
    torch.testing.assert_close(logprobs[0], logits[0, :3].log_softmax(dim=0))
    assert torch.isneginf(logprobs[1]).all()
