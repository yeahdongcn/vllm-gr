# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

import pytest
import torch

from vllm_gr.platforms.musa.attention import reorder_suffix_kv

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    ("parent_ids", "active_mask", "step", "execute"),
    [
        ([1, 0, 1], [True, True, True], 1, True),
        ([2, -1, 0], [True, False, True], 3, True),
        ([-1, -1, -1], [True, True, True], 2, False),
    ],
)
def test_reorder_suffix_kv_preserves_source_history(
    parent_ids: list[int], active_mask: list[bool], step: int, execute: bool
) -> None:
    source = torch.arange(192, dtype=torch.float32).reshape(2, 3, 2, 4, 4)
    key = source.clone()
    value = source + 100
    expected = source.clone()

    reorder_suffix_kv(
        key,
        value,
        1,
        torch.tensor(parent_ids),
        torch.tensor(step),
        torch.tensor(active_mask),
        torch.tensor(execute),
    )

    for destination, parent in enumerate(parent_ids):
        if execute and active_mask[destination]:
            expected[1, destination, :, : step + 1] = source[1, parent, :, : step + 1]

    torch.testing.assert_close(key, expected, rtol=0, atol=0)
    torch.testing.assert_close(value, expected + 100, rtol=0, atol=0)
