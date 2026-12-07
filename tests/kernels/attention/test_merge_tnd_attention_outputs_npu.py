# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="misc"
"""Edge cases of the NPU cascade prefix/suffix LSE merge on the device."""

from __future__ import annotations

import pytest
import torch

try:
    import torch_npu  # noqa: F401
except (ImportError, RuntimeError) as exc:
    pytest.skip(f"torch-npu is not installed: {exc}", allow_module_level=True)

if not hasattr(torch, "npu") or not torch.npu.is_available():
    pytest.skip("Ascend NPU is not available", allow_module_level=True)

from vllm_gr.v1.attention.backends import beam_attn_npu  # noqa: E402

pytestmark = pytest.mark.npu_test

DEVICE = torch.device("npu")
NEG_INF = float("-inf")


def _merge(
    lse_a: float, lse_b: float, out_a: float, out_b: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Merge two constant [T, N, D] states with constant [T, N, 1] LSEs."""
    shape = (3, 4, 8)
    state_a = torch.full(shape, out_a, dtype=torch.bfloat16, device=DEVICE)
    state_b = torch.full(shape, out_b, dtype=torch.bfloat16, device=DEVICE)
    lse_a_t = torch.full((*shape[:2], 1), lse_a, dtype=torch.float32, device=DEVICE)
    lse_b_t = torch.full((*shape[:2], 1), lse_b, dtype=torch.float32, device=DEVICE)
    output, lse = beam_attn_npu.merge_tnd_attention_outputs(state_a, lse_a_t, state_b, lse_b_t)
    torch.npu.synchronize()
    assert output.dtype == torch.bfloat16
    assert lse.dtype == torch.float32
    assert tuple(output.shape) == shape
    assert tuple(lse.shape) == (*shape[:2], 1)
    return output.cpu(), lse.cpu()


@pytest.mark.l2
@pytest.mark.parametrize("live_first", [True, False])
def test_merge_tnd_one_empty_side_returns_the_other(live_first: bool) -> None:
    """An empty side has -inf LSE and must contribute neither value nor weight."""
    if live_first:
        lse_a, lse_b, out_a, out_b = 1.0, NEG_INF, 0.75, 123.0
    else:
        lse_a, lse_b, out_a, out_b = NEG_INF, 1.0, 123.0, 0.75
    output, lse = _merge(lse_a, lse_b, out_a, out_b)
    torch.testing.assert_close(
        output.float(), torch.full_like(output.float(), 0.75), atol=0, rtol=0
    )
    torch.testing.assert_close(lse, torch.full_like(lse, 1.0), atol=1e-6, rtol=0)


@pytest.mark.l2
def test_merge_tnd_both_empty_is_zero_with_clamped_lse() -> None:
    """Two empty sides yield zero output and the -10000 LSE floor, never NaN."""
    output, lse = _merge(NEG_INF, NEG_INF, 123.0, -45.0)
    assert torch.isfinite(output.float()).all()
    assert torch.count_nonzero(output) == 0
    torch.testing.assert_close(lse, torch.full_like(lse, -10000.0), atol=0, rtol=0)


@pytest.mark.l2
def test_merge_tnd_equal_sides_average_exactly() -> None:
    """Equal LSEs weight both sides equally and keep the natural-log LSE."""
    output, lse = _merge(0.5, 0.5, 4.0, 8.0)
    torch.testing.assert_close(output.float(), torch.full_like(output.float(), 6.0), atol=0, rtol=0)
    torch.testing.assert_close(
        lse, torch.full_like(lse, 0.5 + torch.log(torch.tensor(2.0))), atol=1e-6, rtol=0
    )


@pytest.mark.l2
def test_merge_tnd_dominant_side_wins() -> None:
    """A far larger LSE on one side makes that side's output dominate."""
    output, _ = _merge(50.0, -50.0, 2.0, 1000.0)
    torch.testing.assert_close(
        output.float(), torch.full_like(output.float(), 2.0), atol=0.02, rtol=0
    )
