# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# Copyright 2025 The xLLM Authors. All Rights Reserved.
# Adapted from https://github.com/xLLM-AI/xllm-ops

"""NPU precision guard tests for the fused ``select_unshared_kv`` op.

Derived from xllm-ops' ``test_select_unshared_kv.py``.  The op rearranges the
unshared beam KV pools of every layer in place after a beam selection, driven
by ``group_token_num`` prefix sums.  The CPU golden is the package's own
``_select_unshared_kv_torch`` reference, whose semantics were already locked
down by ``test_onerec_decode_ops.py``.
"""

from __future__ import annotations

import pytest
import torch

from vllm_gr.ops.onerec_decode import _select_unshared_kv_torch

# mypy: disable-error-code="misc"


pytestmark = pytest.mark.npu_test


try:
    import torch_npu  # noqa: F401
except (ImportError, RuntimeError) as exc:
    pytest.skip(f"torch-npu is not installed: {exc}", allow_module_level=True)

if not hasattr(torch, "npu") or not torch.npu.is_available():
    pytest.skip("Ascend NPU is not available", allow_module_level=True)

try:
    import custom_ops_lib as custom_ops
except ImportError as exc:
    pytest.skip(f"custom_ops_lib is not installed: {exc}", allow_module_level=True)


DEVICE = torch.device("npu")


def _sorted_parents(batch: int, beam_size: int) -> torch.Tensor:
    """Beam sources per target slot, sorted ascending within each batch."""
    parents = torch.randint(0, beam_size, (batch, beam_size), dtype=torch.int32)
    return torch.sort(parents, dim=1).values


def _prefix_from_parents(parents: torch.Tensor, beam_size: int) -> torch.Tensor:
    """Request-local prefix sums consumed by select_unshared_kv."""
    counts = torch.stack([torch.bincount(row, minlength=beam_size).cumsum(0) for row in parents])
    return counts.to(torch.int32).reshape(-1)


@pytest.mark.parametrize("batch,layer_num", [(1, 1), (2, 1), (2, 2)])
@pytest.mark.parametrize("max_decode_steps", [3, 4, 6])
def test_select_unshared_kv_npu_matches_torch_reference(
    batch: int,
    layer_num: int,
    max_decode_steps: int,
) -> None:
    """Multi-step cache -> select pipeline must match the CPU reference."""
    torch.manual_seed(1234)
    dtype = torch.bfloat16

    beam_size = 128
    kv_heads = 8
    head_dim = 128
    num_blocks = batch
    pool_shape = (num_blocks, beam_size, kv_heads, max_decode_steps, head_dim)
    block_table = torch.arange(batch, dtype=torch.int32)

    golden_keys = [torch.zeros(pool_shape, dtype=dtype) for _ in range(layer_num)]
    golden_values = [torch.zeros(pool_shape, dtype=dtype) for _ in range(layer_num)]
    npu_keys = [torch.zeros(pool_shape, dtype=dtype, device=DEVICE) for _ in range(layer_num)]
    npu_values = [torch.zeros(pool_shape, dtype=dtype, device=DEVICE) for _ in range(layer_num)]

    for decode_step in range(1, max_decode_steps + 1):
        # --- cache stage: fill this step's slice for every beam (CPU fill,
        # mirrored into both pools; mirrors cache_unshared_kv semantics).
        for layer in range(layer_num):
            curr_key = torch.rand((batch * beam_size, kv_heads, head_dim), dtype=dtype)
            curr_value = torch.rand((batch * beam_size, kv_heads, head_dim), dtype=dtype)
            for batch_idx, block_idx in enumerate(block_table.tolist()):
                start = batch_idx * beam_size
                stop = start + beam_size
                golden_keys[layer][block_idx, :, :, decode_step - 1, :] = curr_key[start:stop]
                golden_values[layer][block_idx, :, :, decode_step - 1, :] = curr_value[start:stop]
            npu_keys[layer].copy_(golden_keys[layer].to(DEVICE))
            npu_values[layer].copy_(golden_values[layer].to(DEVICE))

        # --- select stage: same selection applied to both pools.
        parents = _sorted_parents(batch, beam_size)
        beam_index = parents.reshape(-1)
        group_token_num = _prefix_from_parents(parents, beam_size)

        _select_unshared_kv_torch(
            beam_index,
            golden_keys,
            golden_values,
            block_table,
            group_token_num,
            decode_step,
            beam_size,
            layer_num,
        )
        result = custom_ops.select_unshared_kv(
            beam_index.to(DEVICE),
            npu_keys,
            npu_values,
            block_table.to(DEVICE),
            group_token_num.to(DEVICE),
            decode_step,
            beam_size,
            layer_num,
        )
        torch.npu.synchronize()
        assert result is None  # in-place contract

        # Only the referenced pool slots and the already-written time steps
        # are governed by the op contract.
        for layer in range(layer_num):
            expected_key = golden_keys[layer][block_table.to(torch.int64)]
            expected_value = golden_values[layer][block_table.to(torch.int64)]
            torch.testing.assert_close(
                npu_keys[layer].cpu()[block_table.to(torch.int64)],
                expected_key,
                rtol=0,
                atol=0,
            )
            torch.testing.assert_close(
                npu_values[layer].cpu()[block_table.to(torch.int64)],
                expected_value,
                rtol=0,
                atol=0,
            )


@pytest.mark.l2
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("max_decode_steps", [3, 6])
def test_select_unshared_kv_npu_multilayer_nonzero_slot(
    dtype: torch.dtype, max_decode_steps: int
) -> None:
    """Several layers, a non-zero pool slot and every earlier step are reordered.

    Only the referenced block may change; the other blocks keep their content.
    """
    torch.manual_seed(31415)
    batch, beam_size, kv_heads, head_dim = 1, 128, 8, 128
    num_blocks, layer_num = 5, 2
    pool_shape = (num_blocks, beam_size, kv_heads, max_decode_steps, head_dim)
    block_table = torch.tensor([3], dtype=torch.int32)
    sentinel = -7.0

    golden_keys = [torch.full(pool_shape, sentinel, dtype=dtype) for _ in range(layer_num)]
    golden_values = [torch.full(pool_shape, sentinel, dtype=dtype) for _ in range(layer_num)]
    for layer in range(layer_num):
        golden_keys[layer][3] = torch.rand(pool_shape[1:], dtype=dtype) + layer
        golden_values[layer][3] = torch.rand(pool_shape[1:], dtype=dtype) - layer
    npu_keys = [tensor.clone().to(DEVICE) for tensor in golden_keys]
    npu_values = [tensor.clone().to(DEVICE) for tensor in golden_values]

    parents = _sorted_parents(batch, beam_size)
    group_token_num = _prefix_from_parents(parents, beam_size)

    _select_unshared_kv_torch(
        parents.reshape(-1),
        golden_keys,
        golden_values,
        block_table,
        group_token_num,
        max_decode_steps,
        beam_size,
        layer_num,
    )
    result = custom_ops.select_unshared_kv(
        parents.reshape(-1).to(DEVICE),
        npu_keys,
        npu_values,
        block_table.to(DEVICE),
        group_token_num.to(DEVICE),
        max_decode_steps,
        beam_size,
        layer_num,
    )
    torch.npu.synchronize()
    assert result is None  # in-place contract

    for layer in range(layer_num):
        torch.testing.assert_close(npu_keys[layer].cpu(), golden_keys[layer], rtol=0, atol=0)
        torch.testing.assert_close(npu_values[layer].cpu(), golden_values[layer], rtol=0, atol=0)
        # The xllm kernel copies the complete time axis; later steps must not
        # be left with the sentinel.
        assert not (npu_keys[layer].cpu()[3] == sentinel).any()
        assert not (npu_values[layer].cpu()[3] == sentinel).any()
        untouched = torch.full(pool_shape[1:], sentinel, dtype=dtype)
        for block in (0, 1, 2, 4):
            assert torch.equal(npu_keys[layer].cpu()[block], untouched)
            assert torch.equal(npu_values[layer].cpu()[block], untouched)


@pytest.mark.l2
def test_beam_search_group_prefix_sums_drive_select_unshared_kv() -> None:
    """The real decision chain: ``beam_search_group`` output feeds the reorder.

    The NPU worker converts the op's global parents and prefix sums to
    request-local form and calls ``select_unshared_kv`` in the same step
    (``_finalize_decision`` / ``_reorder_kv_same_step``).  This runs that chain
    with two requests on non-zero pool slots and two layers.
    """
    from vllm_gr.ops.onerec_decode import _beam_search_group_torch

    torch.manual_seed(2718)
    request_num, beam_width, current_step = 2, 128, 2
    kv_heads, head_dim, layer_num, max_decode_steps = 8, 128, 2, 6
    num_blocks = 5
    block_table = torch.tensor([3, 1], dtype=torch.int32)
    log_probs = torch.randn(request_num * beam_width, 1)
    top_tokens = torch.randint(0, 10000, (request_num * beam_width, beam_width), dtype=torch.int32)
    top_probs = torch.randn(request_num * beam_width, beam_width)
    history = torch.randint(
        0, 10000, (request_num, beam_width, current_step + 1), dtype=torch.int32
    )

    actual = custom_ops.beam_search_group(
        log_probs.to(DEVICE),
        top_tokens.to(DEVICE),
        top_probs.to(DEVICE),
        history.to(DEVICE),
        current_step,
        beam_width,
    )
    torch.npu.synchronize()
    request_offsets = torch.arange(request_num, dtype=torch.int32).unsqueeze(1) * beam_width
    local_parents = (actual[1].cpu() - request_offsets).to(torch.int32)
    local_prefix = (actual[3].cpu() - request_offsets).to(torch.int32)
    expected = _beam_search_group_torch(
        log_probs, top_tokens, top_probs, history, current_step, beam_width
    )
    torch.testing.assert_close(local_parents, expected[1] - request_offsets, rtol=0, atol=0)
    torch.testing.assert_close(local_prefix, expected[3] - request_offsets, rtol=0, atol=0)

    pool_shape = (num_blocks, beam_width, kv_heads, max_decode_steps, head_dim)
    golden_keys = [torch.rand(pool_shape, dtype=torch.bfloat16) for _ in range(layer_num)]
    golden_values = [torch.rand(pool_shape, dtype=torch.bfloat16) for _ in range(layer_num)]
    npu_keys = [tensor.clone().to(DEVICE) for tensor in golden_keys]
    npu_values = [tensor.clone().to(DEVICE) for tensor in golden_values]
    _select_unshared_kv_torch(
        local_parents.reshape(-1),
        golden_keys,
        golden_values,
        block_table,
        local_prefix.reshape(-1),
        current_step + 1,
        beam_width,
        layer_num,
    )
    result = custom_ops.select_unshared_kv(
        local_parents.reshape(-1).to(DEVICE),
        npu_keys,
        npu_values,
        block_table.to(DEVICE),
        local_prefix.reshape(-1).to(DEVICE),
        current_step + 1,
        beam_width,
        layer_num,
    )
    torch.npu.synchronize()
    assert result is None
    for layer in range(layer_num):
        torch.testing.assert_close(npu_keys[layer].cpu(), golden_keys[layer], rtol=0, atol=0)
        torch.testing.assert_close(npu_values[layer].cpu(), golden_values[layer], rtol=0, atol=0)


def test_select_unshared_kv_npu_untouched_blocks_stay_intact() -> None:
    """Blocks not referenced by block_table must not be modified."""
    torch.manual_seed(4321)
    dtype = torch.bfloat16

    batch, beam_size, kv_heads, head_dim = 1, 128, 8, 128
    max_decode_steps, num_blocks, layer_num = 2, 3, 1
    pool_shape = (num_blocks, beam_size, kv_heads, max_decode_steps, head_dim)
    block_table = torch.tensor([1], dtype=torch.int32)

    key_pool = torch.rand(pool_shape, dtype=dtype)
    value_pool = torch.rand(pool_shape, dtype=dtype)
    npu_key = key_pool.clone().to(DEVICE)
    npu_value = value_pool.clone().to(DEVICE)

    parents = _sorted_parents(batch, beam_size)
    group_token_num = _prefix_from_parents(parents, beam_size)

    custom_ops.select_unshared_kv(
        parents.reshape(-1).to(DEVICE),
        [npu_key],
        [npu_value],
        block_table.to(DEVICE),
        group_token_num.to(DEVICE),
        1,
        beam_size,
        layer_num,
    )
    torch.npu.synchronize()

    untouched = [block for block in range(num_blocks) if block not in block_table.tolist()]
    for block in untouched:
        torch.testing.assert_close(npu_key.cpu()[block], key_pool[block], rtol=0, atol=0)
        torch.testing.assert_close(npu_value.cpu()[block], value_pool[block], rtol=0, atol=0)
