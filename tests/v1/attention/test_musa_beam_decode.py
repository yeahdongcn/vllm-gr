# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disallow-untyped-decorators=False

from types import SimpleNamespace

import pytest
import torch

from vllm_gr.v1.attention.backends.musa.beam_attn import MUSABeamAttentionBackend

pytestmark = [pytest.mark.cpu_test, pytest.mark.l2]


@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("capturing", [False, True], ids=["eager", "capture"])
def test_musa_beam_decode_isolates_requests(
    batch_size: int, capturing: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_current_stream_capturing=lambda: capturing), raising=False
    )
    rng = torch.Generator().manual_seed(8)
    width, kv_heads, query_heads, dim = 3, 2, 4, 4
    rows = batch_size * width
    query = torch.randn(rows + 1, query_heads, dim, generator=rng)
    active = torch.tensor([True, False, True] * batch_size)
    query[:rows][~active] = torch.nan
    key_cache = torch.randn(5, 2, kv_heads, dim, generator=rng)
    value_cache = torch.randn(5, 2, kv_heads, dim, generator=rng)
    key_cache[0].fill_(torch.nan)
    value_cache[0].fill_(torch.nan)
    key_cache[1, 1].fill_(torch.nan)
    value_cache[1, 1].fill_(torch.nan)
    key_cache[2, 1].fill_(torch.nan)
    value_cache[2, 1].fill_(torch.nan)
    blocks = torch.tensor([[4, 1, -1], [2, -1, -1]])[:batch_size]
    prefix_lengths = [3, 1][:batch_size]
    suffix_length = 2
    slot = 1 if batch_size == 1 else 0
    key_pool = torch.randn(2, rows + 1, kv_heads, 3, dim, generator=rng)
    value_pool = torch.randn(2, rows + 1, kv_heads, 3, dim, generator=rng)
    for pool in (key_pool, value_pool):
        pool[1 - slot].fill_(torch.nan)
        pool[slot, :rows, :, suffix_length:].fill_(torch.nan)
        pool[slot, :rows][~active] = torch.nan

    session = SimpleNamespace(
        slot=slot,
        beam_width=rows,
        context=SimpleNamespace(decode_step_buf=torch.tensor([suffix_length - 1])),
    )
    if batch_size > 1:
        session.request_width = width
    metadata = SimpleNamespace(
        std_indices=None,
        num_reqs=batch_size,
        prefix_indices=torch.arange(rows),
        beam_session=session,
        incremental_suffix_kv_len=1 if capturing else suffix_length,
        prefix_block_table=blocks,
        prefix_seqlens_kv_cpu=[1] * batch_size if capturing else prefix_lengths,
        prefix_seqlens_kv_device=torch.tensor(prefix_lengths),
        beam_active_mask=active,
    )
    output = torch.full_like(query, -100)
    scale = dim**-0.5
    impl = MUSABeamAttentionBackend.get_impl_cls()(
        num_heads=query_heads,
        head_size=dim,
        scale=scale,
        num_kv_heads=kv_heads,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="auto",
    )
    impl._run_cascade_attention(
        output,
        query,
        key_cache,
        value_cache,
        metadata,
        beam_pool=SimpleNamespace(unshared_key=key_pool, unshared_value=value_pool),
    )

    expected = torch.zeros_like(query[:rows])
    for row in active.nonzero().flatten().tolist():
        request = row // width
        prefix_length = prefix_lengths[request]
        prompt_pages = blocks[request, : (prefix_length + 1) // 2]
        key = torch.cat(
            (
                key_cache[prompt_pages].flatten(0, 1)[:prefix_length],
                key_pool[slot, row, :, :suffix_length].transpose(0, 1),
            )
        ).repeat_interleave(query_heads // kv_heads, dim=1)
        value = torch.cat(
            (
                value_cache[prompt_pages].flatten(0, 1)[:prefix_length],
                value_pool[slot, row, :, :suffix_length].transpose(0, 1),
            )
        ).repeat_interleave(query_heads // kv_heads, dim=1)
        weights = ((key * query[row]).sum(dim=-1) * scale).softmax(dim=0)
        expected[row] = (weights[..., None] * value).sum(dim=0)
    torch.testing.assert_close(output[:rows], expected)
    torch.testing.assert_close(output[rows:], torch.full_like(output[rows:], -100))
