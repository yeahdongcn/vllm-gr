# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="misc"
"""Numerical coverage for the NPU prefill attention primitives on the device."""

from __future__ import annotations

from types import SimpleNamespace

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
DTYPE = torch.bfloat16
NUM_HEADS = 8
NUM_KV_HEADS = 8
HEAD_DIM = 128
BLOCK_SIZE = 128
SCALE = HEAD_DIM**-0.5
TOLERANCE = 2e-2


@pytest.fixture(scope="module")
def causal_mask() -> torch.Tensor:
    return torch.triu(torch.ones(2048, 2048), diagonal=1).to(torch.int8).to(DEVICE)


def _causal_reference(
    query: torch.Tensor,
    full_keys: list[torch.Tensor],
    full_values: list[torch.Tensor],
    query_lengths: tuple[int, ...],
    context_lengths: tuple[int, ...],
) -> torch.Tensor:
    """FP32 causal attention of each request over its context and fresh tokens."""
    expected = torch.empty(sum(query_lengths), NUM_HEADS, HEAD_DIM)
    start = 0
    for query_length, context_length, keys, values in zip(
        query_lengths, context_lengths, full_keys, full_values, strict=True
    ):
        scores = (
            torch.einsum("qhd,khd->hqk", query[start : start + query_length].float(), keys.float())
            * SCALE
        )
        visible = torch.arange(context_length + query_length)[None, :] <= (
            context_length + torch.arange(query_length)[:, None]
        )
        scores = scores.masked_fill(~visible, float("-inf"))
        expected[start : start + query_length] = torch.einsum(
            "hqk,khd->qhd", scores.softmax(-1), values.float()
        )
        start += query_length
    return expected


def _paged_batch(
    query_lengths: tuple[int, ...],
    context_lengths: tuple[int, ...],
    first_page: int,
    num_pages: int,
) -> SimpleNamespace:
    """Shuffled pages in a zeroed cache; context first, then fresh tokens."""
    torch.manual_seed(611 + first_page)
    total = sum(query_lengths)
    kv_lengths = [q + c for q, c in zip(query_lengths, context_lengths, strict=True)]
    pages = [-(-length // BLOCK_SIZE) for length in kv_lengths]
    assert first_page + sum(pages) <= num_pages
    order = torch.randperm(num_pages - first_page)[: sum(pages)] + first_page
    table = torch.zeros(len(query_lengths), max(pages), dtype=torch.int32)
    key_cache = torch.zeros(num_pages, BLOCK_SIZE, NUM_KV_HEADS, HEAD_DIM, dtype=DTYPE)
    value_cache = torch.zeros_like(key_cache)
    full_keys, full_values = [], []
    used = 0
    for request, length in enumerate(kv_lengths):
        table[request, : pages[request]] = order[used : used + pages[request]]
        used += pages[request]
        rows = torch.arange(length)
        blocks = table[request, rows // BLOCK_SIZE].long()
        keys = torch.randn(length, NUM_KV_HEADS, HEAD_DIM, dtype=DTYPE) * 0.3
        values = torch.randn(length, NUM_KV_HEADS, HEAD_DIM, dtype=DTYPE) * 0.3
        key_cache[blocks, rows % BLOCK_SIZE] = keys
        value_cache[blocks, rows % BLOCK_SIZE] = values
        full_keys.append(keys)
        full_values.append(values)
    query = torch.randn(total, NUM_HEADS, HEAD_DIM, dtype=DTYPE) * 0.3
    starts = [0]
    for query_length in query_lengths:
        starts.append(starts[-1] + query_length)
    return SimpleNamespace(
        query=query,
        key_cache=key_cache,
        value_cache=value_cache,
        table=table,
        full_keys=full_keys,
        full_values=full_values,
        query_lengths=query_lengths,
        context_lengths=context_lengths,
        kv_lengths=kv_lengths,
        starts=starts,
        total=total,
    )


def _paged_metadata(batch: SimpleNamespace, causal_mask: torch.Tensor) -> SimpleNamespace:
    return SimpleNamespace(
        num_reqs=len(batch.query_lengths),
        num_actual_tokens=batch.total,
        max_query_len=max(batch.query_lengths),
        query_start_loc=torch.tensor(batch.starts, dtype=torch.int32, device=DEVICE),
        query_start_loc_cpu=batch.starts,
        seq_lens=torch.tensor(batch.kv_lengths, dtype=torch.int32, device=DEVICE),
        seq_lens_cpu=batch.kv_lengths,
        max_seq_len=max(batch.kv_lengths),
        block_table=batch.table.to(DEVICE),
        block_size=BLOCK_SIZE,
        num_heads=NUM_HEADS,
        num_kv_heads=NUM_KV_HEADS,
        causal=True,
        npu_causal_atten_mask=causal_mask,
        is_prefill_graph_exec=False,
    )


def _run_prefill(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    metadata: SimpleNamespace,
    output: torch.Tensor,
) -> None:
    beam_attn_npu.prefill_attention(
        output=output,
        query=query,
        key_cache=key_cache,
        value_cache=value_cache,
        attn_metadata=metadata,
        sliding_window_size=None,
        scale=SCALE,
        logits_soft_cap=0.0,
    )


def _bsnd_inputs(
    lengths: tuple[int, ...], padded_length: int, causal_mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, SimpleNamespace]:
    """Right-padded fresh K/V per request plus the BSND attention metadata."""
    torch.manual_seed(3 + sum(lengths))
    tokens = len(lengths) * padded_length
    query = torch.randn(tokens, NUM_HEADS, HEAD_DIM, dtype=DTYPE) * 0.5
    key = torch.randn(tokens, NUM_KV_HEADS, HEAD_DIM, dtype=DTYPE) * 0.5
    value = torch.randn_like(key)
    metadata = SimpleNamespace(
        bsnd_resources={},
        num_reqs=len(lengths),
        num_heads=NUM_HEADS,
        num_kv_heads=NUM_KV_HEADS,
        causal=True,
        npu_causal_atten_mask=causal_mask,
    )
    return query, key, value, metadata


def _bsnd_reference(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    lengths: tuple[int, ...],
    padded: int,
) -> list[tuple[slice, torch.Tensor]]:
    rows_and_expected = []
    for request, length in enumerate(lengths):
        rows = slice(request * padded, request * padded + length)
        scores = torch.einsum("qhd,khd->hqk", query[rows].float(), key[rows].float()) * SCALE
        visible = torch.arange(length)[None, :] <= torch.arange(length)[:, None]
        scores = scores.masked_fill(~visible, float("-inf"))
        expected = torch.einsum("hqk,khd->qhd", scores.softmax(-1), value[rows].float())
        rows_and_expected.append((rows, expected))
    return rows_and_expected


@pytest.mark.l2
@pytest.mark.parametrize(
    ("query_lengths", "context_lengths", "padding"),
    [
        ((300,), (0,), 0),
        ((1, 300), (256, 0), 0),
        ((200,), (512,), 0),
        ((700, 1300, 64), (0, 0, 0), 0),
        ((300,), (0,), 37),
    ],
)
def test_prefill_attention_cached_context_and_padding(
    causal_mask: torch.Tensor,
    query_lengths: tuple[int, ...],
    context_lengths: tuple[int, ...],
    padding: int,
) -> None:
    """Paged TND prefill attends over cached context plus fresh tokens.

    A decode row (q_len=1) with cached context beside a fresh prompt, and a
    prompt whose earlier tokens are cached, must both equal the reference.
    Padded query rows beyond ``num_actual_tokens`` must not be written.
    """
    batch = _paged_batch(query_lengths, context_lengths, first_page=0, num_pages=24)
    query = torch.cat([batch.query, torch.full((padding, NUM_HEADS, HEAD_DIM), 9.0, dtype=DTYPE)])
    query = query.to(DEVICE)
    key_cache = batch.key_cache.to(DEVICE)
    value_cache = batch.value_cache.to(DEVICE)
    output = torch.full_like(query, 7.0)
    _run_prefill(query, key_cache, value_cache, _paged_metadata(batch, causal_mask), output)
    torch.npu.synchronize()
    expected = _causal_reference(
        batch.query, batch.full_keys, batch.full_values, query_lengths, context_lengths
    )
    actual = output.cpu()
    torch.testing.assert_close(actual[: batch.total].float(), expected, atol=TOLERANCE, rtol=0)
    if padding:
        assert torch.all(actual[batch.total :] == 7.0)


@pytest.mark.l2
@pytest.mark.parametrize(
    ("lengths", "padded_length"), [((5, 8), 8), ((37, 64), 64), ((3, 7, 8), 8)]
)
def test_prefill_attention_bsnd_matches_reference(
    causal_mask: torch.Tensor, lengths: tuple[int, ...], padded_length: int
) -> None:
    """BSND prefill equals per-request causal attention over the fresh K/V.

    Padding keys past a request's length are causal-masked, so only real rows
    carry meaning; every output row, padded or not, must stay finite.
    """
    query, key, value, metadata = _bsnd_inputs(lengths, padded_length, causal_mask)
    output = torch.full_like(query, 7.0).to(DEVICE)
    args = (query.to(DEVICE), key.to(DEVICE), value.to(DEVICE))
    beam_attn_npu.prefill_attention_bsnd(output, *args, metadata, SCALE)
    torch.npu.synchronize()
    actual = output.cpu()
    for rows, expected in _bsnd_reference(query, key, value, lengths, padded_length):
        torch.testing.assert_close(actual[rows].float(), expected, atol=TOLERANCE, rtol=0)
    assert torch.isfinite(actual.float()).all()


@pytest.mark.l2
def test_prefill_attention_bsnd_graph_replay_reads_refreshed_inputs(
    causal_mask: torch.Tensor,
) -> None:
    """A captured BSND prefill replays over refreshed inputs without task updates."""
    lengths, padded_length = (5, 8), 8
    query, key, value, metadata = _bsnd_inputs(lengths, padded_length, causal_mask)
    query, key, value = (tensor.to(DEVICE) for tensor in (query, key, value))
    output = torch.full_like(query, 7.0)

    def run() -> None:
        beam_attn_npu.prefill_attention_bsnd(output, query, key, value, metadata, SCALE)

    with torch.inference_mode():
        for _ in range(2):
            run()
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, capture_error_mode="global"):
            run()
        for _ in range(3):
            query.mul_(0.5).add_(0.03125)
            key.add_(0.001953125)
            value.sub_(0.001953125)
            output.fill_(7.0)
            graph.replay()
            torch.npu.synchronize()
            replayed = output.clone()
            output.fill_(7.0)
            run()
            torch.npu.synchronize()
            torch.testing.assert_close(replayed.cpu(), output.cpu(), atol=0, rtol=0)
            assert not torch.any(replayed == 7.0)


@pytest.mark.l2
@pytest.mark.parametrize("num_requests", [1, 2])
def test_prefill_graph_capture_update_replay_keeps_paged_attention(
    causal_mask: torch.Tensor, num_requests: int
) -> None:
    """A captured prefill graph replays paged attention over a cached context.

    Capture uses one-token sequence-length dummies. The task update then rebinds
    the real per-request lengths and block table; the replay must equal the
    reference over the cached context plus the fresh tokens.
    """
    bucket = 300
    first: tuple[tuple[int, ...], tuple[int, ...]]
    second: tuple[tuple[int, ...], tuple[int, ...]]
    if num_requests == 1:
        first, second = ((300,), (256,)), ((300,), (700,))
    else:
        first, second = ((200, 100), (128, 256)), ((100, 200), (0, 512))
    # One cache holds both scenarios: A's pages then B's disjoint page range.
    pages_a = sum(
        -(-(query_length + context_length) // BLOCK_SIZE)
        for query_length, context_length in zip(*first, strict=True)
    )
    num_pages = pages_a + sum(
        -(-(query_length + context_length) // BLOCK_SIZE)
        for query_length, context_length in zip(*second, strict=True)
    )
    scenario_a = _paged_batch(*first, first_page=0, num_pages=pages_a)
    scenario_b = _paged_batch(*second, first_page=pages_a, num_pages=num_pages)
    key_cache = scenario_b.key_cache.clone()
    value_cache = scenario_b.value_cache.clone()
    key_cache[:pages_a] = scenario_a.key_cache[:pages_a]
    value_cache[:pages_a] = scenario_a.value_cache[:pages_a]
    key_cache, value_cache = key_cache.to(DEVICE), value_cache.to(DEVICE)
    query = scenario_a.query.to(DEVICE)
    output = torch.empty_like(query)
    dummy_table = torch.zeros(num_requests, 4, dtype=torch.int32, device=DEVICE)
    dummy_starts = [bucket // num_requests * request for request in range(num_requests + 1)]
    metadata = SimpleNamespace(
        num_reqs=num_requests,
        num_actual_tokens=bucket,
        query_start_loc_cpu=dummy_starts,
        seq_lens_cpu=[1] * num_requests,
        block_table=dummy_table,
        block_size=BLOCK_SIZE,
        num_heads=NUM_HEADS,
        num_kv_heads=NUM_KV_HEADS,
        causal=True,
        npu_causal_atten_mask=causal_mask,
        is_prefill_graph_exec=True,
    )

    def capture_call() -> None:
        _run_prefill(query, key_cache, value_cache, metadata, output)

    entry = beam_attn_npu.NPUPrefillGraphEntry(bucket=bucket, max_kvlen=1024)
    update_stream = torch.npu.Stream()
    with torch.inference_mode():
        # Mirror the runner: warm up eagerly before capturing the task group.
        for _ in range(2):
            capture_call()
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with (
            beam_attn_npu.prefill_graph_capture(entry),
            torch.npu.graph(graph, capture_error_mode="global"),
        ):
            capture_call()
        torch.npu.synchronize()
        assert len(entry.layers) == 1
        assert entry.workspace is not None

        def replay(scenario: SimpleNamespace) -> torch.Tensor:
            # Keep the device block table alive through the async task update
            # and the replay; update_graph_params only snapshots raw pointers.
            block_table = scenario.table.to(DEVICE)
            assert beam_attn_npu.update_graph_params(
                update_stream,
                entry,
                scenario.starts[1:],
                scenario.kv_lengths,
                block_table,
            )
            torch.npu.current_stream().wait_stream(update_stream)
            output.fill_(7.0)
            graph.replay()
            torch.npu.synchronize()
            return output.cpu().clone()

        # Refresh the captured query rows in place before each replay: the
        # graph must read the new contents, not the capture-time values.
        for scenario in (scenario_a, scenario_b, scenario_a):
            query.copy_(scenario.query.to(DEVICE))
            torch.npu.synchronize()
            actual = replay(scenario)
            expected = _causal_reference(
                scenario.query,
                scenario.full_keys,
                scenario.full_values,
                scenario.query_lengths,
                scenario.context_lengths,
            )
            torch.testing.assert_close(actual.float(), expected, atol=TOLERANCE, rtol=0)
        assert entry._last_update_signature is not None
