# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Full-window numerical parity of actual streamed CUDA candidate kernels."""

from types import SimpleNamespace
from typing import Any

import pytest
import torch

from tests.helpers.gr_config import engine_config
from tests.kernels.test_rec_constrained_topk_cuda import _wide_window_inputs
from tests.v1.worker.test_streaming_constrained_head import plain_head
from vllm_gr.constraints.cuda_backend import CUDAConstraintBackend
from vllm_gr.ops.cuda.rec_constrained_topk import (
    _rec_constrained_topk_cuda_out_unchecked,
)
from vllm_gr.v1.worker.cuda.head_projection import ProjectionSliceWorkspace
from vllm_gr.v1.worker.cuda.streaming_constrained_head import StreamingConstrainedHead

# mypy: disable-error-code="misc,no-untyped-call"
pytestmark = [
    pytest.mark.gpu_test,
    pytest.mark.l2,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"),
]


def outputs(rows: int, width: int) -> tuple[torch.Tensor, ...]:
    return (
        torch.empty((rows, width), dtype=torch.int32, device="cuda"),
        torch.empty((rows, width), dtype=torch.float32, device="cuda"),
        torch.empty((rows, width), dtype=torch.bool, device="cuda"),
        torch.empty((rows,), dtype=torch.int32, device="cuda"),
    )


def prepare(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype, vocab: int, *, slice_cols: int = 16384
) -> tuple[Any, ...]:
    inputs = _wide_window_inputs(dtype, 3, vocab, 64)
    metadata = SimpleNamespace(
        vocab_size=vocab, trie_count=1, max_prefix1_degree=64, max_prefix2_degree=64
    )
    first_ids, first_offsets, first_values, pair_keys, second_offsets, second_values = inputs[2:8]
    backend = CUDAConstraintBackend(
        first_token_ids=first_ids,
        prefix1_offsets=first_offsets,
        prefix1_values=first_values,
        prefix1_pair_keys=pair_keys,
        prefix2_value_offsets=second_offsets,
        prefix2_values=second_values,
        info=SimpleNamespace(table_metadata=metadata),
    )
    backend.mark_ready()
    weight = torch.empty((vocab, 1), dtype=dtype, device="cuda")
    head = StreamingConstrainedHead(
        weight, backend, 16, min(slice_cols, vocab), ProjectionSliceWorkspace(weight.device)
    )

    def project(hidden: torch.Tensor, block: torch.Tensor, *, out: torch.Tensor) -> torch.Tensor:
        # Isolate collection/normalization from GEMM rounding: the projected
        # values are identical to the full-window oracle, still on the GPU.
        start = block.storage_offset()
        out.copy_(inputs[0][:, start : start + out.shape[1]])
        return out

    monkeypatch.setattr(torch, "mm", project)
    hidden = torch.empty((3, 1), dtype=dtype, device="cuda")
    return inputs, head, hidden


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("vocab", [2049, 8193, 24576, 65537])
@pytest.mark.parametrize("step", [0, 1, 2])
def test_streamed_candidates_match_identical_full_logits(
    monkeypatch: pytest.MonkeyPatch,
    dtype: torch.dtype,
    vocab: int,
    step: int,
) -> None:
    inputs, head, hidden = prepare(monkeypatch, dtype, vocab)
    reference, actual = outputs(3, 16), outputs(3, 16)
    _rec_constrained_topk_cuda_out_unchecked(
        *inputs,
        step,
        16,
        64,
        64,
        *reference,
        vocab_offset=0,
        table_vocab_size=inputs[0].shape[1],
        out_wire_logprobs=None,
    )
    head.select(hidden, inputs[1], inputs[-1], actual[:3], actual[3], None, current_step=step)
    for expected, value in zip(reference, actual):
        torch.testing.assert_close(value, expected, atol=0, rtol=0, equal_nan=True)


@pytest.mark.parametrize(
    "poison", ["leading_tile", "trailing_tile", "full_window", "nan", "positive_infinity"]
)
def test_streamed_lse_preserves_nonfinite_window_semantics(
    monkeypatch: pytest.MonkeyPatch,
    poison: str,
) -> None:
    inputs, head, hidden = prepare(monkeypatch, torch.float32, 8193, slice_cols=2048)
    if poison == "leading_tile":
        inputs[0][:, :2048].fill_(-float("inf"))
    elif poison == "trailing_tile":
        inputs[0][:, -2049:].fill_(-float("inf"))
    elif poison == "full_window":
        inputs[0].fill_(-float("inf"))
    else:
        inputs[0][:, 1024] = float("nan") if poison == "nan" else float("inf")
    reference, actual = outputs(3, 16), outputs(3, 16)
    _rec_constrained_topk_cuda_out_unchecked(
        *inputs,
        0,
        16,
        64,
        64,
        *reference,
        vocab_offset=0,
        table_vocab_size=inputs[0].shape[1],
        out_wire_logprobs=None,
    )
    head.select(hidden, inputs[1], inputs[-1], actual[:3], actual[3], None)
    for expected, value in zip(reference, actual):
        torch.testing.assert_close(value, expected, atol=0, rtol=0, equal_nan=True)
    if poison in ("leading_tile", "trailing_tile", "full_window"):
        stats = head.workspace.stats
        assert stats is not None
        if poison == "full_window":
            assert torch.isneginf(stats[:, 0]).all().item()
            assert not stats[:, 1].any().item()
        denominator = stats[:, 0] + torch.log(stats[:, 1])
        torch.testing.assert_close(
            denominator,
            torch.logsumexp(
                inputs[0] / torch.where(inputs[-1] == 0, 1.0, inputs[-1])[:, None], dim=1
            ),
            atol=2e-6,
            rtol=2e-6,
        )


def test_graph_replay_reads_updated_logits_and_step(monkeypatch: pytest.MonkeyPatch) -> None:
    inputs, head, hidden = prepare(monkeypatch, torch.bfloat16, 8193)
    actual, reference = outputs(3, 16), outputs(3, 16)
    step = torch.zeros(1, dtype=torch.int32, device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        head.select(hidden, inputs[1], inputs[-1], actual[:3], actual[3], step)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        head.select(hidden, inputs[1], inputs[-1], actual[:3], actual[3], step)
    for current in (0, 1, 2):
        step.fill_(current)
        inputs[0].add_(0.25)
        graph.replay()
        _rec_constrained_topk_cuda_out_unchecked(
            *inputs,
            current,
            16,
            64,
            64,
            *reference,
            vocab_offset=0,
            table_vocab_size=inputs[0].shape[1],
            out_wire_logprobs=None,
        )
        for expected, value in zip(reference, actual):
            torch.testing.assert_close(value, expected, atol=0, rtol=0)


def test_changed_output_geometry_is_rejected_before_projection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inputs, head, hidden = prepare(monkeypatch, torch.bfloat16, 8193)
    wrong = outputs(3, 8)
    with pytest.raises(ValueError, match="output geometry changed"):
        head.select(hidden, inputs[1], inputs[-1], wrong[:3], wrong[3], None)


def _processor(vocab: int, head_dtype: torch.dtype | None) -> Any:
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.logits_processor import LogitsProcessor

    with set_current_vllm_config(VllmConfig()):
        processor = LogitsProcessor(vocab)
    processor.head_dtype = head_dtype
    return processor


def _worker_model(worker: Any, weight: torch.Tensor, head_dtype: torch.dtype | None = None) -> None:
    head = plain_head(weight)
    processor = _processor(weight.shape[0], head_dtype)
    worker.parallel_config = SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1)
    if not hasattr(worker, "model_config"):
        worker.model_config = SimpleNamespace()
    worker.model = SimpleNamespace(
        lm_head=head,
        logits_processor=processor,
        compute_logits=lambda hidden: processor(head, hidden, skip_gather=True),
    )


def _test_weight(vocab: int) -> torch.Tensor:
    weight = torch.zeros((vocab, 1), dtype=torch.bfloat16, device="cuda")
    weight[10:18, 0].copy_(torch.arange(1, 9, device="cuda", dtype=torch.bfloat16))
    return weight


@torch.inference_mode()
def test_enabled_streaming_preserves_unconstrained_decode() -> None:
    from tests.kernels.beam_stage_test_utils import (
        dispatch,
        metadata,
        prepare_binding,
        runtime,
    )
    from vllm_gr.v1.beam.dispatch import GR_WORKER_RESULT_ATTR
    from vllm_gr.v1.worker.cuda.gpu_beam_stage_runner import _hidden_logits

    owner = runtime(
        torch.bfloat16,
        unconstrained=True,
        gr_options={"head_slice": 16384},
    )
    _worker_model(owner.worker, _test_weight(24576))
    for stage in range(3):
        entry = owner.admit(dispatch(metadata(stage))).entries[0]
        hidden = torch.ones((4 if stage else 1, 1), device="cuda", dtype=torch.bfloat16)
        if stage:
            prepare_binding(owner, entry)
            owner.logits = _hidden_logits(owner, hidden)
            assert owner.logits is not None
        else:
            owner.logits = owner.worker.model.compute_logits(hidden)
        result = getattr(owner.sample().get_output(), GR_WORKER_RESULT_ATTR)["session-0"]
    assert result.finished and result.terminal_result.output is not None


def _table_for_reload(degree: int, vocab: int, first_count: int = 1) -> Any:
    import numpy as np

    from vllm_gr.constraints.table import (
        ConstraintTable,
        ConstraintTableMetadata,
        validate_constraint_table,
    )

    seconds = np.arange(10, 10 + degree, dtype=np.int32)
    first_ids = np.arange(1, first_count + 1, dtype=np.int32)
    degrees = np.zeros(vocab + 1, dtype=np.int32)
    degrees[2 : first_count + 2] = 1
    degrees[2] = degree
    pair_count = degree + first_count - 1
    arrays = {
        "first_token_ids": first_ids,
        "prefix1_offsets": degrees.cumsum(dtype=np.int32),
        "prefix1_values": np.r_[seconds, np.full(first_count - 1, 10, dtype=np.int32)],
        "prefix1_pair_keys": np.r_[
            vocab + seconds.astype(np.int64), first_ids[1:].astype(np.int64) * vocab + 10
        ],
        "prefix2_value_offsets": np.arange(pair_count + 1, dtype=np.int32),
        "prefix2_values": np.full(pair_count, vocab - 1, dtype=np.int32),
    }
    table = ConstraintTable(
        **arrays,
        metadata=ConstraintTableMetadata(
            format="constraint_table_v1",
            artifact_digest="sha256:" + f"{degree * 16 + first_count:064x}",
            tokenizer_digest="sha256:" + "a" * 64,
            vocab_size=vocab,
            max_prefix1_degree=degree,
            max_prefix2_degree=1,
            total_bytes=sum(a.nbytes for a in arrays.values()),
        ),
    )
    validate_constraint_table(table)
    return table


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("head_dtype", [None, torch.float32])
@torch.inference_mode()
def test_head_slice_matches_native_gemm(dtype: torch.dtype, head_dtype: torch.dtype | None) -> None:
    from tests.kernels.beam_stage_test_utils import (
        dispatch,
        metadata,
        prepare_binding,
        runtime,
    )
    from vllm_gr.constraints.loader import _upload_cuda_backend
    from vllm_gr.v1.worker.cuda.gpu_beam_stage_runner import _hidden_logits

    device, vocab = torch.device("cuda"), 24576
    generator = torch.Generator(device=device).manual_seed(43)
    weight = torch.empty((vocab, 32), dtype=dtype, device=device)
    hidden = torch.randn((4, 32), dtype=dtype, device=device, generator=generator)
    weight.uniform_(-0.1, 0.1, generator=generator)
    if head_dtype is None:
        # Exactly representable dot products isolate the real sliced GEMM
        # and reducer from changes in rounding for nearly tied logits.
        weight.mul_(1024).round_().div_(1024)
        hidden.mul_(8).round_().div_(8)
    backend, _ = _upload_cuda_backend(
        _table_for_reload(8, vocab), device=device, max_top_k=4, max_rows=4
    )
    backend.vocab_slice = None
    backend.mark_ready()

    def sample_decode(streaming: bool) -> tuple[torch.Tensor, ...]:
        owner = runtime(dtype, gr_options={"head_slice": 8192 if streaming else 0})
        owner.backend = backend
        _worker_model(owner.worker, weight, head_dtype)
        owner.admit(dispatch(metadata()))
        owner.logits = owner.worker.model.compute_logits(hidden[:1])
        owner.sample().get_output()
        entry = owner.admit(dispatch(metadata(1))).entries[0]
        prepare_binding(owner, entry)
        owner.logits = _hidden_logits(owner, hidden)
        if streaming and head_dtype is None:
            assert owner.logits is None and owner.hidden is not None
        else:
            assert owner.logits is not None and owner.logits.dtype == (head_dtype or dtype)
            if head_dtype is not None:
                assert not torch.equal(owner.logits, owner.logits.to(dtype).float())
        owner.sample().get_output()
        result = tuple(t.clone() for t in (owner.tokens, owner.scores, owner.valid, owner.counts))
        done = torch.Event()
        done.record()
        owner.release(owner.binding, consumer_done=done)
        return result

    try:
        reference, actual = sample_decode(False), sample_decode(True)
        # Counts describe the legal degree before truncating to Top-K.
        assert reference[3][0].item() == 8
        assert reference[2][0].sum().item() == 4
        for expected, value in zip(reference, actual, strict=True):
            torch.testing.assert_close(value, expected, atol=0, rtol=0)
    finally:
        backend.close()


@torch.inference_mode()
def test_streamed_sampling_rebuilds_after_same_manager_reload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.helpers.gr_config import update_worker_config
    from tests.kernels.beam_stage_test_utils import (
        dispatch,
        metadata,
        prepare_binding,
        runtime,
    )
    from vllm_gr.constraints.loader import _upload_cuda_backend
    from vllm_gr.constraints.versioned_table import INITIAL_CONSTRAINT_VERSION
    from vllm_gr.ops.cuda.rec_constrained_topk import (
        _fused_topk_kernel,
        _stream_constraint_logits_kernel,
    )
    from vllm_gr.v1.worker import hot_update
    from vllm_gr.v1.worker.cuda import streaming_constrained_head as streaming
    from vllm_gr.v1.worker.cuda.gpu_beam_stage_runner import _hidden_logits

    vocab = 24576
    owner = runtime(torch.bfloat16, gr_options={"head_slice": 16384})
    _worker_model(owner.worker, _test_weight(vocab))
    owner.worker.device = owner.beam.state.device
    update_worker_config(owner.worker, beam_max_width=4)

    def load(degree: int) -> Any:
        backend, _ = _upload_cuda_backend(
            _table_for_reload(degree, vocab),
            device=owner.beam.state.device,
            max_top_k=4,
            max_rows=4,
        )
        backend.vocab_slice = None
        backend.mark_ready()
        return backend

    original = load(2)
    replacement = load(8)
    warmed: list[tuple[int, int]] = []
    prewarm = streaming.prewarm_streaming_constrained_head

    def record_warmup(worker: Any, backend: Any, top_k: int) -> None:
        assert manager.version == INITIAL_CONSTRAINT_VERSION
        assert manager.get() is original and backend is replacement
        prewarm(worker, backend, top_k)
        warmed.append(_streaming_kernel_cache_sizes())

    monkeypatch.setattr(hot_update, "_load_trie", lambda *_: replacement)
    monkeypatch.setattr(streaming, "prewarm_streaming_constrained_head", record_warmup)
    manager = hot_update.versioned_constraint_table(owner.worker, original)
    owner.backend = manager
    owner.worker.constraint_backend = manager
    owner.admit(dispatch(metadata()))
    owner.logits = owner.worker.model.compute_logits(
        torch.ones((1, 1), device="cuda", dtype=torch.bfloat16)
    )
    owner.sample().get_output()
    entry = owner.admit(dispatch(metadata(1))).entries[0]
    prepare_binding(owner, entry)
    hidden = torch.ones((4, 1), device="cuda", dtype=torch.bfloat16)
    owner.logits = _hidden_logits(owner, hidden)
    assert owner.logits is None
    old_head = owner._streaming_head_for(hidden)
    assert old_head is not None and old_head.candidate_columns == 4

    # Keep only the original 4-column variant in the in-process cache.
    index = torch.accelerator.current_device_index()
    kernels = (_stream_constraint_logits_kernel, _fused_topk_kernel)
    for kernel in kernels:
        kernel.device_caches[index][0].clear()
    old_head.select(
        hidden,
        owner.prefixes,
        owner.temperatures,
        (owner.tokens, owner.scores, owner.valid),
        owner.counts,
        owner.constraint_steps,
    )
    original_sizes = _streaming_kernel_cache_sizes()
    workspace = owner.worker._gr_head_slice_workspace
    tile_address = workspace.tile.data_ptr()
    before_bytes = workspace.workspace_bytes
    # Publish a higher-degree table after Decode Forward, but before sampling.
    assert hot_update.reload_trie(SimpleNamespace(model_runner=owner.worker), "new", "B")["ready"]
    assert workspace.tile.data_ptr() == tile_address
    assert workspace.workspace_bytes == before_bytes
    assert owner.backend is manager and manager.get() is replacement
    assert len(warmed) == 1 and all(
        after > before for after, before in zip(warmed[0], original_sizes, strict=True)
    )

    def unexpected_compile(*args: Any, **kwargs: Any) -> None:
        pytest.fail("the first Decode entered JIT after the catalog was published")

    for kernel in kernels:
        monkeypatch.setattr(kernel, "_do_compile", unexpected_compile)
    owner.sample().get_output()
    assert _streaming_kernel_cache_sizes() == warmed[0]
    assert workspace is old_head.workspace
    assert workspace.tile.data_ptr() == tile_address
    assert workspace.candidates.shape == (4, 8)
    assert workspace.workspace_bytes - before_bytes == 4 * (8 - 4) * hidden.element_size()
    assert owner.tokens[0].tolist() == [17, 16, 15, 14]
    done = torch.Event()
    done.record()
    owner.release(owner.binding, consumer_done=done)


def _streaming_kernel_cache_sizes() -> tuple[int, int]:
    from vllm_gr.ops.cuda.rec_constrained_topk import (
        _fused_topk_kernel,
        _stream_constraint_logits_kernel,
    )

    device = torch.accelerator.current_device_index()
    return (
        len(_stream_constraint_logits_kernel.device_caches[device][0]),
        len(_fused_topk_kernel.device_caches[device][0]),
    )


@torch.inference_mode()
def test_catalog_cardinality_only_reuses_streaming_kernels(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_gr.constraints.loader import _upload_cuda_backend
    from vllm_gr.ops.cuda.rec_constrained_topk import (
        _fused_topk_kernel,
        _stream_constraint_logits_kernel,
    )

    device, vocab, k = torch.device("cuda"), 24576, 4
    runner = SimpleNamespace(vllm_config=engine_config(head_slice=16384))
    _worker_model(runner, _test_weight(vocab))
    step = torch.ones(1, dtype=torch.int32, device=device)
    index = torch.accelerator.current_device_index()
    # Start without an in-process variant. Disk-cache hits still enter JIT.
    for kernel in (_stream_constraint_logits_kernel, _fused_topk_kernel):
        kernel.device_caches[index][0].clear()

    def select(degree: int, first_count: int = 1, rows: int = 4) -> torch.Tensor:
        backend, _ = _upload_cuda_backend(
            _table_for_reload(degree, vocab, first_count), device=device, max_top_k=k, max_rows=16
        )
        backend.vocab_slice = None
        backend.mark_ready()
        try:
            head = StreamingConstrainedHead.for_worker(runner, backend, rows, k)
            assert head is not None and head.candidate_columns == 8
            hidden = torch.ones((rows, 1), dtype=torch.bfloat16, device=device)
            prefixes = torch.tensor([[1, -1, -1]] * rows, dtype=torch.int32, device=device)
            result = outputs(rows, k)
            head.select(
                hidden, prefixes, torch.ones(rows, device=device), result[:3], result[3], step
            )
            assert head.workspace is runner._gr_head_slice_workspace
            return result[0]
        finally:
            backend.close()

    assert select(5)[0].tolist() == [14, 13, 12, 11]
    workspace = runner._gr_head_slice_workspace
    warmed = _streaming_kernel_cache_sizes()
    assert all(warmed)

    def unexpected_compile(*args: Any, **kwargs: Any) -> None:
        pytest.fail("catalog cardinality alone entered the streaming JIT")

    for kernel in (_stream_constraint_logits_kernel, _fused_topk_kernel):
        monkeypatch.setattr(kernel, "_do_compile", unexpected_compile)
    assert select(6)[0].tolist() == [15, 14, 13, 12]
    assert select(5, first_count=2, rows=16)[0].tolist() == [14, 13, 12, 11]
    addresses = tuple(t.data_ptr() for t in (workspace.tile, workspace.candidates, workspace.stats))
    retained = workspace.workspace_bytes
    for rows in (8, 4, 1, 16):
        assert select(5, first_count=2, rows=rows)[0].tolist() == [14, 13, 12, 11]
        assert runner._gr_head_slice_workspace is workspace
        assert workspace.workspace_bytes == retained
        assert (
            tuple(t.data_ptr() for t in (workspace.tile, workspace.candidates, workspace.stats))
            == addresses
        )
    assert _streaming_kernel_cache_sizes() == warmed


def _multi_trie_reload_table(degree: int, vocab: int) -> Any:
    from dataclasses import replace

    import numpy as np

    from vllm_gr.constraints.table import ConstraintTable, validate_constraint_table

    single = _table_for_reload(degree, vocab)
    arrays = dict(
        first_token_ids=np.concatenate((single.first_token_ids, single.first_token_ids)),
        first_token_offsets=np.array([0, 1, 2], dtype=np.int32),
        prefix1_offsets=np.concatenate(
            (single.prefix1_offsets, single.prefix1_offsets[1:] + degree)
        ),
        prefix1_values=np.concatenate((single.prefix1_values, single.prefix1_values + 16)),
        prefix1_pair_keys=np.concatenate(
            (single.prefix1_pair_keys, single.prefix1_pair_keys + vocab * vocab + 16)
        ),
        prefix2_value_offsets=np.arange(2 * degree + 1, dtype=np.int32),
        prefix2_values=np.concatenate((single.prefix2_values, single.prefix2_values)),
    )
    table = ConstraintTable(
        **arrays,
        metadata=replace(
            single.metadata,
            format="constraint_table_v2",
            trie_count=2,
            total_bytes=sum(array.nbytes for array in arrays.values()),
        ),
    )
    validate_constraint_table(table)
    return table


@torch.inference_mode()
def test_multi_trie_reload_warms_mixed_selectors_and_device_steps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.helpers.gr_config import update_worker_config
    from vllm_gr.constraints.backend import ConstraintMetadata
    from vllm_gr.constraints.loader import _upload_cuda_backend
    from vllm_gr.ops.cuda.rec_constrained_topk import (
        _fused_topk_kernel,
        _stream_constraint_logits_kernel,
    )
    from vllm_gr.v1.worker import hot_update

    device, vocab, k, rows = torch.device("cuda"), 24577, 4, 4
    runner = SimpleNamespace(device=device, vllm_config=engine_config(head_slice=8192))
    update_worker_config(runner, beam_max_width=k)
    _worker_model(runner, _test_weight(vocab))

    def load(degree: int) -> Any:
        table, _ = _upload_cuda_backend(
            _multi_trie_reload_table(degree, vocab), device=device, max_top_k=k, max_rows=rows
        )
        table.vocab_slice = None
        table.mark_ready()
        return table

    old, replacement = load(2), load(8)
    monkeypatch.setattr(hot_update, "_load_trie", lambda *_: replacement)
    manager = hot_update.versioned_constraint_table(runner, old)
    runner.constraint_backend = manager
    hidden = torch.ones((rows, 1), dtype=torch.bfloat16, device=device)
    temperatures = torch.ones(rows, dtype=torch.float32, device=device)
    trie_ids = torch.tensor([0, 1, 0, 1], dtype=torch.int32, device=device)
    prefixes = torch.tensor(
        [[1, 10, -1], [1, 26, -1], [1, 17, -1], [1, 33, -1]], dtype=torch.int32, device=device
    )
    device_step = torch.zeros(1, dtype=torch.int32, device=device)
    logits = runner.model.compute_logits(hidden)
    references = []
    for step in (1, 2):
        device_step.fill_(step)
        tokens, scores, valid, counts = results = outputs(rows, k)
        replacement.select_out_unchecked(
            logits,
            ConstraintMetadata(prefixes, temperatures, 0, k, trie_ids=trie_ids),
            out_token_ids=tokens,
            out_logprobs=scores,
            out_valid_mask=valid,
            out_valid_counts=counts,
            device_step=device_step,
        )
        references.append(results)
    assert references[0][0][0].tolist() == [17, 16, 15, 14]
    assert references[0][0][1].tolist() == [26, 27, 28, 29]

    kernels = (_stream_constraint_logits_kernel, _fused_topk_kernel)
    for kernel in kernels:
        kernel.device_caches[torch.accelerator.current_device_index()][0].clear()
    try:
        assert hot_update.reload_trie(SimpleNamespace(model_runner=runner), "new", "B")["ready"]
        assert manager.get() is replacement
        assert not hasattr(runner, "_gr_head_slice_workspace")
        warmed = _streaming_kernel_cache_sizes()
        assert all(warmed)

        def unexpected_compile(*args: Any, **kwargs: Any) -> None:
            pytest.fail("multi-Trie Decode entered JIT after the replacement table was published")

        for kernel in kernels:
            monkeypatch.setattr(kernel, "_do_compile", unexpected_compile)
        head = StreamingConstrainedHead.for_worker(runner, manager.get(), rows, k)
        assert head is not None
        for step, expected in zip((1, 2), references, strict=True):
            device_step.fill_(step)
            actual = outputs(rows, k)
            head.select(
                hidden,
                prefixes,
                temperatures,
                actual[:3],
                actual[3],
                device_step,
                trie_ids=trie_ids,
            )
            for value, reference in zip(actual, expected, strict=True):
                torch.testing.assert_close(value, reference, rtol=0, atol=0)
        assert _streaming_kernel_cache_sizes() == warmed
    finally:
        manager.close()
