# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="misc"
"""Host-side lifecycle contracts for the persistent NPU Beam stage runner."""

from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch

from tests.helpers.gr_config import table_constraint, worker_config
from tests.v1.worker.test_model_runner_patch_npu import _eager_stage_output
from tests.v1.worker.test_stage_preparation_rollback_npu import _retirement
from tests.v1.worker.test_stage_preparation_rollback_npu import _stage as _failed_stage
from vllm_gr.config import GRConfig
from vllm_gr.constraints.backend import (
    ConstraintMetadata,
    ConstraintOutput,
    metadata_from_request,
    result_from_output,
)
from vllm_gr.v1.attention.backends.ascend.context import (
    AscendBeamAttentionContext as BeamAttentionContext,
)
from vllm_gr.v1.beam.dispatch import GR_RETIRE_RESULT_ATTR
from vllm_gr.v1.beam.session import BeamSearchSession
from vllm_gr.v1.worker import gr_context as _gr_context
from vllm_gr.v1.worker.npu.npu_beam_stage_adapter import (
    NPUEagerStagePlan,
    validate_npu_eager_capabilities,
)
from vllm_gr.v1.worker.npu.npu_beam_stage_runner import (
    NPUEagerBeamStageRunner,
    execute_npu_gr_retirement,
    get_npu_stage_runner,
)

pytestmark = pytest.mark.cpu_test

_WIDTH = 3
_SESSION = "batch-0"
# Decode candidates are unique per (parent, column), so a selected token
# identifies its source parent without any production helper.
_TOKENS = {
    0: torch.tensor([[10, 20, 30]], dtype=torch.int32),
    1: torch.tensor([[11, 12, 13], [21, 22, 23], [31, 32, 33]], dtype=torch.int32),
    2: torch.tensor([[41, 42, 43], [51, 52, 53], [61, 62, 63]], dtype=torch.int32),
}
_SCORES = {
    0: torch.tensor([[-0.1, -0.2, -0.3]]),
    1: torch.tensor([[-0.8, -1.0, -1.2], [-0.01, -0.02, -2.0], [-0.03, -2.0, -3.0]]),
    2: torch.tensor([[-0.5, -2.0, -3.0], [-0.01, -0.02, -3.0], [-0.01, -2.0, -0.01]]),
}


def _beam_params(steps: int, **changes: Any) -> SimpleNamespace:
    params = SimpleNamespace(
        beam_width=_WIDTH,
        max_tokens=steps,
        temperature=1.0,
        stop_token_ids=(),
        ignore_stop_tokens=False,
        length_penalty=0.0,
    )
    vars(params).update(changes)
    return params


def _request(batch_size: int, params: SimpleNamespace) -> Any:
    return SimpleNamespace(
        batch_id=_SESSION,
        items=tuple(
            SimpleNamespace(
                item_index=row,
                trie_id=0,
                request=SimpleNamespace(request_id=f"request-{row}", prompt_token_ids=[1, 2]),
            )
            for row in range(batch_size)
        ),
        beam_params=params,
        output_options=SimpleNamespace(
            num_return_sequences=_WIDTH,
            include_stop_token=False,
            include_cumulative_logprob=True,
            include_parent_beam_indices=False,
        ),
    )


def _context(batch_size: int, *, layers: int = 2, steps: int = 3) -> BeamAttentionContext:
    return BeamAttentionContext(
        batch_size, _WIDTH, 1, steps, 2, layers, torch.device("cpu"), torch.float16
    )


def _select(
    batch_size: int,
    *,
    tokens: Any = None,
    scores: Any = None,
    prefill: Any = None,
) -> Any:
    """Deterministic candidate backend; each request adds 100 to its tokens."""

    def select(logits: torch.Tensor, metadata: ConstraintMetadata) -> ConstraintOutput:
        step = metadata.current_step
        if step == 0 and prefill is not None:
            return prefill(logits.shape[0])
        rows = torch.cat(
            [{**_TOKENS, **(tokens or {})}[step] + row * 100 for row in range(batch_size)]
        )
        return ConstraintOutput(
            token_ids=rows,
            logprobs={**_SCORES, **(scores or {})}[step].repeat(batch_size, 1),
            valid_mask=torch.ones_like(rows, dtype=torch.bool),
        )

    return select


def _worker(context: BeamAttentionContext, select: Any, *, captured: bool = True) -> Any:
    def select_request(logits: torch.Tensor, request: Any) -> Any:
        return result_from_output(select(logits, metadata_from_request(request)))

    return SimpleNamespace(
        device=torch.device("cpu"),
        vllm_config=worker_config(GRConfig(constraint=table_constraint())),
        _gr_npu_graph_context=context if captured else None,
        _gr_npu_beam_graph_shapes={(context.max_batch, _WIDTH)} if captured else set(),
        _gr_npu_eager_context=None,
        constraint_backend=SimpleNamespace(
            info=SimpleNamespace(
                max_rows=context.max_batch * _WIDTH,
                table_metadata=SimpleNamespace(trie_count=1),
            ),
            select=select,
            select_request=select_request,
        ),
        execute_model_state=None,
        kv_connector_output=None,
        _beam_sessions={},
        _beam_context=None,
    )


def _new_stage(worker: Any) -> NPUEagerBeamStageRunner:
    stage = object.__new__(NPUEagerBeamStageRunner)
    stage.worker = worker
    stage.previous = None
    stage.pending_plan = None
    stage.execution_error = None
    stage._rejected_stage = None
    stage.logical_scheduler_output = None
    stage.prefill_candidates = None
    stage.latest_token_ids = None
    stage.parent_history = None
    stage.session_request = None
    stage._session_trie_ids = None
    stage._trie_ids_by_width = {}
    stage.decode_candidates = None
    stage.logits = None
    stage.attention_batch = None
    stage.dynamic_state = None
    stage.closed = False
    return stage


def _pools(context: BeamAttentionContext) -> list[torch.Tensor]:
    """Clone every layer's key and value pool in a stable order."""
    return [
        getattr(pool, name).clone()
        for pool in context.pools
        for name in ("unshared_key", "unshared_value")
    ]


def _decode_plan(worker: Any, max_tokens: int, batch_size: int) -> NPUEagerStagePlan:
    """Publish a Decode frame on the worker and return its validated plan."""
    scheduled = _eager_stage_output(kind="decode", batch_size=batch_size, beam_width=_WIDTH)
    next(iter(scheduled.gr_stage_metadata.values())).beam_params = _beam_params(max_tokens)
    worker._current_scheduler_output = scheduled
    return NPUEagerStagePlan.from_scheduler_output(scheduled)


def _primed_stage(worker: Any, batch_size: int) -> Any:
    """A stage that completed Prefill and holds its winners."""
    stage = _new_stage(worker)
    stage.previous = NPUEagerStagePlan.from_scheduler_output(
        _eager_stage_output(kind="prefill", batch_size=batch_size, beam_width=_WIDTH)
    ).execution
    stage.prefill_candidates = ConstraintOutput(
        token_ids=torch.arange(batch_size * _WIDTH, dtype=torch.int32).view(batch_size, _WIDTH),
        logprobs=torch.full((batch_size, _WIDTH), -0.5),
        valid_mask=torch.ones((batch_size, _WIDTH), dtype=torch.bool),
    )
    stage.latest_token_ids = stage.prefill_candidates.token_ids
    return stage


def _run_session(
    worker: Any,
    request: Any,
    *,
    batch_size: int,
    after_execute: Any = None,
    before_sample: Any = None,
) -> tuple[Any, list[Any]]:
    """Drive one session through the real execute()/sample() pair per stage."""
    params = request.beam_params
    steps = params.max_tokens
    stage = _new_stage(worker)
    results = []
    for index in range(steps):
        kind = "prefill" if index == 0 else "decode"
        scheduled = _eager_stage_output(
            kind=kind, batch_size=batch_size, beam_width=_WIDTH, decode_step=max(index - 1, 0)
        )
        metadata = next(iter(scheduled.gr_stage_metadata.values()))
        metadata.beam_params = params
        metadata.is_last_stage = index == steps - 1
        metadata.output_device_state = None
        metadata.output_options = request.output_options
        metadata.session_init = request if index == 0 else None

        def forward(worker: Any, runtime_output: Any) -> None:
            worker.execute_model_state = SimpleNamespace(
                logits=torch.zeros((batch_size * (1 if kind == "prefill" else _WIDTH), 128))
            )

        stage.execute(scheduled, forward)
        if after_execute is not None:
            after_execute(index, stage)
        if before_sample is not None:
            before_sample(index, stage)
        results.append(stage.sample().gr_worker_results[_SESSION])
    return stage, results


def _sequences(result: Any) -> list[list[tuple[Any, ...]]]:
    return [
        [(sequence.token_ids, sequence.cumulative_logprob) for sequence in item.sequences]
        for item in result.terminal_result.output.items
    ]


@pytest.mark.l1
@pytest.mark.parametrize(
    ("fault", "message"),
    [
        ("device", "requires an NPU worker"),
        ("async", "requires async scheduling"),
        ("tensor_parallel", "TP/PP/DP/DCP/PCP=1"),
        ("pipeline_parallel", "TP/PP/DP/DCP/PCP=1"),
        ("data_parallel", "TP/PP/DP/DCP/PCP=1"),
        ("decode_context_parallel", "TP/PP/DP/DCP/PCP=1"),
        ("prefill_context_parallel", "TP/PP/DP/DCP/PCP=1"),
        ("speculative", "does not support speculative decode"),
        ("dtype", "requires FP16 or BF16"),
        ("encoder_decoder", "plain text decoder"),
        ("hybrid", "plain text decoder"),
        ("multimodal", "plain text decoder"),
        ("lora", "plain text decoder"),
        ("kv_transfer", "plain text decoder"),
    ],
)
def test_npu_capability_rejections_name_the_unsupported_layout(fault: str, message: str) -> None:
    parallel = SimpleNamespace(
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        data_parallel_size=1,
        decode_context_parallel_size=1,
        prefill_context_parallel_size=1,
    )
    worker = SimpleNamespace(
        device="npu",
        model_config=SimpleNamespace(
            dtype=torch.bfloat16, is_encoder_decoder=False, is_hybrid=False
        ),
        use_async_scheduling=True,
        parallel_config=parallel,
        speculative_config=None,
        supports_mm_inputs=False,
        lora_config=None,
        vllm_config=None,
    )
    validate_npu_eager_capabilities(worker)
    if fault == "device":
        worker.device = "cuda"
    elif fault == "async":
        worker.use_async_scheduling = False
    elif fault.endswith("parallel"):
        setattr(parallel, fault + "_size", 2)
    elif fault == "speculative":
        worker.speculative_config = SimpleNamespace()
    elif fault == "dtype":
        worker.model_config.dtype = torch.float32
    elif fault == "encoder_decoder":
        worker.model_config.is_encoder_decoder = True
    elif fault == "hybrid":
        worker.model_config.is_hybrid = True
    elif fault == "multimodal":
        worker.supports_mm_inputs = True
    elif fault == "lora":
        worker.lora_config = SimpleNamespace()
    else:
        worker.vllm_config = SimpleNamespace(kv_transfer_config=SimpleNamespace())

    with pytest.raises(ValueError, match=message):
        validate_npu_eager_capabilities(worker)


@pytest.mark.l1
def test_npu_capability_rejection_precedes_owner_creation() -> None:
    worker = SimpleNamespace(
        device="npu",
        model_config=SimpleNamespace(dtype=torch.bfloat16),
        use_async_scheduling=False,
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            data_parallel_size=1,
        ),
        speculative_config=None,
        vllm_config=SimpleNamespace(
            additional_config={
                "vllm_gr": {"gr": {"beam_width": [_WIDTH] * 3, "candidate_width": [_WIDTH] * 3}}
            }
        ),
    )
    scheduled = _eager_stage_output(kind="prefill", batch_size=1, beam_width=_WIDTH)

    with pytest.raises(ValueError, match="requires async scheduling"):
        get_npu_stage_runner(worker, scheduled)
    assert not hasattr(worker, "_gr_npu_stage_runner")

    worker.use_async_scheduling = True
    owner = get_npu_stage_runner(worker, scheduled)
    assert worker._gr_npu_stage_runner is owner
    assert not owner.closed and owner.previous is None and owner.pending_plan is None


@pytest.mark.l1
@pytest.mark.parametrize("batch_size", [1, 2])
def test_npu_fixed_width_decision_reorders_every_layer_from_the_selected_parent(
    batch_size: int,
) -> None:
    context = _context(batch_size)
    worker = _worker(context, _select(batch_size))
    history: dict[str, Any] = {"beams": list(zip([-0.1, -0.2, -0.3], range(_WIDTH)))}
    snapshots: list[list[torch.Tensor]] = []

    def source_value(layer: int, row: int, parent: int) -> int:
        return 1000 * layer + 10 * row + parent

    def before_sample(index: int, stage: Any) -> None:
        if index == 0:
            return
        snapshots.append(_pools(context))
        # Independent oracle over (surviving beam, column) pairs. Winners are
        # regrouped by source row because the device history groups by parent;
        # the next stage's candidate rows then follow the regrouped positions.
        winners = sorted(
            (
                (score + float(_SCORES[index][beam, column]), beam)
                for beam, (score, _) in enumerate(history["beams"])
                for column in range(_WIDTH)
            ),
            key=lambda choice: -choice[0],
        )[:_WIDTH]
        winners.sort(key=lambda choice: (choice[1], -choice[0]))
        history["beams"] = [(score, beam) for beam, (score, _) in enumerate(winners)]
        history[f"parents{index}"] = [source for _, source in winners]
        # Refill parent rows only before the first Decode: the pool seen after
        # the session is then exactly what the stage-1 decision left behind.
        if index == 2:
            return
        for layer, pool in enumerate(context.pools):
            for row in range(batch_size):
                for parent in range(_WIDTH):
                    value = source_value(layer, row, parent)
                    pool.unshared_key[row, parent].fill_(value)
                    pool.unshared_value[row, parent].fill_(-value)

    stage, _ = _run_session(
        worker,
        _request(batch_size, _beam_params(3)),
        batch_size=batch_size,
        before_sample=before_sample,
    )
    assert stage.closed
    sequence = context.decision.sequence[:batch_size].tolist()
    for row in range(batch_size):
        assert sorted(context.decision.beam_scores[row].tolist(), reverse=True) == pytest.approx(
            sorted((score for score, _ in history["beams"]), reverse=True)
        )
        for stage_index in (1, 2):
            # Stage tokens encode (source row * 10 + column); Prefill parents are 0.
            selected = sorted(
                (token - row * 100 - (11 if stage_index == 1 else 41)) // 10
                for token in (beam[stage_index] for beam in sequence[row])
            )
            assert selected == history[f"parents{stage_index}"]
        assert [beam[0] for beam in sequence[row]] == [
            int(_TOKENS[0][0, parent]) + row * 100
            for parent in sorted((beam[1] - row * 100 - 11) // 10 for beam in sequence[row])
        ]
    # Check the pools the stage-1 decision left behind directly: stage 2 is
    # terminal and does not reorder them, so indexing through the final
    # sequence would couple this contract to stage-2's winner order.
    after_stage_one = snapshots[-1]
    for layer in range(len(context.pools)):
        layer_key = after_stage_one[2 * layer]
        layer_value = after_stage_one[2 * layer + 1]
        for row in range(batch_size):
            for child, parent in enumerate(history["parents1"]):
                value = source_value(layer, row, parent)
                assert torch.all(layer_key[row, child, :, 0] == value)
                assert torch.all(layer_value[row, child, :, 0] == -value)
    # The final stage is terminal: nothing downstream consumes a reordered pool.
    for actual, snapshot in zip(_pools(context), after_stage_one, strict=True):
        torch.testing.assert_close(actual, snapshot, rtol=0, atol=0)
    assert context.decision.worker_decode_steps == 3
    assert context.registry.num_active_sessions == 0


@pytest.mark.l1
@pytest.mark.parametrize("stop_survives", [True, False])
def test_npu_stop_token_is_an_ordinary_candidate_truncated_on_host(stop_survives: bool) -> None:
    """A stop token neither freezes nor ends its beam; only the host truncates."""
    batch_size = 2
    context = _context(batch_size)
    # Parent 0's first column is the request's stop token (99 + request offset)
    # and wins the whole first Decode.
    tokens = {
        1: torch.tensor([[99, 12, 13], [21, 22, 23], [31, 32, 33]], dtype=torch.int32),
        2: _TOKENS[2],
    }
    scores = {
        1: torch.tensor([[-0.01, -0.02, -0.03], [-0.5, -0.6, -0.7], [-0.8, -0.9, -1.0]]),
        # The stopped beam's children either dominate or lose the last stage.
        2: torch.tensor(
            [
                [-0.001, -0.002, -0.003] if stop_survives else [-0.5, -2.0, -3.0],
                [-0.01, -0.02, -3.0],
                [-0.02, -2.0, -0.03],
            ]
        ),
    }
    worker = _worker(context, _select(batch_size, tokens=tokens, scores=scores))
    request = _request(
        batch_size,
        _beam_params(3, stop_token_ids=tuple(99 + row * 100 for row in range(batch_size))),
    )

    stage, results = _run_session(worker, request, batch_size=batch_size)

    assert [result.produced_token_count for result in results] == [1, 1, 1]
    assert [result.finished for result in results] == [False, False, True]
    assert [result.terminal_result for result in results[:2]] == [None, None]
    assert [result.resources_released for result in results] == [False, False, True]
    # The device history keeps every step; the stop token is an ordinary candidate.
    history = context.decision.sequence[:batch_size]
    assert history.shape == (batch_size, _WIDTH, 3)
    assert (
        bool(
            (
                history[:, :, 1]
                == torch.tensor([99 + row * 100 for row in range(batch_size)])[:, None]
            ).all()
        )
        is stop_survives
    )
    if stop_survives:
        assert history[:, :, 2].tolist() == [
            [41 + row * 100, 42 + row * 100, 43 + row * 100] for row in range(batch_size)
        ]
    else:
        # The stopped beam was displaced by ordinary children of other beams.
        assert history[:, :, 1].tolist() == [
            [12 + row * 100, 12 + row * 100, 13 + row * 100] for row in range(batch_size)
        ]
    terminal = results[-1].terminal_result
    assert terminal.failure is None and terminal.output is not None
    for row, item in enumerate(terminal.output.items):
        assert item.request_id == f"request-{row}"
        offset = row * 100
        stopped: list[tuple[str, tuple[int, ...], int | None]] = [
            ("stop", (10 + offset,), 99 + offset)
        ] * _WIDTH
        length_limited: list[tuple[str, tuple[int, ...], int | None]] = [
            ("length", (10 + offset, 12 + offset, 51 + offset), None),
            ("length", (10 + offset, 12 + offset, 52 + offset), None),
            ("length", (10 + offset, 13 + offset, 61 + offset), None),
        ]
        expected = stopped if stop_survives else length_limited
        assert sorted(
            (sequence.finish_reason, sequence.token_ids, sequence.stop_token_id)
            for sequence in item.sequences
        ) == sorted(expected)
    assert stage.closed and context.registry.num_active_sessions == 0


@pytest.mark.l1
def test_npu_all_masked_prefill_returns_no_valid_beams_and_releases() -> None:
    batch_size = 2
    context = _context(batch_size)

    def masked(rows: int) -> ConstraintOutput:
        return ConstraintOutput(
            token_ids=torch.ones((rows, _WIDTH), dtype=torch.int32),
            logprobs=torch.full((rows, _WIDTH), -0.5),
            valid_mask=torch.zeros((rows, _WIDTH), dtype=torch.bool),
        )

    worker = _worker(context, _select(batch_size, prefill=masked))
    request = _request(batch_size, _beam_params(1))

    stage, results = _run_session(worker, request, batch_size=batch_size)

    (receipt,) = results
    assert receipt.finished and receipt.resources_released and receipt.produced_token_count == 1
    assert stage.closed and stage.pending_plan is None
    terminal = receipt.terminal_result
    assert terminal.output is None and terminal.failure is not None
    assert (terminal.failure.code, terminal.failure.item_index) == ("no_valid_beams", 0)
    assert context.registry.num_active_sessions == 0
    assert worker._beam_sessions == {}
    assert worker._beam_context is None


@pytest.mark.l1
def test_npu_second_dispatch_while_pending_is_refused() -> None:
    worker = _worker(_context(1), _select(1))
    stage = _new_stage(worker)
    pending = object()
    stage.pending_plan = pending
    native = Mock(side_effect=AssertionError("a pending stage must not forward"))
    scheduled = _eager_stage_output(kind="prefill", batch_size=1, beam_width=_WIDTH)

    with pytest.raises(RuntimeError, match="must consume the previous dispatch"):
        stage.execute(scheduled, native)

    native.assert_not_called()
    assert stage.pending_plan is pending
    assert not hasattr(worker, "_gr_npu_stage_plan")
    assert stage.execution_error is None


@pytest.mark.l1
@pytest.mark.parametrize("fault", ["tokens", "counts", "stage", "unfinished", "untyped"])
def test_npu_retirement_rejects_invalid_control_frames_without_release(fault: str) -> None:
    stage, worker, _, _ = _failed_stage()
    retirement = _retirement()
    if fault == "tokens":
        retirement.total_num_scheduled_tokens = 1
    elif fault == "counts":
        retirement.num_scheduled_tokens = {"request-0": 1}
    elif fault == "stage":
        retirement.gr_stage_metadata = {_SESSION: object()}
    elif fault == "unfinished":
        retirement.finished_req_ids = {"other-batch"}
    else:
        retirement.gr_retire_metadata = None

    with pytest.raises(
        ValueError, match="invalid Asynchronous scheduling retirement control frame"
    ):
        execute_npu_gr_retirement(worker, retirement)

    assert not stage.closed
    worker._update_states.assert_not_called()


@pytest.mark.l1
def test_npu_retirement_refuses_owner_with_unconsumed_stage_then_succeeds() -> None:
    stage, worker, _, _ = _failed_stage()
    retirement = _retirement()
    stage.pending_plan = object()

    with pytest.raises(RuntimeError, match="no matching live NPU owner"):
        execute_npu_gr_retirement(worker, retirement)

    assert not stage.closed
    worker._update_states.assert_not_called()
    stage.pending_plan = None
    output = execute_npu_gr_retirement(worker, retirement)
    assert getattr(output, GR_RETIRE_RESULT_ATTR).released
    assert stage.closed
    worker._update_states.assert_called_once_with(retirement)


@pytest.mark.l1
def test_npu_retirement_drains_input_staging_before_native_cleanup() -> None:
    stage, worker, _, _ = _failed_stage()
    retirement = _retirement()
    order: list[str] = []
    event = SimpleNamespace(synchronize=Mock(side_effect=lambda: order.append("staging")))
    worker.prepare_inputs_event = event
    worker._update_states = Mock(side_effect=lambda _: order.append("native"))

    output = execute_npu_gr_retirement(worker, retirement)

    assert getattr(output, GR_RETIRE_RESULT_ATTR).released
    event.synchronize.assert_called_once_with()
    worker._update_states.assert_called_once_with(retirement)
    assert order == ["staging", "native"]


@pytest.mark.l1
def test_npu_eager_context_is_not_replaced_while_sessions_are_active() -> None:
    existing = _context(2)
    slot = existing.registry.allocate("occupied", beam_width=_WIDTH, prefix_len=17)
    occupied = BeamSearchSession("occupied", slot, existing)
    occupied.begin_session(_WIDTH, 17)
    occupied._state.decode_step = 2
    worker = _worker(existing, _select(1), captured=False)
    worker._gr_npu_eager_context = existing
    created: list[int] = []

    def create(worker: Any, config: Any, *, max_batch: int) -> BeamAttentionContext:
        created.append(max_batch)
        return _context(max_batch)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("vllm_gr.platforms.ascend.decode.create_beam_context", create)
        patch.setattr(_gr_context, "_get_gr_config", lambda worker: object())
        stage = _primed_stage(worker, batch_size=1)

        with pytest.raises(RuntimeError, match="cannot replace an active NPU Beam eager"):
            stage._ensure_attention_batch(_decode_plan(worker, 3, batch_size=1))

        assert created == []
        assert worker._gr_npu_eager_context is existing
        assert occupied.is_active and occupied.decode_step == 2
        assert existing.registry.num_active_sessions == 1
        assert stage.attention_batch is None
        assert worker._beam_sessions == {}

        occupied.end_session()
        stage._ensure_attention_batch(_decode_plan(worker, 3, batch_size=1))
        assert created == [1]
        replacement = worker._gr_npu_eager_context
        assert replacement is not existing and replacement.max_batch == 1
        assert existing.registry.num_active_sessions == 0
        assert replacement.registry.num_active_sessions == 1
        assert stage.attention_batch is not None

    stage._release()
    assert replacement.registry.num_active_sessions == 0
    assert worker._beam_sessions == {}


@pytest.mark.l1
def test_npu_decision_state_is_reset_before_a_reused_context_starts_a_session() -> None:
    batch_size = 2
    context = _context(batch_size)
    worker = _worker(context, _select(batch_size))
    request = _request(batch_size, _beam_params(3))
    _, first = _run_session(worker, request, batch_size=batch_size)
    # Leave stale state behind exactly like a finished session would.
    context.decision.sequence.fill_(91)
    context.decision.beam_scores.fill_(-13.0)
    context.decision.group_token_num.fill_(7)
    context.decision.worker_decode_steps = 5

    def after_execute(index: int, stage: Any) -> None:
        if index != 1:
            return
        decision = context.decision
        assert decision.sequence[:batch_size, :, :1].tolist() == [
            [[10 + row * 100], [20 + row * 100], [30 + row * 100]] for row in range(batch_size)
        ]
        assert not decision.sequence[:, :, 1:].any()
        torch.testing.assert_close(
            decision.beam_scores[:batch_size], torch.tensor([[-0.1, -0.2, -0.3]] * batch_size)
        )
        assert not decision.group_token_num.any()
        assert decision.worker_decode_steps == 1

    _, second = _run_session(worker, request, batch_size=batch_size, after_execute=after_execute)

    assert _sequences(first[-1]) == _sequences(second[-1])


@pytest.mark.l1
def test_npu_decode_capacity_above_context_is_rejected_before_slot_allocation() -> None:
    context = _context(2, steps=2)
    worker = _worker(context, _select(2))
    stage = _primed_stage(worker, batch_size=2)
    allocate = Mock(wraps=context.registry.allocate)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(context.registry, "allocate", allocate)
        with pytest.raises(ValueError, match="exceeds the configured Decode capacity"):
            stage._ensure_attention_batch(_decode_plan(worker, 3, batch_size=2))
        allocate.assert_not_called()
        assert context.registry.num_active_sessions == 0
        assert worker._beam_sessions == {}
        assert worker._beam_context is None
        assert stage.attention_batch is None

        stage._ensure_attention_batch(_decode_plan(worker, 2, batch_size=2))
        assert allocate.call_count == 2
        assert context.registry.num_active_sessions == 2

    stage._release()
    assert context.registry.num_active_sessions == 0
    assert worker._beam_sessions == {}
