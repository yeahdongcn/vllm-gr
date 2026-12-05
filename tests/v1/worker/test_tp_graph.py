# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="no-untyped-def"

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from vllm_gr.v1.beam.dispatch import GR_STAGE_OUTPUT_ATTR, GRStageKind
from vllm_gr.v1.worker.cuda import gpu_beam_stage_runner, tp_graph
from vllm_gr.v1.worker.cuda.beam_decode_graph import BeamDecodeGraph
from vllm_gr.v1.worker.cuda.v1 import gpu_model_runner_patch as patch
from vllm_gr.v1.worker.cuda.v1.gpu_beam_stage_runner_v1 import CudaStageHooksV1

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


def set_votes(monkeypatch: pytest.MonkeyPatch, votes: list[tuple[object, ...]]) -> None:
    group = SimpleNamespace(world_size=2, cpu_group=object())
    monkeypatch.setattr(tp_graph, "get_tp_group", lambda: group)

    def gather(received, local, *, group):
        assert local in votes
        received[:] = votes

    monkeypatch.setattr(tp_graph.dist, "all_gather_object", gather)


@pytest.mark.parametrize("peer", [(2, 32), (2, 16), None])
def test_each_rank_gets_the_same_replay_decision(monkeypatch, peer):
    local = (2, 32)
    set_votes(monkeypatch, [("Prefill", local, None), ("Prefill", peer, None)])
    for plan in (local, peer):
        assert tp_graph.agree_tp_graph("Prefill", plan) is (peer == local)


def test_preflight_failure_is_reported_on_both_ranks(monkeypatch):
    plan = ("replay", 1, 2, 2, 0)
    error = ValueError("invalid binding")
    set_votes(
        monkeypatch, [("Decode", plan, None), ("Decode", None, "ValueError: invalid binding")]
    )
    for local, exc in ((plan, None), (None, error)):
        with pytest.raises(RuntimeError, match="rank 1: ValueError: invalid binding"):
            tp_graph.agree_tp_graph("Decode", local, error=exc)


@pytest.mark.parametrize("ready", [True, False])
def test_missing_decode_graph_makes_both_ranks_fall_back(monkeypatch, ready):
    plan = ("replay", 1, 2, 2, 0)
    peer = ("capture", 1, 2, 2, 0)
    set_votes(monkeypatch, [("Decode", plan, None), ("Decode", peer, None)])
    inputs = SimpleNamespace(width=2)
    attention = object()
    graph = SimpleNamespace(
        ready=ready,
        select=Mock(),
        prepare_replay=Mock(),
        replay=Mock(),
        capture_inputs=inputs,
        capture_attention=attention,
        signature=SimpleNamespace(batch_size=1, beam_width=2, num_model_rows=2, prefix_bucket=0),
    )
    worker = SimpleNamespace()
    hooks = object.__new__(CudaStageHooksV1)
    hooks.worker = worker
    monkeypatch.setattr(hooks, "decode_graph", lambda *_: graph)
    eager = object()
    owner = SimpleNamespace(
        inputs=inputs,
        attention=attention,
        bindings=[object()],
        graph=None,
        _forward=Mock(return_value=eager),
    )
    cfg = SimpleNamespace(deployment=SimpleNamespace(beam_batch_sizes=[1, 2]))
    assert hooks._decode_tp_graph(owner, cfg) is eager
    owner._forward.assert_called_once()
    graph.replay.assert_not_called()


def test_prefill_missing_local_runner_votes_before_fallback(monkeypatch):
    set_votes(monkeypatch, [("Prefill", (16, 1, (4,)), None), ("Prefill", None, None)])
    request = SimpleNamespace(kind=GRStageKind.PREFILL)
    output = SimpleNamespace()
    setattr(output, GR_STAGE_OUTPUT_ATTR, {"request": request})
    worker = SimpleNamespace(
        _current_scheduler_output=output,
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(tensor_parallel_size=2),
            device_config=SimpleNamespace(device_type="musa"),
        ),
    )
    monkeypatch.setattr(patch, "is_prefill_graph_enabled", lambda _: True)
    monkeypatch.setattr(patch, "is_forward_context_available", lambda: False)
    eager = Mock(return_value=object())
    assert (
        patch.make_patched_model_forward_gpu(eager)(worker, object(), object())
        is eager.return_value
    )
    eager.assert_called_once()


@pytest.mark.parametrize("local_fails", [False, True])
def test_decode_graph_entry_failure_stops_both_ranks_before_model(monkeypatch, local_fails):
    plan = (1, 2, 2, 0)
    phase = "Decode capture context entry"
    set_votes(monkeypatch, [(phase, plan, None), (phase, None, "RuntimeError: graph entry failed")])
    model = Mock()
    graph = object.__new__(BeamDecodeGraph)
    graph.wrapper = SimpleNamespace(runnable=model)

    def forward(_):
        if local_fails:
            raise RuntimeError("graph entry failed")
        graph.wrapper.runnable()

    with pytest.raises(
        RuntimeError, match="graph preflight failed on TP rank 1: RuntimeError: graph entry failed"
    ):
        graph._capture_tp_forward(forward, plan)
    model.assert_not_called()
    assert graph.wrapper.runnable is model


@pytest.mark.parametrize("fails_locally", [False, True])
def test_adapter_failure_stops_both_ranks_before_admitting_work(monkeypatch, fails_locally):
    phase = "Beam request adapter"
    set_votes(monkeypatch, [(phase, (), None), (phase, None, "RuntimeError: adapter unavailable")])
    owner = Mock()
    get_stage_runner = Mock(return_value=owner)
    if fails_locally:
        get_stage_runner.side_effect = RuntimeError("adapter unavailable")
    monkeypatch.setattr(gpu_beam_stage_runner, "_coordinate_tp_stage_graphs", lambda _: True)
    monkeypatch.setattr(gpu_beam_stage_runner, "get_stage_runner", get_stage_runner)

    with pytest.raises(
        RuntimeError, match="preflight failed on TP rank 1: RuntimeError: adapter unavailable"
    ):
        gpu_beam_stage_runner.execute_cuda_stage(
            object(), object(), Mock(), hooks_type=CudaStageHooksV1
        )
    owner.execute.assert_not_called()


@pytest.mark.parametrize("fails_locally", [False, True])
def test_native_prefill_preparation_error_reaches_peer_before_forward(monkeypatch, fails_locally):
    worker = SimpleNamespace()
    hook = object.__new__(CudaStageHooksV1)
    hook.worker = worker
    plan = (16, 1, (4,))
    set_votes(
        monkeypatch, [("Prefill", plan, None), ("Prefill", None, "ValueError: native inputs")]
    )
    model = Mock()

    def execute_native(self, _):
        if fails_locally:
            raise ValueError("native inputs")
        if self._gr_prefill_vote(plan):
            model()

    with pytest.raises(
        RuntimeError, match="Prefill graph preflight failed on TP rank 1: ValueError: native inputs"
    ):
        hook._prefill_with_agreement(execute_native, object())
    model.assert_not_called()
    assert not hasattr(worker, "_gr_prefill_vote")
