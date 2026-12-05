# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="no-untyped-def,no-untyped-call"

from collections import deque
from types import SimpleNamespace

import pytest
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.executor.multiproc_executor import WorkerProc
from vllm.v1.outputs import ModelRunnerOutput

from vllm_gr.v1.beam.dispatch import (
    GR_RETIRE_OUTPUT_ATTR,
    GR_RETIRE_RESULT_ATTR,
    GR_STAGE_OUTPUT_ATTR,
    GR_WORKER_RESULT_ATTR,
    GRDeviceStateRef,
    GRRetireMetadata,
    GRRetireResult,
    GRWorkerResult,
)
from vllm_gr.v1.engine.multiproc_executor import GRMultiprocExecutor

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]
SUCCESS = WorkerProc.ResponseStatus.SUCCESS
FAILURE = WorkerProc.ResponseStatus.FAILURE


class ResponseQueue:
    def __init__(self):
        self.replies: deque[tuple[object, object]] = deque()

    def dequeue(self, *, timeout):
        assert timeout > 0
        return self.replies.popleft()


@pytest.fixture
def rpc():
    executor = object.__new__(GRMultiprocExecutor)
    broadcasts: list[tuple[str, tuple[object, ...], dict[str, object], int | None]] = []
    executor.rpc_broadcast_mq = SimpleNamespace(enqueue=broadcasts.append)
    executor.response_mqs = [ResponseQueue(), ResponseQueue()]
    executor.futures_queue = deque()
    executor.is_failed = False
    executor.output_rank = 0
    executor.kv_output_aggregator = executor.ec_output_aggregator = None
    return executor, broadcasts


def stage_output():
    scheduler_output = SchedulerOutput.make_empty()
    setattr(scheduler_output, GR_STAGE_OUTPUT_ATTR, {"beam": object()})
    return scheduler_output


def stage_receipt(*, dispatch_id=1):
    output = ModelRunnerOutput(req_ids=[], req_id_to_index={}, sampled_token_ids=[])
    result = GRWorkerResult("beam", dispatch_id, 0, 1, GRDeviceStateRef("beam", 0), False)
    setattr(output, GR_WORKER_RESULT_ATTR, {"beam": result})
    return output


def test_gr_exec_and_sample_collect_both_replies(rpc):
    executor, broadcasts = rpc
    output = stage_receipt()
    for queue, receipt in zip(executor.response_mqs, (output, stage_receipt()), strict=True):
        queue.replies.extend(((SUCCESS, None), (SUCCESS, receipt)))

    executed = executor.execute_model(stage_output(), non_block=True)
    assert executed.result() is None
    sampled = executor.sample_tokens(None, non_block=True)
    assert sampled.result() is output
    assert [(message[0], message[3]) for message in broadcasts] == [
        ("execute_model", None),
        ("sample_tokens", None),
    ]
    assert all(not queue.replies for queue in executor.response_mqs)


def test_gr_execute_reports_non_output_rank_error_before_sampling(rpc):
    executor, broadcasts = rpc
    executor.response_mqs[0].replies.append((SUCCESS, None))
    executor.response_mqs[1].replies.append((FAILURE, "rank 1 execute failed"))
    future = executor.execute_model(stage_output(), non_block=True)
    with pytest.raises(RuntimeError, match="Worker failed with error 'rank 1 execute failed'"):
        future.result()
    assert [(message[0], message[3]) for message in broadcasts] == [("execute_model", None)]


@pytest.mark.parametrize(
    ("reply", "match"),
    [
        ("failure", "Worker failed with error 'rank 1 failed'"),
        ("missing", "rank 1 did not return the expected Beam stage receipts"),
        ("different", "rank 1 disagreed with the output rank"),
    ],
)
def test_gr_sample_requires_a_matching_reply_from_non_output_rank(rpc, reply, match):
    executor, _ = rpc
    for queue in executor.response_mqs:
        queue.replies.append((SUCCESS, None))
    executor.response_mqs[0].replies.append((SUCCESS, stage_receipt()))
    replies = {
        "failure": (FAILURE, "rank 1 failed"),
        "missing": (SUCCESS, None),
        "different": (SUCCESS, stage_receipt(dispatch_id=2)),
    }
    executor.response_mqs[1].replies.append(replies[reply])
    assert executor.execute_model(stage_output()) is None
    with pytest.raises(RuntimeError, match=match):
        executor.sample_tokens(None)


@pytest.mark.parametrize("released", [True, False])
def test_gr_retirement_requires_release_on_both_ranks(rpc, released):
    executor, broadcasts = rpc
    scheduler_output = SchedulerOutput.make_empty()
    setattr(scheduler_output, GR_RETIRE_OUTPUT_ATTR, GRRetireMetadata("beam", 1, 2))
    receipts = []
    for queue, rank_released in zip(executor.response_mqs, (True, released), strict=True):
        output = ModelRunnerOutput(req_ids=[], req_id_to_index={}, sampled_token_ids=[])
        setattr(output, GR_RETIRE_RESULT_ATTR, GRRetireResult("beam", 1, 2, rank_released))
        queue.replies.append((SUCCESS, output))
        receipts.append(output)
    future = executor.execute_model(scheduler_output, non_block=True)
    assert broadcasts[0][3] is None
    if released:
        assert future.result() is receipts[0]
    else:
        with pytest.raises(RuntimeError, match="rank 1 did not confirm retiring Beam session beam"):
            future.result()
    assert all(not queue.replies for queue in executor.response_mqs)


def test_native_exec_and_sample_keep_the_output_rank_only(rpc):
    executor, broadcasts = rpc
    output = ModelRunnerOutput(req_ids=[], req_id_to_index={}, sampled_token_ids=[])
    executor.response_mqs[0].replies.extend(((SUCCESS, None), (SUCCESS, output)))
    assert executor.execute_model(SchedulerOutput.make_empty()) is None
    assert executor.sample_tokens(None) is output
    assert [(message[0], message[3]) for message in broadcasts] == [
        ("execute_model", 0),
        ("sample_tokens", 0),
    ]
