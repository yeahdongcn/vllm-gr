# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Collect every worker's control receipts for MUSA tensor-parallel Beam."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import Future
from functools import partial
from typing import Any, cast

from vllm import envs
from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
from vllm.v1.executor.multiproc_executor import FutureWrapper, MultiprocExecutor
from vllm.v1.outputs import ModelRunnerOutput

from vllm_gr.v1.beam.dispatch import (
    GR_RETIRE_OUTPUT_ATTR,
    GR_RETIRE_RESULT_ATTR,
    GR_STAGE_OUTPUT_ATTR,
    GR_WORKER_RESULT_ATTR,
    GRRetireMetadata,
    GRRetireResult,
    GRWorkerResult,
)


class GRMultiprocExecutor(MultiprocExecutor):  # type: ignore[misc]
    """Use all-rank replies on the serial GR step and native replies elsewhere."""

    _gr_sample_sessions: tuple[str, ...] = ()

    def execute_model(
        self, scheduler_output: SchedulerOutput, non_block: bool = False
    ) -> ModelRunnerOutput | None | Future[ModelRunnerOutput | None]:
        if self._gr_sample_sessions:
            raise RuntimeError("GR execute submitted before sampling the previous stage")
        retirement = getattr(scheduler_output, GR_RETIRE_OUTPUT_ATTR, None)
        stages = getattr(scheduler_output, GR_STAGE_OUTPUT_ATTR, None)
        aggregate: Callable[[list[ModelRunnerOutput | None]], ModelRunnerOutput | None]
        if retirement is not None:
            aggregate = partial(_verify_retirement, retirement, self.output_rank)
        elif stages:
            self._gr_sample_sessions = tuple(stages)
            aggregate = _verify_execute
        else:
            return super().execute_model(scheduler_output, non_block=non_block)
        return self._gr_rpc("execute_model", (scheduler_output,), aggregate, non_block)

    def sample_tokens(
        self, grammar_output: GrammarOutput | None, non_block: bool = False
    ) -> ModelRunnerOutput | Future[ModelRunnerOutput]:
        sessions = self._gr_sample_sessions
        if not sessions:
            return super().sample_tokens(grammar_output, non_block=non_block)
        self._gr_sample_sessions = ()
        aggregate = partial(_verify_sample, sessions, self.output_rank)
        return self._gr_rpc("sample_tokens", (grammar_output,), aggregate, non_block)

    def _gr_rpc(
        self,
        method: str,
        args: tuple[Any, ...],
        aggregate: Callable[[list[Any]], Any],
        non_block: bool,
    ) -> Any:
        # vLLM 0.32's FutureWrapper applies this reducer while draining its own
        # FIFO. The RPC still uses upstream's timeout and worker error handling.
        future: FutureWrapper = self.collective_rpc(
            method, args=args, timeout=envs.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS, non_block=True
        )
        future.aggregate = aggregate
        return future if non_block else future.result()


def _verify_execute(outputs: list[ModelRunnerOutput | None]) -> None:
    for rank, output in enumerate(outputs):
        if output is not None:
            raise RuntimeError(f"GR rank {rank} returned output before sampling a Beam stage")


def _verify_sample(
    sessions: tuple[str, ...], output_rank: int, outputs: list[ModelRunnerOutput | None]
) -> ModelRunnerOutput:
    output = outputs[output_rank]
    reference = getattr(output, GR_WORKER_RESULT_ATTR, None)
    expected_sessions = set(sessions)
    for rank, output in enumerate(outputs):
        receipt = getattr(output, GR_WORKER_RESULT_ATTR, None)
        if (
            not isinstance(receipt, dict)
            or receipt.keys() != expected_sessions
            or any(not isinstance(result, GRWorkerResult) for result in receipt.values())
        ):
            raise RuntimeError(f"GR rank {rank} did not return the expected Beam stage receipts")
        if receipt != reference:
            raise RuntimeError(
                f"GR rank {rank} disagreed with the output rank on Beam stage receipts"
            )
    return cast("ModelRunnerOutput", outputs[output_rank])


def _verify_retirement(
    metadata: GRRetireMetadata, output_rank: int, outputs: list[ModelRunnerOutput | None]
) -> ModelRunnerOutput:
    expected = GRRetireResult(
        metadata.session_id, metadata.owner_generation, metadata.retire_id, True
    )
    for rank, output in enumerate(outputs):
        if getattr(output, GR_RETIRE_RESULT_ATTR, None) != expected:
            raise RuntimeError(
                f"GR rank {rank} did not confirm retiring Beam session {metadata.session_id}"
            )
    return cast("ModelRunnerOutput", outputs[output_rank])
