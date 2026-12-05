# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch.distributed as dist
from vllm.distributed import get_tp_group


def use_musa_tp_graph_agreement(worker: Any, enabled: bool) -> bool:
    config = getattr(worker, "vllm_config", None)
    parallel = getattr(config, "parallel_config", None)
    device = getattr(config, "device_config", None)
    return (
        enabled
        and getattr(device, "device_type", None) == "musa"
        and getattr(parallel, "tensor_parallel_size", 1) == 2
    )


def agree_tp_graph(
    stage: str,
    plan: tuple[object, ...] | None,
    *,
    error: Exception | None = None,
) -> bool:
    """Decide before entering capturable device collectives.

    Use the TP host group so the agreement itself never becomes part of a
    captured device graph. A missing or different plan sends every rank down
    the eager path. A failed preflight prevents all ranks from proceeding.
    """
    group = get_tp_group()
    votes: list[Any] = [None] * group.world_size
    failure = None if error is None else f"{type(error).__name__}: {error}"
    dist.all_gather_object(votes, (stage, plan, failure), group=group.cpu_group)
    for rank, (remote_stage, _, remote_failure) in enumerate(votes):
        if remote_stage != stage:
            raise RuntimeError(f"GR graph stage mismatch at TP rank {rank}: {votes}")
        if remote_failure is not None:
            raise RuntimeError(
                f"GR {stage} graph preflight failed on TP rank {rank}: {remote_failure}"
            )
    return plan is not None and all(vote[1] == plan for vote in votes)


@contextmanager
def tp_graph_preflight(enabled: bool, stage: str, plan: tuple[object, ...]) -> Iterator[None]:
    """Coordinate a local-only phase before the next device collective."""
    if not enabled:
        yield
        return

    try:
        yield
    except Exception as error:
        agree_tp_graph(stage, None, error=error)
        raise
    if not agree_tp_graph(stage, plan):
        raise RuntimeError(f"GR {stage} graph plans differ across TP ranks")
