# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Feasible GPU V1 Prefill shapes for buffer allocation and graph capture."""

from collections.abc import Iterable


def _capture_request_counts(configured: tuple[int, ...], max_num_seqs: int) -> tuple[int, ...]:
    return tuple(count for count in configured if count <= max_num_seqs)


def _capture_eligible_request_counts(
    bucket: int,
    capture_num_reqs: tuple[int, ...],
    max_context_len: int,
    custom_total_buckets: bool,
) -> tuple[int, ...]:
    return tuple(
        count
        for count in capture_num_reqs
        if bucket >= count
        and (not custom_total_buckets or not max_context_len or bucket <= count * max_context_len)
    )


def _capture_request_lengths(
    bucket: int, num_reqs: int, max_context_len: int, custom_total_buckets: bool
) -> list[int]:
    base_len, remainder = divmod(bucket, num_reqs)
    lengths = [base_len + (index < remainder) for index in range(num_reqs)]
    if custom_total_buckets and max_context_len and max(lengths) > max_context_len:
        raise ValueError(
            f"prefill graph bucket {bucket} exceeds the per-request "
            f"model limit {max_context_len} at B={num_reqs}"
        )
    return lengths


def _capture_query_len(bucket: int, max_context_len: int, custom_total_buckets: bool) -> int:
    return min(bucket, max_context_len) if custom_total_buckets and max_context_len else bucket


def plan_prefill_capture(
    buckets: Iterable[int],
    request_counts: Iterable[int],
    *,
    max_num_seqs: int,
    max_num_batched_tokens: int | None,
    max_model_len: int,
    total_token_buckets: bool,
) -> dict[int, tuple[int, ...]]:
    """Return only buckets with at least one feasible request count.

    A configured GPU V1 bucket counts total tokens across requests. With the
    list unset, V1 retains its per-context grid; V2's native-grid policy is
    handled by its own planner. Capacity clamping preserves existing endpoints.
    """
    limits = [value for value in (max_num_batched_tokens,) if value and value > 0]
    if not total_token_buckets and max_model_len > 0:
        limits.append(max_model_len)
    limit = min(limits) if limits else None
    grid = sorted({min(bucket, limit) if limit else bucket for bucket in buckets})
    counts = sorted({count for count in request_counts if 0 < count <= max_num_seqs})
    result = {}
    for bucket in grid:
        feasible = tuple(
            count
            for count in counts
            if count <= bucket and (max_model_len <= 0 or bucket <= count * max_model_len)
        )
        if feasible:
            result[bucket] = feasible
    return result
