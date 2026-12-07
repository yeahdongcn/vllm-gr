# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="misc,no-untyped-call,no-any-return"
"""Resource-bounded NPU public-API eager/graph correctness regression.

The graph test uses two different raw 127-token prompts (128 each after SID),
exact Prefill bucket 256, and strict same-B ordered tokens/scores. It retains
native compilation, Beam FULL Decode, repeats and B=2 -> B=1 -> B=2 reuse.
VLLM_GR_TEST_PADDED_PREFILL=1 selects the original 129+161-token case with
caller-configured buckets, preserving the known padding precision reproducer.
Only small forward metadata is observed; no operator hooks or tensor dumps.
The B=1 User KV case checks history-page reuse, recovery after replay rejection,
actual TND and Beam FULL replay, and same-shape scores against native controls.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import pytest

from tests.e2e.npu_beam_diagnostics import NPUForwardTrace
from tests.helpers.npu import require_npu
from tests.helpers.onerec_npu import BEAM_WIDTH as _BEAM_WIDTH
from tests.helpers.onerec_npu import BEGIN_TOKEN as _BEGIN_TOKEN
from tests.helpers.onerec_npu import END_TOKEN as _END_TOKEN
from tests.helpers.onerec_npu import assert_batch_equal as _assert_batch_equal
from tests.helpers.onerec_npu import assert_public_outputs as _assert_public_outputs
from tests.helpers.onerec_npu import (
    build_constraint_artifact as _build_constraint_artifact,
)
from tests.helpers.onerec_npu import prompt_tokens as _prompt_tokens
from tests.helpers.paths import REPO_ROOT
from vllm_gr.user_kv import UserKVRef, history_token_digest

require_npu(allow_module_level=True)

from vllm_gr.ops.npu import beam_ops  # noqa: E402

if not beam_ops.is_available():
    pytest.skip(
        f"xllm Beam operators are unavailable: {beam_ops.unavailable_reason()}",
        allow_module_level=True,
    )

pytestmark = pytest.mark.npu_test

_GRAPH_TEST_WORKER = "tests.e2e.test_onerec_public_api_npu.OneRecNPUGraphTestWorkerExtension"


def _padded_prefill_requested(env: Mapping[str, str]) -> bool:
    return env.get("VLLM_GR_TEST_PADDED_PREFILL") == "1"


def _graph_test_settings(env: Mapping[str, str]) -> dict[str, list[int]]:
    if _padded_prefill_requested(env):
        return {"prefill_token_buckets": [384]}
    return {"prefill_token_buckets": [128, 256]}


def _comparison_prompts(tokenizer: Any, *, exact_prefill: bool) -> list[list[int]]:
    if not exact_prefill:
        return [_prompt_tokens(tokenizer, length) for length in (128, 160)]
    # Keep different content at equal lengths, rather than testing duplicates
    # only. The public API appends one SID begin token to each raw prompt.
    prompts = [_prompt_tokens(tokenizer, 127), _prompt_tokens(tokenizer, 159)[:127]]
    assert all(len(prompt) == 127 for prompt in prompts)
    assert prompts[0] != prompts[1], "exact-bucket coverage needs distinct prompts"
    return prompts


def _assert_exact_prefill(prefill: dict[str, Any], label: str) -> None:
    assert prefill["actual_tokens"] == prefill["padded_tokens"] == 256, label
    assert prefill["input_ids_shape"] == prefill["positions_shape"] == [256], label
    assert prefill["attention"]["query_start_loc"] == [0, 128, 256], label
    assert prefill["attention"]["seq_lens"] == [128, 128], label
    replay = prefill["gr_prefill_replay_delta"]
    if prefill["enforce_eager"]:
        assert prefill["compilation_mode"] == "NONE" and not replay, label
    else:
        assert prefill["compilation_mode"] == "VLLM_COMPILE", label
        assert prefill["skip_compiled"] is False, label
        # The outer runner's runtime mode alone does not prove GR Prefill replay.
        assert replay == {"256": 1}, f"{label}: expected exact Prefill replay, got {replay}"
    print(f"NPU exact Prefill: {label}; actual=256; bucket=256; replay={replay}", flush=True)


def _run_case(
    llm: Any,
    tokenizer: Any,
    prompts: list[list[int]],
    legal: set[tuple[int, int, int]],
    steps: int,
    *,
    cache_salts: list[str] | None = None,
    user_kv_ref: UserKVRef | None = None,
    reset_cache: bool = True,
) -> list[Any]:
    from vllm_gr.sampling_params import BeamSearchParams

    if cache_salts is None:
        request_prompts = [{"prompt_token_ids": prompt} for prompt in prompts]
    else:
        from vllm.inputs import tokens_input

        if len(cache_salts) != len(prompts):
            raise ValueError("cache_salts must contain one value per prompt")
        request_prompts = [
            tokens_input(prompt, cache_salt=cache_salt)
            for prompt, cache_salt in zip(prompts, cache_salts, strict=True)
        ]

    params = BeamSearchParams(
        beam_width=_BEAM_WIDTH,
        max_tokens=steps + 2,
        temperature=0.0,
        ignore_eos=True,
        begin_token=_BEGIN_TOKEN,
        end_token=_END_TOKEN,
        length_penalty=1.0,
    )
    print(
        f"NPU V1 inputs: B={len(prompts)}, N={steps}, W={_BEAM_WIDTH}; "
        f"prompt_lengths={[len(prompt) for prompt in prompts]}; cache_salts={cache_salts}",
        flush=True,
    )
    options = {"user_kv_refs": [user_kv_ref]} if user_kv_ref is not None else {}
    outputs = llm.beam_search(request_prompts, params, output_mode="full", **options)
    _assert_public_outputs(tokenizer, prompts, outputs, legal, steps)
    assert not llm.llm_engine.has_unfinished_requests()
    if reset_cache:
        assert llm.reset_prefix_cache(), "NPU session retained scheduler resources"
    print(
        f"NPU V1 E2E: B={len(prompts)}, N={steps}, W={_BEAM_WIDTH}, passed",
        flush=True,
    )
    return outputs


def _print_comparison(
    reference: Any,
    candidate: Any,
    *,
    label: str,
    prompt_length: int,
) -> None:
    def rows(output: Any) -> list[tuple[tuple[int, ...], float]]:
        return [
            (
                tuple(int(token) for token in sequence.tokens[prompt_length:]),
                float(sequence.cum_logprob),
            )
            for sequence in output.sequences
        ]

    reference_rows, candidate_rows = rows(reference), rows(candidate)
    reference_tokens = [tokens for tokens, _ in reference_rows]
    candidate_tokens = [tokens for tokens, _ in candidate_rows]
    reference_scores = dict(reference_rows)
    candidate_scores = dict(candidate_rows)
    common = set(reference_scores) & set(candidate_scores)
    max_score_delta = max(
        (abs(candidate_scores[tokens] - reference_scores[tokens]) for tokens in common),
        default=0.0,
    )
    print(
        f"NPU V1 diagnostic: {label}; prompt_length={prompt_length}; "
        f"ordered_equal={reference_tokens == candidate_tokens}; "
        f"set_equal={set(reference_tokens) == set(candidate_tokens)}; "
        f"common={len(common)}/{_BEAM_WIDTH}; "
        f"max_score_delta={f'{max_score_delta:.9f}' if common else 'n/a'}",
        flush=True,
    )


def _graph_context_signature(worker: Any) -> tuple[int, tuple[int, ...]]:
    """Observe captured storage in the same Worker without changing it."""
    context = worker.model_runner._gr_npu_graph_context
    buffers = [
        context.decode_step_buf,
        context.decode_step_1based_buf,
        context.xllm_block_table_buf,
        context.suffix_k_buf,
        context.suffix_v_buf,
        context.decision.sequence,
        context.decision.beam_scores,
        context.decision.group_token_num,
    ]
    for pool in context.pools:
        buffers.extend((pool.unshared_key, pool.unshared_value))
    return id(context), tuple(tensor.data_ptr() for tensor in buffers)


class OneRecNPUGraphTestWorkerExtension:
    """Observe runner metadata and graph buffer addresses, not model operators."""

    _onerec_trace: NPUForwardTrace | None = None

    def onerec_npu_graph_context_signature(self) -> tuple[int, tuple[int, ...]]:
        return _graph_context_signature(self)

    def onerec_npu_trace_start(self, batch_size: int = 2, *, trace_user_kv: bool = False) -> None:
        from vllm.forward_context import get_forward_context

        if getattr(self, "_onerec_trace", None) is not None:
            raise RuntimeError("an NPU forward trace is already active")
        self._onerec_trace = NPUForwardTrace(
            getattr(self, "model_runner"),
            get_forward_context,
            batch_size=batch_size,
            trace_user_kv=trace_user_kv,
        )

    def onerec_npu_trace_stop(self) -> list[dict[str, Any]]:
        if self._onerec_trace is None:
            raise RuntimeError("no NPU forward trace is active")
        try:
            return self._onerec_trace.finish()
        finally:
            self._onerec_trace = None

    def onerec_npu_reject_next_prefill(self) -> None:
        graph_runner = getattr(self, "model_runner")._prefill_graph_runner
        original = graph_runner.execute_model_prefill

        def reject(*_args: Any, **_kwargs: Any) -> None:
            graph_runner.execute_model_prefill = original
            return None

        graph_runner.execute_model_prefill = reject


def _run_traced_case(
    llm: Any,
    tokenizer: Any,
    prompts: list[list[int]],
    legal: set[tuple[int, int, int]],
    label: str,
) -> tuple[list[Any], list[dict[str, Any]]]:
    llm.collective_rpc("onerec_npu_trace_start")
    try:
        outputs = _run_case(
            llm,
            tokenizer,
            prompts,
            legal,
            steps=3,
            cache_salts=[f"{label}-row-{row}" for row in range(len(prompts))],
        )
    finally:
        events = llm.collective_rpc("onerec_npu_trace_stop")[0]
        for event in events:
            print("NPU forward trace: " + json.dumps(dict(label=label, **event)), flush=True)
    assert [event["stage"] for event in events] == [0, 1, 2], f"incomplete trace: {label}"
    prefill = events[0]
    begin = int(tokenizer.convert_tokens_to_ids(_BEGIN_TOKEN))
    expected_tokens = [token for prompt in prompts for token in [*prompt, begin]]
    expected_positions = [position for prompt in prompts for position in range(len(prompt) + 1)]
    actual = prefill["actual_tokens"]
    assert actual == len(expected_tokens), label
    assert prefill["input_ids"][:actual] == expected_tokens, label
    assert prefill["positions"][:actual] == expected_positions, label
    assert len(set(prefill["input_request_ids"])) == len(prompts), label
    if not _padded_prefill_requested(os.environ):
        _assert_exact_prefill(prefill, label)
    return outputs, events


def _diagnose_batch(
    tokenizer: Any,
    prompts: list[list[int]],
    reference: list[Any],
    candidate: list[Any],
    label: str,
) -> None:
    for row, (prompt, left, right) in enumerate(zip(prompts, reference, candidate, strict=True)):
        _print_comparison(
            left,
            right,
            label=f"{label} request={row}",
            prompt_length=len(prompt),
        )


def _onerec_setup(
    work_dir: Path,
) -> tuple[Any, set[tuple[int, int, int]], dict[str, Any], dict[str, Any]]:
    model = os.environ.get("VLLM_GR_TEST_MODEL", "OpenOneRec/OneRec-1.7B")
    tokenizer, digest, tokenizer_digest, legal = _build_constraint_artifact(
        model,
        work_dir / "onerec_npu_constraints.safetensors",
    )
    config: dict[str, Any] = {
        "beam_graph_enabled": False,
        "worker_decision": True,
        "beam_width": [_BEAM_WIDTH] * 3,
        "max_decode_steps": 3,
        "constraint_mode": "table",
        "constraint_table": {
            "backend": "npu",
            "max_top_k": _BEAM_WIDTH,
            "path": str(work_dir / "onerec_npu_constraints.safetensors"),
            "format": "constraint_table_v1",
            "digests": {"artifact": digest, "tokenizer": tokenizer_digest},
        },
        "candidate_width": [_BEAM_WIDTH] * 3,
    }

    engine_kwargs: dict[str, Any] = {
        "model": model,
        "trust_remote_code": True,
        "dtype": "float16",
        "seed": 0,
        "async_scheduling": True,
        "enable_prefix_caching": True,
        "enable_chunked_prefill": False,
        "max_model_len": 512,
        "max_num_batched_tokens": 512,
        "max_num_seqs": _BEAM_WIDTH,
        "max_logprobs": _BEAM_WIDTH,
        "gpu_memory_utilization": 0.5,
    }
    return tokenizer, legal, config, engine_kwargs


def _run_npu_e2e(work_dir: Path, *, graph: bool = False) -> None:
    from vllm_gr.entrypoints.beam_search.exceptions import BeamSearchRequestError
    from vllm_gr.entrypoints.gr import GRLLM

    exact_prefill = graph and not _padded_prefill_requested(os.environ)
    tokenizer, legal, config, engine_kwargs = _onerec_setup(work_dir)
    if graph:
        config.update(_graph_test_settings(os.environ))
        engine_kwargs["worker_extension_cls"] = _GRAPH_TEST_WORKER
    comparison_prompts = _comparison_prompts(tokenizer, exact_prefill=exact_prefill)
    if graph:
        print(
            "NPU Prefill regression: "
            f"case={'exact128x2' if exact_prefill else 'legacy290'}; "
            f"raw_lengths={[len(prompt) for prompt in comparison_prompts]}; "
            f"effective_lengths={[len(prompt) + 1 for prompt in comparison_prompts]}; "
            "padding precision issue remains open (NPU-PREFILL-PADDING-001)",
            flush=True,
        )
    with (
        GRLLM(
            attention_config={"backend": "CUSTOM"}, gr=config, **engine_kwargs, enforce_eager=True
        ) as llm,
    ):
        staged_prompt = comparison_prompts[0]
        isolated = _run_case(
            llm,
            tokenizer,
            [staged_prompt],
            legal,
            steps=3,
            cache_salts=["eager-isolated-n3-row-0"],
        )[0]

        # Separate salts keep prefix caching enabled while forcing both
        # duplicate requests through a complete Multi-Batch Prefill.
        duplicate_outputs = _run_case(
            llm,
            tokenizer,
            [staged_prompt, staged_prompt.copy()],
            legal,
            steps=3,
            cache_salts=[
                "npu-e2e-duplicate-n3-request-row-0",
                "npu-e2e-duplicate-n3-request-row-1",
            ],
        )
        _print_comparison(
            duplicate_outputs[0],
            duplicate_outputs[1],
            label="same-batch duplicate N=3 request rows",
            prompt_length=len(staged_prompt),
        )

        if graph:
            batched_outputs, _ = _run_traced_case(
                llm, tokenizer, comparison_prompts, legal, "eager-reference-n3"
            )
            eager_repeat, _ = _run_traced_case(
                llm,
                tokenizer,
                comparison_prompts,
                legal,
                "eager-repeat-n3",
            )
            _diagnose_batch(
                tokenizer,
                comparison_prompts,
                batched_outputs,
                eager_repeat,
                "eager repeat B=2 N=3",
            )
        else:
            batched_outputs = _run_case(
                llm,
                tokenizer,
                comparison_prompts,
                legal,
                steps=3,
                cache_salts=[
                    f"eager-reference-n3-row-{row}" for row in range(len(comparison_prompts))
                ],
            )
        _print_comparison(
            isolated,
            batched_outputs[0],
            label="cross-B N=3 request=0",
            prompt_length=len(staged_prompt),
        )
        print(
            "NPU V1 E2E: B=1/N=3, duplicate B=2/N=3 and "
            "different-prompt B=2/N=3 functional checks passed",
            flush=True,
        )

    if not graph:
        return
    # Keep native compilation/graph defaults enabled, disabling only Beam
    # FULL. This is NOT an enforce_eager reference: Decode may be PIECEWISE.
    config.update(beam_graph_enabled=False, decode_graph_batch_size=2)
    with (
        GRLLM(
            attention_config={"backend": "CUSTOM"}, gr=config, **engine_kwargs, enforce_eager=False
        ) as llm,
    ):
        native_before = llm.collective_rpc("get_gr_beam_graph_runtime_stats")[0]
        native_outputs, native_trace = _run_traced_case(
            llm, tokenizer, comparison_prompts, legal, "native-no-beam-full-n3"
        )
        native_after = llm.collective_rpc("get_gr_beam_graph_runtime_stats")[0]
        print(f"NPU native control dispatch: stats={native_after}", flush=True)
        _diagnose_batch(
            tokenizer,
            comparison_prompts,
            batched_outputs,
            native_outputs,
            "eager/native control B=2 N=3",
        )
        assert not native_after["beam_graph_enabled"]
        assert native_after["full_dispatches"] == native_before["full_dispatches"] == 0
        assert native_after["fallbacks"] - native_before["fallbacks"] == 2
        assert (
            native_after["fallback_reasons"].get("graph_disabled", 0)
            - native_before["fallback_reasons"].get("graph_disabled", 0)
            == 2
        )
        for event in native_trace:
            forward = event
            assert forward["compilation_mode"] == "VLLM_COMPILE"
            assert forward["enforce_eager"] is False
            if event["stage"]:
                assert forward["runtime_mode"] in ("NONE", "PIECEWISE")

    config.update(beam_graph_enabled=True, decode_graph_batch_size=2)
    with (
        GRLLM(
            attention_config={"backend": "CUSTOM"}, gr=config, **engine_kwargs, enforce_eager=False
        ) as llm,
    ):
        stats = llm.collective_rpc("get_gr_beam_graph_runtime_stats")[0]
        assert [2, _BEAM_WIDTH] in [list(shape) for shape in stats["captured_shapes"]]
        signature = llm.collective_rpc("onerec_npu_graph_context_signature")[0]
        for index, batch_size in enumerate((2, 1, 2)):
            prompts = comparison_prompts[:batch_size]
            if batch_size == 2:
                outputs, graph_trace = _run_traced_case(
                    llm, tokenizer, prompts, legal, f"graph-switch-{index}"
                )
                assert all(event["runtime_mode"] == "FULL" for event in graph_trace[1:]), (
                    "B=2 Decode must retain Beam FULL replay"
                )
            else:
                outputs = _run_case(
                    llm,
                    tokenizer,
                    prompts,
                    legal,
                    steps=3,
                    cache_salts=[f"graph-switch-{index}-row-{row}" for row in range(batch_size)],
                )
            current = llm.collective_rpc("get_gr_beam_graph_runtime_stats")[0]
            print(
                f"NPU graph dispatch: iteration={index}; B={batch_size}; stats={current}",
                flush=True,
            )
            if batch_size == 2:
                _diagnose_batch(
                    tokenizer,
                    prompts,
                    batched_outputs,
                    outputs,
                    f"eager/graph B=2 N=3 W={_BEAM_WIDTH} iteration={index}",
                )
            expected_full = 2 if batch_size == 2 else 0
            assert current["full_dispatches"] - stats["full_dispatches"] == expected_full
            assert current["fallbacks"] - stats["fallbacks"] == (0 if batch_size == 2 else 2)
            if batch_size == 1:
                assert (
                    current["fallback_reasons"].get("shape_miss", 0)
                    - stats["fallback_reasons"].get("shape_miss", 0)
                    == 2
                )
            else:
                if index == 0:
                    graph_repeat, _ = _run_traced_case(
                        llm, tokenizer, prompts, legal, "graph-repeat-n3"
                    )
                    _diagnose_batch(
                        tokenizer,
                        prompts,
                        outputs,
                        graph_repeat,
                        "graph repeat B=2 N=3",
                    )
                    _diagnose_batch(
                        tokenizer,
                        prompts,
                        native_outputs,
                        outputs,
                        "native control/graph B=2 N=3",
                    )
                    repeated_stats = llm.collective_rpc("get_gr_beam_graph_runtime_stats")[0]
                    print(f"NPU graph repeat dispatch: stats={repeated_stats}", flush=True)
                    assert repeated_stats["full_dispatches"] - current["full_dispatches"] == 2
                    assert repeated_stats["fallbacks"] == current["fallbacks"]
                    current = repeated_stats
                    _assert_batch_equal(batched_outputs, eager_repeat, "eager repeat")
                    _assert_batch_equal(outputs, graph_repeat, "graph repeat")
                _assert_batch_equal(batched_outputs, outputs, f"eager/graph iteration={index}")
                _assert_batch_equal(native_outputs, outputs, f"native/graph iteration={index}")
            assert llm.collective_rpc("onerec_npu_graph_context_signature")[0] == signature
            print(
                f"NPU graph switch: B={batch_size}, stats={current}, captured addresses stable",
                flush=True,
            )
            stats = current
        # Short SIDs cannot traverse the enabled three-layer constraint table.
        for steps in (1, 2):
            with pytest.raises(
                BeamSearchRequestError, match="must equal constraint_table_v1 depth"
            ):
                _run_case(
                    llm,
                    tokenizer,
                    comparison_prompts,
                    legal,
                    steps=steps,
                    cache_salts=["graph-invalid-length-row-0", "graph-invalid-length-row-1"],
                )
            assert not llm.llm_engine.has_unfinished_requests()
        current = llm.collective_rpc("get_gr_beam_graph_runtime_stats")[0]
        assert current["full_dispatches"] == stats["full_dispatches"]
        assert current["fallbacks"] == stats["fallbacks"]
        print(
            "NPU graph correctness: B=2 -> B=1 -> B=2 passed; N=1/2 rejected before dispatch",
            flush=True,
        )


def _run_user_kv_graph(work_dir: Path) -> None:
    from vllm_gr.entrypoints.beam_search.exceptions import BeamSearchEngineError
    from vllm_gr.entrypoints.gr import GRLLM

    tokenizer, legal, config, engine_kwargs = _onerec_setup(work_dir)
    seed = _prompt_tokens(tokenizer, 255)
    warm = seed.copy()
    warm[128] = next(token for token in seed[129:] if token != seed[128])
    begin = int(tokenizer.convert_tokens_to_ids(_BEGIN_TOKEN))
    digest = history_token_digest(seed[:128])
    config.update(
        beam_graph_enabled=True,
        decode_graph_batch_size=1,
        npu_decode_execution="xllm",
        npu_bsnd_capture_specs="",
        prefill_token_buckets=[128, 256],
        user_kv={"enabled": True, "namespace": "onerec-test", "max_users": 1, "max_blocks": 8},
    )
    engine_kwargs["worker_extension_cls"] = _GRAPH_TEST_WORKER
    with GRLLM(
        attention_config={"backend": "CUSTOM"}, gr=config, **engine_kwargs, enforce_eager=False
    ) as llm:

        def run(
            label: str,
            prompt: list[int],
            cached: int,
            *,
            salt: str,
            uid: str | None = None,
            operation: Literal["populate", "reuse"] = "reuse",
        ) -> tuple[list[Any], list[int], int]:
            ref = UserKVRef(uid, "v1", 128, digest, operation) if uid is not None else None
            llm.collective_rpc(
                "onerec_npu_trace_start", kwargs={"batch_size": 1, "trace_user_kv": True}
            )
            try:
                outputs = _run_case(
                    llm,
                    tokenizer,
                    [prompt],
                    legal,
                    steps=3,
                    cache_salts=[salt],
                    user_kv_ref=ref,
                    reset_cache=False,
                )
            finally:
                events = llm.collective_rpc("onerec_npu_trace_stop")[0]
            assert [event["kind"] for event in events] == ["prefill", "decode", "decode"]
            prefill = events[0]
            query = 256 - cached
            assert prefill["computed_tokens"] == cached
            assert prefill["actual_tokens"] == prefill["padded_tokens"] == query
            assert prefill["input_ids"][:query] == [*prompt, begin][cached:]
            assert prefill["positions"][:query] == list(range(cached, 256))
            assert prefill["gr_prefill_replay_delta"] == {str(query): 1}
            attention = prefill["attention"]
            assert attention["seq_lens"][:1] == [256]
            assert attention["query_start_loc"][:2] == [0, query]
            size = attention["block_size"]
            assert 128 % size == 0
            blocks = attention["block_table"][0][: (256 + size - 1) // size]
            assert all(block > 0 for block in blocks)
            assert attention["slot_mapping"][:query] == [
                blocks[position // size] * size + position % size for position in range(cached, 256)
            ]
            assert all(
                e["runtime_mode"] == "FULL" and e["beam_acl_replays"] == 1 for e in events[1:]
            )
            print(
                f"{label}: U={cached}, Q={query}, page_ids={blocks}, TND and Beam ACL replay",
                flush=True,
            )
            return outputs, blocks, 128 // size

        salt_a, salt_b = "user-kv-history-a", "user-kv-history-b"
        cold, _, _ = run("native-cold", warm, 0, salt="user-kv-cold-control")
        rejected_salt = "user-kv-rejected-prefill"
        llm.collective_rpc("onerec_npu_reject_next_prefill")
        with pytest.raises(BeamSearchEngineError) as rejected:
            _run_case(
                llm,
                tokenizer,
                [warm],
                legal,
                steps=3,
                cache_salts=[rejected_salt],
                user_kv_ref=UserKVRef("rejected", "v1", 128, digest, "populate"),
                reset_cache=False,
            )
        assert rejected.value.failure.code == "user_kv_replay_rejected"
        # Reuse the failed request's salt to detect any uncomputed APC pages.
        recovered, _, _ = run("cold-after-replay-rejection", warm, 0, salt=rejected_salt)
        _assert_batch_equal(cold, recovered, "native cold vs after replay rejection")
        _, seed_blocks, pages = run(
            "populate-a", seed, 0, salt=salt_a, uid="a", operation="populate"
        )
        native_warm, native_blocks, _ = run("native-apc-warm", warm, 128, salt=salt_a)
        user_warm, warm_blocks, _ = run("user-a-warm", warm, 128, salt=salt_a, uid="a")
        assert native_blocks[:pages] == warm_blocks[:pages] == seed_blocks[:pages]
        assert set(warm_blocks[pages:]).isdisjoint(warm_blocks[:pages])

        # A native warm entry already exists for this salt. User B must still miss.
        other_user, _, _ = run("wrong-user-miss", warm, 0, salt=salt_a, uid="b")
        _, seed_b, pages_b = run("evict-a", seed, 0, salt=salt_b, uid="b", operation="populate")
        evicted, _, _ = run("evicted-a-miss", warm, 0, salt=salt_a, uid="a")
        user_b, warm_b, _ = run("user-b-warm", warm, 128, salt=salt_b, uid="b")
        assert warm_b[:pages_b] == seed_b[:pages_b]
        assert set(warm_b[pages_b:]).isdisjoint(warm_b[:pages_b])
        assert llm.reset_prefix_cache(), "user history pins survived reset"
        after_reset, _, _ = run("reset-b-miss", warm, 0, salt=salt_b, uid="b")

        # Native cold/warm changes the Prefill row count and can change Ascend QKV
        # scores before KV reuse is exercised. Record that control independently.
        assert [list(seq.tokens) for seq in cold[0].sequences] == [
            list(seq.tokens) for seq in native_warm[0].sequences
        ], "native APC cold vs warm: ordered tokens differ"
        label = "native APC cross-shape score diagnostic"
        _print_comparison(cold[0], native_warm[0], label=label, prompt_length=len(warm))
        try:
            _assert_batch_equal(cold, native_warm, label)
        except AssertionError as exc:
            print(f"{label}: FAIL (diagnostic only): {exc}", flush=True)
        else:
            print(f"{label}: PASS", flush=True)

        for reference, actual, label in (
            (native_warm, user_warm, "native APC vs user A warm (Q=128)"),
            (native_warm, user_b, "native APC vs user B warm (Q=128)"),
            (cold, other_user, "native cold vs wrong-user miss (Q=256)"),
            (cold, evicted, "native cold vs evicted miss (Q=256)"),
            (cold, after_reset, "native cold vs reset miss (Q=256)"),
        ):
            _print_comparison(reference[0], actual[0], label=label, prompt_length=len(warm))
            _assert_batch_equal(reference, actual, label)
        print("User KV B=1 same-shape scores and lifecycle: PASS (abs=1e-4, rel=1e-5)", flush=True)


def _run_subprocess(tmp_path: Path, *, mode: str | None = None) -> None:
    env = dict(os.environ)
    env.update(
        USE_TF="0",
        VLLM_USE_V2_MODEL_RUNNER="0",
        VLLM_ENABLE_V1_MULTIPROCESSING="1",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
    )
    command = [sys.executable, "-m", "tests.e2e.test_onerec_public_api_npu", str(tmp_path)]
    if mode is not None:
        command.append(mode)
    with subprocess.Popen(
        command,
        cwd=REPO_ROOT,
        env=env,
        start_new_session=True,
    ) as process:
        try:
            assert process.wait(timeout=600) == 0, "NPU Beam V1 E2E subprocess failed"
        finally:
            if process.poll() is None:
                if os.name == "posix":
                    kill_process_group = getattr(os, "killpg")
                    sigkill = getattr(signal, "SIGKILL")
                    kill_process_group(process.pid, sigkill)
                else:
                    process.kill()
                process.wait()


@pytest.mark.npu_test
@pytest.mark.model_test
@pytest.mark.slow
@pytest.mark.timeout(660)
def test_onerec_npu_public_api_end_to_end(tmp_path: Path) -> None:
    _run_subprocess(tmp_path)


@pytest.mark.npu_test
@pytest.mark.model_test
@pytest.mark.slow
@pytest.mark.timeout(660)
def test_onerec_npu_graph_shape_switch(tmp_path: Path) -> None:
    _run_subprocess(tmp_path, mode="--graph")


@pytest.mark.l3
@pytest.mark.model_test
@pytest.mark.slow
@pytest.mark.timeout(660)
def test_onerec_npu_user_kv_graph_b1(tmp_path: Path) -> None:
    _run_subprocess(tmp_path, mode="--user-kv")


if __name__ == "__main__":
    if "--user-kv" in sys.argv[2:]:
        _run_user_kv_graph(Path(sys.argv[1]))
    else:
        _run_npu_e2e(Path(sys.argv[1]), graph="--graph" in sys.argv[2:])
