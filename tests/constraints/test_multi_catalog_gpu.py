# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""CUDA multi-catalog constraint tables: root routing, readiness and unchecked selection."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch

from tests.constraints.test_multi_catalog import (
    DIGEST,
    SIDS,
    assert_root_defaults_and_range_errors,
    make_tries,
)
from vllm_gr.config.models import (
    MULTI_TRIE_CONSTRAINT_TABLE_FORMAT,
    ConstraintTableSpec,
)
from vllm_gr.constraints.artifact import save_constraint_table_artifact
from vllm_gr.constraints.backend import ConstraintMetadata
from vllm_gr.constraints.loader import _upload_cuda_backend, load_constraint_backend

pytestmark = [
    pytest.mark.gpu_test,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable"),
]


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.parametrize("count", [1, 2])  # type: ignore[misc]
@pytest.mark.parametrize("mode", ["cuda", "cuda_out", "cuda_raw"])  # type: ignore[misc]
def test_checked_backends_share_root_defaults_and_range_errors(count: int, mode: str) -> None:
    """The CUDA entry points apply the same root defaults and range errors as the CPU one."""
    assert_root_defaults_and_range_errors(count, mode)


@pytest.mark.l2  # type: ignore[misc]
def test_worker_unchecked_selection_skips_public_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Worker sampling calls the unchecked entry point, so public validation is skipped."""
    from vllm_gr.constraints import cuda_backend

    def reject_checked_call(*args: Any, **kwargs: Any) -> None:
        pytest.fail("Worker sampling must not call checked validation")

    monkeypatch.setattr(cuda_backend, "validate_select_inputs", reject_checked_call)
    backend, _ = _upload_cuda_backend(
        make_tries(), device=torch.device("cuda"), max_top_k=2, max_rows=1
    )
    backend.mark_ready()
    tokens = torch.empty((1, 2), dtype=torch.int32, device="cuda")
    scores = torch.empty((1, 2), dtype=torch.float32, device="cuda")
    valid = torch.empty((1, 2), dtype=torch.bool, device="cuda")
    counts = torch.empty(1, dtype=torch.int32, device="cuda")
    try:
        backend.select_out_unchecked(
            torch.arange(6, dtype=torch.float16, device="cuda").reshape(1, 6),
            ConstraintMetadata(
                torch.tensor([[1, 2, 0]], dtype=torch.int32, device="cuda"),
                torch.ones(1, device="cuda"),
                2,
                2,
                torch.zeros(1, dtype=torch.int32, device="cuda"),
            ),
            out_token_ids=tokens,
            out_logprobs=scores,
            out_valid_mask=valid,
            out_valid_counts=counts,
        )
        assert tokens[valid].tolist() == [1, 0]
    finally:
        backend.close()


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.parametrize("count", [1, 2])  # type: ignore[misc]
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])  # type: ignore[misc]
def test_cuda_loader_readiness_and_all_stages_match_scalar_reference(
    tmp_path: Path, count: int, dtype: torch.dtype
) -> None:
    """The loader's readiness gate accepts every root, and every stage matches its reference."""
    table = make_tries(count)
    path = tmp_path / "roots.safetensors"
    digest = save_constraint_table_artifact(table, path)
    backend = load_constraint_backend(
        ConstraintTableSpec(
            max_top_k=4,
            enabled=True,
            path=str(path),
            format=MULTI_TRIE_CONSTRAINT_TABLE_FORMAT,
            artifact_digest=digest,
            tokenizer_digest=DIGEST,
        ),
        device=torch.device("cuda"),
        vocab_size=6,
        dtype=dtype,
        max_rows=count,
    )
    logits = torch.tensor([[0.1, 0.7, -0.3, 0.2, 0.5, -0.9]] * count, device="cuda", dtype=dtype)
    for step, prefix in enumerate(((), (1,), (1, 2))):
        output = backend.select(
            logits,
            ConstraintMetadata(
                torch.tensor(
                    [list(prefix) + [0] * (3 - step)] * count, device="cuda", dtype=torch.int32
                ),
                torch.ones(count, device="cuda"),
                step,
                4,
                torch.arange(count, device="cuda", dtype=torch.int32),
            ),
        )
        expected_scores = logits.float().log_softmax(-1)
        for root in range(count):
            candidates = {sid[step] for sid in SIDS[root] if sid[:step] == prefix}
            expected = sorted(candidates, key=lambda token: -float(logits[root, token]))[:4]
            valid = output.valid_mask[root]
            assert output.token_ids[root, valid].tolist() == expected
            assert torch.allclose(
                output.logprobs[root, valid], expected_scores[root, expected], atol=1e-6
            )
    assert (
        backend._first_token_offsets is None
        if count == 1
        else backend._first_token_offsets is not None
    )
    backend.close()
