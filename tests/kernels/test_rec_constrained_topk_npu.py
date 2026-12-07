# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""NPU precision guard tests for the fused ``rec_constrained_topk`` op.

These tests intentionally call the NPU custom-op wrapper directly instead of
the public dispatcher.  That prevents a missing custom op from silently
falling back to the Torch implementation and makes the test a real NPU-op
precision check.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
import torch

from tests.constraints.test_table import make_table
from vllm_gr.config import ConstraintBackendKind, ConstraintTableSpec
from vllm_gr.constraints.artifact import save_constraint_table_artifact
from vllm_gr.constraints.backend import INVALID_LOGIT, ConstraintMetadata
from vllm_gr.constraints.loader import load_constraint_backend
from vllm_gr.constraints.npu_backend import NPUConstraintBackend
from vllm_gr.ops.npu.rec_constrained_topk import (
    is_available as rec_constrained_topk_npu_available,
)
from vllm_gr.ops.npu.rec_constrained_topk import (
    rec_constrained_topk_npu,
)
from vllm_gr.ops.npu.rec_constrained_topk import (
    unavailable_reason as rec_constrained_topk_npu_unavailable_reason,
)
from vllm_gr.ops.rec_constrained_topk import rec_constrained_topk_torch

# pytest parametrization decorators are untyped in the strict mypy environment.
# Keep this exception local to the NPU-only test module.
# mypy: disable-error-code="misc"


pytestmark = pytest.mark.npu_test


try:
    import torch_npu  # noqa: F401
except (ImportError, RuntimeError) as exc:
    pytest.skip(f"torch-npu is not installed: {exc}", allow_module_level=True)

if not hasattr(torch, "npu") or not torch.npu.is_available():
    pytest.skip("Ascend NPU is not available", allow_module_level=True)

if not rec_constrained_topk_npu_available():
    pytest.skip(
        f"NPU rec_constrained_topk is unavailable: {rec_constrained_topk_npu_unavailable_reason()}",
        allow_module_level=True,
    )


DEVICE = torch.device("npu")
DTYPES = [torch.float16, torch.bfloat16]


def _constraint_tables(
    vocab_size: int,
    candidate_width: int,
    pair_count: int = 4096,
) -> tuple[torch.Tensor, ...]:
    """Build a compact, sorted three-level OneRec constraint table.

    Every token has ``candidate_width`` step-1 candidates.  The first two
    tokens of every step-2 pair are valid, and each pair has the same number
    of step-2 candidates.  The regular layout keeps the expected result easy
    to reproduce while still exercising the large-table NPU path.
    """
    first_token_ids = torch.arange(candidate_width, dtype=torch.int32)

    prefix1_offsets = torch.arange(
        0,
        (vocab_size + 1) * candidate_width,
        candidate_width,
        dtype=torch.int32,
    )
    prefix1_values = (
        torch.arange(vocab_size, dtype=torch.int32).unsqueeze(1)
        + torch.arange(1, candidate_width + 1, dtype=torch.int32)
    ).remainder(vocab_size)
    prefix1_values = prefix1_values.reshape(-1)

    # Pair keys are sorted as required by the operator's binary search.
    # The runtime only requires sorted keys for the pairs used by the batch;
    # materialising all vocab_size**2 pairs would make a correctness test
    # needlessly consume gigabytes of host/NPU memory.
    pair_count = min(pair_count, vocab_size * vocab_size)
    pair_keys = torch.arange(pair_count, dtype=torch.int64)
    prefix2_degree = candidate_width
    prefix2_value_offsets = torch.arange(
        0,
        (pair_keys.numel() + 1) * prefix2_degree,
        prefix2_degree,
        dtype=torch.int32,
    )
    prefix2_values = (
        (
            torch.arange(pair_keys.numel(), dtype=torch.int64).unsqueeze(1)
            + torch.arange(1, prefix2_degree + 1, dtype=torch.int64)
        )
        .remainder(vocab_size)
        .to(torch.int32)
    )
    prefix2_values = prefix2_values.reshape(-1)

    return (
        first_token_ids,
        prefix1_offsets,
        prefix1_values,
        pair_keys,
        prefix2_value_offsets,
        prefix2_values,
    )


def _build_case(
    *,
    step: int,
    dtype: torch.dtype,
    rows: int = 32,
    vocab_size: int = 8192,
    candidate_width: int = 8,
    top_k: int = 4,
    per_row_temperature: bool = False,
) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...], int]:
    tables = _constraint_tables(vocab_size, candidate_width)
    (
        first_token_ids,
        prefix1_offsets,
        prefix1_values,
        prefix1_pair_keys,
        prefix2_value_offsets,
        prefix2_values,
    ) = tables

    # Use valid prefixes for every row.  The first two columns are sufficient
    # for step 1/2; the extra column also matches the runtime's sequence view.
    sequence_group = torch.zeros((rows, 3), dtype=torch.int32)
    if step == 2:
        # Pair keys are [0, 1, ..., pair_count); use the first rows so every
        # step-2 row exercises a valid binary-search hit.
        sequence_group[:, 0] = 0
        sequence_group[:, 1] = torch.arange(rows, dtype=torch.int32)
    else:
        sequence_group[:, 0] = torch.arange(rows, dtype=torch.int32) % vocab_size
        sequence_group[:, 1] = (sequence_group[:, 0] + 1) % vocab_size
    sequence_group[:, 2] = (sequence_group[:, 1] + 1) % vocab_size

    # Build deterministic logits with a stable Top-K margin. Random bf16 logits
    # can put several constrained candidates extremely close to each other; then
    # CPU reference and NPU fused kernels may disagree on a few boundary tokens
    # due to different rounding/order stability. The precision guard should check
    # the operator contract, not accidental near-ties in random test data.
    logits = torch.full(
        (rows, vocab_size),
        -20.0,
        dtype=torch.float32,
    )

    for row in range(rows):
        if step == 0:
            candidate_ids = first_token_ids
        elif step == 1:
            prev_token = int(sequence_group[row, 0].item())
            start = int(prefix1_offsets[prev_token].item())
            end = int(prefix1_offsets[prev_token + 1].item())
            candidate_ids = prefix1_values[start:end]
        else:
            # The test constructs pair keys as [0, 1, ...]. With
            # sequence_group[row] = [0, row, ...], the pair key is exactly row.
            pair_index = int(sequence_group[row, 1].item())
            start = int(prefix2_value_offsets[pair_index].item())
            end = int(prefix2_value_offsets[pair_index + 1].item())
            candidate_ids = prefix2_values[start:end]

        # Make candidate ranking deterministic and well separated even after bf16
        # conversion. Higher-ranked candidates get larger logits.
        for rank, token_id in enumerate(candidate_ids.tolist()):
            logits[row, token_id] = 10.0 + float(candidate_ids.numel() - rank)

    logits = logits.to(dtype)

    if per_row_temperature:
        temperatures = torch.linspace(0.7, 1.3, rows, dtype=torch.float32)
    else:
        temperatures = torch.tensor(1.0, dtype=torch.float32)

    cpu_inputs = (
        logits,
        sequence_group,
        first_token_ids,
        prefix1_offsets,
        prefix1_values,
        prefix1_pair_keys,
        prefix2_value_offsets,
        prefix2_values,
        temperatures,
    )
    npu_inputs = tuple(tensor.to(DEVICE) for tensor in cpu_inputs)
    return cpu_inputs, npu_inputs, top_k


@pytest.mark.parametrize("step", [0, 1, 2])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("per_row_temperature", [False, True])
def test_rec_constrained_topk_npu_matches_torch_reference(
    step: int,
    dtype: torch.dtype,
    per_row_temperature: bool,
) -> None:
    """Guard token ids and log-prob precision for all OneRec decode steps."""
    cpu_inputs, npu_inputs, top_k = _build_case(
        step=step,
        dtype=dtype,
        per_row_temperature=per_row_temperature,
    )

    expected_tokens, expected_logprobs = rec_constrained_topk_torch(
        *cpu_inputs,
        current_step=step,
        top_k=top_k,
    )
    actual_tokens, actual_logprobs = rec_constrained_topk_npu(
        *npu_inputs,
        current_step=step,
        top_k=top_k,
    )
    torch.npu.synchronize()

    torch.testing.assert_close(
        actual_tokens.cpu().to(expected_tokens.dtype),
        expected_tokens,
        rtol=0,
        atol=0,
    )
    # The reference accumulates in fp32 just like the NPU contract, but the
    # input logits may be fp16/bf16 and can differ by a few ulps after gather.
    torch.testing.assert_close(
        actual_logprobs.cpu(),
        expected_logprobs,
        rtol=2e-3,
        atol=2e-3,
    )


def test_rec_constrained_topk_npu_preserves_output_contract() -> None:
    """Check the NPU operator's dtype/shape contract on a larger batch."""
    cpu_inputs, npu_inputs, top_k = _build_case(
        step=1,
        dtype=torch.bfloat16,
        rows=64,
        vocab_size=16384,
        candidate_width=16,
        top_k=8,
    )
    del cpu_inputs

    tokens, logprobs = rec_constrained_topk_npu(
        *npu_inputs,
        current_step=1,
        top_k=top_k,
        max_prefix1_degree=16,
    )
    torch.npu.synchronize()

    assert tokens.shape == (64, top_k)
    assert logprobs.shape == (64, top_k)
    # The NPU custom op follows the xLLM contract and returns int32 token ids;
    # the Torch reference widens them to int64 for indexing convenience.
    assert tokens.dtype == torch.int32
    assert logprobs.dtype == torch.float32
    assert tokens.device.type == "npu"
    assert logprobs.device.type == "npu"


@pytest.mark.l2
@pytest.mark.parametrize(
    "rows,vocab_size,candidate_width,top_k,step,dtype,per_row_temperature",
    [
        (1024, 65536, 16, 8, 1, torch.float16, False),
        (256, 65536, 16, 8, 2, torch.bfloat16, True),
        (1024, 50000, 8, 4, 0, torch.float16, False),
        # Degree above ``top_k`` at the largest supported ``top_k``.  float16
        # keeps every distinct rank logit distinct; bfloat16 ties above 256.
        (64, 50432, 300, 256, 1, torch.float16, True),
    ],
)
def test_rec_constrained_topk_npu_real_vocabulary_rows(
    rows: int,
    vocab_size: int,
    candidate_width: int,
    top_k: int,
    step: int,
    dtype: torch.dtype,
    per_row_temperature: bool,
) -> None:
    """A ~50k-64k vocabulary and a 1024-row (8 x 128 beam) batch stay exact."""
    cpu_inputs, npu_inputs, top_k = _build_case(
        step=step,
        dtype=dtype,
        rows=rows,
        vocab_size=vocab_size,
        candidate_width=candidate_width,
        top_k=top_k,
        per_row_temperature=per_row_temperature,
    )
    expected_tokens, expected_logprobs = rec_constrained_topk_torch(
        *cpu_inputs, current_step=step, top_k=top_k
    )
    actual_tokens, actual_logprobs = rec_constrained_topk_npu(
        *npu_inputs, current_step=step, top_k=top_k
    )
    torch.npu.synchronize()
    assert actual_tokens.shape == (rows, top_k)
    torch.testing.assert_close(
        actual_tokens.cpu().to(expected_tokens.dtype), expected_tokens, rtol=0, atol=0
    )
    torch.testing.assert_close(actual_logprobs.cpu(), expected_logprobs, rtol=2e-3, atol=2e-3)


@pytest.fixture
def backend(tmp_path: Path) -> Iterator[NPUConstraintBackend]:
    path = tmp_path / "table.safetensors"
    digest = save_constraint_table_artifact(make_table(), path)
    loaded = load_constraint_backend(
        ConstraintTableSpec(
            enabled=True,
            backend=ConstraintBackendKind.NPU,
            path=str(path),
            artifact_digest=digest,
            tokenizer_digest="sha256:" + "b" * 64,
            max_top_k=4,
        ),
        device=DEVICE,
        vocab_size=6,
        dtype=torch.float32,
        max_rows=2,
    )
    assert isinstance(loaded, NPUConstraintBackend)
    try:
        yield loaded
    finally:
        loaded.close()


@pytest.mark.l2
@pytest.mark.parametrize(
    "invalid_prefix,step",
    [
        ((-1, 0, 0), 1),  # negative first token
        ((6, 0, 0), 1),  # first token outside the vocabulary
        ((1, 9, 0), 2),  # pair missing from the pair table
        ((-1, -1, 0), 2),  # negative pair
    ],
)
def test_rec_constrained_topk_npu_invalid_prefix_returns_only_padding(
    backend: NPUConstraintBackend, invalid_prefix: tuple[int, int, int], step: int
) -> None:
    """A prefix without legal candidates must not crash or leak candidates.

    Row 0 carries the invalid prefix; row 1 uses the valid prefix (1, 2, 0),
    whose legal sets are ``[2, 4]`` at step 1 and ``[0, 1]`` at step 2 in
    ``make_table``.  The backend derives the mask from the tables, so the
    invalid row is pure padding and the valid row is unchanged.
    """
    top_k = 4
    torch.manual_seed(0)
    prefixes = torch.tensor([list(invalid_prefix), [1, 2, 0]], dtype=torch.int32)
    temperatures = torch.ones(2, dtype=torch.float32)
    output = backend.select(
        torch.randn(2, 6, dtype=torch.float32, device=DEVICE),
        ConstraintMetadata(
            prefix_token_ids=prefixes.to(DEVICE),
            temperatures=temperatures.to(DEVICE),
            current_step=step,
            top_k=top_k,
        ),
    )
    torch.npu.synchronize()
    tokens, scores, valid = output.token_ids.cpu(), output.logprobs.cpu(), output.valid_mask.cpu()
    assert tokens.dtype == torch.int32 and scores.dtype == torch.float32
    assert tokens.shape == scores.shape == valid.shape == (2, top_k)
    assert not valid[0].any()
    assert (scores[0] == INVALID_LOGIT).all()
    assert valid[1].tolist() == [True, True, False, False]
    legal = {1: {2, 4}, 2: {0, 1}}[step]
    assert set(tokens[1, valid[1]].tolist()) == legal
    assert torch.isfinite(scores[1, valid[1]]).all()
    assert (scores[1, ~valid[1]] == INVALID_LOGIT).all()
    assert not scores.isnan().any()


@pytest.mark.l2
@pytest.mark.parametrize(
    "value,all_nan",
    [(float("nan"), True), (float("inf"), True), (float("-inf"), False)],
)
def test_rec_constrained_topk_npu_nonfinite_legal_candidate(value: float, all_nan: bool) -> None:
    """A NaN or ``+inf`` legal candidate surfaces as NaN logprobs for its row.

    The NPU runner drops beams with non-finite scores, so the fused op must not
    sanitize a poisoned candidate into an ordinary finite score.  A ``-inf``
    candidate simply loses and leaves the other candidates finite.
    """
    cpu_inputs, _, top_k = _build_case(
        step=1, dtype=torch.float16, rows=2, vocab_size=512, candidate_width=8, top_k=4
    )
    logits, sequence_group, _, prefix1_offsets, prefix1_values, *_ = cpu_inputs
    # Row 0's best-ranked legal candidate (largest logit) gets the poisoned
    # value; the other candidates stay finite and ordered.
    begin = int(prefix1_offsets[int(sequence_group[0, 0])])
    logits[0, int(prefix1_values[begin])] = value
    actual_tokens, actual_logprobs = rec_constrained_topk_npu(
        *(tensor.to(DEVICE) for tensor in cpu_inputs), current_step=1, top_k=top_k
    )
    torch.npu.synchronize()
    tokens = actual_tokens.cpu()[0].tolist()
    logprobs = actual_logprobs.cpu()[0]
    if all_nan:
        assert torch.isnan(logprobs).all()
    else:
        assert tokens == prefix1_values[begin + 1 : begin + 1 + top_k].tolist()
        assert torch.isfinite(logprobs).all()
    # The untouched row stays finite in every case.
    assert torch.isfinite(actual_logprobs.cpu()[1]).all()
