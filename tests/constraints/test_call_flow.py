# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Pin the canonical constraint call flow: artifact -> loader -> select.

This test is the regression net for the cleanup and extension refactors. It
asserts the observable output of the CPU Backend for every generation step,
both table formats, a mix of roots in one batch, and a prefix with no legal
continuation. Device kernels are covered by their own tests; this one keeps
running on CPU.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import torch

from vllm_gr.config.models import (
    CONSTRAINT_TABLE_FORMAT,
    MULTI_TRIE_CONSTRAINT_TABLE_FORMAT,
    ConstraintBackendKind,
    ConstraintTableSpec,
)
from vllm_gr.constraints.artifact import save_constraint_table_artifact
from vllm_gr.constraints.artifact_compiler import ConstraintTableArtifactCompiler
from vllm_gr.constraints.backend import (
    ConstraintBackend,
    ConstraintMetadata,
    ConstraintOutput,
)
from vllm_gr.constraints.json_compiler import compile_relations_json
from vllm_gr.constraints.loader import load_constraint_backend
from vllm_gr.constraints.scoring import INVALID_LOGIT
from vllm_gr.constraints.table import ConstraintTable
from vllm_gr.constraints.versioned_table import (
    VersionedConstraintTable,
    current_backend,
)

DIGEST = "sha256:" + "c" * 64
VOCAB = 6
TOP_K = 3

pytestmark = pytest.mark.cpu_test

# Two catalogs that share token prefixes, so a mixed-root batch proves routing.
CATALOGS: tuple[tuple[tuple[int, int, int], ...], ...] = (
    ((1, 2, 0), (1, 2, 1), (1, 4, 3), (3, 5, 1), (3, 5, 4)),
    ((1, 2, 5), (1, 4, 0), (4, 0, 2), (4, 0, 3), (4, 5, 1)),
)


class ToyTokenizer:
    def convert_tokens_to_ids(self, tokens: list[str]) -> list[int]:
        return [int(token) for token in tokens]


def _document(catalog: tuple[tuple[int, int, int], ...]) -> dict[str, Any]:
    return cast(
        "dict[str, Any]",
        compile_relations_json([[str(value) for value in sid] for sid in catalog]),
    )


def _artifact(tmp_path: Path, catalog_count: int) -> tuple[ConstraintTable, ConstraintBackend]:
    compiler = ConstraintTableArtifactCompiler(ToyTokenizer(), VOCAB, tokenizer_digest=DIGEST)
    if catalog_count == 1:
        table = compiler.compile(_document(CATALOGS[0]))
        table_format = CONSTRAINT_TABLE_FORMAT
    else:
        table = compiler.compile_tries([_document(catalog) for catalog in CATALOGS])
        table_format = MULTI_TRIE_CONSTRAINT_TABLE_FORMAT
    path = tmp_path / "table.safetensors"
    artifact_digest = save_constraint_table_artifact(table, path)
    backend = load_constraint_backend(
        ConstraintTableSpec(
            max_top_k=TOP_K,
            enabled=True,
            backend=ConstraintBackendKind.CPU,
            path=str(path),
            format=table_format,
            artifact_digest=artifact_digest,
            tokenizer_digest=DIGEST,
        ),
        device=torch.device("cpu"),
        vocab_size=VOCAB,
        dtype=torch.float32,
        max_rows=4,
    )
    assert backend is not None
    return table, backend


def _legal(table: ConstraintTable, step: int, root: int, prefix: tuple[int, int, int]) -> list[int]:
    """Derive the legal continuation set from the canonical table itself."""
    vocab = table.metadata.vocab_size
    if step == 0:
        begin, end = table.root_offsets[root], table.root_offsets[root + 1]
        return [int(value) for value in table.first_token_ids[begin:end]]
    row = root * vocab + prefix[0]
    if step == 1:
        begin, end = int(table.prefix1_offsets[row]), int(table.prefix1_offsets[row + 1])
        return [int(value) for value in table.prefix1_values[begin:end]]
    key = row * vocab + prefix[1]
    position = int(np.searchsorted(table.prefix1_pair_keys, key))
    if position >= table.prefix1_pair_keys.size or int(table.prefix1_pair_keys[position]) != key:
        return []
    begin = int(table.prefix2_value_offsets[position])
    end = int(table.prefix2_value_offsets[position + 1])
    return [int(value) for value in table.prefix2_values[begin:end]]


def _select(
    backend: ConstraintBackend,
    table: ConstraintTable,
    *,
    step: int,
    roots: tuple[int, ...],
    prefixes: tuple[tuple[int, int, int], ...],
    temperatures: tuple[float, ...],
) -> tuple[torch.Tensor, ConstraintOutput]:
    rows = len(prefixes)
    # Higher token IDs score higher; the illegal token 5 wins when present.
    logits = torch.arange(VOCAB, dtype=torch.float32).repeat(rows, 1)
    metadata = ConstraintMetadata(
        prefix_token_ids=torch.tensor(prefixes, dtype=torch.int32),
        temperatures=torch.tensor(temperatures, dtype=torch.float32),
        current_step=step,
        top_k=TOP_K,
        trie_ids=(
            torch.tensor(roots, dtype=torch.int32) if table.metadata.trie_count > 1 else None
        ),
    )
    return logits, backend.select(logits, metadata)


def _expected(
    logits: torch.Tensor, legal: list[int], temperature: float
) -> tuple[list[int], list[float]]:
    scores = logits.double()
    divisor = 1.0 if temperature == 0.0 else temperature
    scaled = scores / divisor
    denominator = torch.logsumexp(scaled, dim=0)
    ordered = sorted(legal, key=lambda token: (-float(scores[token]), token))
    selected = ordered[:TOP_K]
    logprobs = [float(scaled[token] - denominator) for token in selected]
    return selected, logprobs


def _assert_row(
    output: ConstraintOutput,
    row: int,
    logits: torch.Tensor,
    legal: list[int],
    temperature: float,
) -> None:
    expected_tokens, expected_logprobs = _expected(logits[row], legal, temperature)
    valid = min(len(legal), TOP_K)
    mask = output.valid_mask[row]
    assert mask.tolist() == [True] * valid + [False] * (TOP_K - valid)
    assert output.token_ids[row, :valid].tolist() == expected_tokens
    assert output.token_ids.dtype == torch.int32
    assert output.logprobs.dtype == torch.float32
    for slot in range(valid):
        assert float(output.logprobs[row, slot]) == pytest.approx(
            expected_logprobs[slot], rel=1e-5, abs=1e-6
        )
    if valid < TOP_K:
        padding = output.logprobs[row, valid:]
        assert torch.equal(padding, torch.full_like(padding, INVALID_LOGIT))


@pytest.mark.parametrize("catalog_count", [1, 2])  # type: ignore[misc]
@pytest.mark.parametrize("step", [0, 1, 2])  # type: ignore[misc]
@pytest.mark.l1  # type: ignore[misc]
def test_call_flow_every_step(tmp_path: Path, catalog_count: int, step: int) -> None:
    table, backend = _artifact(tmp_path, catalog_count)
    roots = (0,) if catalog_count == 1 else (0, 1)
    if step == 0:
        prefixes = tuple((0, 0, 0) for _ in roots)
    elif step == 1:
        prefixes = tuple((1, 0, 0) for _ in roots)
    else:
        prefixes = tuple((1, 2, 0) for _ in roots)
    temperatures = tuple(0.0 if index % 2 == 0 else 2.0 for index in range(len(roots)))

    logits, output = _select(
        backend,
        table,
        step=step,
        roots=roots,
        prefixes=prefixes,
        temperatures=temperatures,
    )

    assert output.token_ids.shape == (len(roots), TOP_K)
    assert output.valid_mask.dtype == torch.bool
    for row, root in enumerate(roots):
        _assert_row(
            output, row, logits, _legal(table, step, root, prefixes[row]), temperatures[row]
        )
    backend.close()


@pytest.mark.parametrize("step", [1, 2])  # type: ignore[misc]
@pytest.mark.l1  # type: ignore[misc]
def test_call_flow_illegal_prefix_returns_padding(tmp_path: Path, step: int) -> None:
    table, backend = _artifact(tmp_path, 2)
    # Token 5 is in the vocabulary but is not a legal first token in root 0.
    prefixes = ((5, 0, 0), (1, 2, 0))
    if step == 2:
        # (1, 5) is not a stored pair, so the row has no legal continuation.
        prefixes = ((1, 5, 0), (1, 2, 5))

    logits, output = _select(
        backend,
        table,
        step=step,
        roots=(0, 1),
        prefixes=prefixes,
        temperatures=(1.0, 1.0),
    )

    for row, root in enumerate((0, 1)):
        legal = _legal(table, step, root, prefixes[row])
        _assert_row(output, row, logits, legal, 1.0)
    backend.close()


@pytest.mark.l1  # type: ignore[misc]
def test_call_flow_multi_trie_same_prefix_different_roots(tmp_path: Path) -> None:
    """The same token prefix may resolve to different candidate sets per root."""
    table, backend = _artifact(tmp_path, 2)
    prefix = (1, 2, 0)
    logits, output = _select(
        backend,
        table,
        step=2,
        roots=(0, 1),
        prefixes=(prefix, prefix),
        temperatures=(1.0, 1.0),
    )

    root0 = _legal(table, 2, 0, prefix)
    root1 = _legal(table, 2, 1, prefix)
    assert root0 != root1
    _assert_row(output, 0, logits, root0, 1.0)
    _assert_row(output, 1, logits, root1, 1.0)
    backend.close()


@pytest.mark.l1  # type: ignore[misc]
def test_versioned_wrapper_does_not_forward_backend_attributes(tmp_path: Path) -> None:
    """The wrapper exposes version state only; callers unwrap explicitly.

    Attribute forwarding was removed so a stale or mistyped backend member
    fails loudly instead of silently reaching the live backend.
    """
    table, backend = _artifact(tmp_path, 1)
    wrapper = VersionedConstraintTable(backend, loader=lambda _: backend)

    assert wrapper.current is backend
    assert current_backend(wrapper) is backend
    assert current_backend(backend) is backend
    assert current_backend(None) is None
    # Backend-only members must not reach through the wrapper.
    for forwarded in ("info", "select", "is_ready", "select_out_unchecked", "vocab_slice"):
        assert not hasattr(wrapper, forwarded), forwarded
    assert hasattr(backend, "info")
    # The wrapper keeps its own version map and lifecycle.
    assert wrapper.tables == {"__initial__": backend}
    wrapper.close()
