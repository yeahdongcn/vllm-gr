# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Parity between the CSR layout and a test-local reference layout.

The reference layout proves the extension point: a second ``ConstraintLayout``
implementation needs no change to backends, the loader or the request protocol.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from vllm_gr.config.models import MULTI_TRIE_CONSTRAINT_TABLE_FORMAT
from vllm_gr.constraints.artifact_compiler import ConstraintTableArtifactCompiler
from vllm_gr.constraints.json_compiler import compile_relations_json
from vllm_gr.constraints.layout import (
    ConstraintLayout,
    Csr3Layout,
    LayoutMeta,
    csr3_table_set,
)
from vllm_gr.constraints.table import (
    CONSTRAINT_TABLE_TENSOR_NAMES,
    ConstraintTable,
    trie_pair_key,
    trie_row,
    validate_constraint_table,
)

pytestmark = pytest.mark.cpu_test

DIGEST = "sha256:" + "d" * 64
VOCAB = 6

CATALOGS: tuple[tuple[tuple[int, int, int], ...], ...] = (
    ((1, 2, 0), (1, 2, 1), (1, 4, 3), (3, 5, 1), (3, 5, 4)),
    ((1, 2, 5), (1, 4, 0), (4, 0, 2), (4, 0, 3), (4, 5, 1)),
)


class ReferenceTrieLayout:
    """Test-local second layout: nested paths ``root -> a -> b -> (c, ...)``.

    Deliberately lives in the test, not in ``vllm_gr/constraints``: a
    production trie layout needs sparse-matrix operators that do not exist
    yet. This class exists only to prove that a second layout can satisfy
    ``ConstraintLayout`` without touching backends, the loader or the request
    protocol, and to serve as the parity oracle for ``Csr3Layout``.
    """

    def __init__(
        self,
        paths: tuple[dict[int, dict[int, tuple[int, ...]]], ...],
        meta: LayoutMeta,
    ) -> None:
        self.paths = paths
        self.meta = meta

    @classmethod
    def from_table(cls, table: ConstraintTable) -> ReferenceTrieLayout:
        validate_constraint_table(table)
        vocab = table.metadata.vocab_size
        keys = table.prefix1_pair_keys
        paths: list[dict[int, dict[int, tuple[int, ...]]]] = []
        for trie_id in range(table.metadata.trie_count):
            root: dict[int, dict[int, tuple[int, ...]]] = {}
            begin, end = table.root_offsets[trie_id], table.root_offsets[trie_id + 1]
            for raw_a in table.first_token_ids[begin:end]:
                row = trie_row(trie_id, vocab, int(raw_a))
                b_begin, b_end = table.prefix1_offsets[row], table.prefix1_offsets[row + 1]
                children: dict[int, tuple[int, ...]] = {}
                for raw_b in table.prefix1_values[b_begin:b_end]:
                    key = trie_pair_key(trie_id, vocab, int(raw_a), int(raw_b))
                    position = int(np.searchsorted(keys, key))
                    if position < keys.size and int(keys[position]) == key:
                        c_begin = int(table.prefix2_value_offsets[position])
                        c_end = int(table.prefix2_value_offsets[position + 1])
                        children[int(raw_b)] = tuple(
                            int(value) for value in table.prefix2_values[c_begin:c_end]
                        )
                    else:
                        children[int(raw_b)] = ()
                root[int(raw_a)] = children
            paths.append(root)
        metadata = table.metadata
        return cls(
            paths=tuple(paths),
            meta=LayoutMeta(
                format=f"{metadata.format}+reference-trie",
                depth=3,
                trie_count=metadata.trie_count,
                vocab_size=metadata.vocab_size,
                max_prefix1_degree=metadata.max_prefix1_degree,
                max_prefix2_degree=metadata.max_prefix2_degree,
            ),
        )

    def validate(self) -> None:
        if len(self.paths) != self.meta.trie_count:
            raise ValueError("reference trie must contain one path map per root")

    def root_key(self, trie_id: int) -> int:
        if not 0 <= trie_id < self.meta.trie_count:
            raise ValueError("trie_id is outside the constraint table")
        return trie_id

    def candidates(self, trie_id: int, prefix: tuple[int, ...], step: int) -> tuple[int, ...]:
        if not 0 <= trie_id < self.meta.trie_count:
            raise ValueError("trie_id is outside the constraint table")
        root = self.paths[trie_id]
        if step == 0:
            return tuple(sorted(root))
        children = root.get(int(prefix[0]))
        if children is None:
            return ()
        if step == 1:
            return tuple(sorted(children))
        return children.get(int(prefix[1]), ())

    def candidate_counts(
        self,
        prefixes: np.ndarray,
        step: int,
        roots: np.ndarray | None = None,
    ) -> np.ndarray:
        if step not in (0, 1, 2):
            raise ValueError(f"step must be 0, 1, or 2, got {step!r}")
        rows = np.asarray(prefixes, dtype=np.int64).reshape(-1, np.shape(prefixes)[-1])
        count = rows.shape[0]
        if roots is None:
            if self.meta.trie_count > 1:
                raise ValueError("multi-trie candidate counts require roots")
            trie_ids = np.zeros(count, dtype=np.int64)
        else:
            trie_ids = np.asarray(roots, dtype=np.int64).reshape(-1)
            if trie_ids.size != count:
                raise ValueError("roots must contain one Trie ID per row")
        return np.asarray(
            [
                len(self.candidates(int(trie_ids[row]), tuple(rows[row].tolist()), step))
                for row in range(count)
            ],
            dtype=np.int64,
        )


class ToyTokenizer:
    def convert_tokens_to_ids(self, tokens: list[str]) -> list[int]:
        return [int(token) for token in tokens]


def _table(catalog_count: int) -> ConstraintTable:
    compiler = ConstraintTableArtifactCompiler(ToyTokenizer(), VOCAB, tokenizer_digest=DIGEST)
    documents = [
        compile_relations_json([[str(v) for v in sid] for sid in source])
        for source in CATALOGS[:catalog_count]
    ]
    return (
        compiler.compile_tries(documents) if catalog_count > 1 else compiler.compile(documents[0])
    )


def _reachable_prefixes(
    table: ConstraintTable, root: int
) -> tuple[list[tuple[int, int, int]], list[tuple[int, int, int]]]:
    """Every reachable step-1 and step-2 prefix, plus one illegal prefix each."""

    vocab = table.metadata.vocab_size
    begin, end = table.root_offsets[root], table.root_offsets[root + 1]
    step1: list[tuple[int, int, int]] = []
    step2: list[tuple[int, int, int]] = []
    for raw_a in table.first_token_ids[begin:end]:
        a = int(raw_a)
        step1.append((a, 0, 0))
        row = trie_row(root, vocab, a)
        for raw_b in table.prefix1_values[
            table.prefix1_offsets[row] : table.prefix1_offsets[row + 1]
        ]:
            step2.append((a, int(raw_b), 0))
    step1.append((vocab - 1, 0, 0))
    step2.append((vocab - 1, vocab - 1, 0))
    return step1, step2


def _legal_step2(
    table: ConstraintTable, root: int, prefix: tuple[int, int, int]
) -> tuple[int, ...]:
    vocab = table.metadata.vocab_size
    key = trie_pair_key(root, vocab, prefix[0], prefix[1])
    position = int(np.searchsorted(table.prefix1_pair_keys, key))
    if position >= table.prefix1_pair_keys.size or int(table.prefix1_pair_keys[position]) != key:
        return ()
    begin = int(table.prefix2_value_offsets[position])
    end = int(table.prefix2_value_offsets[position + 1])
    return tuple(int(value) for value in table.prefix2_values[begin:end])


@pytest.mark.parametrize("catalog_count", [1, 2])  # type: ignore[misc]
@pytest.mark.l1  # type: ignore[misc]
def test_trie_layout_matches_csr_layout(catalog_count: int) -> None:
    table = _table(catalog_count)
    csr = Csr3Layout.from_table(table)
    trie = ReferenceTrieLayout.from_table(table)

    assert isinstance(csr, ConstraintLayout)
    assert isinstance(trie, ConstraintLayout)
    csr.validate()
    trie.validate()
    csr_keys = [csr.root_key(root) for root in range(table.metadata.trie_count)]
    trie_keys = [trie.root_key(root) for root in range(table.metadata.trie_count)]
    assert len(set(csr_keys)) == len(csr_keys)
    assert len(set(trie_keys)) == len(trie_keys)

    assert trie.meta.depth == csr.meta.depth == 3
    assert trie.meta.trie_count == csr.meta.trie_count
    assert trie.meta.vocab_size == csr.meta.vocab_size

    for root in range(table.metadata.trie_count):
        begin, end = table.root_offsets[root], table.root_offsets[root + 1]
        assert trie.candidates(root, (0, 0, 0), 0) == tuple(
            sorted(int(value) for value in table.first_token_ids[begin:end])
        )
        step1, step2 = _reachable_prefixes(table, root)
        for prefix in step1:
            row = trie_row(root, VOCAB, prefix[0])
            expected = tuple(
                sorted(
                    int(value)
                    for value in table.prefix1_values[
                        table.prefix1_offsets[row] : table.prefix1_offsets[row + 1]
                    ]
                )
            )
            assert trie.candidates(root, prefix, 1) == expected
        for prefix in step2:
            assert trie.candidates(root, prefix, 2) == _legal_step2(table, root, prefix)


@pytest.mark.parametrize("catalog_count", [1, 2])  # type: ignore[misc]
@pytest.mark.parametrize("step", [0, 1, 2])  # type: ignore[misc]
@pytest.mark.l1  # type: ignore[misc]
def test_candidate_counts_match(catalog_count: int, step: int) -> None:
    table = _table(catalog_count)
    csr = Csr3Layout.from_table(table)
    trie = ReferenceTrieLayout.from_table(table)

    prefixes: list[tuple[int, int, int]] = []
    roots: list[int] = []
    for root in range(table.metadata.trie_count):
        step1, step2 = _reachable_prefixes(table, root)
        chosen: Any = [(0, 0, 0)] if step == 0 else step1 if step == 1 else step2
        for prefix in chosen:
            prefixes.append(prefix)
            roots.append(root)

    rows = np.asarray(prefixes, dtype=np.int64).reshape(-1, 3)
    root_array = np.asarray(roots, dtype=np.int64) if catalog_count > 1 else None
    assert np.array_equal(
        csr.candidate_counts(rows, step, root_array),
        trie.candidate_counts(rows, step, root_array),
    )


@pytest.mark.l1  # type: ignore[misc]
def test_csr3_table_set_rebases_one_root() -> None:
    table = _table(2)
    for root in range(2):
        tables = csr3_table_set(table, root)
        assert tuple(tables) == CONSTRAINT_TABLE_TENSOR_NAMES
        assert int(tables["prefix1_offsets"][0]) == 0
        assert int(tables["prefix2_value_offsets"][0]) == 0
        if tables["prefix1_pair_keys"].size:
            assert int(tables["prefix1_pair_keys"][0]) >= 0
        begin, end = table.root_offsets[root], table.root_offsets[root + 1]
        assert np.array_equal(tables["first_token_ids"], table.first_token_ids[begin:end])
    assert table.metadata.format == MULTI_TRIE_CONSTRAINT_TABLE_FORMAT
