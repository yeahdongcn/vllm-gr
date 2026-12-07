# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""The layout contract shared by every constraint representation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np


@dataclass(frozen=True, slots=True)
class LayoutMeta:
    """Small, immutable facts a backend needs without touching table arrays.

    ``max_prefix1_degree`` and ``max_prefix2_degree`` describe the current
    three-level CSR layout. A layout with a different shape should generalize
    them (for example as per-level degrees) instead of adding renamed copies.
    """

    format: str
    depth: int
    trie_count: int
    vocab_size: int
    max_prefix1_degree: int
    max_prefix2_degree: int


@runtime_checkable
class ConstraintLayout(Protocol):
    """Which tokens are legal for a prefix, and how a root is addressed."""

    @property
    def meta(self) -> LayoutMeta: ...

    def validate(self) -> None:
        """Raise ``ValueError`` when the layout violates its own contract."""
        ...

    def candidate_counts(
        self,
        prefixes: np.ndarray,
        step: int,
        roots: np.ndarray | None = None,
    ) -> np.ndarray:
        """Legal continuation count for every row at ``step``."""
        ...

    def root_key(self, trie_id: int) -> int:
        """Integer key that namespaces one root inside the layout."""
        ...
