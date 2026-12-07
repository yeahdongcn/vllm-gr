# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Request identity for the opt-in offline user-history KV cache."""

from __future__ import annotations

import sys
from array import array
from collections.abc import Iterable
from dataclasses import asdict, dataclass, fields
from hashlib import sha256
from typing import Literal

__all__ = ["UserKVRef", "history_token_digest"]

USER_KV_EXTRA_ARG = "user_kv"


def history_token_digest(token_ids: Iterable[int]) -> str:
    """Hash the actual history as a sequence of little-endian int64 tokens."""
    encoded = array("q", token_ids)
    if sys.byteorder != "little":
        encoded.byteswap()
    return sha256(encoded).hexdigest()


@dataclass(frozen=True, slots=True)
class UserKVRef:
    """Identify one immutable, token-aligned history in a trusted namespace."""

    uid: str
    history_version: str
    history_length: int
    history_digest: str
    operation: Literal["populate", "reuse"]

    def __post_init__(self) -> None:
        for name in ("uid", "history_version"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"user_kv.{name} must be a nonempty string")
        if type(self.history_length) is not int or self.history_length < 1:
            raise ValueError("user_kv.history_length must be a positive integer")
        if (
            not isinstance(self.history_digest, str)
            or len(self.history_digest) != 64
            or any(char not in "0123456789abcdef" for char in self.history_digest)
        ):
            raise ValueError("user_kv.history_digest must be a lowercase SHA-256 hex digest")
        if self.operation not in ("populate", "reuse"):
            raise ValueError("user_kv.operation must be populate or reuse")

    def to_wire(self) -> dict[str, str | int]:
        return asdict(self)

    @classmethod
    def from_wire(cls, value: object) -> UserKVRef:
        if not isinstance(value, dict) or value.keys() != {item.name for item in fields(cls)}:
            raise ValueError("user_kv must contain exactly the UserKVRef fields")
        return cls(**value)
