# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Prove that a new device family needs no core edit.

The fixture platform implements ``create_constraint_backend`` over the CPU
backend, then the loader runs the whole artifact -> select flow through the
``PLATFORM`` branch. If this test ever needs a change under ``vllm_gr/`` to add
a device, the extension point is not finished.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

import vllm_gr.platforms as platforms_module
from vllm_gr.config.models import (
    CONSTRAINT_TABLE_FORMAT,
    ConstraintBackendKind,
    ConstraintTableSpec,
)
from vllm_gr.constraints.artifact import save_constraint_table_artifact
from vllm_gr.constraints.artifact_compiler import ConstraintTableArtifactCompiler
from vllm_gr.constraints.backend import (
    BackendState,
    Capabilities,
    ConstraintBackendInfo,
    ConstraintMetadata,
    SelectionRequest,
    SingleRoot,
)
from vllm_gr.constraints.cpu_backend import CPUConstraintBackend
from vllm_gr.constraints.json_compiler import compile_relations_json
from vllm_gr.constraints.loader import load_constraint_backend

pytestmark = pytest.mark.cpu_test

DIGEST = "sha256:" + "e" * 64
VOCAB = 6
TOP_K = 3
CATALOG = ((1, 2, 0), (1, 2, 1), (1, 4, 3), (3, 5, 1))


class ToyTokenizer:
    def convert_tokens_to_ids(self, tokens: list[str]) -> list[int]:
        return [int(token) for token in tokens]


class _NonReadyBackend(CPUConstraintBackend):  # type: ignore[misc]
    """CPU Backend whose published state is not READY until it is closed."""

    def __init__(self, table: Any, info: ConstraintBackendInfo, state: BackendState) -> None:
        super().__init__(table, info)
        self._forced_state = state

    @property
    def state(self) -> BackendState:
        return BackendState.CLOSED if self._closed else self._forced_state


class FixtureGRPlatform:
    """A vendor-shaped platform: one hook, no core changes."""

    backend_id = "fixture"
    capabilities = Capabilities()

    def __init__(self) -> None:
        self.created: list[CPUConstraintBackend] = []
        self.override: Callable[[ConstraintBackendInfo], ConstraintBackendInfo] | None = None
        self.state_override: BackendState | None = None

    def create_constraint_backend(
        self, table: Any, *, device: torch.device, dtype: torch.dtype, max_rows: int, max_top_k: int
    ) -> CPUConstraintBackend:
        info = ConstraintBackendInfo(
            table_metadata=table.metadata,
            backend=ConstraintBackendKind.PLATFORM,
            max_top_k=max_top_k,
            max_rows=max_rows,
            host_memory_bytes=table.total_bytes,
            device_memory_bytes=0,
            capabilities=self.capabilities,
        )
        if self.override is not None:
            info = self.override(info)
        backend: CPUConstraintBackend = CPUConstraintBackend(table, info)
        if self.state_override is not None:
            backend = _NonReadyBackend(table, info, self.state_override)
        self.created.append(backend)
        return backend


def _artifact(tmp_path: Path) -> tuple[Any, str]:
    compiler = ConstraintTableArtifactCompiler(ToyTokenizer(), VOCAB, tokenizer_digest=DIGEST)
    table = compiler.compile(compile_relations_json([[str(v) for v in sid] for sid in CATALOG]))
    path = tmp_path / "table.safetensors"
    digest = save_constraint_table_artifact(table, path)
    return path, digest


def _load(path: Path, digest: str, backend: ConstraintBackendKind) -> Any:
    loaded = load_constraint_backend(
        ConstraintTableSpec(
            max_top_k=TOP_K,
            enabled=True,
            backend=backend,
            path=str(path),
            format=CONSTRAINT_TABLE_FORMAT,
            artifact_digest=digest,
            tokenizer_digest=DIGEST,
        ),
        device=torch.device("cpu"),
        vocab_size=VOCAB,
        dtype=torch.float32,
        max_rows=4,
    )
    assert loaded is not None
    return loaded


def _metadata(step: int, prefix: tuple[int, int, int]) -> ConstraintMetadata:
    return ConstraintMetadata(
        prefix_token_ids=torch.tensor([prefix], dtype=torch.int32),
        temperatures=torch.ones(1),
        current_step=step,
        top_k=TOP_K,
    )


@pytest.mark.parametrize("step", [0, 1, 2])  # type: ignore[misc]
@pytest.mark.l1  # type: ignore[misc]
def test_platform_hook_is_selected_and_matches_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, step: int
) -> None:
    path, digest = _artifact(tmp_path)
    platform = FixtureGRPlatform()
    monkeypatch.setattr(platforms_module, "get_current_gr_platform", lambda **_: platform)

    reference = _load(path, digest, ConstraintBackendKind.CPU)
    backend = _load(path, digest, ConstraintBackendKind.PLATFORM)
    assert isinstance(backend, CPUConstraintBackend)
    assert backend.info.backend is ConstraintBackendKind.PLATFORM
    assert platform.created == [backend]

    logits = torch.arange(VOCAB, dtype=torch.float32).repeat(1, 1)
    prefix = (0, 0, 0) if step == 0 else (1, 0, 0) if step == 1 else (1, 2, 0)
    expected = reference.select(logits, _metadata(step, prefix))
    actual = backend.select(logits, _metadata(step, prefix))
    assert torch.equal(actual.token_ids, expected.token_ids)
    assert torch.equal(actual.valid_mask, expected.valid_mask)
    assert torch.allclose(actual.logprobs, expected.logprobs)
    assert backend.state is BackendState.READY


@pytest.mark.l1  # type: ignore[misc]
def test_platform_hook_rejects_incompatible_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, digest = _artifact(tmp_path)
    platform = FixtureGRPlatform()
    platform.override = lambda info: replace(info, max_rows=1)
    monkeypatch.setattr(platforms_module, "get_current_gr_platform", lambda **_: platform)

    with pytest.raises(ValueError, match="incompatible constraint metadata"):
        _load(path, digest, ConstraintBackendKind.PLATFORM)
    assert platform.created and platform.created[0].state is BackendState.CLOSED


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize("state", [BackendState.INITIALIZING, BackendState.CLOSED])  # type: ignore[misc]
def test_platform_hook_rejects_non_ready_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, state: BackendState
) -> None:
    path, digest = _artifact(tmp_path)
    platform = FixtureGRPlatform()
    platform.state_override = state
    monkeypatch.setattr(platforms_module, "get_current_gr_platform", lambda **_: platform)

    with pytest.raises(ValueError, match="incompatible constraint metadata"):
        _load(path, digest, ConstraintBackendKind.PLATFORM)
    created = platform.created[0]
    assert created._closed  # noqa: SLF001


@pytest.mark.l1  # type: ignore[misc]
def test_platform_hook_exposes_capabilities(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, digest = _artifact(tmp_path)
    platform = FixtureGRPlatform()
    platform.capabilities = Capabilities(host_routing=True, kernel_valid_mask=False)
    monkeypatch.setattr(platforms_module, "get_current_gr_platform", lambda **_: platform)

    backend = _load(path, digest, ConstraintBackendKind.PLATFORM)
    assert backend.info.capabilities.host_routing is True
    assert backend.info.capabilities.kernel_valid_mask is False


@pytest.mark.l1  # type: ignore[misc]
def test_select_request_matches_legacy_select(tmp_path: Path) -> None:
    path, digest = _artifact(tmp_path)
    backend = _load(path, digest, ConstraintBackendKind.CPU)
    logits = torch.arange(VOCAB, dtype=torch.float32).repeat(1, 1)
    metadata = _metadata(1, (1, 0, 0))
    request = SelectionRequest(
        prefixes=metadata.prefix_token_ids,
        temperatures=metadata.temperatures,
        step=metadata.current_step,
        top_k=metadata.top_k,
        routing=SingleRoot(),
    )
    legacy = backend.select(logits, metadata)
    result = backend.select_request(logits, request)
    assert torch.equal(result.token_ids, legacy.token_ids)
    assert torch.equal(result.valid_mask, legacy.valid_mask)
    assert np.array_equal(result.token_ids.numpy(), legacy.token_ids.numpy())
