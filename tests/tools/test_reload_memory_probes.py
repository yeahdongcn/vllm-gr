# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Host regression coverage for the reload-memory diagnostic hooks."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch

from tests.constraints.test_table import make_table
from vllm_gr.config import ConstraintBackendKind
from vllm_gr.constraints import versioned_table
from vllm_gr.constraints.backend import ConstraintBackendInfo
from vllm_gr.constraints.cpu_backend import CPUConstraintBackend
from vllm_gr.constraints.versioned_table import (
    INITIAL_CONSTRAINT_VERSION,
    VersionedConstraintTable,
)

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def _backend() -> CPUConstraintBackend:
    table = make_table()
    return CPUConstraintBackend(
        table,
        ConstraintBackendInfo(
            table_metadata=table.metadata,
            backend=ConstraintBackendKind.CPU,
            max_top_k=4,
            max_rows=1,
            host_memory_bytes=table.total_bytes,
            device_memory_bytes=0,
        ),
    )


def test_memory_probes_serialize_versions_and_flush_only_after_final_expiry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Import without the launcher installing its process-wide hooks implicitly.
    monkeypatch.delenv("GR_RELOAD_MEMORY_LOG", raising=False)
    monkeypatch.delenv("GR_RELOAD_HEAD_CACHE", raising=False)
    from vllm.v1.worker.gpu_worker import Worker

    from tests.e2e.run_reload_memory import install_probes
    from vllm_gr.v1.worker.cuda.beam_decode_graph import BeamDecodeGraph
    from vllm_gr.v1.worker.cuda.v1.gpu_prefill_graph_runner import GPUPrefillGraphRunner
    from vllm_gr.v1.worker.cuda.worker import CudaGRWorker

    # Register the originals for restoration after install_probes replaces them.
    for owner, name in (
        (CudaGRWorker, "reload_weights"),
        (BeamDecodeGraph, "replay"),
        (GPUPrefillGraphRunner, "execute_model_prefill"),
        (VersionedConstraintTable, "reload"),
        (VersionedConstraintTable, "get"),
    ):
        monkeypatch.setattr(owner, name, getattr(owner, name))

    upstream_reload = Worker.reload_weights
    native_reload = Mock(return_value=object())

    def reload_weights(self: Any, *args: Any, **kwargs: Any) -> Any:
        return native_reload(self, *args, **kwargs)

    monkeypatch.setattr(CudaGRWorker, "reload_weights", reload_weights)

    log = tmp_path / "memory.jsonl"
    monkeypatch.setenv("GR_RELOAD_MEMORY_LOG", str(log))
    monkeypatch.setenv("GR_RELOAD_MEMORY_CYCLES", "2")
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(versioned_table, "time", SimpleNamespace(monotonic=lambda: clock.now))
    empty_cache = Mock()
    monkeypatch.setattr(
        torch,
        "accelerator",
        SimpleNamespace(
            synchronize=Mock(),
            get_memory_info=Mock(return_value=(768, 1024)),
            memory_allocated=Mock(return_value=128),
            memory_reserved=Mock(return_value=256),
            max_memory_allocated=Mock(return_value=128),
            reset_peak_memory_stats=Mock(),
            empty_cache=empty_cache,
        ),
    )
    install_probes()
    wrappers = (
        CudaGRWorker.reload_weights,
        VersionedConstraintTable.reload,
        VersionedConstraintTable.get,
    )
    install_probes()
    assert wrappers == (
        CudaGRWorker.reload_weights,
        VersionedConstraintTable.reload,
        VersionedConstraintTable.get,
    )
    assert Worker.reload_weights is upstream_reload
    manager = VersionedConstraintTable(_backend(), loader=lambda _: _backend(), retention_seconds=1)
    try:
        for cycle in (1, 2):
            replacement = manager.reload("unused", f"cycle-{cycle}")
            empty_cache.assert_not_called()
            clock.now += 2
            assert manager.get() is replacement
            if cycle == 1:
                empty_cache.assert_not_called()

        empty_cache.assert_called_once_with()
        records = [json.loads(line) for line in log.read_text().splitlines()]
        assert [(record["event"], record["version"]) for record in records] == [
            ("trie_before", INITIAL_CONSTRAINT_VERSION),
            ("trie_after", "cycle-1"),
            ("trie_expired", "cycle-1"),
            ("trie_before", "cycle-1"),
            ("trie_after", "cycle-2"),
            ("trie_expired", "cycle-2"),
            ("trie_allocator_flush", "cycle-2"),
        ]
        assert [record["versions"] for record in records] == [1, 2, 1, 1, 2, 1, 1]

        worker = SimpleNamespace()
        assert (
            CudaGRWorker.reload_weights(worker, "checkpoint", marker="forwarded")
            is native_reload.return_value
        )
        native_reload.assert_called_once_with(worker, "checkpoint", marker="forwarded")
        records = [json.loads(line) for line in log.read_text().splitlines()]
        assert [record["event"] for record in records[-2:]] == ["weight_before", "weight_after"]
        torch.accelerator.reset_peak_memory_stats.assert_called_once_with()
    finally:
        manager.close()


def test_pause_drain_probe_wraps_gr_worker_reload_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GR_PAUSE_DRAIN_EVENTS", raising=False)
    from vllm.v1.engine.core import EngineCoreProc
    from vllm.v1.worker.gpu_worker import Worker

    from tests.e2e.run_pause_drain import install_probes
    from vllm_gr.v1.worker.cuda.gpu_beam_stage_runner import GPUBeamStageRunner
    from vllm_gr.v1.worker.cuda.worker import CudaGRWorker

    for owner, name in (
        (EngineCoreProc, "pause_scheduler"),
        (EngineCoreProc, "resume_scheduler"),
        (GPUBeamStageRunner, "execute"),
    ):
        monkeypatch.setattr(owner, name, getattr(owner, name))
    upstream_reload = Worker.reload_weights
    native_reload = Mock(return_value=object())

    def reload_weights(self: Any, *args: Any, **kwargs: Any) -> Any:
        return native_reload(self, *args, **kwargs)

    monkeypatch.setattr(CudaGRWorker, "reload_weights", reload_weights)
    log = tmp_path / "pause-drain.jsonl"
    monkeypatch.setenv("GR_PAUSE_DRAIN_EVENTS", str(log))

    install_probes()
    wrapped_reload = CudaGRWorker.reload_weights
    install_probes()
    assert CudaGRWorker.reload_weights is wrapped_reload
    assert Worker.reload_weights is upstream_reload
    worker = SimpleNamespace()
    assert (
        CudaGRWorker.reload_weights(worker, "checkpoint", marker="forwarded")
        is native_reload.return_value
    )
    native_reload.assert_called_once_with(worker, "checkpoint", marker="forwarded")
    records = [json.loads(line) for line in log.read_text().splitlines()]
    assert [record["event"] for record in records] == ["reload_begin", "reload_complete"]
