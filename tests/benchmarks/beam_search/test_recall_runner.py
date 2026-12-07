# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Check Recall process isolation, confirmation runs and retained diagnostics."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from benchmarks.beam_search.compare_recall_baseline import TASKS, summarize
from tests.benchmarks.beam_search.beam_recall import (
    make_repeated_results,
    set_sid_recall,
)
from tests.e2e import test_beam_v1_recall as benchmark
from tests.helpers.result import write_json

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


@pytest.mark.parametrize("kind", ["missing", "directory", "invalid-json"])  # type: ignore[misc]
def test_recall_validates_baseline_before_preparing_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    baseline = tmp_path / "baseline.json"
    if kind == "directory":
        baseline.mkdir()
    elif kind == "invalid-json":
        baseline.write_text("{", encoding="utf-8")
    monkeypatch.setenv("V1_RECALL_BASELINE_FILE", str(baseline))
    monkeypatch.setenv("V1_RECALL_OUTPUT_DIR", str(tmp_path / "output"))
    prepare = Mock()
    monkeypatch.setattr(benchmark, "_prepare_inputs", prepare)
    with pytest.raises(ValueError):
        benchmark.test_beam_v1_recall(tmp_path)
    prepare.assert_not_called()


@pytest.mark.parametrize("count", ["0", "2", "-1", "01", "invalid"])  # type: ignore[misc]
def test_recall_rejects_invalid_repeat_counts_before_measurement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, count: str
) -> None:
    baseline = tmp_path / "baseline.json"
    write_json(baseline, {})
    monkeypatch.setenv("V1_RECALL_BASELINE_FILE", str(baseline))
    monkeypatch.setenv("V1_RECALL_OUTPUT_DIR", str(tmp_path / "output"))
    monkeypatch.setenv("V1_RECALL_REPEATS", count)
    with pytest.raises(pytest.fail.Exception, match="Recall gate requires|positive integer"):
        benchmark.test_beam_v1_recall(tmp_path)


@pytest.mark.parametrize("outcome", ["passed", "recovered", "regression", "explicit-three"])  # type: ignore[misc]
@pytest.mark.parametrize("memory", [None, "0.6"])  # type: ignore[misc]
def test_recall_case_preserves_measurements_and_confirmation_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outcome: str, memory: str | None
) -> None:
    recorded = tmp_path / "recorded"
    recorded.mkdir()
    make_repeated_results(recorded, monkeypatch)
    candidate, results, _, _ = summarize(recorded, 3)
    candidate["source_ci"] = {"calibration_repeats": 3}
    candidate["calibration_sid_recall32"] = {
        task: [run["tasks"][task]["recall@32"] for run in results["runs"]] for task in TASKS
    }
    baseline = tmp_path / "accepted.json"
    write_json(baseline, candidate)
    if outcome in ("recovered", "regression"):
        for run in (1, 2, 3) if outcome == "regression" else (1, 2):
            set_sid_recall(recorded, run, "video", 0.038)
    output = tmp_path / "output"
    monkeypatch.setenv("V1_RECALL_OUTPUT_DIR", str(output))
    monkeypatch.setenv("V1_RECALL_BASELINE_FILE", str(baseline))
    monkeypatch.setenv("V1_RECALL_REPEATS", "3" if outcome == "explicit-three" else "1")
    monkeypatch.setenv("VLLM_GR_TEST_MODEL", "OpenOneRec/OneRec-1.7B")
    monkeypatch.setenv("V1_RECALL_MODEL_REVISION", "cc4d0b5b7294ecf75e40be1c77fa6b7d284bb84b")
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "1")
    if memory is None:
        monkeypatch.delenv("V1_RECALL_GPU_MEMORY_UTILIZATION", raising=False)
    else:
        monkeypatch.setenv("V1_RECALL_GPU_MEMORY_UTILIZATION", memory)
    snapshot = Mock(return_value=str(tmp_path / "model-snapshot"))
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=snapshot))
    monkeypatch.setattr(
        benchmark,
        "_prepare_inputs",
        lambda _: (tmp_path / "dataset", {key: tmp_path / key for key in ("sid2pid", "sid2iid")}),
    )
    monkeypatch.setattr(subprocess, "check_output", lambda *_args, **_kwargs: "test-commit\n")
    monkeypatch.setattr(shutil, "which", lambda _: None)
    calls: list[tuple[list[str], dict[str, str]]] = []

    def measure(command: list[str], env: dict[str, str], log: Path) -> None:
        calls.append((command, env.copy()))
        run_dir = Path(command[command.index("--result-dir") + 1])
        tasks = command[command.index("--task-types") + 1 : command.index("--num-prompts")]
        for task in tasks:
            source = recorded / "runs" / run_dir.name / task
            destination = run_dir / task
            destination.mkdir()
            for path in source.iterdir():
                shutil.copyfile(path, destination / path.name)
        log.write_text(
            "Beam attention: requested prefill=auto, effective prefill FA3, decode FA2\n",
            encoding="utf-8",
        )

    monkeypatch.setattr(benchmark, "_run_logged", measure)
    if outcome == "regression":
        with pytest.raises(AssertionError, match="Recall gate failed.*video"):
            benchmark.test_beam_v1_recall(tmp_path)
    else:
        benchmark.test_beam_v1_recall(tmp_path)
    repeats = 1 if outcome == "passed" else 3
    assert len(calls) == repeats * 2
    for index, (command, env) in enumerate(calls):
        assert command[:3] == [sys.executable, "-m", "benchmarks.beam_search.measure_onerec_recall"]
        tasks = command[command.index("--task-types") + 1 : command.index("--num-prompts")]
        assert tasks == (
            ["video", "ad", "label_cond", "interactive"] if index % 2 == 0 else ["product"]
        )
        assert env["VLLM_USE_V2_MODEL_RUNNER"] == env["VLLM_ENABLE_V1_MULTIPROCESSING"] == "0"
        artifact = Path(command[command.index("--constraint-artifact") + 1])
        assert artifact.is_relative_to(tmp_path)
        assert not artifact.is_relative_to(output)
        assert artifact.suffix == ".safetensors"
        assert ("--gpu-memory-utilization" in command) is (memory is not None)
        if memory is not None:
            assert command[command.index("--gpu-memory-utilization") + 1] == memory
    assert os.environ["VLLM_USE_V2_MODEL_RUNNER"] == "1"
    report = json.loads((output / "b4_repeat_summary.json").read_text(encoding="utf-8"))
    assert report["repeat_count"] == repeats
    assert not report["confirmation_required"]
    assert bool(report["baseline_failures"]) is (outcome == "regression")
    assert (output / "b4_baseline_candidate.json").is_file()
    assert (output / "b4_repeat_summary.md").is_file()
    assert len(list(output.glob("runs/run-*/groups/*/run.log"))) == repeats * 2
    assert len(list(output.glob("runs/run-*/groups/*/attention_diagnostics.json"))) == repeats * 2
    snapshot.assert_called_once_with(
        repo_id="OpenOneRec/OneRec-1.7B", revision="cc4d0b5b7294ecf75e40be1c77fa6b7d284bb84b"
    )


@pytest.mark.parametrize("status", [0, 3])  # type: ignore[misc]
def test_measurement_subprocess_keeps_its_output_on_failure(tmp_path: Path, status: int) -> None:
    log = tmp_path / "measurement.log"
    command = [sys.executable, "-c", f"print('measurement evidence'); raise SystemExit({status})"]
    if status:
        with pytest.raises(subprocess.CalledProcessError) as failure:
            benchmark._run_logged(command, dict(os.environ), log)
        assert failure.value.returncode == status
    else:
        benchmark._run_logged(command, dict(os.environ), log)
    assert "measurement evidence" in log.read_text(encoding="utf-8")
