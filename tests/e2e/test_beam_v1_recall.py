# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Gate Beam V1 Recall against fixed OneRec samples."""

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from benchmarks.beam_search.compare_recall_baseline import write_summary
from benchmarks.beam_search.recall_diagnostics import effective_attention
from tests.helpers.baseline import get_baseline_path, read_baseline
from tests.helpers.datasets import download_datasets
from tests.helpers.paths import REPO_ROOT
from tests.helpers.result import write_json

pytestmark = [pytest.mark.gpu_test, pytest.mark.l4, pytest.mark.slow, pytest.mark.timeout(0)]


def _run_logged(command: list[str], env: dict[str, str], log: Path) -> None:
    """Stream one fresh measurement process to the console and its retained log."""
    with log.open("w", encoding="utf-8", buffering=1) as stream:
        with subprocess.Popen(
            command,
            cwd=REPO_ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        ) as process:
            assert process.stdout is not None
            for line in process.stdout:
                print(line, end="", flush=True)
                stream.write(line)
            status = process.wait()
    if status:
        raise subprocess.CalledProcessError(status, command)


def _prepare_inputs(tmp_path: Path) -> tuple[Path, dict[str, Path]]:
    dataset = download_datasets()
    triples = {}
    for mapping in ("sid2pid", "sid2iid"):
        catalog = tmp_path / f"{mapping}_catalog.json"
        subprocess.run(
            [
                sys.executable,
                "benchmarks/open_one_rec/tools/convert_catalog.py",
                "--dataset-path",
                str(dataset),
                "--mapping-file",
                f"{mapping}.json",
                "--output-path",
                str(catalog),
            ],
            cwd=REPO_ROOT,
            check=True,
        )
        subprocess.run(
            [
                sys.executable,
                "tools/constraints/build_constraint_triples.py",
                "--catalog",
                str(catalog),
                "--output",
                str(tmp_path / f"{mapping}_triples.json"),
                "--begin",
                "<|sid_begin|>",
                "--end",
                "<|sid_end|>",
            ],
            cwd=REPO_ROOT,
            check=True,
        )
        triples[mapping] = tmp_path / f"{mapping}_triples.json"
    return dataset, triples


def test_beam_v1_recall(tmp_path: Path) -> None:
    if not (output := os.environ.get("V1_RECALL_OUTPUT_DIR", "")):
        pytest.skip("Set V1_RECALL_OUTPUT_DIR to opt in to the Beam V1 Recall benchmark")
    baseline = get_baseline_path(
        "beam_v1_recall.json", override=os.environ.get("V1_RECALL_BASELINE_FILE") or None
    )
    read_baseline(baseline)
    output_dir = Path(output).resolve()
    if (output_dir / "runs").exists():
        pytest.fail(
            f"Refusing to mix results with an existing repeat directory: {output_dir / 'runs'}"
        )
    raw_repeats = os.environ.get("V1_RECALL_REPEATS", "1")
    try:
        repeats = int(raw_repeats)
    except ValueError:
        pytest.fail("V1_RECALL_REPEATS must be a positive integer")
    if repeats <= 0 or str(repeats) != raw_repeats:
        pytest.fail("V1_RECALL_REPEATS must be a positive integer")
    if repeats == 2:
        pytest.fail("A configured Recall gate requires one screening run or at least three runs")

    model = os.environ.get("VLLM_GR_TEST_MODEL", "OpenOneRec/OneRec-1.7B")
    if Path(model).is_dir():
        pytest.fail("A calibrated Recall gate requires the pinned model snapshot")
    revision = os.environ.get(
        "V1_RECALL_MODEL_REVISION", "cc4d0b5b7294ecf75e40be1c77fa6b7d284bb84b"
    )
    from huggingface_hub import snapshot_download

    model_path = snapshot_download(repo_id=model, revision=revision)
    dataset, triples = _prepare_inputs(tmp_path)
    # Compiled constraint tables stay in pytest's temporary directory, outside
    # the uploaded results tree.
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir = tmp_path / "constraint-artifacts"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "commit.txt").write_text(
        subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True),
        encoding="utf-8",
    )
    if shutil.which("nvidia-smi"):
        with (output_dir / "gpu.csv").open("w", encoding="utf-8") as stream:
            subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv"],
                stdout=stream,
                check=False,
            )
    env = {
        **os.environ,
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "VLLM_GR_TARGET_DEVICE": "cuda",
        "VLLM_USE_V2_MODEL_RUNNER": "0",
        "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
        "V1_RECALL_DIAGNOSTICS": "1",
    }
    memory_args = []
    if memory := os.environ.get("V1_RECALL_GPU_MEMORY_UTILIZATION"):
        memory_args = ["--gpu-memory-utilization", memory]
    started = time.monotonic()

    def write_seconds(path: Path, start: float) -> None:
        path.write_text(f"{int(time.monotonic() - start)}\n", encoding="utf-8")

    def run_once(number: int) -> None:
        run_dir = output_dir / "runs" / f"run-{number:02d}"
        run_start = time.monotonic()
        for group, tasks in (
            ("sid2pid", ("video", "ad", "label_cond", "interactive")),
            ("sid2iid", ("product",)),
        ):
            group_dir = run_dir / "groups" / group
            group_dir.mkdir(parents=True)
            group_start = time.monotonic()
            log = group_dir / "run.log"
            _run_logged(
                [
                    sys.executable,
                    "-m",
                    "benchmarks.beam_search.measure_onerec_recall",
                    "--model",
                    str(model_path),
                    "--model-revision",
                    revision,
                    *memory_args,
                    "--dataset-path",
                    str(dataset),
                    "--catalog-path",
                    str(triples[group]),
                    "--constraint-artifact",
                    str(artifact_dir / f"{group}.safetensors"),
                    "--task-types",
                    *tasks,
                    "--num-prompts",
                    "1000",
                    "--batch-size",
                    "4",
                    "--n",
                    "128",
                    "--temperature",
                    "0.6",
                    "--result-dir",
                    str(run_dir),
                ],
                env,
                log,
            )
            write_json(
                group_dir / "attention_diagnostics.json",
                {
                    "effective_attention": effective_attention(
                        log.read_text(encoding="utf-8", errors="replace")
                    )
                },
            )
            write_seconds(group_dir / "wall_seconds.txt", group_start)
        write_seconds(run_dir / "total_wall_seconds.txt", run_start)

    def compare(count: int) -> tuple[dict[str, Any], list[str]]:
        write_seconds(output_dir / "total_wall_seconds.txt", started)
        result, failures = write_summary(output_dir, count, baseline)
        return result, failures

    if repeats == 1:
        run_once(1)
        result, failures = compare(1)
        if result["confirmation_required"]:
            run_once(2)
            run_once(3)
            _, failures = compare(3)
    else:
        for number in range(1, repeats + 1):
            run_once(number)
        _, failures = compare(repeats)
    assert not failures, "Recall gate failed: " + "; ".join(failures)
