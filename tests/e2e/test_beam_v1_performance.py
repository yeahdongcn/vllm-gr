# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Measure Beam V1 latency once and compare with a fixed JSON baseline."""

import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
from copy import deepcopy
from importlib.metadata import version
from pathlib import Path
from typing import Any

import pytest

from benchmarks.beam_search.compare_latency_ab import (
    COUNTS,
    CROSS_RUNTIME_SETUP_KEYS,
    GATED_METRICS,
    THRESHOLD_ROUNDING_TOLERANCE,
    artifact_workload_digest,
    measured_cases,
    read_json,
)
from tests.helpers.baseline import (
    MetricRule,
    compare_baseline,
    get_baseline_path,
    read_baseline,
    select_hardware_baseline,
)
from tests.helpers.datasets import download_datasets
from tests.helpers.paths import REPO_ROOT
from tests.helpers.result import get_result_path, write_json

pytestmark = [pytest.mark.gpu_test, pytest.mark.l4, pytest.mark.slow, pytest.mark.timeout(0)]


SCHEMA_VERSION = 1
CALIBRATED_SCHEMA_VERSION = 2
MAX_BASELINE_REGRESSION_PERCENT = 3.0
FIXED_WORKLOAD = {
    "model": "OpenOneRec/OneRec-1.7B",
    "revision": "cc4d0b5b7294ecf75e40be1c77fa6b7d284bb84b",
    "input_tokens_including_sid_begin": 1024,
    "beam_width": 128,
    "generated_steps": 3,
    "batch_sizes": list(COUNTS),
    "warmup_runs": 10,
    "measured_runs": 20,
    "graph_enabled": True,
    "prefix_caching": False,
    "chunked_prefill": False,
}


def _statistics(samples: Any) -> dict[str, float]:
    if (
        not isinstance(samples, list)
        or len(samples) != FIXED_WORKLOAD["measured_runs"]
        or any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
            for value in samples
        )
    ):
        raise ValueError("Expected 20 finite, positive latency samples for each batch size")
    mean = statistics.fmean(samples)
    return {
        "mean": mean,
        "p50": statistics.median(samples),
        "p90": statistics.quantiles(samples, n=10, method="inclusive")[8],
        "cv_percent": statistics.pstdev(samples) / mean * 100,
    }


def _validate_measurement(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError("Expected a measurement object")
    commit = value.get("commit")
    if (
        not isinstance(commit, str)
        or len(commit) != 40
        or any(char not in "0123456789abcdef" for char in commit)
    ):
        raise ValueError("Expected a full measurement commit SHA")
    hardware = value.get("hardware")
    if not isinstance(hardware, str) or not hardware.strip():
        raise ValueError("Missing GPU hardware identity")
    settings = value.get("settings")
    if not isinstance(settings, dict) or set(settings) != set(CROSS_RUNTIME_SETUP_KEYS):
        raise ValueError("Incomplete benchmark settings")
    if any(
        type(settings.get(key)) is not type(expected) or settings[key] != expected
        for key, expected in FIXED_WORKLOAD.items()
    ) or any(type(count) is not int for count in settings["batch_sizes"]):
        raise ValueError("Baseline requires the fixed OneRec B=1,2,4 workload")
    runtime = value.get("runtime")
    if not isinstance(runtime, dict) or any(
        not isinstance(runtime.get(key), str) or not runtime[key]
        for key in ("python", "torch", "vllm", "vllm_gr", "device", "runner")
    ):
        raise ValueError("Missing measured runtime provenance")
    fingerprints = value.get("fingerprints")
    if not isinstance(fingerprints, dict) or set(fingerprints) != {"prompt", "constraints"}:
        raise ValueError("Missing prompt or constraint workload identity")
    for digest in fingerprints.values():
        if (
            not isinstance(digest, str)
            or not digest.startswith("sha256:")
            or len(digest) != 71
            or any(char not in "0123456789abcdef" for char in digest[7:])
        ):
            raise ValueError("Invalid workload digest")
    cases = value.get("cases")
    if not isinstance(cases, dict) or set(cases) != {str(count) for count in COUNTS}:
        raise ValueError("Expected exactly B=1,2,4 latency cases")
    for case in cases.values():
        if not isinstance(case, dict):
            raise ValueError("Invalid latency case")
        expected = _statistics(case.get("samples_ms"))
        for key, actual in expected.items():
            recorded = case.get(key)
            if (
                isinstance(recorded, bool)
                or not isinstance(recorded, (int, float))
                or not math.isfinite(recorded)
                or not math.isclose(recorded, actual, rel_tol=1e-9, abs_tol=1e-12)
            ):
                raise ValueError(f"Inconsistent recorded latency statistic: {key}")
    return value


def read_measurement(root: Path) -> dict[str, Any]:
    """Validate one complete run and retain workload identity without its artifact."""
    setup = read_json(root / "setup.json")
    if any(key not in setup for key in CROSS_RUNTIME_SETUP_KEYS):
        raise ValueError("Incomplete benchmark setup")
    cases = measured_cases(root, "offline", 20, 1024)
    measurement = {
        "commit": (root / "commit.txt").read_text(encoding="utf-8").strip(),
        "hardware": (root / "gpu.csv").read_text(encoding="utf-8").strip(),
        "runtime": read_json(root / "runtime.json"),
        "settings": {key: setup[key] for key in CROSS_RUNTIME_SETUP_KEYS},
        "fingerprints": {
            "prompt": "sha256:"
            + hashlib.sha256((root / "prompt_token_ids.json").read_bytes()).hexdigest(),
            "constraints": artifact_workload_digest(root, setup),
        },
        "runtime_identities": {key: setup[key] for key in ("artifact_digest", "tokenizer_digest")},
        "cases": {
            str(count): {
                "samples_ms": case["group_samples_ms"],
                **_statistics(case["group_samples_ms"]),
            }
            for count, case in cases.items()
        },
    }
    return _validate_measurement(measurement)


def make_baseline(measurement: dict[str, Any]) -> dict[str, Any]:
    return {"schema_version": SCHEMA_VERSION, "reference": _validate_measurement(measurement)}


def make_calibrated_baseline(measurements: list[dict[str, Any]]) -> dict[str, Any]:
    """Average complete runs while retaining their original timing samples."""
    if not isinstance(measurements, list) or len(measurements) < 3:
        raise ValueError("A calibrated baseline requires at least three complete measurements")
    runs = [_validate_measurement(measurement) for measurement in measurements]
    for run in runs[1:]:
        for key in ("hardware", "settings", "fingerprints"):
            if run[key] != runs[0][key]:
                raise ValueError(f"Calibration measurements differ in {key}")

    reference = deepcopy(runs[0])
    reference["cases"] = {}
    for count in map(str, COUNTS):
        reference["cases"][count] = {}
        for metric in (*GATED_METRICS, "cv_percent"):
            values = [run["cases"][count][metric] for run in runs]
            reference["cases"][count][metric] = statistics.fmean(values)

    return {
        "schema_version": CALIBRATED_SCHEMA_VERSION,
        "reference": reference,
        "calibration": {
            "aggregation": "arithmetic_mean_of_run_statistics",
            "measurements": deepcopy(runs),
        },
    }


def _baseline_reference(baseline: dict[str, Any]) -> dict[str, Any]:
    schema = baseline.get("schema_version")
    if type(schema) is not int or schema not in (SCHEMA_VERSION, CALIBRATED_SCHEMA_VERSION):
        raise ValueError("Unsupported Beam performance baseline schema")
    if schema == SCHEMA_VERSION:
        return _validate_measurement(baseline.get("reference"))
    calibration = baseline.get("calibration")
    if not isinstance(calibration, dict) or not isinstance(calibration.get("measurements"), list):
        raise ValueError("Missing baseline calibration measurements")
    expected = make_calibrated_baseline(calibration["measurements"])
    if baseline.get("reference") != expected["reference"] or calibration != expected["calibration"]:
        raise ValueError("Inconsistent calibrated baseline statistics")
    reference: dict[str, Any] = expected["reference"]
    return reference


def load_baseline(path: Path, *, accelerator: str | None = None) -> dict[str, Any]:
    baseline: dict[str, Any] = read_baseline(path)
    if type(baseline.get("schema_version")) is not int or baseline["schema_version"] not in (
        SCHEMA_VERSION,
        CALIBRATED_SCHEMA_VERSION,
    ):
        raise ValueError("Unsupported Beam performance baseline schema")
    if "hardware_baselines" in baseline:
        if accelerator is None:
            raise ValueError("Specify the actual accelerator model for a hardware baseline")
        baseline, _ = select_hardware_baseline(baseline, accelerator)
    elif accelerator is not None:
        reference = _baseline_reference(baseline)
        baseline, _ = select_hardware_baseline(
            {"hardware_baselines": {reference["runtime"]["device"]: baseline}}, accelerator
        )
    _baseline_reference(baseline)
    return baseline


def compare_performance_baseline(baseline_file: Path, result_file: Path) -> dict[str, Any]:
    candidate = load_baseline(result_file)["reference"]
    accelerator = candidate["runtime"]["device"]
    baseline = load_baseline(baseline_file, accelerator=accelerator)
    reference = baseline["reference"]
    calibration = baseline.get("calibration", {})
    for key in ("settings", "fingerprints"):
        if reference[key] != candidate[key]:
            raise ValueError(f"Measurement differs from the baseline in {key}")
    # gpu.csv, including the NVIDIA driver version, stays in reference.hardware
    # as provenance. The blocking hardware check is the GPU model already used
    # to select the profile.
    expected_device = reference["runtime"]["device"]
    actual_device = candidate["runtime"]["device"]
    if (
        not isinstance(expected_device, str)
        or not isinstance(actual_device, str)
        or expected_device.strip().casefold() != actual_device.strip().casefold()
    ):
        raise ValueError(
            "Measurement GPU model differs from the baseline: "
            f"expected {expected_device!r}, actual {actual_device!r}"
        )
    comparison = compare_baseline(
        baseline_file,
        result_file,
        [
            MetricRule(
                f"reference.cases.{count}.{metric}",
                (None, MAX_BASELINE_REGRESSION_PERCENT),
                higher_is_better=False,
            )
            for count in COUNTS
            for metric in GATED_METRICS
        ],
        rounding_tolerance=THRESHOLD_ROUNDING_TOLERANCE,
        accelerator=accelerator,
    )
    rows = []
    failures = []
    for row in comparison["rows"]:
        count, metric = row["parameter"].split(".")[-2:]
        rows.append(
            {
                "batch_size": int(count),
                "metric": metric,
                "baseline_ms": row["baseline_value"],
                "measured_ms": row["result_value"],
                "change_percent": row["change_percent"],
                "status": row["status"],
            }
        )
        if row["status"] == "FAIL":
            failures.append(
                f"offline B={count} {metric}: {row['change_percent']:+.2f}% "
                f"> +{MAX_BASELINE_REGRESSION_PERCENT:.2f}%"
            )
    return {
        "baseline_commit": reference["commit"],
        "baseline_hardware": reference["runtime"]["device"],
        "candidate_commit": candidate["commit"],
        "baseline_commits": list(
            dict.fromkeys(run["commit"] for run in calibration.get("measurements", [reference]))
        ),
        "baseline_calibration_runs": len(calibration.get("measurements", [reference])),
        "max_regression_percent": MAX_BASELINE_REGRESSION_PERCENT,
        "rows": rows,
        "cv_percent": {
            str(count): {
                "baseline": reference["cases"][str(count)]["cv_percent"],
                "measured": candidate["cases"][str(count)]["cv_percent"],
            }
            for count in COUNTS
        },
        "failures": failures,
        "complete": True,
    }


def _prepare_triples(work_dir: Path) -> Path:
    dataset_dir = download_datasets()
    catalog = work_dir / "video_catalog.json"
    triples = work_dir / "video_constraint_triples.json"
    subprocess.run(
        [
            sys.executable,
            "benchmarks/open_one_rec/tools/create_task_catalog.py",
            "-t",
            "video",
            "-d",
            str(dataset_dir),
            "-o",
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
            str(triples),
            "--begin",
            "<|sid_begin|>",
            "--end",
            "<|sid_end|>",
        ],
        cwd=REPO_ROOT,
        check=True,
    )
    return triples


def test_beam_v1_performance(tmp_path: Path) -> None:
    if not (output := os.environ.get("V1_PERF_OUTPUT_DIR", "")):
        pytest.skip("Set V1_PERF_OUTPUT_DIR to opt in to the Beam V1 benchmark")

    output_dir = Path(output).resolve()
    baseline_file = get_baseline_path(
        "beam_v1_performance.json", override=os.environ.get("V1_PERF_BASELINE_FILE")
    )
    if baseline_file.is_relative_to(output_dir):
        pytest.fail("The accepted baseline must be outside the measurement output directory")
    output_dir.mkdir(parents=True, exist_ok=True)
    model = str(FIXED_WORKLOAD["model"])
    result_file = get_result_path(output_dir, model, "beam_v1_performance")
    # A failed rerun must not reuse an earlier raw latency measurement.
    (output_dir / "offline.json").unlink(missing_ok=True)
    import torch

    assert torch.cuda.is_available(), "Beam performance requires a visible CUDA device"
    write_json(
        output_dir / "runtime.json",
        {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "vllm": version("vllm"),
            "vllm_gr": version("vllm-gr"),
            "device": torch.cuda.get_device_name(),
            "runner": "v1",
            "beam_graph_enabled": True,
            "graph_replay_verified": False,
        },
    )
    triples = _prepare_triples(tmp_path)
    subprocess.run(
        ["bash", "tests/system/run_beam_v1_performance.sh", "--prefill-grid"],
        cwd=REPO_ROOT,
        env={
            **os.environ,
            "VLLM_GR_TARGET_DEVICE": "cuda",
            "VLLM_USE_V2_MODEL_RUNNER": "0",
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "TRIPLES_PATH": str(triples),
            "V1_PERF_REPO_ROOT": str(REPO_ROOT),
            "V1_PERF_DRIVER": str(REPO_ROOT / "benchmarks/beam_search/measure_latency.py"),
            "V1_PERF_OUTPUT_DIR": str(output_dir),
            "VLLM_GR_TEST_MODEL": str(FIXED_WORKLOAD["model"]),
            "V1_PERF_MODEL_REVISION": str(FIXED_WORKLOAD["revision"]),
            "V1_PERF_BATCH_SIZES": " ".join(str(size) for size in COUNTS),
            "V1_PERF_INPUT_LEN": str(FIXED_WORKLOAD["input_tokens_including_sid_begin"]),
            "V1_PERF_GENERATED_STEPS": str(FIXED_WORKLOAD["generated_steps"]),
            "V1_PERF_MAX_MODEL_LEN": "8192",
            "V1_PERF_GPU_MEMORY_UTILIZATION": "0.7",
            "V1_PERF_BEAM_WIDTH": "128",
            "V1_PERF_WARMUP_RUNS": "10",
            "V1_PERF_MEASURED_RUNS": "20",
            "V1_PERF_MEASURE_ONLY": "1",
            "V1_PERF_OFFLINE_ONLY": "1",
        },
        check=True,
    )
    measurement = read_measurement(output_dir)
    result = make_baseline(measurement)
    result["comparison"] = {"complete": False, "failures": ["Comparison has not completed"]}
    write_json(result_file, result)
    # Commit and GPU metadata are now preserved in the combined result.
    for name in ("commit.txt", "gpu.csv"):
        (output_dir / name).unlink()
    print(f"Performance result: {result_file}", flush=True)
    try:
        report = compare_performance_baseline(baseline_file, result_file)
    except (OSError, ValueError, KeyError, TypeError) as error:
        result["comparison"] = {"complete": False, "failures": [str(error)]}
        write_json(result_file, result)
        pytest.fail(str(error))
    result["comparison"] = report
    write_json(result_file, result)
    print(json.dumps(report, indent=2), flush=True)
    assert not report["failures"], "\n".join(report["failures"])
