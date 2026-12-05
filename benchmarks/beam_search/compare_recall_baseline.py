# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Summarize repeated fixed-sample Beam V1 Recall gates without loading a model."""

import argparse
import json
import math
import os
import statistics
import sys
from pathlib import Path

# Direct script invocation has the script directory on sys.path, not the checkout.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benchmarks.baseline import read_baseline, select_hardware_baseline, write_json

TASKS = ("video", "ad", "product", "label_cond", "interactive")
IDENTITY_KEYS = (
    "source_sha256",
    "sample_ids",
    "constraint_workload_digest",
    "prompt_workload_digest",
    "interactive_tailcut_count",
    "model_revision",
    "engine_config",
    "prefill_graph_buckets",
    "prefill_graph_capture_num_reqs",
    "v1_startup_capture_batch_size",
)


def _read_seconds(path):
    value = int(path.read_text(encoding="utf-8"))
    if value < 0:
        raise ValueError(f"negative elapsed time in {path}")
    return value


def _task_result(run_dir, task):
    files = list((run_dir / task).glob("*_bs4_1000.json"))
    if len(files) != 1:
        raise ValueError(f"{run_dir.name}/{task}: expected one B=4 1000-sample metrics file")
    metrics = json.loads(files[0].read_text(encoding="utf-8"))
    for key in ("constraint_workload_digest", "prompt_workload_digest"):
        digest = metrics.get(key)
        if (
            not isinstance(digest, str)
            or not digest.startswith("sha256:")
            or len(digest) != 71
            or any(char not in "0123456789abcdef" for char in digest[7:])
        ):
            raise ValueError(f"{run_dir.name}/{task}: missing or invalid {key}; rerun Recall")
    if (
        metrics.get("task") != task
        or metrics.get("total_samples") != 1000
        or metrics.get("batch_size") != 4
        or metrics.get("beam_width") != 128
        or metrics.get("temperature") != 0.6
        or len(metrics.get("sample_ids", [])) != 1000
        or not all(
            isinstance(metrics.get(key), (int, float))
            and math.isfinite(metrics[key])
            and 0 <= metrics[key] <= 1
            for key in ("recall@32", "pid_recall@32")
        )
        or not isinstance(metrics.get("elapsed_time"), (int, float))
        or not math.isfinite(metrics["elapsed_time"])
        or metrics["elapsed_time"] < 0
    ):
        raise ValueError(f"{run_dir.name}/{task}: incomplete or invalid accuracy result")
    identity = {key: metrics[key] for key in IDENTITY_KEYS if key != "engine_config"}
    identity["engine_config"] = {
        "max_model_len": metrics["engine_config"]["max_model_len"],
        "max_num_batched_tokens": metrics["engine_config"]["max_num_batched_tokens"],
    }
    policy = {
        key: metrics["engine_config"][key]
        for key in (
            "async_scheduling",
            "enable_prefix_caching",
            "enable_chunked_prefill",
            "max_num_seqs",
            "max_logprobs",
            "enforce_eager",
            "dtype",
            "seed",
        )
    }
    graph_profile = metrics.get("graph_profile")
    graph_runtime = metrics.get("graph_runtime")
    if (
        not isinstance(graph_profile, dict)
        or set(graph_profile)
        != {
            "prefill_bucket_grid",
            "prefill_capture_num_reqs",
            "prefill_kv_bound",
            "v1_startup_capture_batch_size",
        }
        or not isinstance(graph_runtime, dict)
        or not graph_runtime.get("captures")
        or not graph_runtime.get("effective_profiles")
        or any(not any(width == 4 for _, width in worker) for worker in graph_runtime["captures"])
        or graph_runtime.get("dispatches", {}).get("replay:4", 0)
        != graph_runtime.get("expected_b4_replays", -1)
        or graph_runtime.get("expected_b4_replays", 0) <= 0
        or any(
            key.startswith("fallback:4:") and count
            for key, count in graph_runtime.get("dispatches", {}).items()
        )
    ):
        raise ValueError(f"{run_dir.name}/{task}: B=4 graph execution was not verified")
    return {
        "recall@32": metrics["recall@32"],
        "pid_recall@32": metrics["pid_recall@32"],
        "inference_seconds": metrics["elapsed_time"],
        "task_work_seconds": _read_seconds(run_dir / task / "wall_seconds.txt"),
        "identity": identity,
        "runtime_identities": {
            key: metrics[key] for key in ("artifact_digest", "tokenizer_digest")
        },
        "graph_profile": graph_profile,
        "graph_runtime": graph_runtime,
        "engine_policy": policy,
        "runtime_provenance": metrics.get("runtime_provenance"),
    }


def _stats(values, scale=1):
    return {
        "min": min(values) * scale,
        "median": statistics.median(values) * scale,
        "max": max(values) * scale,
        "mean": statistics.mean(values) * scale,
        "range": (max(values) - min(values)) * scale,
        "sample_stddev": (statistics.stdev(values) if len(values) > 1 else 0.0) * scale,
        "max_abs_deviation_from_median": max(
            abs(value - statistics.median(values)) for value in values
        )
        * scale,
    }


def _select_recall_baseline(document, accelerator):
    """Adapt the Recall schema to the shared hardware baseline selector."""
    schema = document.get("schema_version")
    if type(schema) is int and schema == 2:
        selected, name = select_hardware_baseline(document, accelerator)
    elif type(schema) is int and schema == 1:
        name = (document.get("runtime_provenance") or {}).get("accelerator")
        selected, name = select_hardware_baseline(
            {"hardware_baselines": {name: document}}, accelerator
        )
    else:
        raise ValueError("Unsupported Recall baseline schema")
    recorded = (selected.get("runtime_provenance") or {}).get("accelerator")
    if (
        not isinstance(recorded, str)
        or recorded.strip().casefold() != accelerator.strip().casefold()
    ):
        raise ValueError(f"Recall baseline does not match accelerator {accelerator!r}")
    selected["schema_version"] = 1
    return selected, name


def summarize(root, repeats, baseline_path=None):
    if repeats <= 0:
        raise ValueError("repeats must be positive")
    candidate = {
        "schema_version": 1,
        "commit": (root / "commit.txt").read_text(encoding="utf-8").strip(),
        "metric_scale": "fraction",
        "sample_selection": "pandas sample(n=1000, random_state=42) on source row IDs",
        "batch_size": 4,
        "beam_width": 128,
        "temperature": 0.6,
        "sample_count_per_task": 1000,
        "execution_groups": [["video", "ad", "label_cond", "interactive"], ["product"]],
        "graph_profile": None,
        "engine_policy": None,
        "runtime_provenance": None,
        "tasks": {},
    }
    runs = []
    for index in range(1, repeats + 1):
        run_dir = root / "runs" / f"run-{index:02d}"
        run = {
            "number": index,
            "wall_seconds": _read_seconds(run_dir / "total_wall_seconds.txt"),
            "sid_group_wall_seconds": _read_seconds(
                run_dir / "groups" / "sid2pid" / "wall_seconds.txt"
            ),
            "product_group_wall_seconds": _read_seconds(
                run_dir / "groups" / "sid2iid" / "wall_seconds.txt"
            ),
            "tasks": {task: _task_result(run_dir, task) for task in TASKS},
        }
        if index == 1:
            candidate["graph_profile"] = run["tasks"][TASKS[0]]["graph_profile"]
            candidate["engine_policy"] = run["tasks"][TASKS[0]]["engine_policy"]
            candidate["runtime_provenance"] = run["tasks"][TASKS[0]]["runtime_provenance"]
            candidate["tasks"] = {
                task: {
                    "recall@32": run["tasks"][task]["recall@32"],
                    "pid_recall@32": run["tasks"][task]["pid_recall@32"],
                    **run["tasks"][task]["identity"],
                    **run["tasks"][task]["runtime_identities"],
                }
                for task in TASKS
            }
        else:
            for task in TASKS:
                for key in IDENTITY_KEYS:
                    if run["tasks"][task]["identity"][key] != candidate["tasks"][task][key]:
                        raise ValueError(f"run {index}/{task}: input differs from run 1: {key}")
        for task in TASKS:
            if (
                run["tasks"][task]["graph_profile"] != candidate["graph_profile"]
                or run["tasks"][task]["engine_policy"] != candidate["engine_policy"]
                or run["tasks"][task]["runtime_provenance"] != candidate["runtime_provenance"]
            ):
                raise ValueError(f"run {index}/{task}: graph, engine, or runtime profile differs")
        runs.append(run)

    variability = {
        task: {
            "sid_recall32_pp": _stats([run["tasks"][task]["recall@32"] for run in runs], scale=100),
            "pid_recall32_pp": _stats(
                [run["tasks"][task]["pid_recall@32"] for run in runs], scale=100
            ),
        }
        for task in TASKS
    }
    total_times = _stats([run["wall_seconds"] for run in runs])
    failures = []
    baseline = None
    floors = None
    calibration_repeats = None
    baseline_hardware = None
    suspected_tasks = []
    if baseline_path is not None:
        baseline, baseline_hardware = _select_recall_baseline(
            read_baseline(baseline_path),
            (candidate["runtime_provenance"] or {}).get("accelerator"),
        )
        if (
            baseline.get("schema_version") != 1
            or baseline.get("batch_size") != 4
            or baseline.get("beam_width") != 128
            or baseline.get("temperature") != 0.6
            or baseline.get("sample_count_per_task") != 1000
            or baseline.get("execution_groups") != candidate["execution_groups"]
            or baseline.get("graph_profile") != candidate["graph_profile"]
            or baseline.get("engine_policy") != candidate["engine_policy"]
            or set(baseline.get("tasks", {})) != set(TASKS)
        ):
            raise ValueError("invalid B=4 1000-sample Recall baseline")
        calibration = baseline.get("calibration_sid_recall32")
        if not isinstance(calibration, dict) or set(calibration) != set(TASKS):
            raise ValueError("baseline must contain SID calibration results for every task")
        source_ci = baseline.get("source_ci", {})
        if not isinstance(source_ci, dict):
            raise ValueError("baseline source_ci must be an object")
        # Legacy baselines without provenance used ten measurements. New
        # calibrations declare their actual count; never duplicate samples.
        calibration_repeats = source_ci.get("calibration_repeats", 10)
        if type(calibration_repeats) is not int or calibration_repeats < 3:
            raise ValueError("baseline must declare at least three calibration measurements")
        floors = {}
        for task in TASKS:
            expected = baseline["tasks"][task]
            for key in IDENTITY_KEYS:
                if candidate["tasks"][task][key] != expected.get(key):
                    raise ValueError(f"{task}: baseline input differs: {key}")
            values = calibration[task]
            if (
                not isinstance(values, list)
                or len(values) != calibration_repeats
                or any(
                    not isinstance(value, (int, float))
                    or not math.isfinite(value)
                    or not 0 <= value <= 1
                    for value in values
                )
                or values[0] != expected["recall@32"]
            ):
                raise ValueError(f"{task}: invalid historical SID calibration")
            floors[task] = min(values)
            if runs[0]["tasks"][task]["recall@32"] < floors[task]:
                suspected_tasks.append(task)
        if repeats >= 3:
            for task in suspected_tasks:
                if all(run["tasks"][task]["recall@32"] < floors[task] for run in runs[:3]):
                    failures.append(
                        f"{task}: SID Recall@32 below committed baseline "
                        f"{floors[task]:.4%} in all three measurements"
                    )
    confirmation_required = bool(suspected_tasks) and repeats < 3
    result = {
        "schema_version": 1,
        "repeat_count": repeats,
        "first_run_baseline_candidate": "b4_baseline_candidate.json",
        "runs": runs,
        "total_wall_seconds": _read_seconds(root / "total_wall_seconds.txt"),
        "per_run_wall_seconds": total_times,
        "task_variability": variability,
        "baseline_file": str(baseline_path) if baseline_path is not None else None,
        "baseline_hardware": baseline_hardware,
        "baseline_sid_recall32_floors": floors,
        "baseline_calibration_repeats": calibration_repeats,
        "suspected_tasks": suspected_tasks,
        "confirmation_required": confirmation_required,
        "confirmation_runs": 3 if baseline is not None else None,
        "baseline_failures": failures,
    }
    lines = [
        f"## Beam V1 B=4 OneRec Recall@32: {repeats} "
        f"{'run' if repeats == 1 else 'runs'} × five tasks × 1000 samples",
        "",
        "Each run starts two fresh engines, uses the same fixed samples, and includes "
        "model initialization, constraint artifact construction and graph capture in "
        "its wall time. Model download and source-catalog generation happen outside "
        "these timings.",
        "",
        (
            "The candidate file records the initial measurement. No Recall floor is configured."
            if baseline_path is None
            else "The committed SID baseline is each task's minimum Recall@32 "
            f"from {calibration_repeats} calibration measurements on fixed samples. A result below "
            "it triggers two fresh confirmation runs. The gate fails only if "
            "all three measurements for the same task are below that baseline."
        ),
        "",
    ]
    if baseline is not None:
        lines.extend(
            (
                f"GPU model: {candidate['runtime_provenance']['accelerator']}. "
                f"Selected baseline: {baseline_hardware}.",
                "",
                "### Accuracy compared with the committed baseline",
                "",
                "Current values are medians across the available measurements "
                "(one measurement when there is one run). Delta = current - "
                "baseline, in percentage points. Only the SID baseline is gated; "
                "the PID baseline is a fixed reference for comparison.",
                "",
                "| Task | SID baseline | Current SID | Delta SID (pp) | "
                "PID baseline | Current PID | Delta PID (pp) |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            )
        )
        for task in TASKS:
            sid_baseline = floors[task]
            sid_current = statistics.median(run["tasks"][task]["recall@32"] for run in runs)
            pid_baseline = baseline["tasks"][task]["pid_recall@32"]
            pid_current = statistics.median(run["tasks"][task]["pid_recall@32"] for run in runs)
            lines.append(
                f"| {task} | {sid_baseline:.4%} | {sid_current:.4%} | "
                f"{(sid_current - sid_baseline) * 100:+.4f} | {pid_baseline:.4%} | "
                f"{pid_current:.4%} | {(pid_current - pid_baseline) * 100:+.4f} |"
            )
    lines.extend(
        (
            "",
            (
                "| Five-task wall s | Shared SID group s | Product group s |"
                if repeats == 1
                else "| Run | Five-task wall s | Shared SID group s | Product group s |"
            ),
            "| ---: | ---: | ---: |" if repeats == 1 else "| ---: | ---: | ---: | ---: |",
        )
    )
    for run in runs:
        if repeats == 1:
            lines.append(
                f"| {run['wall_seconds']} | {run['sid_group_wall_seconds']} | "
                f"{run['product_group_wall_seconds']} |"
            )
        else:
            lines.append(
                f"| {run['number']} | {run['wall_seconds']} | "
                f"{run['sid_group_wall_seconds']} | {run['product_group_wall_seconds']} |"
            )
    if repeats > 1:
        lines.extend(
            (
                "",
                "| Task | SID min | SID median | SID max | SID range (pp) | "
                "SID sample SD (pp) | PID range (pp) |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            )
        )
        for task in TASKS:
            sid = variability[task]["sid_recall32_pp"]
            pid = variability[task]["pid_recall32_pp"]
            lines.append(
                f"| {task} | {sid['min']:.4f}% | {sid['median']:.4f}% | "
                f"{sid['max']:.4f}% | {sid['range']:.4f} | "
                f"{sid['sample_stddev']:.4f} | {pid['range']:.4f} |"
            )
    single_baseline = baseline is not None and repeats == 1
    if single_baseline:
        lines.extend(
            (
                "",
                "### Task timing",
                "",
                "| Task | Inference s | Task work s |",
                "| --- | ---: | ---: |",
            )
        )
    else:
        lines.extend(
            ("", "| Task | Run | SID Recall@32 | PID Recall@32 | Inference s | Task work s |")
        )
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for task in TASKS:
        for run in runs:
            item = run["tasks"][task]
            if single_baseline:
                lines.append(
                    f"| {task} | {item['inference_seconds']:.1f} | {item['task_work_seconds']} |"
                )
            else:
                lines.append(
                    f"| {task} | {run['number']} | {item['recall@32']:.4%} | "
                    f"{item['pid_recall@32']:.4%} | {item['inference_seconds']:.1f} | "
                    f"{item['task_work_seconds']} |"
                )
    lines.append("")
    if repeats > 1:
        lines.append(
            f"Per-repeat wall time: min {total_times['min']:.0f} s, "
            f"median {total_times['median']:.1f} s, max {total_times['max']:.0f} s, "
            f"sample SD {total_times['sample_stddev']:.1f} s."
        )
    lines.append(
        f"Total wall time: {result['total_wall_seconds']} s."
        if repeats == 1
        else f"All {repeats} repeats wall time: {result['total_wall_seconds']} s."
    )
    if repeats > 1:
        lines.append(
            "This variation is on one fixed 1000-sample set; it does not estimate "
            "uncertainty relative to the full test sets."
        )
    if baseline_path is not None:
        status = (
            "FAILED" if failures else "pending confirmation" if confirmation_required else "passed"
        )
        lines.append(f"Baseline check: {status}.")
        if confirmation_required:
            lines.append("Confirmation needed for: " + ", ".join(suspected_tasks) + ".")
    if failures:
        lines.extend(("", *[f"- {failure}" for failure in failures]))
    return candidate, result, "\n".join(lines) + "\n", failures


def write_summary(root, repeats, baseline_path=None):
    """Persist the comparison before the caller decides whether the gate fails."""
    candidate, result, summary, failures = summarize(root, repeats, baseline_path)
    write_json(root / "b4_baseline_candidate.json", candidate)
    write_json(root / "b4_repeat_summary.json", result)
    (root / "b4_repeat_summary.md").write_text(summary, encoding="utf-8")
    print(summary, flush=True)
    if path := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(path, "a", encoding="utf-8") as stream:
            stream.write(summary)
    return result, failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--repeats", type=int, required=True)
    args = parser.parse_args()
    baseline_name = os.environ.get("V1_RECALL_BASELINE_FILE")
    baseline_path = Path(baseline_name) if baseline_name else None
    _, failures = write_summary(args.result_dir, args.repeats, baseline_path)
    if failures:
        raise SystemExit("Recall gate failed: " + "; ".join(failures))


if __name__ == "__main__":
    main()
