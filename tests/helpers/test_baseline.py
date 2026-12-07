# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Check metric directions, percentage ranges and invalid comparison inputs."""

import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from tests.helpers import baseline as baseline_helpers
from tests.helpers.baseline import (
    MetricRule,
    compare_baseline,
    get_baseline_path,
    select_hardware_baseline,
)

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def files(root: Path, baseline: dict[str, Any], result: dict[str, Any]) -> tuple[Path, Path]:
    paths = root / "baseline.json", root / "result.json"
    for path, value in zip(paths, (baseline, result), strict=True):
        # Invalid-input cases deliberately serialize non-finite numeric values.
        path.write_text(json.dumps(value), encoding="utf-8")
    return paths


def test_blank_baseline_override_uses_the_checked_in_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(baseline_helpers, "BASELINE_DIR", tmp_path)
    checked_in = tmp_path / "beam_v1_performance.json"
    checked_in.write_text("{}\n", encoding="utf-8")
    assert get_baseline_path("beam_v1_performance.json") == checked_in.resolve()
    assert get_baseline_path("beam_v1_performance.json", override=None) == checked_in.resolve()
    assert get_baseline_path("beam_v1_performance.json", override="") == checked_in.resolve()
    custom = tmp_path / "custom.json"
    assert get_baseline_path("beam_v1_performance.json", override=str(custom)) == custom.resolve()


def test_hardware_baseline_merges_shared_fields_without_mutating_inputs() -> None:
    baseline = {
        "metrics": {"latency": {"p50": 100, "p90": 120}, "throughput": 200},
        "hardware_baselines": {
            "NVIDIA A100": {"metrics": {"latency": {"p50": 50}}},
            "NVIDIA L4": {"metrics": {"latency": {"p50": 90}}},
        },
    }
    original = deepcopy(baseline)
    selected, model = select_hardware_baseline(baseline, " nvidia l4 ")
    assert model == "NVIDIA L4"
    assert selected == {"metrics": {"latency": {"p50": 90, "p90": 120}, "throughput": 200}}
    selected["metrics"]["latency"]["p90"] = 999
    assert baseline == original


@pytest.mark.parametrize("allow_default", [False, True])  # type: ignore[misc]
def test_hardware_baseline_defaults_require_explicit_opt_in(allow_default: bool) -> None:
    baseline = {"value": 100, "hardware_baselines": {"NVIDIA L4": {"value": 90}}}
    if allow_default:
        selected, model = select_hardware_baseline(baseline, "NVIDIA H200", allow_default=True)
        assert selected == {"value": 100} and model is None
    else:
        with pytest.raises(ValueError, match="No baseline for accelerator.*NVIDIA H200"):
            select_hardware_baseline(baseline, "NVIDIA H200")
    with pytest.raises(ValueError, match="actual accelerator model"):
        select_hardware_baseline(baseline, "", allow_default=allow_default)


@pytest.mark.parametrize("models", [["NVIDIA L4", " nvidia l4 "], [""], [None]])  # type: ignore[misc]
def test_hardware_baseline_rejects_ambiguous_or_invalid_model_names(models: list[Any]) -> None:
    baseline: dict[str, Any] = {"hardware_baselines": dict.fromkeys(models, {})}
    with pytest.raises(ValueError, match="invalid or duplicate accelerator models"):
        select_hardware_baseline(baseline, "NVIDIA L4")


def test_metric_comparison_uses_the_selected_hardware_reference(tmp_path: Path) -> None:
    paths = files(
        tmp_path,
        {"hardware_baselines": {"NVIDIA A100": {"value": 90}, "NVIDIA L4": {"value": 100}}},
        {"value": 101},
    )
    rule = [MetricRule("value", (None, 1), False)]
    report = compare_baseline(*paths, rule, accelerator="NVIDIA L4")
    assert not report["failures"]
    assert report["rows"][0]["baseline_value"] == 100
    assert compare_baseline(*paths, rule, accelerator="NVIDIA A100")["failures"]
    with pytest.raises(ValueError, match="actual accelerator model"):
        compare_baseline(*paths, rule)


@pytest.mark.parametrize(  # type: ignore[misc]
    ("actual", "higher_is_better", "passed"),
    [
        (101, False, True),
        (101.01, False, False),
        (99, True, True),
        (98.99, True, False),
        (80, False, True),
        (120, True, True),
    ],
)
def test_metric_direction_and_one_percent_boundary(
    tmp_path: Path, actual: float, higher_is_better: bool, passed: bool
) -> None:
    paths = files(tmp_path, {"value": 100}, {"value": actual})
    report = compare_baseline(
        paths[0], paths[1], [MetricRule("value", (None, 1), higher_is_better)]
    )
    assert report["complete"]
    assert (not report["failures"]) is passed
    assert report["rows"][0]["status"] == ("PASS" if passed else "FAIL")


@pytest.mark.parametrize(  # type: ignore[misc]
    ("actual", "passed"), [(98, False), (99, True), (101, True), (102, False)]
)
def test_both_range_bounds_are_inclusive(tmp_path: Path, actual: float, passed: bool) -> None:
    paths = files(tmp_path, {"value": 100}, {"value": actual})
    report = compare_baseline(paths[0], paths[1], [MetricRule("value", (-1, 1), False)])
    assert (not report["failures"]) is passed


def test_nested_metrics_keep_independent_thresholds_and_directions(tmp_path: Path) -> None:
    paths = files(
        tmp_path,
        {"metrics": {"throughput": 200, "latency": {"p90": 100}}},
        {"metrics": {"throughput": 198, "latency": {"p90": 102}}},
    )
    report = compare_baseline(
        paths[0],
        paths[1],
        [
            MetricRule("metrics.throughput", (None, 2), True),
            MetricRule("metrics.latency.p90", (None, 1), False),
        ],
    )
    assert [row["status"] for row in report["rows"]] == ["PASS", "FAIL"]
    assert len(report["failures"]) == 1
    assert "metrics.latency.p90" in report["failures"][0]


@pytest.mark.parametrize(("actual", "higher_is_better"), [(-99, True), (-101, False)])  # type: ignore[misc]
def test_negative_reference_preserves_metric_direction(
    tmp_path: Path, actual: float, higher_is_better: bool
) -> None:
    paths = files(tmp_path, {"value": -100}, {"value": actual})
    report = compare_baseline(
        paths[0], paths[1], [MetricRule("value", (None, 0), higher_is_better)]
    )
    assert not report["failures"]
    assert report["rows"][0]["regression_percent"] < 0


@pytest.mark.parametrize(  # type: ignore[misc]
    "invalid",
    ["missing-baseline", "missing-result", "boolean", "string", "nan", "infinity", "zero"],
)
def test_missing_or_invalid_metrics_cannot_pass(tmp_path: Path, invalid: str) -> None:
    baseline: dict[str, Any] = {"value": 100}
    result: dict[str, Any] = {"value": 100}
    if invalid == "missing-baseline":
        del baseline["value"]
    elif invalid == "missing-result":
        del result["value"]
    elif invalid == "zero":
        baseline["value"] = 0
    else:
        result["value"] = {
            "boolean": True,
            "string": "100",
            "nan": float("nan"),
            "infinity": float("inf"),
        }[invalid]
    paths = files(tmp_path, baseline, result)
    with pytest.raises(ValueError):
        compare_baseline(paths[0], paths[1], [MetricRule("value", (None, 1), False)])


@pytest.mark.parametrize(  # type: ignore[misc]
    "bounds", [(1, -1), (None, None), (float("nan"), 1), (None, float("inf"))]
)
def test_invalid_threshold_ranges_are_rejected(bounds: tuple[float | None, float | None]) -> None:
    with pytest.raises(ValueError):
        MetricRule("value", bounds, False)


@pytest.mark.parametrize("duplicate", [False, True])  # type: ignore[misc]
def test_empty_or_duplicate_metric_selection_cannot_pass(tmp_path: Path, duplicate: bool) -> None:
    paths = files(tmp_path, {"value": 100}, {"value": 100})
    rules = [MetricRule("value", (None, 1), False)] * 2 if duplicate else []
    with pytest.raises(ValueError, match="at least one metric"):
        compare_baseline(paths[0], paths[1], rules)
