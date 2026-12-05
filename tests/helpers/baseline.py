# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Shared baseline-file helpers for tests."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from benchmarks.baseline import read_baseline as read_baseline
from benchmarks.baseline import select_hardware_baseline as select_hardware_baseline
from tests.helpers.paths import TESTS_DIR
from tests.helpers.result import read_json

BASELINE_DIR: Path = TESTS_DIR / "baseline"


def get_baseline_path(filename: str, *, override: str | None = None) -> Path:
    """Locate a checked-in baseline or an explicitly selected reference.

    A missing or blank override, including ``""``, selects the checked-in file.
    """
    if override:
        return Path(override).resolve()
    return (BASELINE_DIR / filename).resolve()


@dataclass(frozen=True)
class MetricRule:
    """A dot-separated metric path, allowed regression percentages and direction."""

    parameter: str
    threshold_range: tuple[float | None, float | None]
    higher_is_better: bool

    def __post_init__(self) -> None:
        if not self.parameter or any(not part for part in self.parameter.split(".")):
            raise ValueError("A metric needs a non-empty dot-separated parameter name")
        if not isinstance(self.higher_is_better, bool):
            raise ValueError("higher_is_better must be a Boolean")
        lower, upper = self.threshold_range
        if lower is None and upper is None:
            raise ValueError("A metric needs at least one threshold bound")
        for bound in (lower, upper):
            if bound is not None and (
                isinstance(bound, bool)
                or not isinstance(bound, (int, float))
                or not math.isfinite(bound)
            ):
                raise ValueError("Threshold bounds must be finite numbers or None")
        if lower is not None and upper is not None and lower > upper:
            raise ValueError("The lower threshold must not exceed the upper threshold")


def _metric(document: dict[str, Any], parameter: str, source: Path) -> float:
    value: Any = document
    for part in parameter.split("."):
        if not isinstance(value, dict) or part not in value:
            raise ValueError(f"Missing metric {parameter!r} in {source}")
        value = value[part]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"Metric {parameter!r} must be a finite number in {source}")
    return float(value)


def compare_baseline(
    baseline_path: Path,
    result_path: Path,
    rules: Sequence[MetricRule],
    *,
    rounding_tolerance: float = 1e-12,
    accelerator: str | None = None,
) -> dict[str, Any]:
    """Compare JSON metrics against inclusive ranges of regression percentages.

    Positive regression means worse performance for either metric direction.
    For example, (None, 1.0) allows at most 1% regression, with no improvement
    limit. References must be nonzero. Callers validate workload identity and
    decide whether reported failures are blocking or advisory.
    """
    if not rules or len({rule.parameter for rule in rules}) != len(rules):
        raise ValueError("Specify at least one metric, without duplicate parameter names")
    if (
        isinstance(rounding_tolerance, bool)
        or not math.isfinite(rounding_tolerance)
        or rounding_tolerance < 0
    ):
        raise ValueError("rounding_tolerance must be finite and nonnegative")
    baseline = read_baseline(baseline_path)
    if "hardware_baselines" in baseline:
        if accelerator is None:
            raise ValueError("Specify the actual accelerator model for a hardware baseline")
        baseline, _ = select_hardware_baseline(baseline, accelerator)
    result = read_json(result_path)
    rows = []
    failures = []
    for rule in rules:
        expected = _metric(baseline, rule.parameter, baseline_path)
        actual = _metric(result, rule.parameter, result_path)
        if expected == 0:
            raise ValueError(
                f"Cannot compare percentage change against zero for {rule.parameter!r}"
            )
        change = (actual / expected - 1) * 100
        if expected < 0:
            change = -change
        if not math.isfinite(change):
            raise ValueError(f"Non-finite percentage change for {rule.parameter!r}")
        regression = -change if rule.higher_is_better else change
        lower, upper = rule.threshold_range
        lower_ok = (
            lower is None
            or regression >= lower
            or math.isclose(regression, lower, rel_tol=0, abs_tol=rounding_tolerance)
        )
        upper_ok = (
            upper is None
            or regression <= upper
            or math.isclose(regression, upper, rel_tol=0, abs_tol=rounding_tolerance)
        )
        passed = lower_ok and upper_ok
        rows.append(
            {
                "parameter": rule.parameter,
                "baseline_value": expected,
                "result_value": actual,
                "change_percent": change,
                "regression_percent": regression,
                "threshold_range": [lower, upper],
                "higher_is_better": rule.higher_is_better,
                "status": "PASS" if passed else "FAIL",
            }
        )
        if not passed:
            failures.append(
                f"{rule.parameter}: regression {regression:+.2f}% outside {rule.threshold_range}"
            )
    return {"rows": rows, "failures": failures, "complete": True}
