# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Shared result-file helpers for tests."""

from pathlib import Path
from time import time_ns

from benchmarks.baseline import read_json as read_json
from benchmarks.baseline import write_json as write_json


def get_result_path(
    output_dir: Path, model: str, feature: str, *, timestamp: int | None = None
) -> Path:
    """Name a JSON result using its model, feature and Unix nanoseconds."""
    if timestamp is None:
        timestamp = time_ns()
    return output_dir / f"result_{Path(model).name}_{feature}_{timestamp}.json"
