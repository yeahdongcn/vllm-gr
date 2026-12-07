# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Check benchmark entry points in the Buildkite pipelines."""

import pytest
import yaml

from tests.helpers.paths import REPO_ROOT

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def test_buildkite_ready_runs_migrated_benchmarks() -> None:
    ready = yaml.safe_load((REPO_ROOT / ".buildkite/test-cuda-ready.yml").read_text())
    jobs = {step["key"]: step for step in ready["steps"] if "key" in step}
    assert "beam-v1-performance" in jobs
    assert "decode-benchmark" in jobs
    assert "test_beam_v1_performance.py" in jobs["beam-v1-performance"]["command"]
    assert "[compare]" not in jobs["beam-v1-performance"]["command"]
    assert "find-beam" not in jobs["beam-v1-performance"]["command"]
    merge = yaml.safe_load((REPO_ROOT / ".buildkite/test-cuda-merge.yml").read_text())
    assert "tests/e2e/test_beam_v1_performance.py" not in yaml.safe_dump(merge)
