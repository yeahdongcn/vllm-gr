# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

import runpy
import subprocess
from collections.abc import Callable
from typing import cast
from unittest.mock import patch

import pytest

from tests.helpers.paths import REPO_ROOT

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


@pytest.fixture  # type: ignore[misc]
def classify(monkeypatch: pytest.MonkeyPatch) -> Callable[[], bool]:
    monkeypatch.setenv("BUILDKITE_PULL_REQUEST", "42")
    monkeypatch.setenv("BUILDKITE_PULL_REQUEST_BASE_BRANCH", "main")
    monkeypatch.setenv("BUILDKITE_PULL_REQUEST_HEAD_COMMIT", "a" * 40)
    script = REPO_ROOT / ".buildkite/common/scripts/upload_pipeline.py"
    return cast(Callable[[], bool], runpy.run_path(str(script))["is_docs_only_pr"])


@pytest.mark.parametrize(  # type: ignore[misc]
    ("diff", "docs_only"),
    [
        (b"M\0docs/assets/logo.png\0A\0examples/README.md\0M\0mkdocs.yml\0", True),
        (b"M\0docs/guide.md\0M\0.buildkite/test-cuda-ready.yml\0", False),
        (b"M\0docs/design/runtime_patch_inventory.md\0", False),
        (b"M\0docs/design/patch_inventory.yaml\0", False),
        (b"D\0src.py\0A\0docs/guide.md\0", False),
        (b"D\0docs/guide.md\0A\0src.py\0", False),
        (b"D\0docs/old.md\0A\0docs/new.md\0", True),
        (b"", False),
        (b"M\0docs/guide.md", False),
        (b"M\0docs/guide.md\0A\0", False),
        (b"T\0docs/guide.md\0", False),
    ],
    ids=[
        "docs-only",
        "mixed-buildkite",
        "runtime-patch-inventory-markdown",
        "patch-inventory-yaml",
        "code-to-docs",
        "docs-to-code",
        "docs-rename",
        "empty",
        "missing-terminator",
        "missing-path",
        "unsupported-status",
    ],
)
def test_classify_diff(classify: Callable[[], bool], diff: bytes, docs_only: bool) -> None:
    base = "b" * 40
    outputs = [
        subprocess.CompletedProcess([], 0, stdout=stdout)
        for stdout in (b"false\n", b"", base.encode() + b"\n", diff)
    ]
    with patch("subprocess.run", side_effect=outputs) as git:
        assert classify() is docs_only

    command = git.call_args.args[0]
    assert command[:2] == ["git", "diff"]
    assert "--no-renames" in command
    assert "-z" in command
    assert command[-3:] == [base, "a" * 40, "--"]


@pytest.mark.parametrize(  # type: ignore[misc]
    ("pr", "base_branch"), [("false", "main"), ("42", "release")]
)
def test_other_builds_do_not_read_diff(
    classify: Callable[[], bool],
    monkeypatch: pytest.MonkeyPatch,
    pr: str,
    base_branch: str,
) -> None:
    monkeypatch.setenv("BUILDKITE_PULL_REQUEST", pr)
    monkeypatch.setenv("BUILDKITE_PULL_REQUEST_BASE_BRANCH", base_branch)
    with patch("subprocess.run") as git:
        assert classify() is False
        git.assert_not_called()


def test_git_failure_keeps_ci(classify: Callable[[], bool]) -> None:
    with patch("subprocess.run", side_effect=subprocess.CalledProcessError(1, "git")):
        assert classify() is False
