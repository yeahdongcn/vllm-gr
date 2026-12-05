# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

import hashlib
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from tests.helpers.paths import REPO_ROOT

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


@pytest.mark.parametrize(("full_status", "catalog_status"), [(0, 0), (0, 7), (5, 7)])
def test_musa_smoke_runner_preserves_artifacts_and_exit_status(
    tmp_path: Path, full_status: int, catalog_status: int
) -> None:
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    model = checkout / "model folder"
    model.mkdir()
    (model / "config.json").write_text("{}")
    wheel = checkout / "wheel file.whl"
    wheel.write_bytes(b"wheel")

    runner = checkout / "tools/ci/run_musa_smoke.sh"
    runner.parent.mkdir(parents=True)
    shutil.copyfile(REPO_ROOT / "tools/ci/run_musa_smoke.sh", runner)
    smoke = checkout / "examples/online_serving/beam_search/musa_smoke.sh"
    smoke.parent.mkdir(parents=True)
    smoke.write_text(
        """set -eu
        [[ "$PWD" != "$CHECKOUT" ]] && [[ -r "$ONEREC_MODEL/config.json" ]]
        [[ "$HF_HUB_OFFLINE:$TRANSFORMERS_OFFLINE" == 1:1 ]]
        [[ "$2" == --atomic-batch ]]
        mkdir "$ONEREC_SMOKE_ARTIFACTS"
        echo "$1" > "$ONEREC_SMOKE_ARTIFACTS/server.log"
        echo "ran $1"
        if [[ "$1" == catalog ]]; then exit "$CATALOG_STATUS"; fi
        exit "$FULL_STATUS"
        """
    )
    python = tmp_path / "python"
    python.write_text(
        """#!/usr/bin/env bash
        set -eu
        if [[ "$1" == "-" ]]; then
            cat >/dev/null
            echo runtime-probe
        else
            [[ "$*" == "-m pip install --no-index --no-deps --force-reinstall $CHECKOUT/wheel file.whl" ]]
            echo installed-wheel
        fi
        """
    )
    python.chmod(0o755)

    completed = subprocess.run(
        ["bash", str(runner), wheel.name, "artifacts"],
        cwd=checkout,
        env={
            **os.environ,
            "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
            "ONEREC_MODEL": model.name,
            "CHECKOUT": str(checkout),
            "CATALOG_STATUS": str(catalog_status),
            "FULL_STATUS": str(full_status),
        },
        check=False,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert completed.returncode == (full_status or catalog_status), completed.stderr
    assert completed.stdout.splitlines()[1:] == [
        "installed-wheel",
        "runtime-probe",
        "ran full-vocabulary",
        "ran catalog",
    ]
    artifacts = checkout / "artifacts"
    sha = hashlib.sha256(wheel.read_bytes()).hexdigest()
    assert (artifacts / "wheel.sha256").read_text() == f"{sha}  {wheel}\n"
    assert (artifacts / "install.log").read_text() == "installed-wheel\n"
    assert (artifacts / "runtime.log").read_text() == "runtime-probe\n"
    for mode in ("full-vocabulary", "catalog"):
        assert (artifacts / f"{mode}.log").read_text() == f"ran {mode}\n"
        assert (artifacts / mode / "server.log").read_text() == f"{mode}\n"
