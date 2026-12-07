# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="misc"
"""Real-process regressions for the E2E subprocess cleanup boundary."""

import os
import signal
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path

import pytest

from tests.helpers.processes import stop_process_group

pytestmark = [
    pytest.mark.cpu_test,
    pytest.mark.l1,
    pytest.mark.skipif(sys.platform != "linux", reason="worker liveness check reads /proc"),
]


@pytest.mark.parametrize("leader_exits", [False, True])
def test_cleanup_stops_workers_after_leader_exit(tmp_path: Path, leader_exits: bool) -> None:
    worker_ready = tmp_path / "worker.pid"
    worker_code = (
        "import os, signal, sys, time; from pathlib import Path; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "Path(sys.argv[1]).write_text(str(os.getpid())); time.sleep(60)"
    )
    leader_code = (
        "import subprocess, sys, time; from pathlib import Path; "
        "subprocess.Popen([sys.executable, '-c', sys.argv[1], sys.argv[2]]); "
        "time.sleep(60) if sys.argv[3] == 'False' else None"
    )
    child = subprocess.Popen(
        [sys.executable, "-c", leader_code, worker_code, str(worker_ready), str(leader_exits)],
        start_new_session=True,
    )
    try:
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            if worker_ready.exists() and worker_ready.stat().st_size:
                break
            time.sleep(0.01)
        assert worker_ready.exists(), "worker failed to start"
        worker_pid = int(worker_ready.read_text())
        if leader_exits:
            assert child.wait(timeout=10) == 0
        stop_process_group(child, timeout=1)
        assert child.poll() is not None
        # An orphan can remain as a zombie until the host's init reaps it;
        # a zombie has already exited and cannot retain accelerator memory.
        worker_stat = Path(f"/proc/{worker_pid}/stat")
        deadline = time.monotonic() + 10
        while worker_stat.exists() and time.monotonic() < deadline:
            with suppress(FileNotFoundError):
                if worker_stat.read_text().rsplit(")", 1)[1].split()[0] == "Z":
                    break
            time.sleep(0.01)
        else:
            assert not worker_stat.exists(), "worker survived process-group cleanup"
        stop_process_group(child, timeout=1)
    finally:
        with suppress(ProcessLookupError):
            os.killpg(child.pid, signal.SIGKILL)
        child.wait()


def test_cleanup_escalates_when_leader_ignores_sigterm(tmp_path: Path) -> None:
    ready = tmp_path / "leader.ready"
    code = (
        "import signal, sys, time; from pathlib import Path; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "Path(sys.argv[1]).touch(); time.sleep(60)"
    )
    child = subprocess.Popen([sys.executable, "-c", code, str(ready)], start_new_session=True)
    try:
        deadline = time.monotonic() + 10
        while not ready.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert ready.exists(), "leader failed to start"
        stop_process_group(child, timeout=0.1)
        assert child.returncode == -signal.SIGKILL
    finally:
        with suppress(ProcessLookupError):
            os.killpg(child.pid, signal.SIGKILL)
        child.wait()
