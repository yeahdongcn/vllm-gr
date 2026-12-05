# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Cleanup for test subprocesses started in a new session."""

import os
import signal
import subprocess
from contextlib import suppress


def stop_process_group(child: subprocess.Popen[bytes], *, timeout: float = 30) -> None:
    """Terminate a session leader and its workers, including orphaned workers.

    The caller must have started ``child`` with ``start_new_session=True``.
    Workers may remain after the leader exits, so always signal the group.
    """
    with suppress(ProcessLookupError):
        os.killpg(child.pid, signal.SIGTERM)
    try:
        child.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        pass
    finally:
        # A successful wait only reaps the leader. Kill any remaining workers
        # even when it exited before cleanup or before the grace period ended.
        with suppress(ProcessLookupError):
            os.killpg(child.pid, signal.SIGKILL)
        child.wait()
