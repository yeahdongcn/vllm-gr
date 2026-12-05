# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="misc"
"""Exercise the process bootstrap and session transport through public entry points."""

import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

from tests.helpers.entrypoint_drivers import check_grpc, check_http, check_offline
from tests.helpers.paths import REPO_ROOT
from tests.helpers.processes import stop_process_group


@pytest.mark.slow
@pytest.mark.model_test
@pytest.mark.timeout(420)
@pytest.mark.parametrize("entrypoint", ["offline", "http", "grpc"])
def test_engine_entrypoint_startup(tmp_path: Path, entrypoint: str) -> None:
    import torch

    from examples.online_serving.grpc.prepare_model import prepare_model

    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if entrypoint == "grpc":
        pytest.importorskip("smg_grpc_servicer", reason="install vllm-gr[grpc]")

    model, config = prepare_model(tmp_path)
    env = dict(
        os.environ,
        VLLM_USE_V2_MODEL_RUNNER="0",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
        HF_HUB_OFFLINE="1",
        PYTHONPATH=os.pathsep.join([str(REPO_ROOT), os.environ.get("PYTHONPATH", "")]),
    )
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    address = f"127.0.0.1:{port}"
    if entrypoint == "offline":
        cmd = [sys.executable, __file__, str(model), str(config)]
    else:
        cmd = [
            sys.executable,
            "-m",
            "vllm_gr.entrypoints.cli.main",
            "serve",
            str(model),
            "--gr",
            "--config",
            str(config),
            "--dtype",
            "float16",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--async-scheduling",
            "--no-enable-chunked-prefill",
            "--no-enable-prefix-caching",
            "--max-model-len",
            "64",
            "--max-num-batched-tokens",
            "128",
            "--max-num-seqs",
            "16",
            "--gpu-memory-utilization",
            "0.1",
            "--enforce-eager",
        ]
        if entrypoint == "grpc":
            cmd.append("--grpc")

    log = tmp_path / "engine.log"
    with log.open("w") as stream:
        child = subprocess.Popen(
            cmd,
            cwd=REPO_ROOT,
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            if entrypoint == "offline":
                assert child.wait(timeout=300) == 0, log.read_text()[-8000:]
                return
            deadline = time.monotonic() + 240
            while time.monotonic() < deadline:
                assert child.poll() is None, log.read_text()[-8000:]
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=1):
                        break
                except OSError:
                    time.sleep(0.2)
            else:
                pytest.fail(f"Server startup timed out: {log.read_text()[-8000:]}")
            if entrypoint == "http":
                check_http(address, model)
            else:
                check_grpc(address)
        finally:
            stop_process_group(child)


if __name__ == "__main__":
    check_offline(*sys.argv[1:])
