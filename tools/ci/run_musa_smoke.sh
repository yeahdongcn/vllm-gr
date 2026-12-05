#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
set -euo pipefail

if [[ $# != 2 || "$1" != *.whl || ! -f "$1" ]]; then
    echo "Usage: $0 <musa-wheel> <new-artifact-directory>" >&2
    exit 2
fi
if [[ -z ${ONEREC_MODEL:-} || ! -r "$ONEREC_MODEL/config.json" ]]; then
    echo "Set ONEREC_MODEL to the local pinned OneRec-1.7B snapshot" >&2
    exit 2
fi

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
wheel=$(realpath -- "$1")
mkdir -- "$2"
artifacts=$(cd -- "$2" && pwd -P)
ONEREC_MODEL=$(cd -- "$ONEREC_MODEL" && pwd -P)
export ONEREC_MODEL HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

workdir=$(mktemp -d)
trap 'rm -r -- "$workdir"' EXIT
cd -- "$workdir"
sha256sum -- "$wheel" | tee "$artifacts/wheel.sha256"
python -m pip install --no-index --no-deps --force-reinstall "$wheel" \
    2>&1 | tee "$artifacts/install.log"
python - <<'PYTHON' 2>&1 | tee "$artifacts/runtime.log"
from importlib.metadata import PackageNotFoundError, distribution, version
from importlib.util import find_spec
import os
from pathlib import Path

installed = distribution("vllm-gr").locate_file("vllm_gr/__init__.py").resolve()
spec = find_spec("vllm_gr")
if not spec or not spec.origin or Path(spec.origin).resolve() != installed:
    raise SystemExit("The smoke must import vllm_gr from the installed wheel")

import torchada  # noqa: F401
import torch

print(f"vllm_gr import {installed}")
print(f"OneRec model {os.environ['ONEREC_MODEL']}")
for package in ("vllm-gr", "vllm", "torch", "torch-musa", "torchada", "mate", "flash-attn-3"):
    try:
        print(f"{package} {version(package)}")
    except PackageNotFoundError:
        print(f"{package} unavailable")
print("MUSA runtime", torch.version.musa)
print("MUSA devices", [torch.musa.get_device_name(i) for i in range(torch.musa.device_count())])
PYTHON

smoke=$repo/examples/online_serving/beam_search/musa_smoke.sh
status=0
for mode in full-vocabulary catalog; do
    result=0
    ONEREC_SMOKE_ARTIFACTS="$artifacts/$mode" bash "$smoke" "$mode" --atomic-batch \
        2>&1 | tee "$artifacts/$mode.log" || result=$?
    if (( status == 0 )); then
        status=$result
    fi
done
exit "$status"
