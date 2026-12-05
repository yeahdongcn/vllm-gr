# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Dataset helpers for tests."""

import os
from pathlib import Path


def download_datasets() -> Path:
    """Return the local or cached OpenOneRec benchmark_data directory."""
    if dataset := os.environ.get("VLLM_GR_ONEREC_DATASET_DIR"):
        benchmark_data = Path(dataset).resolve() / "benchmark_data"
    else:
        from huggingface_hub import snapshot_download

        snapshot = snapshot_download(
            "OpenOneRec/OpenOneRec-RecIF", repo_type="dataset", allow_patterns="benchmark_data/*"
        )
        benchmark_data = Path(snapshot) / "benchmark_data"

    assert benchmark_data.is_dir(), (
        f"OpenOneRec benchmark_data directory not found: {benchmark_data}"
    )
    return benchmark_data
