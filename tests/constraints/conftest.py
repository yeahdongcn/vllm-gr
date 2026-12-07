# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Device availability gates for the constraint-table tests."""

from __future__ import annotations

import pytest

from tests.helpers.cuda_graph_pool import isolate_cuda_graph_pool  # noqa: F401
from tests.helpers.npu import require_npu


@pytest.fixture  # type: ignore[misc]
def require_npu_constrained_topk() -> None:
    """Skip the test unless the real Ascend constrained TopK operator can run.

    The check runs at setup time so that host-side cases in a mixed module
    are collected and run on machines without an Ascend device.
    """
    require_npu()
    from vllm_gr.ops.npu.rec_constrained_topk import is_available

    if not is_available():
        pytest.skip("real NPU rec_constrained_topk is unavailable")
