# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Fixtures shared by the directories that capture CUDA graphs in tests."""

from __future__ import annotations

import gc
from collections.abc import Iterator

import pytest


@pytest.fixture(autouse=True)  # type: ignore[misc]
def isolate_cuda_graph_pool(request: pytest.FixtureRequest) -> Iterator[None]:
    """Isolate GPU tests from retired pools and deferred graph destruction."""
    if request.node.get_closest_marker("gpu_test") is None:
        yield
        return
    from vllm.platforms import current_platform

    if current_platform.device_type != "cuda":
        yield
        return
    # An automatic cyclic GC inside capture can destroy a previous graph and
    # invalidate the active capture. Collection can resume between tests.
    gc_was_enabled = gc.isenabled()
    gc.disable()
    # vLLM caches the handle at class scope. A previous test may destroy its
    # last graph while an output allocation remains alive; reusing that pool
    # in a later test then trips PyTorch's allocator assertion.
    platform_type = type(current_platform)
    platform_type._global_graph_pool = None
    try:
        yield
    finally:
        # Do not restore a previous handle: its last graph may be gone.
        platform_type._global_graph_pool = None
        if gc_was_enabled:
            gc.enable()
        else:
            gc.disable()
