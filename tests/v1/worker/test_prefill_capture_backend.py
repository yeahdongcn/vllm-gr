# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Exercise V1 Prefill capture through the CUDA and MUSA graph adapters."""

from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import pytest
import torch
from vllm.distributed.device_communicators import pynccl_allocator

from tests.helpers.gr_config import engine_config
from vllm_gr.v1.forward_context import in_fresh_prefill_capture
from vllm_gr.v1.worker.cuda.v1.gpu_prefill_graph_runner import GPUPrefillGraphRunner
from vllm_gr.v1.worker.musa.prefill_graph_runner import MUSAPrefillGraphRunner
from vllm_gr.v1.worker.prefill_graph_common import BasePrefillGraphRunner

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


@pytest.mark.parametrize(  # type: ignore[misc]
    ("runner_cls", "backend_name", "graph_name"),
    [
        (GPUPrefillGraphRunner, "cuda", "CUDAGraph"),
        (MUSAPrefillGraphRunner, "musa", "MUSAGraph"),
    ],
)
@pytest.mark.parametrize(  # type: ignore[misc]
    "error_message",
    [None, "operation not permitted when stream is capturing", "illegal memory access"],
    ids=["success", "unsupported", "fatal"],
)
def test_capture_uses_vendor_graph_stream_and_pool(
    monkeypatch: pytest.MonkeyPatch,
    runner_cls: type[BasePrefillGraphRunner],
    backend_name: str,
    graph_name: str,
    error_message: str | None,
) -> None:
    worker_stream = object()
    graph = object()
    pool = (1, 2)
    fallback_pool = (3, 4)
    # Exercise the communicator's fallback pool as well as a native pool.
    native_pool = pool if backend_name == "cuda" else None
    calls: list[str] = []

    @contextmanager
    def capture(
        actual_graph: object, *, pool: tuple[int, int] | None, stream: object
    ) -> Iterator[None]:
        assert actual_graph is graph
        assert pool == native_pool
        assert stream is worker_stream
        assert in_fresh_prefill_capture()
        calls.append("capture")
        if error_message is not None:
            raise RuntimeError(error_message)
        yield

    fake_backend = SimpleNamespace(
        **{graph_name: lambda: graph},
        graph=capture,
        current_stream=lambda: worker_stream,
        is_available=lambda: True,
    )
    monkeypatch.setattr(torch, backend_name, fake_backend, raising=False)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: calls.append("sync"))
    monkeypatch.setattr(
        "vllm_gr.platforms.get_vendor_platform",
        lambda: SimpleNamespace(
            get_global_graph_pool=lambda: native_pool,
            graph_pool_handle=lambda: fallback_pool,
        ),
    )

    def set_graph_pool_id(value: tuple[int, int]) -> None:
        assert value == (pool if backend_name == "cuda" else fallback_pool)
        calls.append("pool")

    monkeypatch.setattr(pynccl_allocator, "set_graph_pool_id", set_graph_pool_id)
    monkeypatch.setattr("vllm.forward_context.set_forward_context", lambda *a, **kw: nullcontext())
    runner = SimpleNamespace(
        device=torch.device("cpu"),
        vllm_config=engine_config(prefill_graph_enabled=True),
        model=lambda **kwargs: calls.append("model"),
        _build_attention_metadata=lambda **kwargs: (SimpleNamespace(), None),
    )
    prefill = runner_cls(runner, buckets=[1])

    if error_message == "illegal memory access":
        with pytest.raises(RuntimeError, match=error_message):
            prefill.capture_graphs(runner)
    else:
        prefill.capture_graphs(runner)

    assert calls[:5] == ["pool", "model", "model", "sync", "capture"]
    assert not in_fresh_prefill_capture()
    assert prefill.has_captured_graph(1) is (error_message is None)
    if error_message is None:
        assert calls[5:] == ["model", "sync"]
        assert prefill.buffers[1].captured_graphs[1] is graph
    elif error_message == "illegal memory access":
        assert calls[5:] == []
    else:
        assert calls[5:] == ["sync"]
