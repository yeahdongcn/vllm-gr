# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Context resources follow the selected implementation, including on host tensors."""

from types import SimpleNamespace
from typing import Any

import pytest
import torch

from vllm_gr.config import GRConfig
from vllm_gr.platforms.ascend.decode import create_beam_context as create_ascend_context
from vllm_gr.v1.attention.backends.ascend.context import AscendBeamAttentionContext
from vllm_gr.v1.attention.backends.cuda.context import CudaBeamAttentionContext
from vllm_gr.v1.beam.attention_context import BeamAttentionContext
from vllm_gr.v1.worker.gr_context import (
    _create_beam_context,
    get_beam_graph_runtime_stats,
)

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def runner(mode: str = "cascade") -> SimpleNamespace:
    return SimpleNamespace(
        device=torch.device("cpu"),
        model_config=SimpleNamespace(
            get_num_kv_heads=lambda parallel: 2,
            get_head_size=lambda: 64,
            get_num_layers=lambda parallel: 2,
            dtype=torch.float16,
        ),
        parallel_config=SimpleNamespace(),
        vllm_config=SimpleNamespace(additional_config={}, _gr_npu_decode_execution=mode),
    )


def test_shared_context_allocates_no_backend_specific_resources() -> None:
    context = _create_beam_context(
        runner(), GRConfig(beam_max_width=4), context_cls=BeamAttentionContext
    )
    assert context.pool_key_ptrs is None
    assert context.pool_value_ptrs is None
    assert not context.enable_short_suffix_attention
    assert not hasattr(context, "decode_step_1based_buf")
    assert not hasattr(context, "xllm_block_table_buf")


def test_cuda_context_owns_stable_all_layer_pointer_tables() -> None:
    # CPU tensors exercise resource ownership without requiring a CUDA kernel.
    context = _create_beam_context(
        runner(), GRConfig(beam_max_width=4), context_cls=CudaBeamAttentionContext
    )
    for table, name in (
        (context.pool_key_ptrs, "unshared_key"),
        (context.pool_value_ptrs, "unshared_value"),
    ):
        assert table.dtype == torch.int64
        assert table.tolist() == [getattr(pool, name).data_ptr() for pool in context.pools]
        ptr = table.data_ptr()
        context.decision.reset()
        assert table.data_ptr() == ptr
    assert not hasattr(context, "xllm_block_table_buf")


@pytest.mark.parametrize("mode", ["cascade", "xllm"])  # type: ignore[misc]
def test_ascend_factory_owns_decode_mode_and_fixed_buffers(mode: str) -> None:
    context = create_ascend_context(runner(mode), GRConfig(beam_max_width=4), max_batch=2)
    assert isinstance(context, AscendBeamAttentionContext)
    assert context.decode_mode == mode
    assert not context.enable_short_suffix_attention
    assert context.pool_key_ptrs is None
    pointers = (context.decode_step_1based_buf.data_ptr(), context.xllm_block_table_buf.data_ptr())
    context.decode_step_1based_buf.fill_(3)
    context.xllm_block_table_buf.copy_(torch.tensor([1, 0], dtype=torch.int32))
    assert context.decode_step_1based_buf.tolist() == [3]
    assert context.xllm_block_table_buf.tolist() == [1, 0]
    assert pointers == (
        context.decode_step_1based_buf.data_ptr(),
        context.xllm_block_table_buf.data_ptr(),
    )


def test_third_context_receives_geometry_and_owns_policy_on_the_same_device() -> None:
    token = object()

    class VendorContext(BeamAttentionContext):  # type: ignore[misc]
        def __init__(self, *, implementation: object, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            assert implementation is token
            self.enable_short_suffix_attention = True
            self.vendor_scratch = torch.zeros(self.max_batch, device=self.device)

    context = _create_beam_context(
        runner(),
        GRConfig(beam_max_width=4, beam_max_decode_steps=7),
        max_batch=3,
        context_cls=VendorContext,
        implementation=token,
    )
    assert type(context) is VendorContext
    assert context.enable_short_suffix_attention
    assert context.vendor_scratch.shape == (3,)
    assert context.pools[0].unshared_key.shape == (3, 4, 2, 7, 64)
    assert len(context.pools) == 2


def test_graph_diagnostics_delegate_to_the_runner_without_device_selection() -> None:
    instance = runner()
    instance.gr_graph_runtime_stats = lambda: {"vendor_replays": 7}
    stats = get_beam_graph_runtime_stats(SimpleNamespace(model_runner=instance))
    assert stats["vendor_replays"] == 7


def test_ascend_diagnostics_keep_existing_report_fields() -> None:
    from vllm_gr.v1.worker.npu.npu_model_runner_patch import graph_runtime_stats

    instance = runner()
    instance._gr_npu_beam_graph_shapes = {(2, 4), (1, 4)}
    instance._beam_graph_fallback_count = 2
    instance._beam_graph_fallback_reasons = {"unsupported_shape": 2}
    instance.gr_graph_runtime_stats = lambda: graph_runtime_stats(instance)
    stats = get_beam_graph_runtime_stats(SimpleNamespace(model_runner=instance))
    assert stats["captured_shapes"] == [(1, 4), (2, 4)]
    assert stats["fallbacks"] == 2
    assert stats["fallback_reasons"] == {"unsupported_shape": 2}
