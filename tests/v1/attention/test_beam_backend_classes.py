# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Concrete attention families coexist without process-wide layout flags."""

import subprocess
import sys
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, create_autospec

import pytest
import torch
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.platforms.interface import DeviceCapability
from vllm.v1.attention.backend import CommonAttentionMetadata, MultipleOf
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.kv_cache_interface import FullAttentionSpec
from vllm.v1.worker.utils import AttentionGroup

from vllm_gr.config import GRAttentionBackend, GRConfig
from vllm_gr.platforms.interface import GRPlatform
from vllm_gr.v1.attention.backends.ascend.beam_attn import (
    AscendBeamAttentionBackend,
    AscendBeamAttentionImpl,
)
from vllm_gr.v1.attention.backends.ascend.metadata import (
    AscendBeamAttentionMetadata,
    AscendBeamAttentionMetadataBuilder,
)
from vllm_gr.v1.attention.backends.beam_attn import (
    BeamAttentionBackend,
    BeamAttentionImpl,
)
from vllm_gr.v1.attention.backends.beam_attn_metadata import (
    BeamAttentionMetadata,
    BeamAttentionMetadataBuilder,
)
from vllm_gr.v1.attention.backends.cuda.beam_attn import (
    CudaBeamAttentionBackend,
    CudaBeamAttentionImpl,
)
from vllm_gr.v1.attention.backends.cuda.metadata import (
    CudaBeamAttentionMetadata,
    CudaBeamAttentionMetadataBuilder,
)

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


@pytest.mark.parametrize(  # type: ignore[misc]
    "backend,impl,builder",
    [
        (CudaBeamAttentionBackend, CudaBeamAttentionImpl, CudaBeamAttentionMetadataBuilder),
        (AscendBeamAttentionBackend, AscendBeamAttentionImpl, AscendBeamAttentionMetadataBuilder),
    ],
)
def test_backend_supplies_matching_classes(backend: Any, impl: Any, builder: Any) -> None:
    assert backend.get_impl_cls() is impl
    assert backend.get_builder_cls() is builder
    assert issubclass(impl, BeamAttentionImpl)
    assert issubclass(builder, BeamAttentionMetadataBuilder)


def test_layout_and_capabilities_are_per_class() -> None:
    cuda = object.__new__(CudaBeamAttentionImpl)
    cuda.head_size = 8
    ascend = object.__new__(AscendBeamAttentionImpl)
    key = torch.arange(2 * 16 * 2 * 8).reshape(2, 16, 2, 8)
    value = key + 1024
    cuda_cache = torch.cat((key, value), dim=-1).transpose(1, 2)
    ascend_cache = torch.stack((key, value))
    # Interleave both implementations in one process, preserving cache views.
    for impl, cache in [(cuda, cuda_cache), (ascend, ascend_cache), (cuda, cuda_cache)]:
        k, v = impl._kv_cache_views(cache)
        torch.testing.assert_close(k, key)
        torch.testing.assert_close(v, value)
        assert k.untyped_storage().data_ptr() == cache.untyped_storage().data_ptr()
        assert v.untyped_storage().data_ptr() == cache.untyped_storage().data_ptr()
    assert CudaBeamAttentionBackend.supports_batch_invariance()
    assert not AscendBeamAttentionBackend.supports_batch_invariance()
    assert not AscendBeamAttentionBackend.supports_kv_cache_dtype("fp8")
    assert not AscendBeamAttentionBackend.supports_sink()
    assert hasattr(ascend, "update_graph_params")
    assert not hasattr(cuda, "update_graph_params")


def test_plugin_can_choose_its_own_attention_family() -> None:
    class PluginImpl(BeamAttentionImpl):  # type: ignore[misc]
        pass

    class PluginBuilder(BeamAttentionMetadataBuilder):  # type: ignore[misc]
        pass

    class PluginBackend(BeamAttentionBackend):  # type: ignore[misc]
        @staticmethod
        def get_impl_cls() -> type[BeamAttentionImpl]:
            return PluginImpl

        @staticmethod
        def get_builder_cls() -> type[BeamAttentionMetadataBuilder]:
            return PluginBuilder

    class PluginPlatform(GRPlatform):  # type: ignore[misc]
        beam_attention_backend_cls = "vendor_plugin.attention.PluginBackend"

    config = VllmConfig()
    GRConfig(attention_backend=GRAttentionBackend.CUSTOM).write_to_vllm_config(config)
    with set_current_vllm_config(config):
        assert PluginPlatform.get_attn_backend_cls(AttentionBackendEnum.CUSTOM, object()) == (
            "vendor_plugin.attention.PluginBackend"
        )
    impl = object.__new__(PluginBackend.get_impl_cls())
    key, value = torch.zeros(2, 1, 8), torch.ones(2, 1, 8)
    assert impl._kv_cache_views((key, value)) == (key, value)
    assert PluginBackend.get_builder_cls() is PluginBuilder
    # The default family does not acquire CUDA/Ascend policies by host identity.
    assert not PluginBuilder.device_seqlens
    assert not PluginBuilder.non_blocking_uploads
    assert not PluginBuilder.slice_identity_block_rows


def test_contiguous_kv_policy_recognizes_real_ascend_implementation() -> None:
    from vllm.v1.attention.backend import AttentionType

    from vllm_gr.v1.attention.backends.ascend import beam_attn
    from vllm_gr.v1.worker.npu.kv_layout_patch import _plain_beam_impl

    class ExtendedAscendImpl(AscendBeamAttentionImpl):  # type: ignore[misc]
        pass

    for impl_cls, expected in (
        (AscendBeamAttentionImpl, True),
        (CudaBeamAttentionImpl, False),
        (ExtendedAscendImpl, False),
    ):
        impl = object.__new__(impl_cls)
        impl.__dict__.update(
            attn_type=AttentionType.DECODER,
            sliding_window=(-1, -1),
            kv_sharing_target_layer_name=None,
            alibi_slopes=None,
            sinks=None,
            logits_soft_cap=0,
            kv_cache_dtype="auto",
        )
        assert _plain_beam_impl(SimpleNamespace(impl=impl), beam_attn) is expected


def _metadata_config() -> Any:
    return SimpleNamespace(
        use_v2_model_runner=False,
        model_config=SimpleNamespace(
            get_num_attention_heads=lambda _: 2,
            get_num_kv_heads=lambda _: 1,
            get_head_size=lambda: 64,
            max_model_len=32,
        ),
        parallel_config=SimpleNamespace(),
        cache_config=SimpleNamespace(cache_dtype="auto"),
        compilation_config=SimpleNamespace(
            cudagraph_mode=SimpleNamespace(has_full_cudagraphs=lambda: False),
            max_cudagraph_capture_size=None,
        ),
        speculative_config=None,
        additional_config={},
    )


def _common_metadata() -> CommonAttentionMetadata:
    return CommonAttentionMetadata(
        query_start_loc=torch.tensor([0, 2], dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 2], dtype=torch.int32),
        seq_lens=torch.tensor([2], dtype=torch.int32),
        num_reqs=1,
        num_actual_tokens=2,
        max_query_len=2,
        max_seq_len=2,
        block_table_tensor=torch.zeros((1, 2), dtype=torch.int32),
        slot_mapping=torch.tensor([0, 1]),
    )


@pytest.mark.parametrize(  # type: ignore[misc]
    "backend,metadata_cls,private_field,foreign_field",
    [
        (CudaBeamAttentionBackend, CudaBeamAttentionMetadata, "max_num_splits", "bsnd_resources"),
        (
            AscendBeamAttentionBackend,
            AscendBeamAttentionMetadata,
            "bsnd_resources",
            "explicit_fa_version",
        ),
    ],
)
def test_native_group_preserves_metadata_family_and_resource_ownership(
    backend: Any, metadata_cls: Any, private_field: str, foreign_field: str
) -> None:
    spec = FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=64, dtype=torch.float16)
    group = AttentionGroup(backend, ["layer.0", "layer.1"], spec, 0)
    group.create_metadata_builders(_metadata_config(), torch.device("cpu"), num_metadata_builders=2)
    common = _common_metadata()
    first, second = group.get_metadata_builder(0), group.get_metadata_builder(1)
    assert first is not second
    live = first.build(0, common)
    captured = first.build_for_cudagraph_capture(common)
    other = second.build(0, common)
    blocks, slots = torch.ones_like(common.block_table_tensor), common.slot_mapping.flip(0)
    updated = first.update_block_table(live, blocks, slots)
    for metadata in (live, captured, other, updated):
        assert type(metadata) is metadata_cls
        assert hasattr(metadata, private_field)
        assert not hasattr(metadata, foreign_field)
    assert updated.block_table is blocks
    assert updated.slot_mapping is slots
    assert live.block_table is common.block_table_tensor
    if isinstance(live, AscendBeamAttentionMetadata):
        assert live.npu_causal_atten_mask is captured.npu_causal_atten_mask
        assert live.npu_causal_atten_mask is not other.npu_causal_atten_mask
        live.bsnd_resources["workspace"] = object()
        assert captured.bsnd_resources == other.bsnd_resources == {}


def test_plugin_can_build_and_execute_without_flash_attention() -> None:
    @dataclass
    class PluginMetadata(BeamAttentionMetadata):  # type: ignore[misc]
        vendor_mode: str = "reference"

    class PluginBuilder(BeamAttentionMetadataBuilder):  # type: ignore[misc]
        metadata_cls = PluginMetadata

    class PluginImpl(BeamAttentionImpl):  # type: ignore[misc]
        def _cache_kv(self, *args: Any) -> None:
            cache_write(*args)

        def _cache_beam_kv(self, *args: Any) -> None:
            beam_write(*args)

        def _run_cascade_attention(
            self,
            output: Any,
            query: Any,
            key_cache: Any,
            value_cache: Any,
            attn_metadata: Any,
            *,
            beam_pool: Any = None,
        ) -> None:
            attention(query, output=output, description=attn_metadata, pool=beam_pool)

        def _run_prefill_attention(
            self,
            output: Any,
            query: Any,
            key_cache: Any,
            value_cache: Any,
            attn_metadata: Any,
            *,
            key: Any,
            value: Any,
        ) -> None:
            attention(query, output=output, description=attn_metadata)

    class PluginBackend(BeamAttentionBackend):  # type: ignore[misc]
        @staticmethod
        def get_impl_cls() -> type[BeamAttentionImpl]:
            return PluginImpl

        @staticmethod
        def get_builder_cls() -> type[BeamAttentionMetadataBuilder]:
            return PluginBuilder

    calls: list[str] = []

    def attention(
        query: torch.Tensor,
        *,
        output: torch.Tensor,
        description: PluginMetadata,
        pool: Any = None,
    ) -> None:
        attn_metadata = description
        assert attn_metadata.vendor_mode == "reference"
        assert not hasattr(attn_metadata, "explicit_fa_version")
        assert not hasattr(attn_metadata, "npu_causal_atten_mask")
        calls.append("beam" if pool is not None else "standard")
        output.copy_(query)

    cache_write, beam_write = Mock(), Mock()
    impl = PluginBackend.get_impl_cls()(2, 64, 0.125, 1, None, None, "auto")
    assert not hasattr(impl, "vllm_flash_attn_version")
    spec = FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=64, dtype=torch.float16)
    builder = PluginBackend.get_builder_cls()(
        spec, ["layer.0"], _metadata_config(), torch.device("cpu")
    )
    metadata = builder.build(0, _common_metadata())
    query = torch.randn(2, 2, 64)
    output = torch.empty_like(query)
    key, value = torch.zeros(2, 1, 64), torch.zeros(2, 1, 64)
    layer = SimpleNamespace(layer_name="layer.0")
    for mode in ("prefill", "standard", "beam"):
        metadata.is_prefill_graph_exec = mode == "prefill"
        metadata.is_beam_decode = mode == "beam"
        metadata.beam_session = SimpleNamespace(
            is_active=True,
            slot=0,
            decode_step=0,
            pools=[SimpleNamespace(unshared_key=key, unshared_value=value)],
        )
        assert impl.forward(layer, query, key, value, (key, value), metadata, output) is output
        torch.testing.assert_close(output, query)
    assert calls == ["standard", "standard", "beam"]
    cache_write.assert_called()
    beam_write.assert_called_once()


@pytest.mark.parametrize("block_size", [None, 8, 12, 16, 24, 32])  # type: ignore[misc]
def test_combination_respects_native_block_size_declaration(
    monkeypatch: pytest.MonkeyPatch, block_size: int | None
) -> None:
    from vllm_gr.v1.attention.backends import beam_attn_gpu

    monkeypatch.setattr(beam_attn_gpu, "is_available", lambda: True)

    class PluginBackend(BeamAttentionBackend):  # type: ignore[misc]
        @staticmethod
        def get_supported_kernel_block_sizes() -> list[int | MultipleOf]:
            return [MultipleOf(8)]

    for backend in (PluginBackend, CudaBeamAttentionBackend, AscendBeamAttentionBackend):
        reason = backend.supports_combination(
            head_size=64,
            dtype=torch.float16,
            kv_cache_dtype="auto",
            block_size=block_size,
            use_mla=False,
            has_sink=False,
            use_sparse=False,
            use_mm_prefix=False,
            device_capability=DeviceCapability(8, 0),
        )
        assert (reason is None) == backend.supports_block_size(block_size)
        if reason is not None:
            assert "block_size" in reason


def test_cuda_impl_supplies_real_kernel_signature_arguments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_gr.v1.attention.backends import beam_attn_gpu

    execution = SimpleNamespace(
        get_flash_attn_version=lambda **_: 2,
        resolve_prefill_flash_attn_version=lambda *args, **kwargs: 3,
        cascade_attention=create_autospec(beam_attn_gpu.cascade_attention),
        prefill_attention=create_autospec(beam_attn_gpu.prefill_attention),
        reshape_and_cache=Mock(),
        cache_unshared_kv=Mock(),
    )
    monkeypatch.setattr(beam_attn_gpu, "is_available", lambda: True)
    for name, function in vars(execution).items():
        monkeypatch.setattr(beam_attn_gpu, name, function)
    impl = CudaBeamAttentionImpl(2, 64, 0.125, 1, None, None, "auto")
    spec = FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=64, dtype=torch.float16)
    builder = CudaBeamAttentionMetadataBuilder(
        spec, ["layer.0"], _metadata_config(), torch.device("cpu")
    )
    metadata = builder.build(0, _common_metadata())
    query = torch.zeros(2, 2, 64)
    key, value = torch.zeros(2, 1, 64), torch.zeros(2, 1, 64)
    for prefill in (False, True):
        metadata.is_prefill_graph_exec = prefill
        impl.forward(
            SimpleNamespace(layer_name="layer.0"), query, key, value, (key, value), metadata, query
        )
    assert execution.cascade_attention.call_args.kwargs["vllm_flash_attn_version"] == 2
    assert execution.cascade_attention.call_args.kwargs["prefill_flash_attn_version"] == 3
    assert execution.prefill_attention.call_args.kwargs["vllm_flash_attn_version"] == 3


def test_cuda_impl_keeps_its_initialized_flash_attention_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_gr.v1.attention.backends import beam_attn_gpu

    monkeypatch.setattr(beam_attn_gpu, "is_available", lambda: True)
    monkeypatch.setattr(beam_attn_gpu, "get_flash_attn_version", lambda **_: 2)
    monkeypatch.setattr(
        beam_attn_gpu, "resolve_prefill_flash_attn_version", lambda requested, decode, **_: decode
    )
    first = CudaBeamAttentionImpl(2, 64, 0.125, 1, None, None, "auto")
    monkeypatch.setattr(beam_attn_gpu, "get_flash_attn_version", lambda **_: 3)
    second = CudaBeamAttentionImpl(2, 64, 0.125, 1, None, None, "auto")
    assert first.vllm_flash_attn_version == first.prefill_flash_attn_version == 2
    assert second.vllm_flash_attn_version == second.prefill_flash_attn_version == 3


def test_cuda_impl_rejects_unresolved_flash_attention_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_gr.v1.attention.backends import beam_attn_gpu

    monkeypatch.setattr(beam_attn_gpu, "is_available", lambda: True)
    monkeypatch.setattr(beam_attn_gpu, "get_flash_attn_version", lambda **_: None)
    with pytest.raises(RuntimeError, match="could not select a FlashAttention version"):
        CudaBeamAttentionImpl(2, 64, 0.125, 1, None, None, "auto")


@pytest.mark.parametrize("capture", [False, True])  # type: ignore[misc]
def test_pure_prefill_runs_vendor_metadata_finalizer(capture: bool) -> None:
    @dataclass
    class PluginMetadata(BeamAttentionMetadata):  # type: ignore[misc]
        finalized: bool = False

    class PluginBuilder(BeamAttentionMetadataBuilder):  # type: ignore[misc]
        metadata_cls = PluginMetadata

        def _finalize_metadata(self, metadata: Any, geom_key: Any) -> Any:
            assert geom_key is None
            assert not metadata.finalized
            metadata.finalized = True
            return metadata

    spec = FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=64, dtype=torch.float16)
    builder = PluginBuilder(spec, ["layer.0"], _metadata_config(), torch.device("cpu"))
    metadata = (
        builder.build_for_cudagraph_capture(_common_metadata())
        if capture
        else builder.build(0, _common_metadata())
    )
    assert metadata.finalized


@pytest.mark.parametrize("capture", [False, True])  # type: ignore[misc]
@pytest.mark.parametrize("batch_invariant", [False, True])  # type: ignore[misc]
def test_cuda_pure_prefill_finalizes_split_policy(
    monkeypatch: pytest.MonkeyPatch, capture: bool, batch_invariant: bool
) -> None:
    from vllm import envs

    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", batch_invariant)
    spec = FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=64, dtype=torch.float16)
    builder = CudaBeamAttentionMetadataBuilder(
        spec, ["layer.0"], _metadata_config(), torch.device("cpu")
    )
    builder.use_full_cuda_graph = True
    builder.max_cudagraph_size = 8
    builder.max_num_splits = 4
    metadata = (
        builder.build_for_cudagraph_capture(_common_metadata())
        if capture
        else builder.build(0, _common_metadata())
    )
    assert metadata.max_num_splits == (1 if batch_invariant else 4)
    assert metadata.prefix_scheduler_metadata is None


@pytest.mark.parametrize("kv_cache_dtype", ["int8", "float32", "fp8_e5m2"])  # type: ignore[misc]
def test_cuda_rejects_unsupported_cache_dtype_with_actual_name(
    monkeypatch: pytest.MonkeyPatch, kv_cache_dtype: str
) -> None:
    from vllm_gr.v1.attention.backends import beam_attn_gpu

    monkeypatch.setattr(beam_attn_gpu, "is_available", lambda: True)
    with pytest.raises(NotImplementedError, match=kv_cache_dtype):
        CudaBeamAttentionImpl(2, 64, 0.125, 1, None, None, kv_cache_dtype)


def test_cuda_version_rejection_survives_optimized_python() -> None:
    code = """
from unittest.mock import patch
from vllm_gr.v1.attention.backends.cuda.beam_attn import CudaBeamAttentionImpl

with (
    patch("vllm_gr.v1.attention.backends.beam_attn_gpu.is_available", return_value=True),
    patch("vllm_gr.v1.attention.backends.beam_attn_gpu.get_flash_attn_version", return_value=None),
):
    impl = object.__new__(CudaBeamAttentionImpl)
    try:
        CudaBeamAttentionImpl.__init__(impl, 2, 64, 0.125, 1, None, None, "auto")
    except RuntimeError as error:
        if "FlashAttention version" not in str(error):
            raise RuntimeError("missing version rejection reason") from error
    else:
        raise RuntimeError("optimized Python accepted an unavailable version")
"""
    result = subprocess.run([sys.executable, "-O", "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("available", [False, True])  # type: ignore[misc]
def test_cuda_capabilities_do_not_resolve_gr_platform(
    monkeypatch: pytest.MonkeyPatch, available: bool
) -> None:
    from vllm.platforms import current_platform

    from vllm_gr import platforms
    from vllm_gr.v1.attention.backends import beam_attn_gpu

    resolve_platform = Mock(side_effect=AssertionError("must not resolve the GR platform"))
    monkeypatch.setattr(platforms, "get_current_gr_platform", resolve_platform)
    monkeypatch.setattr(beam_attn_gpu, "is_available", lambda: available)
    monkeypatch.setattr(beam_attn_gpu, "get_flash_attn_version", lambda: 3)
    monkeypatch.setattr(beam_attn_gpu, "supports_sinks", lambda: True)
    monkeypatch.setattr(current_platform, "is_device_capability_family", lambda _: True)
    assert CudaBeamAttentionBackend.supports_kv_cache_dtype("fp8")
    assert CudaBeamAttentionBackend.supports_sink() is available
    reason = CudaBeamAttentionBackend.supports_combination(
        head_size=64,
        dtype=torch.float16,
        kv_cache_dtype="auto",
        block_size=16,
        use_mla=False,
        has_sink=False,
        use_sparse=False,
        use_mm_prefix=False,
        device_capability=DeviceCapability(8, 0),
    )
    assert reason == (None if available else "No FlashAttention varlen support.")
    resolve_platform.assert_not_called()
