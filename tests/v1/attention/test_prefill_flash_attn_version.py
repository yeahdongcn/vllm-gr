# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disallow-untyped-decorators=False
import sys
from types import ModuleType, SimpleNamespace
from typing import Any, cast

import pytest
import torch
from vllm import envs

from tests.helpers.gr_config import table_constraint
from vllm_gr.config import (
    ConstraintConfig,
    ConstraintMode,
    GRConfig,
    gr_config_from_mapping,
    gr_config_to_mapping,
)
from vllm_gr.v1.attention.backends import beam_attn_gpu
from vllm_gr.v1.attention.backends.ascend.beam_attn import AscendBeamAttentionImpl
from vllm_gr.v1.attention.backends.cuda.beam_attn import CudaBeamAttentionImpl


@pytest.fixture
def flash_backend(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    # These tests exercise policy selection without loading CUDA extensions on NPU.
    flash = ModuleType("vllm.vllm_flash_attn.flash_attn_interface")
    monkeypatch.setattr(flash, "is_fa_version_supported", lambda version: True, raising=False)
    monkeypatch.setattr(
        flash, "fa_version_unsupported_reason", lambda version: "test device", raising=False
    )
    monkeypatch.setitem(sys.modules, flash.__name__, flash)
    return flash


@pytest.mark.parametrize("version", [None, "auto", 2, 3])
@pytest.mark.parametrize("short_suffix", [False, True])
def test_prefill_config_roundtrip(version: Any, short_suffix: bool) -> None:
    config = GRConfig(
        prefill_flash_attn_version=version,
        enable_short_suffix_attention=short_suffix,
        constraint=ConstraintConfig(mode=ConstraintMode.NONE),
    )
    worker = SimpleNamespace(additional_config={})
    config.write_to_vllm_config(worker)
    assert GRConfig.from_vllm_config(worker) == config
    canonical = GRConfig(
        prefill_flash_attn_version=version,
        enable_short_suffix_attention=short_suffix,
        constraint=table_constraint(max_top_k=256),
    )
    mapping = gr_config_to_mapping(canonical)
    assert gr_config_from_mapping(mapping) == canonical
    assert mapping["gr"]["enable_short_suffix_attention"] is short_suffix
    assert mapping["gr"]["prefill_flash_attn_version"] == version


@pytest.mark.parametrize("version", [True, False, 0, 4, 3.0, "3", "fast", [], {}])
def test_prefill_config_rejects_invalid_version(version: Any) -> None:
    with pytest.raises(ValueError, match="prefill_flash_attn_version"):
        GRConfig(prefill_flash_attn_version=version)


def _resolve(requested: Any, decode: int = 2, **changes: Any) -> int:
    options = dict(
        head_size=128,
        kv_cache_dtype="auto",
        requires_alibi=False,
        has_sinks=False,
        batch_invariant=False,
    )
    options.update(changes)
    return cast(int, beam_attn_gpu.resolve_prefill_flash_attn_version(requested, decode, **options))


@pytest.mark.parametrize("available", [True, False])
def test_auto_prefers_fa3_but_explicit_request_must_be_supported(
    monkeypatch: pytest.MonkeyPatch,
    available: bool,
    flash_backend: ModuleType,
) -> None:
    monkeypatch.setattr(flash_backend, "is_fa_version_supported", lambda version: available)
    assert _resolve(None) == 2
    assert _resolve("auto") == (3 if available else 2)
    assert _resolve("auto", decode=4) == 4  # Do not downgrade an existing backend.
    if available:
        assert _resolve(3) == 3
    else:
        with pytest.raises(ValueError, match="test device"):
            _resolve(3)


@pytest.mark.parametrize(
    "options",
    [
        {"kv_cache_dtype": "fp8"},
        {"requires_alibi": True},
        {"has_sinks": True},
        {"batch_invariant": True},
        {"head_size": 7},
    ],
)
def test_special_features_keep_existing_version_or_fail_explicitly(options: dict[str, Any]) -> None:
    assert _resolve("auto", **options) == 2
    with pytest.raises(ValueError, match="Cannot select prefill"):
        _resolve(3, **options)


def _impl() -> Any:
    impl = object.__new__(CudaBeamAttentionImpl)
    impl.kv_sharing_target_layer_name = None
    impl.kv_cache_dtype = "auto"
    impl.sliding_window = (-1, -1)
    impl.scale = 0.125
    impl.logits_soft_cap = 0.0
    impl.vllm_flash_attn_version = 2
    impl.prefill_flash_attn_version = 3
    impl.head_size = 8
    impl.sinks = None
    impl.alibi_slopes = None
    return impl


@pytest.mark.parametrize("graph", [False, True])
def test_forward_routes_both_prefill_entries_without_changing_decode(
    monkeypatch: pytest.MonkeyPatch,
    graph: bool,
) -> None:
    calls: list[dict[str, Any]] = []
    execution = SimpleNamespace(
        reshape_and_cache=lambda *args: None,
        cascade_attention=lambda **kwargs: calls.append(kwargs),
        prefill_attention=lambda **kwargs: calls.append(kwargs),
    )
    for name, function in vars(execution).items():
        monkeypatch.setattr(beam_attn_gpu, name, function)
    impl = _impl()
    q = torch.zeros(4, 2, 8)
    key_cache = torch.zeros(2, 16, 2, 8)
    cache = torch.cat((key_cache, torch.zeros_like(key_cache)), dim=-1).transpose(1, 2)
    output = torch.empty_like(q)
    metadata = SimpleNamespace(is_prefill_graph_exec=graph, slot_mapping=torch.arange(4))
    impl.forward(SimpleNamespace(_k_scale=None, _v_scale=None), q, q, q, cache, metadata, output)
    assert impl.vllm_flash_attn_version == 2
    assert calls[0]["vllm_flash_attn_version"] == (3 if graph else 2)
    if not graph:
        assert calls[0]["prefill_flash_attn_version"] == 3


@pytest.mark.parametrize("q_len", [1, 8])
def test_mixed_cascade_keeps_prefix_suffix_on_fa2(
    monkeypatch: pytest.MonkeyPatch,
    q_len: int,
) -> None:
    versions: list[int] = []

    def flash(**kwargs: Any) -> Any:
        versions.append(kwargs["fa_version"])
        out = torch.zeros_like(kwargs["q"])
        return (out, torch.zeros(2, out.shape[0])) if kwargs.get("return_softmax_lse") else out

    monkeypatch.setattr(beam_attn_gpu, "flash_attn_varlen_func", flash)
    monkeypatch.setattr(beam_attn_gpu, "merge_attn_states", lambda *args: None)

    # This CPU routing test uses nonempty prefixes; device-state repair is
    # covered by the attention kernel tests.
    def clear_empty(state: Any, cu_q: torch.Tensor, lengths: torch.Tensor) -> Any:
        assert torch.all(lengths > 0)
        return state

    monkeypatch.setattr(beam_attn_gpu, "clear_empty_prefix_states", clear_empty)
    pool = SimpleNamespace(
        num_kv_heads=2,
        head_dim=8,
        max_decode_steps=1,
        unshared_key=torch.zeros(1, 1, 2, 1, 8),
        unshared_value=torch.zeros(1, 1, 2, 1, 8),
    )
    session = SimpleNamespace(
        is_active=True,
        slot=0,
        beam_width=1,
        decode_step=0,
        context=SimpleNamespace(enable_short_suffix_attention=False),
        pools=[pool],
        suffix_k_buf=torch.empty(1, 2, 8),
        suffix_v_buf=torch.empty(1, 2, 8),
    )

    md = SimpleNamespace(
        std_indices=torch.tensor([0]),
        num_std_indices=1,
        prefix_indices=torch.tensor([1]),
        std_cu_seqlens_q_device=torch.tensor([0, 1]),
        std_max_q_len=q_len,
        std_seqlens_kv_device=torch.tensor([8]),
        std_max_seq_len=8,
        causal=True,
        std_block_table=torch.zeros(1, 1, dtype=torch.int32),
        prefix_cu_seqlens_q_device=torch.tensor([0, 1]),
        prefix_max_q_len=1,
        prefix_seqlens_kv_device=torch.tensor([8]),
        prefix_max_seq_len=8,
        prefix_scheduler_metadata=None,
        prefix_block_table=torch.zeros(1, 1, dtype=torch.int32),
        max_num_splits=0,
        is_beam_decode=True,
        beam_session=session,
        block_size=16,
        suffix_cu_seqlens_q_device=torch.tensor([0, 1]),
        suffix_cu_seqlens_k_device=torch.tensor([0, 1]),
        suffix_max_q_len=1,
        suffix_max_seq_len=1,
        num_heads=2,
        num_kv_heads=2,
    )
    q = torch.zeros(2, 2, 8)
    beam_attn_gpu.cascade_attention(
        torch.empty_like(q), q, q, q, md, (-1, -1), 0.125, 0, 2, prefill_flash_attn_version=3
    )
    assert versions == ([2, 2, 2] if q_len == 1 else [3, 2, 2])


@pytest.mark.parametrize("policy", [{}, {"prefill_flash_attn_version": 3}])
@pytest.mark.parametrize("decode_version", [2, 3, 4])
@pytest.mark.parametrize("short_suffix", [False, True])
def test_initialization_preserves_global_decode_config(
    monkeypatch: pytest.MonkeyPatch,
    policy: dict[str, Any],
    flash_backend: ModuleType,
    decode_version: int,
    short_suffix: bool,
) -> None:
    import vllm.config

    config = SimpleNamespace(
        attention_config=SimpleNamespace(flash_attn_version=decode_version),
        cache_config=SimpleNamespace(enable_prefix_caching=False),
        scheduler_config=SimpleNamespace(enable_chunked_prefill=False),
        additional_config={
            "vllm_gr": {
                "gr": {
                    "beam_width": [128] * 3,
                    "candidate_width": [128] * 3,
                    "enable_short_suffix_attention": short_suffix,
                    **policy,
                }
            },
        },
    )
    monkeypatch.setattr(vllm.config, "get_current_vllm_config_or_none", lambda: config)
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", False)
    monkeypatch.setattr(beam_attn_gpu, "is_available", lambda: True)
    monkeypatch.setattr(beam_attn_gpu, "get_flash_attn_version", lambda **kwargs: decode_version)
    impl = CudaBeamAttentionImpl(16, 128, 128**-0.5, 8, None, None, "auto")
    assert impl.prefill_flash_attn_version == (
        3 if policy or decode_version == 2 else decode_version
    )
    assert impl.vllm_flash_attn_version == decode_version
    assert config.attention_config.flash_attn_version == decode_version
    assert impl.supports_quant_query_input is (not short_suffix)


def test_omitted_prefill_policy_defaults_to_auto() -> None:
    assert GRConfig().prefill_flash_attn_version == "auto"
    assert (
        GRConfig.from_vllm_config(SimpleNamespace(additional_config={})).prefill_flash_attn_version
        == "auto"
    )
    canonical = GRConfig()
    mapping = gr_config_to_mapping(canonical)
    assert mapping["gr"]["prefill_flash_attn_version"] == "auto"
    assert gr_config_from_mapping(mapping).prefill_flash_attn_version == "auto"


@pytest.mark.parametrize("policy", [None, "auto"])
def test_npu_prefill_default_and_inherit_are_noops(
    monkeypatch: pytest.MonkeyPatch, policy: Any
) -> None:
    import vllm.config

    config = SimpleNamespace(
        additional_config={"vllm_gr": {"gr": {"prefill_flash_attn_version": policy}}}
    )
    monkeypatch.setattr(vllm.config, "get_current_vllm_config_or_none", lambda: config)
    from vllm_gr.v1.attention.backends.ascend import beam_attn as ascend

    monkeypatch.setattr(
        ascend, "import_module", lambda path: SimpleNamespace(is_available=lambda: True)
    )
    monkeypatch.setattr(
        beam_attn_gpu,
        "resolve_prefill_flash_attn_version",
        lambda *args, **kw: pytest.fail("NPU must not resolve CUDA FA"),
    )
    impl = AscendBeamAttentionImpl(16, 128, 128**-0.5, 8, None, None, "auto")
    assert not hasattr(impl, "prefill_flash_attn_version")
    assert not hasattr(impl, "vllm_flash_attn_version")


pytestmark = pytest.mark.cpu_test
