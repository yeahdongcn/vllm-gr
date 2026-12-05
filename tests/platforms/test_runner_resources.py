# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Model readiness and concrete runtime ownership survive reload and failed loads."""

from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
from vllm.v1.attention.backend import AttentionBackend, AttentionType

from vllm_gr.config import GRAttentionBackend, GRConfig
from vllm_gr.v1.attention.backends.ascend.beam_attn import AscendBeamAttentionBackend
from vllm_gr.v1.attention.backends.beam_attn import (
    BeamAttentionBackend,
    BeamAttentionImpl,
)
from vllm_gr.v1.worker import runner as lifecycle

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def runner() -> tuple[Any, Any]:
    config = SimpleNamespace(additional_config={}, model_config=SimpleNamespace(max_model_len=4096))
    GRConfig(beam_max_width=16, attention_backend=GRAttentionBackend.CUSTOM).write_to_vllm_config(
        config
    )
    layer = SimpleNamespace(
        attn_backend=AscendBeamAttentionBackend,
        impl=object.__new__(AscendBeamAttentionBackend.get_impl_cls()),
    )
    return SimpleNamespace(
        vllm_config=config, model=SimpleNamespace(modules=lambda: [layer])
    ), layer


def test_misrouted_custom_marker_fails_at_startup() -> None:
    instance, layer = runner()
    del layer.attn_backend
    with pytest.raises(RuntimeError, match="misrouted"):
        lifecycle.initialize_gr_attention(instance)
    assert not instance._gr_ready


@pytest.mark.parametrize("attn_type", [AttentionType.DECODER, None])  # type: ignore[misc]
def test_mixed_native_and_beam_layers_fail_at_startup(attn_type: Any) -> None:
    instance, layer = runner()
    instance.model.modules = lambda: [
        layer,
        SimpleNamespace(attn_backend=AttentionBackend, attn_type=attn_type),
    ]
    with pytest.raises(RuntimeError, match="misrouted"):
        lifecycle.initialize_gr_attention(instance)
    assert not instance._gr_ready and not instance._gr_attention_layers


@pytest.mark.parametrize(  # type: ignore[misc]
    "attn_type", [AttentionType.ENCODER_ONLY, AttentionType.ENCODER, AttentionType.ENCODER_DECODER]
)
def test_native_non_decoder_layer_is_excluded_from_beam_readiness(attn_type: AttentionType) -> None:
    instance, beam = runner()
    native = SimpleNamespace(attn_backend=AttentionBackend, attn_type=attn_type)
    instance.model.modules = lambda: [native, beam]
    lifecycle.initialize_gr_attention(instance)
    assert instance._gr_attention_layers == (beam,)
    instance.model.modules = lambda: [native]
    with pytest.raises(RuntimeError, match="no Beam attention layers"):
        lifecycle.initialize_gr_attention(instance)


def test_shared_implementation_is_rejected_before_serving() -> None:
    class IncompleteBackend(BeamAttentionBackend):  # type: ignore[misc]
        pass

    instance, layer = runner()
    for backend in (BeamAttentionBackend, IncompleteBackend):
        layer.attn_backend = backend
        layer.impl = object.__new__(BeamAttentionImpl)
        with pytest.raises(RuntimeError, match="concrete"):
            lifecycle.initialize_gr_attention(instance)
        assert not instance._gr_ready


def test_mismatched_backend_impl_fails_at_startup() -> None:
    instance, layer = runner()
    layer.impl = SimpleNamespace()
    with pytest.raises(RuntimeError, match="Backend/Impl"):
        lifecycle.initialize_gr_attention(instance)
    assert not instance._gr_ready


def test_engines_record_their_own_layers_and_close_idempotently() -> None:
    first, layer_a = runner()
    second, layer_b = runner()
    lifecycle.initialize_gr_attention(first)
    lifecycle.initialize_gr_attention(second)
    assert first._gr_attention_layers == (layer_a,)
    assert second._gr_attention_layers == (layer_b,)
    lifecycle.close_gr_attention(first)
    lifecycle.close_gr_attention(first)
    assert first._gr_ready is False and second._gr_ready is True
    assert not first._gr_attention_layers
    assert second._gr_attention_layers == (layer_b,)


def test_reload_closes_runtime_before_loading_replacement() -> None:
    instance, old_layer = runner()
    lifecycle.initialize_gr_attention(instance)
    events = []
    replacement = SimpleNamespace(
        attn_backend=AscendBeamAttentionBackend,
        impl=object.__new__(AscendBeamAttentionBackend.get_impl_cls()),
    )

    def close_runtime(owner: Any) -> None:
        events.append("close")

    def native(owner: Any) -> str:
        assert not owner._gr_ready
        assert not owner._gr_attention_layers
        owner.model = SimpleNamespace(modules=lambda: [replacement])
        events.append("load")
        return "loaded"

    assert lifecycle.load_gr_model(native, close_runtime=close_runtime)(instance) == "loaded"
    assert events == ["close", "load"]
    assert instance._gr_attention_layers == (replacement,)
    assert replacement.impl is not old_layer.impl


def test_failed_initialization_releases_resources_without_hiding_original_error() -> None:
    instance, _ = runner()
    lifecycle.initialize_gr_attention(instance)
    assert instance._gr_loaded_config == GRConfig.from_vllm_config(instance.vllm_config)
    backend = SimpleNamespace(close=Mock())
    failure = ValueError("unsupported attention geometry")
    close_runtime = Mock(side_effect=[None, RuntimeError("secondary cleanup failure")])

    def native(owner: Any) -> None:
        owner.constraint_backend = backend
        raise failure

    with pytest.raises(ValueError, match="geometry") as caught:
        lifecycle.load_gr_model(native, close_runtime=close_runtime)(instance)
    assert caught.value is failure
    backend.close.assert_called_once_with()
    assert close_runtime.call_count == 2
    assert instance._gr_loaded_config is None
    assert not instance._gr_ready and not instance._gr_attention_layers


def test_failed_native_load_closes_partially_created_constraints() -> None:
    instance, _ = runner()
    backend = SimpleNamespace(close=Mock())

    def native(owner: Any) -> None:
        owner.constraint_backend = backend
        raise RuntimeError("load failed")

    with pytest.raises(RuntimeError, match="load failed"):
        lifecycle.load_gr_model(native)(instance)
    backend.close.assert_called_once_with()
    assert instance.constraint_backend is None and not instance._gr_ready


def test_native_autofit_allowed_but_gr_config_drift_rejected() -> None:
    instance, _ = runner()

    def fit(owner: Any) -> None:
        owner.vllm_config.model_config.max_model_len = 2048

    lifecycle.load_gr_model(fit)(instance)
    assert instance._gr_ready

    def drift(owner: Any) -> None:
        GRConfig(beam_max_width=32).write_to_vllm_config(owner.vllm_config)

    with pytest.raises(RuntimeError, match="changed while loading"):
        lifecycle.load_gr_model(drift)(instance)
    assert not instance._gr_ready


def test_reload_rejects_pending_sample_before_releasing_current_resources() -> None:
    instance, layer = runner()
    lifecycle.initialize_gr_attention(instance)
    instance._gr_pending_stage_sample = True
    native, close_runtime = Mock(), Mock()
    with pytest.raises(RuntimeError, match="previous dispatch"):
        lifecycle.load_gr_model(native, close_runtime=close_runtime)(instance)
    close_runtime.assert_not_called()
    native.assert_not_called()
    assert instance._gr_ready and instance._gr_attention_layers == (layer,)
