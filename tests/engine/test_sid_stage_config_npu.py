# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Opt-in SID stage domains survive transport and reject unsupported admission."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict
from types import SimpleNamespace
from typing import Any, Protocol, TypeVar, cast

import msgspec
import pytest

from vllm_gr.config import (
    ConstraintConfig,
    GRConfig,
    gr_config_from_mapping,
    gr_config_to_mapping,
    write_canonical_gr_config,
)
from vllm_gr.config.parser import (
    GR_CONFIG_KEY,
    parse_gr_config,
)
from vllm_gr.platforms.admission import BeamLimits
from vllm_gr.v1.engine.beam_admission import validate_gr_device_config

BEAM_SID_STAGE_VOCAB_KEY = "vllm_gr_beam_sid_stage_vocab"

_TestFunction = TypeVar("_TestFunction", bound=Callable[..., None])


class _Parametrize(Protocol):
    def __call__(self, *args: Any, **kwargs: Any) -> Callable[[_TestFunction], _TestFunction]: ...


_parametrize = cast(_Parametrize, pytest.mark.parametrize)


def _config(**overrides: Any) -> GRConfig:
    values: dict[str, Any] = {
        "constraint": ConstraintConfig(),
        "beam_worker_decision": True,
        "beam_max_width": 128,
        "beam_max_decode_steps": 3,
        "beam_sid_stage_vocab": True,
    }
    values.update(overrides)
    return GRConfig(**values)


def _mapping(*, enabled: bool = True) -> dict[str, Any]:
    config = _config(beam_sid_stage_vocab=enabled)
    return cast(dict[str, Any], gr_config_to_mapping(config))


def _device_config(
    device: str | None, *, enabled: bool = True, supports_sid_stage_vocab: bool = False
) -> SimpleNamespace:
    """A frontend receives capabilities explicitly, independently of placement."""
    return SimpleNamespace(
        additional_config={
            GR_CONFIG_KEY: _mapping(enabled=enabled),
            "vllm_gr_limits": asdict(
                BeamLimits(
                    device_type=device,
                    max_decode_rows=None,
                    retain_candidate_widths=False,
                    constraint_backend="platform",
                    runner_generation="v1",
                    local_kv_heads=None,
                    head_size=None,
                    platform_class="vendor.Platform",
                    supports_unconstrained=True,
                    supports_sid_stage_vocab=supports_sid_stage_vocab,
                )
            ),
        },
        device_config=SimpleNamespace(device=device),
    )


def test_sid_stage_vocab_defaults_off_without_activating_gr() -> None:
    config = GRConfig()
    assert config.beam_sid_stage_vocab is False
    assert config.enabled is False
    assert parse_gr_config(SimpleNamespace(additional_config={})).beam_sid_stage_vocab is False


@_parametrize("value", [None, 0, 1, "true", "false", "1", [], {}])
@_parametrize("input_kind", ["constructor", "canonical"])
def test_sid_stage_vocab_rejects_non_boolean(value: Any, input_kind: str) -> None:
    with pytest.raises(TypeError, match=r"beam\.sid_stage_vocab must be a boolean"):
        if input_kind == "constructor":
            _config(beam_sid_stage_vocab=value)
        else:
            raw = _mapping()
            raw["gr"]["sid_stage_vocab"] = value
            gr_config_from_mapping(raw)


@_parametrize(
    "override",
    [
        {"beam_worker_decision": None},
        {"beam_worker_decision": False},
        {"beam_max_decode_steps": 4},
    ],
)
def test_sid_stage_vocab_requires_explicit_supported_beam_semantics(
    override: dict[str, Any],
) -> None:
    with pytest.raises(ValueError, match=r"gr\.sid_stage_vocab requires"):
        _config(**override)


@_parametrize("steps", [1, 2, 3])
def test_sid_stage_vocab_accepts_supported_generation_budget(steps: int) -> None:
    assert _config(beam_max_decode_steps=steps).beam_sid_stage_vocab is True


@_parametrize("enabled", [False, True])
def test_sid_stage_vocab_canonical_transport_preserves_opt_in(enabled: bool) -> None:
    raw = _mapping(enabled=enabled)
    config = gr_config_from_mapping(raw)
    assert config.beam_sid_stage_vocab is enabled
    assert gr_config_to_mapping(config) == raw
    assert raw["gr"]["sid_stage_vocab"] is enabled
    host = SimpleNamespace(additional_config={"unrelated": {"keep": True}})
    write_canonical_gr_config(host, config)
    transported = SimpleNamespace(
        additional_config=msgspec.msgpack.decode(msgspec.msgpack.encode(host.additional_config))
    )
    assert GRConfig.from_vllm_config(transported) == config
    assert transported.additional_config["unrelated"] == {"keep": True}


def test_explicit_default_does_not_change_existing_canonical_mapping() -> None:
    raw = _mapping(enabled=False)
    original = msgspec.msgpack.decode(msgspec.msgpack.encode(raw))
    assert raw["gr"]["sid_stage_vocab"] is False
    assert gr_config_to_mapping(gr_config_from_mapping(raw)) == original
    raw["gr"]["sid_stage_vocab"] = False
    assert gr_config_to_mapping(gr_config_from_mapping(raw)) == original


def test_sid_stage_vocab_canonical_update_invalidates_parsed_cache() -> None:
    host = SimpleNamespace(additional_config={GR_CONFIG_KEY: _mapping(enabled=False)})
    assert GRConfig.from_vllm_config(host).beam_sid_stage_vocab is False
    write_canonical_gr_config(host, gr_config_from_mapping(_mapping()))
    assert GRConfig.from_vllm_config(host).beam_sid_stage_vocab is True


@_parametrize("legacy_value", [False, True])
def test_sid_stage_vocab_rejects_mixed_canonical_and_legacy_inputs(
    legacy_value: bool,
) -> None:
    host = SimpleNamespace(
        additional_config={
            GR_CONFIG_KEY: _mapping(),
            BEAM_SID_STAGE_VOCAB_KEY: legacy_value,
        }
    )
    with pytest.raises(ValueError, match="Removed"):
        parse_gr_config(host)


@_parametrize("device", ["npu", "npu:0", "npu:7"])
def test_sid_stage_vocab_admits_supported_snapshot_without_device_runtime(device: str) -> None:
    validate_gr_device_config(_device_config(device, supports_sid_stage_vocab=True))


@_parametrize("device", ["cuda", "cuda:0", None])
def test_sid_stage_vocab_rejects_unsupported_snapshot(device: str | None) -> None:
    with pytest.raises(ValueError, match=r"does not support beam.sid_stage_vocab"):
        validate_gr_device_config(_device_config(device))


@_parametrize("device", ["cuda", "cuda:0", "npu", "npu:0", None])
def test_full_vocabulary_default_keeps_snapshot_admission(device: str | None) -> None:
    validate_gr_device_config(_device_config(device, enabled=False))


pytestmark = pytest.mark.cpu_test


@pytest.mark.l1  # type: ignore[misc]
@_parametrize("device", ["cuda", "npu", "vendor"])
@_parametrize("supported", [False, True])
def test_remote_sid_stage_admission_uses_platform_capability(device: str, supported: bool) -> None:
    config = _device_config(device, supports_sid_stage_vocab=supported)
    if supported:
        validate_gr_device_config(config)
    else:
        with pytest.raises(ValueError, match="does not support beam.sid_stage_vocab"):
            validate_gr_device_config(config)


@pytest.mark.l1  # type: ignore[misc]
@_parametrize("device", ["cuda", "npu", "vendor", None])
@_parametrize("supported", [False, True])
def test_local_sid_stage_admission_uses_selected_platform_without_snapshot(
    monkeypatch: pytest.MonkeyPatch, device: str | None, supported: bool
) -> None:
    from vllm_gr import platforms
    from vllm_gr.platforms.interface import GRPlatform

    class SelectedPlatform(GRPlatform):  # type: ignore[misc]
        device_type = "vendor"
        supports_unconstrained = True
        supports_sid_stage_vocab = supported

    selected = SelectedPlatform()
    monkeypatch.setattr(platforms, "get_current_gr_platform", lambda: selected)
    config = _device_config(device)
    del config.additional_config["vllm_gr_limits"]
    if supported:
        validate_gr_device_config(config)
    else:
        with pytest.raises(ValueError, match="does not support beam.sid_stage_vocab"):
            validate_gr_device_config(config)
