# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Admission uses the selected provider or its transported capability snapshot."""

import json
from dataclasses import asdict, replace
from types import SimpleNamespace
from typing import Any

import pytest

from vllm_gr import platforms
from vllm_gr.platforms.admission import beam_limits
from vllm_gr.platforms.errors import UnsupportedBackendError
from vllm_gr.platforms.interface import GRPlatform

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


class VendorPlatform(GRPlatform):  # type: ignore[misc]
    device_type = "cuda"
    canonical_constraint_backend = "platform"
    supports_dynamic_width = False

    def get_beam_limits(self, config: Any) -> Any:
        return replace(super().get_beam_limits(config), max_decode_rows=23)


@pytest.mark.parametrize("placement", [None, "cuda", "npu", "privateuseone"])  # type: ignore[misc]
def test_local_limits_follow_selected_provider_instead_of_device_name(
    monkeypatch: pytest.MonkeyPatch, placement: str | None
) -> None:
    platform = VendorPlatform()
    monkeypatch.setattr(platforms, "get_current_gr_platform", lambda: platform)
    config = SimpleNamespace(additional_config={}, device_config=SimpleNamespace(device=placement))
    actual = beam_limits(config)
    assert actual == platform.get_beam_limits(config)
    assert actual.max_decode_rows == 23
    assert actual.constraint_backend == "platform"
    assert not actual.supports_dynamic_width


def test_remote_snapshot_is_authoritative_without_a_local_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unavailable() -> None:
        raise AssertionError("remote frontend must not discover a local hardware provider")

    expected = VendorPlatform().get_beam_limits(SimpleNamespace())
    config = SimpleNamespace(
        additional_config={"vllm_gr_limits": json.loads(json.dumps(asdict(expected)))},
        device_config=SimpleNamespace(device="npu"),
    )
    monkeypatch.setattr(platforms, "get_current_gr_platform", unavailable)
    assert beam_limits(config) == expected


@pytest.mark.parametrize("placement", [None, "cuda"])  # type: ignore[misc]
def test_missing_provider_does_not_grant_cuda_capabilities(
    monkeypatch: pytest.MonkeyPatch, placement: str | None
) -> None:
    def unavailable() -> None:
        raise UnsupportedBackendError("no selected integration")

    monkeypatch.setattr(platforms, "get_current_gr_platform", unavailable)
    config = SimpleNamespace(device_config=SimpleNamespace(device=placement))
    with pytest.raises(UnsupportedBackendError, match="no selected integration"):
        beam_limits(config)
