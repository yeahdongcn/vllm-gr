# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disallow-untyped-decorators=False

import subprocess
import sys
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch
from vllm import envs

from vllm_gr.v1.attention.backends import beam_attn_gpu
from vllm_gr.v1.attention.backends.ascend import beam_attn as ascend
from vllm_gr.v1.attention.backends.ascend.beam_attn import AscendBeamAttentionImpl
from vllm_gr.v1.attention.backends.cuda.beam_attn import CudaBeamAttentionImpl

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


@pytest.fixture
def attention_config(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    import vllm.config

    config = SimpleNamespace(
        cache_config=SimpleNamespace(enable_prefix_caching=False),
        scheduler_config=SimpleNamespace(enable_chunked_prefill=False),
        additional_config={
            "vllm_gr": {
                "gr": {
                    "npu_decode_execution": "cascade",
                    "enable_short_suffix_attention": False,
                    "prefill_flash_attn_version": None,
                }
            },
        },
    )
    monkeypatch.setattr(vllm.config, "get_current_vllm_config_or_none", lambda: config)
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", False)
    return config


def _options(**features: Any) -> dict[str, Any]:
    options = dict(
        num_heads=2,
        head_size=128,
        scale=128**-0.5,
        num_kv_heads=1,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="auto",
    )
    options.update(features)
    return options


def _assert_rejected_before_initialization(
    monkeypatch: pytest.MonkeyPatch, features: dict[str, Any]
) -> None:
    resolve = Mock(side_effect=AssertionError("must reject before resolving execution module"))
    tensor = Mock(side_effect=AssertionError("must reject before allocating ALiBi tensor"))
    monkeypatch.setattr(ascend, "import_module", resolve)
    monkeypatch.setattr(torch, "tensor", tensor)

    # Call the real initializer on an observable empty instance so a rejected
    # configuration cannot leave partially initialized attention state behind.
    impl = object.__new__(AscendBeamAttentionImpl)
    with pytest.raises(NotImplementedError) as error:
        AscendBeamAttentionImpl.__init__(impl, **_options(**features))

    for name in features:
        assert name in str(error.value)
    assert vars(impl) == {}
    resolve.assert_not_called()
    tensor.assert_not_called()


@pytest.mark.parametrize(
    "features",
    [
        pytest.param({"sliding_window": 1}, id="window-one"),
        pytest.param({"sliding_window": 128}, id="window-128"),
        pytest.param({"sliding_window": 0}, id="window-zero-is-not-none"),
        pytest.param({"sliding_window": -1}, id="raw-minus-one-is-not-sentinel"),
        pytest.param({"alibi_slopes": [0.5, 0.25]}, id="alibi-nonzero"),
        pytest.param({"alibi_slopes": [0.0, 0.0]}, id="alibi-all-zero"),
        pytest.param({"alibi_slopes": []}, id="alibi-empty-is-not-none"),
        pytest.param({"logits_soft_cap": 1.0}, id="softcap-one"),
        pytest.param({"logits_soft_cap": 50.0}, id="softcap-positive"),
        pytest.param({"logits_soft_cap": -1.0}, id="softcap-negative"),
        pytest.param({"logits_soft_cap": float("nan")}, id="softcap-nan"),
        pytest.param({"sinks": torch.zeros(2)}, id="sinks"),
    ],
)
def test_npu_rejects_unsupported_attention_features_before_initialization(
    monkeypatch: pytest.MonkeyPatch,
    attention_config: SimpleNamespace,
    features: dict[str, Any],
) -> None:
    _assert_rejected_before_initialization(monkeypatch, features)


@pytest.mark.parametrize(
    "features",
    [
        {"sliding_window": 128, "alibi_slopes": [0.0, 0.0]},
        {"alibi_slopes": [], "logits_soft_cap": 50.0},
        {"sliding_window": 128, "alibi_slopes": [0.5, 0.25], "logits_soft_cap": 50.0},
        {"sinks": torch.zeros(2), "alibi_slopes": []},
    ],
)
def test_npu_reports_all_unsupported_features_together(
    monkeypatch: pytest.MonkeyPatch,
    attention_config: SimpleNamespace,
    features: dict[str, Any],
) -> None:
    _assert_rejected_before_initialization(monkeypatch, features)


@pytest.mark.parametrize("mode", ["cascade", "xllm"])
def test_npu_rejection_does_not_require_loading_selected_execution_module(
    monkeypatch: pytest.MonkeyPatch,
    attention_config: SimpleNamespace,
    mode: str,
) -> None:
    attention_config.additional_config["vllm_gr"]["gr"]["npu_decode_execution"] = mode
    # The resolver would import xllm when requested. Rejecting before it is
    # called also works on hosts where that optional extension is unavailable.
    _assert_rejected_before_initialization(monkeypatch, {"sliding_window": 128})
    _assert_rejected_before_initialization(monkeypatch, {"sinks": torch.zeros(2)})


def test_npu_sinks_are_rejected_under_optimized_python() -> None:
    code = """
import torch
from unittest.mock import patch
from vllm_gr.v1.attention.backends.ascend.beam_attn import AscendBeamAttentionImpl

with patch(
    "vllm_gr.v1.attention.backends.ascend.beam_attn.import_module",
    side_effect=RuntimeError("executor must not be loaded"),
):
    # Upstream AttentionImpl.__new__ expects a distributed group under -O.
    # Exercise the real GR initializer independently of distributed setup.
    impl = object.__new__(AscendBeamAttentionImpl)
    try:
        AscendBeamAttentionImpl.__init__(impl, 2, 128, 0.125, 1, None, None, "auto", sinks=torch.zeros(2))
    except NotImplementedError as error:
        if "sinks" not in str(error):
            raise RuntimeError("missing sink rejection reason") from error
    else:
        raise RuntimeError("optimized Python accepted unsupported sinks")
"""
    result = subprocess.run([sys.executable, "-O", "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "available,supported,sink_heads",
    [(False, False, 2), (True, False, 2), (True, True, 1), (True, True, 2)],
)
def test_cuda_sinks_validate_capability_and_head_count(
    monkeypatch: pytest.MonkeyPatch,
    attention_config: SimpleNamespace,
    available: bool,
    supported: bool,
    sink_heads: int,
) -> None:
    execution = SimpleNamespace(
        supports_sinks=lambda: supported, get_flash_attn_version=lambda **_: 3
    )
    monkeypatch.setattr(beam_attn_gpu, "is_available", lambda: available)
    for name, function in vars(execution).items():
        monkeypatch.setattr(beam_attn_gpu, name, function)
    options = _options(sinks=torch.zeros(sink_heads))
    if not available:
        with pytest.raises(RuntimeError, match="FlashAttention varlen support"):
            CudaBeamAttentionImpl(**options)
    elif not supported:
        with pytest.raises(NotImplementedError, match="does not support sinks"):
            CudaBeamAttentionImpl(**options)
    elif sink_heads != options["num_heads"]:
        with pytest.raises(ValueError, match="same number of heads"):
            CudaBeamAttentionImpl(**options)
    else:
        assert CudaBeamAttentionImpl(**options).sinks is options["sinks"]


@pytest.mark.parametrize("soft_cap", [None, 0.0, -0.0])
def test_npu_default_features_keep_existing_normalization(
    monkeypatch: pytest.MonkeyPatch,
    attention_config: SimpleNamespace,
    soft_cap: float | None,
) -> None:
    execution = SimpleNamespace(is_available=lambda: True)
    resolve = Mock(return_value=execution)
    monkeypatch.setattr(ascend, "import_module", resolve)

    impl = AscendBeamAttentionImpl(**_options(logits_soft_cap=soft_cap))

    assert impl.sliding_window == (-1, -1)
    assert impl.alibi_slopes is None
    assert impl.logits_soft_cap == 0.0
    assert not hasattr(impl, "prefill_flash_attn_version")
    assert not hasattr(impl, "vllm_flash_attn_version")
    resolve.assert_called_once_with("vllm_gr.v1.attention.backends.beam_attn_npu")


@pytest.mark.parametrize(
    "features",
    [
        {"sliding_window": 128},
        {"alibi_slopes": [0.5, 0.25]},
        {"logits_soft_cap": 50.0},
        {"sliding_window": 128, "alibi_slopes": [0.5, 0.25], "logits_soft_cap": 50.0},
    ],
)
def test_cuda_features_are_not_rejected_by_npu_capability_guard(
    monkeypatch: pytest.MonkeyPatch,
    attention_config: SimpleNamespace,
    features: dict[str, Any],
) -> None:
    flash_version = Mock(return_value=2)
    execution = SimpleNamespace(get_flash_attn_version=flash_version)
    monkeypatch.setattr(beam_attn_gpu, "is_available", lambda: True)
    for name, function in vars(execution).items():
        monkeypatch.setattr(beam_attn_gpu, name, function)

    impl = CudaBeamAttentionImpl(**_options(**features))

    expected_window = (
        (features["sliding_window"] - 1, 0) if "sliding_window" in features else (-1, -1)
    )
    assert impl.sliding_window == expected_window
    if "alibi_slopes" in features:
        assert isinstance(impl.alibi_slopes, torch.Tensor)
        assert impl.alibi_slopes.dtype == torch.float32
        assert impl.alibi_slopes.tolist() == features["alibi_slopes"]
    else:
        assert impl.alibi_slopes is None
    assert impl.logits_soft_cap == features.get("logits_soft_cap", 0.0)
    assert impl.vllm_flash_attn_version == 2
    assert impl.prefill_flash_attn_version == 2
    flash_version.assert_called_once_with(requires_alibi="alibi_slopes" in features, head_size=128)
