# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Contracts for the built-in CUDA and NPU integrations."""

from __future__ import annotations

import sys
from textwrap import dedent
from types import ModuleType
from unittest import mock

import pytest

from tests.helpers.ascend_platform import AscendGRPlatform
from tests.helpers.cuda_platform import CudaGRPlatform
from tests.helpers.vllm_subprocess import run_vllm_script

cuda = CudaGRPlatform()
npu = AscendGRPlatform()


@pytest.mark.l1  # type: ignore[misc]
def test_cuda_startup_preserves_native_runner_fallback() -> None:
    # Isolate native config from vllm-ascend monkey patches in other tests.
    run_vllm_script(
        dedent("""
            import os
            from types import SimpleNamespace
            from unittest.mock import patch

            import pytest
            from vllm import platforms
            from vllm.config import vllm as native

            from tests.helpers.cuda_platform import CudaGRPlatform
            from vllm_gr.engine.startup import configure_model_runner_default

            class Config(SimpleNamespace):
                use_v2_model_runner = native.VllmConfig.use_v2_model_runner
                _get_v2_model_runner_unsupported_features = (
                    native.VllmConfig._get_v2_model_runner_unsupported_features
                )

            config = Config(
                attention_config=SimpleNamespace(hisparse_config=None),
                model_config=SimpleNamespace(logits_processors=[]),
                speculative_config=None,
                compilation_config=SimpleNamespace(
                    mode=native.CompilationMode.NONE,
                    pass_config=SimpleNamespace(enable_sp=False),
                ),
                parallel_config=SimpleNamespace(
                    distributed_executor_backend=None,
                    use_ubatching=False,
                    enable_elastic_ep=False,
                ),
                cache_config=SimpleNamespace(mamba_cache_mode="none"),
            )
            runner_flag = "VLLM_USE_V2_MODEL_RUNNER"
            with (
                patch.dict(os.environ),
                patch.object(native, "HAS_TRITON", True),
                patch.object(platforms, "current_platform", SimpleNamespace(is_rocm=lambda: False)),
                patch("importlib.metadata.entry_points", return_value=()),
                patch("vllm_gr.platforms.get_current_gr_platform", CudaGRPlatform),
            ):
                os.environ.pop(runner_flag, None)
                configure_model_runner_default()
                assert config.use_v2_model_runner is True
                config.model_config.logits_processors = ["example.CustomLogitsProcessor"]
                assert config.use_v2_model_runner is False

                os.environ[runner_flag] = "1"
                configure_model_runner_default()
                assert config.use_v2_model_runner is True
                with pytest.raises(ValueError, match="custom logits processors"):
                    native.VllmConfig._validate_v2_model_runner(config)

                os.environ[runner_flag] = "0"
                configure_model_runner_default()
                config.model_config.logits_processors = []
                assert config.use_v2_model_runner is False
            """)
    )


def test_cuda_runtime_patch_is_noop() -> None:
    assert cuda.prepare_gr_engine() == 0


def test_npu_runtime_patches_preserve_order_and_sum_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_gr.platforms.ascend import config_patch, spawn_patch

    events = []

    def spawn() -> bool:
        events.append("spawn")
        return True

    monkeypatch.setattr(spawn_patch, "apply_npu_spawn_patch", spawn)
    monkeypatch.setattr(
        config_patch, "apply_engine_core_config_sanitizer", lambda cls: events.append("sanitize")
    )
    assert npu.prepare_gr_engine() == 1
    assert events == ["spawn", "sanitize"]


def test_cuda_environment_check_validates_platform_and_versions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_gr.platforms import compat

    platforms = ModuleType("vllm.platforms")
    from tests.helpers.native_platform import native_platform

    monkeypatch.setattr(
        platforms, "current_platform", native_platform("CUDA", "cuda"), raising=False
    )
    monkeypatch.setitem(sys.modules, "vllm.platforms", platforms)

    report = {"vllm": "0.30.0"}
    check_versions = mock.Mock(return_value=report)
    monkeypatch.setattr(compat, "check_vllm_runtime", check_versions)

    assert cuda.check_environment() == {
        "vllm": "0.30.0",
        "platform": "cuda",
    }
    check_versions.assert_called_once_with()

    monkeypatch.setattr(
        platforms, "current_platform", native_platform("ROCM", "cuda"), raising=False
    )
    with pytest.raises(RuntimeError, match="requires the native CUDA platform"):
        cuda.check_environment()


pytestmark = pytest.mark.cpu_test
