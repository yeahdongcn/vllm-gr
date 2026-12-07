# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Integration coverage for native attention selection on Ascend NPU."""

from __future__ import annotations

from unittest import mock

import pytest
import torch

pytestmark = pytest.mark.npu_test


def _require_npu_runtime() -> None:
    try:
        import torch_npu  # noqa: F401
    except ImportError as exc:
        pytest.skip(f"torch-npu is not installed: {exc}")

    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("Ascend NPU is not available")

    from vllm.platforms import current_platform

    if current_platform.device_type != "npu":
        pytest.skip(
            f"vLLM did not select the NPU platform: device_type={current_platform.device_type!r}"
        )


def test_native_backend_loads_after_normal_ascend_op_registration() -> None:
    """Worker-style Ascend initialization can load its native attention backend."""
    _require_npu_runtime()

    import vllm.v1.attention.selector as selector_mod
    from vllm.config import AttentionConfig, VllmConfig, set_current_vllm_config
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    from vllm.v1.attention.selector import AttentionSelectorConfig
    from vllm_ascend.ascend_config import clear_ascend_config, init_ascend_config
    from vllm_ascend.utils import register_ascend_customop

    from vllm_gr.config import GRAttentionBackend, GRConfig
    from vllm_gr.platforms import (
        fence_attention_selection_cache,
        install_gr_platform_on_worker,
    )
    from vllm_gr.platforms.ascend.environment import check_ascend_environment
    from vllm_gr.v1.attention.backends.ascend.beam_attn import (
        AscendBeamAttentionBackend as BeamAttentionBackend,
    )

    check_ascend_environment(require_npu_platform=True)

    config = VllmConfig(attention_config=AttentionConfig())
    config.attention_config.backend = None
    config.cache_config.block_size = 128
    beam_config = VllmConfig(attention_config=AttentionConfig())
    GRConfig(attention_backend=GRAttentionBackend.CUSTOM).write_to_vllm_config(beam_config)
    beam_config.cache_config.block_size = 128

    # AscendWorker.init_device() registers Ascend ops before model/backend use.
    # This test has no real model_config, so use the registration entry point's
    # supported no-config path. vLLM's bundled triton_kernels target standard
    # GPU Triton and are incompatible with Triton-Ascend; they are unrelated to
    # the native Ascend kernels covered here, so report them as unavailable
    # while the registration modules are imported.
    #
    # register_ascend_customop() writes process-global state (vLLM's
    # op_registry_oot and vllm-ascend's _ASCEND_CUSTOMOP_IS_REIGISTERED) that
    # nothing later in the process undoes. Leaving it installed makes every
    # subsequent LogitsProcessor construction in the same pytest process
    # resolve to AscendLogitsProcessor, whose _get_logits reads
    # lm_head.parallel_mode — an attribute the CPU fakes in other test modules
    # do not model. Restore both so the registration stays local to this test.
    from vllm.model_executor.custom_op import op_registry_oot
    from vllm_ascend import utils as ascend_utils

    saved_registry = dict(op_registry_oot)
    saved_flag = ascend_utils._ASCEND_CUSTOMOP_IS_REIGISTERED
    import vllm.platforms as vllm_platforms

    saved_platform = vllm_platforms.current_platform
    try:
        with mock.patch(
            "vllm.utils.import_utils.has_triton_kernels",
            return_value=False,
        ):
            register_ascend_customop()
        # Worker-style: installing the GR platform takes the process's
        # platform slot; an engine without Beam attention keeps the native
        # field and must still resolve the native vendor backend.
        install_gr_platform_on_worker(config)
        assert config.attention_config.backend is None

        selector_config = AttentionSelectorConfig(
            head_size=64,
            dtype=torch.float16,
            kv_cache_dtype=None,
            block_size=config.cache_config.block_size,
        )
        with set_current_vllm_config(config):
            # Engine startup runs NPUPlatform.check_and_update_config, whose
            # step 5 initializes the Ascend config before any backend
            # selection; rc2's get_attn_backend_cls reads rl_config from it
            # during FA3 validation before falling back to the registered
            # plugin backend. Mirror that ordering for every native
            # resolution below, then restore the unset state for the rest of
            # the process.
            init_ascend_config(config)
            try:
                backend = selector_mod._cached_get_attn_backend(None, selector_config)
                # An ordinary engine may resolve under the native CUSTOM slot
                # as well; the vendor platform answers both.
                assert (
                    selector_mod._cached_get_attn_backend(
                        AttentionBackendEnum.CUSTOM, selector_config
                    )
                    is backend
                )

                # A GR engine in the same process: its Worker writes the Beam
                # intent into the native field, and the seam answers CUSTOM
                # with Beam only while that engine is being built.
                assert install_gr_platform_on_worker(beam_config) is False
                assert beam_config.attention_config.backend is AttentionBackendEnum.CUSTOM
                with set_current_vllm_config(beam_config):
                    beam_backend = selector_mod._cached_get_attn_backend(
                        AttentionBackendEnum.CUSTOM, selector_config
                    )
                assert selector_mod._cached_get_attn_backend(None, selector_config) is backend

                # The GR engine finished building its attention layers. An
                # ordinary engine that uses the native CUSTOM slot, resolved
                # afterwards in the same process and with the same selector
                # geometry, must be answered by the vendor platform again.
                fence_attention_selection_cache()
                assert (
                    selector_mod._cached_get_attn_backend(
                        AttentionBackendEnum.CUSTOM, selector_config
                    )
                    is backend
                )
            finally:
                clear_ascend_config()
    finally:
        op_registry_oot.clear()
        op_registry_oot.update(saved_registry)
        ascend_utils._ASCEND_CUSTOMOP_IS_REIGISTERED = saved_flag
        vllm_platforms.current_platform = saved_platform
        selector_mod._cached_get_attn_backend.cache_clear()

    assert backend is not BeamAttentionBackend
    assert backend.__module__.startswith("vllm_ascend.")
    assert config.cache_config.block_size in backend.get_supported_kernel_block_sizes()
    assert beam_backend is BeamAttentionBackend
