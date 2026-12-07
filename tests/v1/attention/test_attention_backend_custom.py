# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

# mypy: disable-error-code="attr-defined,no-untyped-def,no-any-return,misc,arg-type,var-annotated,union-attr,return-value,func-returns-value,no-untyped-call,operator,index,valid-type,no-redef,has-type,type-arg"
from __future__ import annotations

import importlib
import os
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import pytest

from tests.helpers.paths import REPO_ROOT
from vllm_gr.v1.attention.backends.ascend.beam_attn import AscendBeamAttentionBackend
from vllm_gr.v1.attention.backends.cuda import metadata as cuda_metadata
from vllm_gr.v1.attention.backends.cuda.beam_attn import CudaBeamAttentionBackend

ROOT = REPO_ROOT
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class TestCustomAttentionBackendMarker(unittest.TestCase):
    """Verify CUSTOM backend marker persistence across CLI/API paths."""

    @classmethod
    def setUpClass(cls):
        """Apply patches so EngineArgs.create_engine_config is wrapped."""
        from vllm_gr.engine.arg_utils_gr import patch_create_engine_config

        patch_create_engine_config()
        # These tests verify marker reconciliation mechanics, not a platform
        # runner-generation policy. Force ModelRunner V1 so the Ascend
        # platform's own "NPU GR requires ModelRunner V1" admission rule (a
        # real product rule, tested in the platform suites) cannot reject the
        # marker-only configs these fixtures build.
        cls._v2_env = mock.patch.dict(os.environ, {"VLLM_USE_V2_MODEL_RUNNER": "0"})
        cls._v2_env.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls._v2_env.stop()

    def _make_fake_config(self, backend=None, marker=None):
        """Build a lightweight VllmConfig-like object for mocking."""
        from vllm.config import AttentionConfig, VllmConfig

        attention_config = AttentionConfig()
        if backend is not None:
            attention_config.backend = backend
        elif backend is None:
            attention_config.backend = None

        config = VllmConfig(attention_config=attention_config)
        # Model execution is mocked; retain the GR runtime contract on CPU hosts.
        config.scheduler_config.async_scheduling = True
        config.scheduler_config.enable_chunked_prefill = False
        config.scheduler_config.long_prefill_token_threshold = 0
        if marker is not None:
            config.additional_config["vllm_gr"] = {
                "gr": {},
                "attention_backend": marker,
            }
        return config

    @mock.patch("vllm_gr.engine.arg_utils_gr.origin_create_engine_config")
    def test_attention_backend_cli_custom_persists_marker(self, mock_origin_create):
        """--attention-backend CUSTOM persists the marker; the field stays native.

        The Beam intent travels in the GR configuration marker; the platform
        seam resolves it from there. attention_config keeps whatever the
        vendor runtime left (vllm-ascend clears the explicit backend during
        VllmConfig creation), so nothing is restored at engine construction.
        """
        from vllm_gr.engine.arg_utils_gr import create_engine_config

        fake_config = self._make_fake_config()
        mock_origin_create.return_value = fake_config

        class FakeSelf:
            additional_config = {"vllm_gr": {"gr": {}}}
            attention_backend = "CUSTOM"
            attention_config = None

        result = create_engine_config(FakeSelf())

        from vllm_gr.config import GRAttentionBackend, GRConfig

        assert GRConfig.from_vllm_config(result).attention_backend is GRAttentionBackend.CUSTOM
        assert result.attention_config.backend is None

    @mock.patch("vllm_gr.engine.arg_utils_gr.origin_create_engine_config")
    def test_attention_config_backend_custom_persists_marker(self, mock_origin_create):
        """A config-provided CUSTOM backend persists the marker only.

        The engine-args reconciliation keeps the GR marker in sync with the
        requested backend; the native field is never written back.
        """
        from vllm.config import AttentionConfig
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        from vllm_gr.engine.arg_utils_gr import create_engine_config

        fake_config = self._make_fake_config()
        mock_origin_create.return_value = fake_config

        class FakeSelf:
            additional_config = {"vllm_gr": {"gr": {}}}
            attention_backend = None
            attention_config = AttentionConfig(backend=AttentionBackendEnum.CUSTOM)

        result = create_engine_config(FakeSelf())

        from vllm_gr.config import GRAttentionBackend, GRConfig

        assert GRConfig.from_vllm_config(result).attention_backend is GRAttentionBackend.CUSTOM
        assert result.attention_config.backend is None

    @mock.patch("vllm_gr.engine.arg_utils_gr.origin_create_engine_config")
    def test_non_custom_backend_does_not_set_marker(self, mock_origin_create):
        """A native backend leaves the GR attention choice unset.

        The engine carries GR settings, so engine creation takes the GR path;
        without a CUSTOM request the Beam intent stays unset and the native
        field keeps the user's backend.
        """
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        from vllm_gr.config import GRConfig
        from vllm_gr.engine.arg_utils_gr import create_engine_config

        fake_config = self._make_fake_config(backend=AttentionBackendEnum.FLASH_ATTN)
        mock_origin_create.return_value = fake_config

        class FakeSelf:
            additional_config = {"vllm_gr": {"gr": {}}}
            attention_backend = "FLASH_ATTN"
            attention_config = None

        result = create_engine_config(FakeSelf())

        mock_origin_create.assert_called_once()
        assert GRConfig.from_vllm_config(result).attention_backend is None
        assert result.attention_config.backend is AttentionBackendEnum.FLASH_ATTN

    @mock.patch("vllm_gr.engine.arg_utils_gr.origin_create_engine_config")
    def test_explicit_native_backend_conflicts_with_gr_custom(self, mock_origin_create):
        """GR CUSTOM plus an explicit native backend is rejected up front.

        Replacing either choice silently used to leave a beam engine on
        ordinary attention (CUDA) or override the user's backend (Ascend).
        """
        from vllm_gr.engine.arg_utils_gr import create_engine_config

        mock_origin_create.return_value = self._make_fake_config()

        class FakeSelf:
            additional_config = {"vllm_gr": {"gr": {}, "attention-config": {"backend": "CUSTOM"}}}
            attention_backend = "FLASH_ATTN"
            attention_config = None

        with self.assertRaises(ValueError) as caught:
            create_engine_config(FakeSelf())
        self.assertIn("CUSTOM", str(caught.exception))
        self.assertIn("FLASH_ATTN", str(caught.exception))
        mock_origin_create.assert_not_called()

    @mock.patch("vllm_gr.engine.arg_utils_gr.origin_create_engine_config")
    def test_per_kind_native_backend_conflicts_with_requested_custom(self, mock_origin_create):
        """One kind on a native backend would route part of the model away
        from Beam attention, so it is rejected like the global field."""
        from vllm.config import AttentionConfig
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        from vllm_gr.engine.arg_utils_gr import create_engine_config

        mock_origin_create.return_value = self._make_fake_config()

        class FakeSelf:
            additional_config = {"vllm_gr": {"gr": {}}}
            attention_backend = "CUSTOM"
            attention_config = AttentionConfig(
                backend_per_kind={"full_attention": AttentionBackendEnum.FLASH_ATTN}
            )

        with self.assertRaises(ValueError) as caught:
            create_engine_config(FakeSelf())
        self.assertIn("full_attention=FLASH_ATTN", str(caught.exception))
        mock_origin_create.assert_not_called()

    @mock.patch("vllm_gr.engine.arg_utils_gr.origin_create_engine_config")
    def test_auto_native_backend_does_not_conflict_with_gr_custom(self, mock_origin_create):
        """``auto`` asks for automatic selection, not for a native backend.

        vLLM accepts it for ``attention_backend`` in any letter case and
        normalizes it to ``None`` while creating the configuration. The GR
        conflict check runs before that, so it must read the value with the
        same meaning.
        """
        from vllm_gr.config import GRAttentionBackend, GRConfig
        from vllm_gr.engine.arg_utils_gr import create_engine_config

        mock_origin_create.return_value = self._make_fake_config()

        for requested in ("auto", "AUTO"):
            with self.subTest(attention_backend=requested):

                class FakeSelf:
                    additional_config = {
                        "vllm_gr": {"gr": {}, "attention-config": {"backend": "CUSTOM"}}
                    }
                    attention_backend = requested
                    attention_config = None

                result = create_engine_config(FakeSelf())
                assert (
                    GRConfig.from_vllm_config(result).attention_backend is GRAttentionBackend.CUSTOM
                )

        self.assertEqual(mock_origin_create.call_count, 2)


class TestCustomBackendMarkerSerialization(unittest.TestCase):
    """Verify marker survives pickle round-trip."""

    def test_marker_survives_pickle(self):
        """Pickle preserves both backend=CUSTOM and the marker."""
        from vllm.config import AttentionConfig, VllmConfig
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        from vllm_gr.config import GRAttentionBackend, GRConfig
        from vllm_gr.config.parser import parse_gr_config

        config = VllmConfig(attention_config=AttentionConfig())
        config.attention_config.backend = AttentionBackendEnum.CUSTOM
        GRConfig(attention_backend=GRAttentionBackend.CUSTOM).write_to_vllm_config(config)

        _pickle = importlib.import_module("pickle")
        serialized = _pickle.dumps(config)
        restored = _pickle.loads(serialized)

        assert restored.attention_config.backend == AttentionBackendEnum.CUSTOM
        assert parse_gr_config(restored).attention_backend is GRAttentionBackend.CUSTOM


class TestNpuDefaultBlockSize(unittest.TestCase):
    """Guard the vLLM 16 / vLLM-Ascend 128 default mismatch."""

    @staticmethod
    def _config(*, user_specified=False, is_hybrid=False):
        return SimpleNamespace(
            cache_config=SimpleNamespace(
                block_size=16,
                user_specified_block_size=user_specified,
            ),
            model_config=SimpleNamespace(is_hybrid=is_hybrid),
        )

    def test_npu_uses_128_when_block_size_was_not_explicit(self):
        from tests.helpers.ascend_platform import AscendGRPlatform

        config = self._config()
        AscendGRPlatform().check_and_update_gr_config(config)

        assert config.cache_config.block_size == 128

    def test_npu_preserves_explicit_block_size(self):
        from tests.helpers.ascend_platform import AscendGRPlatform

        config = self._config(user_specified=True)
        AscendGRPlatform().check_and_update_gr_config(config)

        assert config.cache_config.block_size == 16

    def test_npu_preserves_hybrid_model_block_size(self):
        from tests.helpers.ascend_platform import AscendGRPlatform

        config = self._config(is_hybrid=True)
        AscendGRPlatform().check_and_update_gr_config(config)

        assert config.cache_config.block_size == 16

    def test_gpu_keeps_vllm_default(self):
        from tests.helpers.cuda_platform import CudaGRPlatform

        config = self._config()
        CudaGRPlatform().check_and_update_gr_config(config)

        assert config.cache_config.block_size == 16


class TestBeamAttentionVllmApiContract(unittest.TestCase):
    """Pin the vLLM 0.30 attention APIs used only on accelerator paths."""

    def test_backend_accepts_native_configuration_validation(self):
        import torch
        from vllm.platforms.interface import DeviceCapability

        from vllm_gr.v1.attention.backends import beam_attn_gpu

        with mock.patch.object(beam_attn_gpu, "is_available", return_value=True):
            reasons = CudaBeamAttentionBackend.validate_configuration(
                head_size=128,
                dtype=torch.bfloat16,
                kv_cache_dtype="auto",
                block_size=16,
                use_mla=False,
                has_sink=False,
                use_sparse=False,
                use_mm_prefix=False,
                use_per_head_quant_scales=False,
                device_capability=DeviceCapability(8, 9),
                attn_type="decoder",
            )
        assert reasons == []

    @pytest.mark.l1
    @pytest.mark.gpu_test
    def test_cuda_platform_routes_gr_engines_to_beam_class(self):
        """The native platform seam answers CUSTOM with the Beam class for the
        GR engine being built and defers to CUDA for every other engine.

        vLLM's selector consults ``GRPlatform.get_attn_backend_cls`` once the
        GR Worker has installed the platform for its process and written the
        engine's Beam intent into the native backend field. CUSTOM is also
        vLLM's slot for separately registered native backends, so the backend
        argument alone cannot tell a GR engine from an ordinary one. The
        slot-era path (register CUSTOM, resolve through CudaPlatform's native
        validation) is gone.
        """
        from vllm.config import VllmConfig, set_current_vllm_config
        from vllm.platforms import cuda as vllm_cuda
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        from vllm_gr.config import GRAttentionBackend, GRConfig
        from vllm_gr.platforms.cuda.platform import CudaGRPlatform

        beam_config = VllmConfig()
        GRConfig(attention_backend=GRAttentionBackend.CUSTOM).write_to_vllm_config(beam_config)
        # An ordinary engine that uses the native CUSTOM slot.
        native_custom = VllmConfig()
        native_custom.attention_config.backend = AttentionBackendEnum.CUSTOM

        with mock.patch.object(
            vllm_cuda.CudaPlatform,
            "get_attn_backend_cls",
            return_value="vendor.answer",
        ):
            # No engine is being built.
            assert (
                CudaGRPlatform.get_attn_backend_cls(AttentionBackendEnum.CUSTOM, object())
                == "vendor.answer"
            )
            with set_current_vllm_config(native_custom):
                assert (
                    CudaGRPlatform.get_attn_backend_cls(AttentionBackendEnum.CUSTOM, object())
                    == "vendor.answer"
                )
            with set_current_vllm_config(beam_config):
                assert CudaGRPlatform.get_attn_backend_cls(
                    AttentionBackendEnum.CUSTOM, object()
                ) == ("vllm_gr.v1.attention.backends.cuda.beam_attn.CudaBeamAttentionBackend")
                assert CudaGRPlatform.get_attn_backend_cls(None, object()) == "vendor.answer"

    @pytest.mark.l2
    @pytest.mark.npu_test
    def test_ascend_platform_routes_gr_engines_to_beam_class(self):
        """Ascend GR engines resolve their backend-specific Beam class.

        ``AscendGRPlatform`` inherits ``GRPlatform.get_attn_backend_cls`` and
        resolves GR engines to ``AscendBeamAttentionBackend``, mirroring the
        CUDA case, while deferring to the Ascend platform for every other
        engine.
        """
        vllm_ascend = pytest.importorskip("vllm_ascend", reason="Ascend runtime is not installed")
        from vllm.config import VllmConfig, set_current_vllm_config
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        from vllm_gr.config import GRAttentionBackend, GRConfig
        from vllm_gr.platforms.ascend.platform import AscendGRPlatform

        beam_config = VllmConfig()
        GRConfig(attention_backend=GRAttentionBackend.CUSTOM).write_to_vllm_config(beam_config)
        # An ordinary engine that uses the native CUSTOM slot.
        native_custom = VllmConfig()
        native_custom.attention_config.backend = AttentionBackendEnum.CUSTOM

        with mock.patch.object(
            vllm_ascend.platform.NPUPlatform,
            "get_attn_backend_cls",
            return_value="vendor.answer",
        ):
            # No engine is being built.
            assert (
                AscendGRPlatform.get_attn_backend_cls(AttentionBackendEnum.CUSTOM, object())
                == "vendor.answer"
            )
            with set_current_vllm_config(native_custom):
                assert (
                    AscendGRPlatform.get_attn_backend_cls(AttentionBackendEnum.CUSTOM, object())
                    == "vendor.answer"
                )
            with set_current_vllm_config(beam_config):
                assert AscendGRPlatform.get_attn_backend_cls(
                    AttentionBackendEnum.CUSTOM, object()
                ) == ("vllm_gr.v1.attention.backends.ascend.beam_attn.AscendBeamAttentionBackend")
                assert AscendGRPlatform.get_attn_backend_cls(None, object()) == "vendor.answer"

    def test_backend_pins_ascend_kv_cache_shape(self):
        """vLLM 0.30 dropped the base-class method; the NPU runner calls it."""
        from vllm import envs as vllm_envs

        def shape_for(layout):
            with mock.patch.object(vllm_envs, "VLLM_KV_CACHE_LAYOUT", layout):
                return AscendBeamAttentionBackend.get_kv_cache_shape(8, 128, 2, 64)

        # Default (unset) and the token-major NHD view.
        assert shape_for(None) == (2, 8, 128, 2, 64)
        assert shape_for("NHD") == (2, 8, 128, 2, 64)
        # Head-major layouts switch the block/head axes, matching vllm-ascend.
        assert shape_for("HND") == (2, 8, 2, 128, 64)
        assert shape_for("LBHNC") == (2, 8, 2, 128, 64)

    def test_impl_accepts_vllm_sinks_keyword(self):
        """Attention forwards extra implementation arguments as ``sinks``."""
        import inspect

        from vllm_gr.v1.attention.backends.beam_attn import BeamAttentionImpl

        parameters = inspect.signature(BeamAttentionImpl.__init__).parameters
        assert "sinks" in parameters
        assert "running_sinks" not in parameters

    def test_fa3_scheduler_uses_num_heads_kv_keyword(self):
        """FA3 requires the scheduler keyword ``num_heads_kv``."""
        from types import SimpleNamespace

        import torch

        builder = object.__new__(cuda_metadata.CudaBeamAttentionMetadataBuilder)
        builder.aot_schedule = True
        builder.cache_config = SimpleNamespace(cache_dtype="auto")
        builder.kv_cache_dtype = torch.bfloat16
        builder.num_heads_q = 16
        builder.num_kv_heads = 4
        builder.headdim = 128
        builder.block_size = 16
        builder.aot_sliding_window = (-1, -1)

        with mock.patch.object(
            cuda_metadata,
            "get_scheduler_metadata",
            return_value={},
        ) as scheduler:
            cuda_metadata.get_schedule(
                builder,
                batch_size=2,
                cu_query_lens=torch.tensor([0, 1, 2], dtype=torch.int32),
                max_query_len=1,
                seqlens=torch.tensor([8, 8], dtype=torch.int32),
                max_seq_len=8,
                causal=True,
                max_num_splits=0,
                scheduler=cuda_metadata.get_scheduler_metadata,
            )

        kwargs = scheduler.call_args.kwargs
        assert kwargs["num_heads_kv"] == 4
        assert "num_kv_heads" not in kwargs

    def test_batch_invariant_forces_single_flash_attention_split(self):
        from vllm_gr.v1.attention.backends import beam_attn_gpu

        with mock.patch.object(beam_attn_gpu.envs, "VLLM_BATCH_INVARIANT", True):
            assert beam_attn_gpu._num_splits(0) == 1
            assert beam_attn_gpu._num_splits(7) == 1
        with mock.patch.object(beam_attn_gpu.envs, "VLLM_BATCH_INVARIANT", False):
            assert beam_attn_gpu._num_splits(0) == 0
            assert beam_attn_gpu._num_splits(7) == 7


if __name__ == "__main__":
    unittest.main()


pytestmark = pytest.mark.cpu_test
