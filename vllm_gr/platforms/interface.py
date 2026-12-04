# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""GR extension points on vLLM's native platform interface."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol

from vllm.platforms.interface import Platform

if TYPE_CHECKING:
    import torch
    from vllm.config import VllmConfig

    from vllm_gr.config import GRConfig
    from vllm_gr.platforms.admission import BeamLimits
    from vllm_gr.v1.attention.backends.beam_attn_metadata import BeamAttentionMetadata
    from vllm_gr.v1.beam.attention_context import BeamAttentionContext
    from vllm_gr.v1.beam.batch_contracts import BeamBatchRequest


class BeamAttentionExecution(Protocol):
    """Execution methods shared by runners and Beam routing.

    Attention kernel signatures belong to the concrete Impl, which adapts
    its own executor. They are deliberately outside this common protocol.
    """

    def is_available(self) -> bool: ...

    def supports_sinks(self) -> bool: ...

    def reshape_and_cache(
        self,
        key: Any,
        value: Any,
        key_cache: Any,
        value_cache: Any,
        slot_mapping: Any,
        kv_cache_dtype: str,
        k_scale: Any,
        v_scale: Any,
    ) -> None: ...

    def cache_unshared_kv(
        self,
        unshared_key: Any,
        unshared_value: Any,
        curr_key: Any,
        curr_value: Any,
        slot: int,
        decode_step: int,
        beam_session: Any = None,
    ) -> None: ...


class BeamDecodeMetadataBuilder(Protocol):
    """Bind the runner's Decode inputs to its Beam attention metadata."""

    def __call__(
        self,
        *,
        layout: dict[str, list[int]],
        views: dict[str, torch.Tensor],
        session: Any,
        mask: torch.Tensor,
        slots: torch.Tensor,
        block_size: int,
        max_model_len: int,
        num_heads: int,
        num_kv_heads: int,
    ) -> BeamAttentionMetadata: ...


def _building_gr_attention_engine() -> bool:
    """Whether the engine vLLM is building selects GR attention.

    vLLM sets the engine's own configuration for the duration of model
    construction, which is the only time attention classes are resolved, so
    this reads the engine being built rather than process-wide state.
    """
    from vllm.config import get_current_vllm_config_or_none

    from vllm_gr.config import GRAttentionBackend, GRConfig

    config = get_current_vllm_config_or_none()
    return (
        config is not None
        and GRConfig.from_vllm_config(config).attention_backend is GRAttentionBackend.CUSTOM
    )


class GRPlatform(Platform):
    """Select concrete GR implementations; engine state belongs to the runner."""

    native_platform_type: type[Platform] | None = None
    backend_id = "unspecified"
    plugin_distribution: str | None = None
    vendor_distribution: str | None = None
    beam_attention_backend_cls: str | None = None
    canonical_constraint_backend = "platform"
    default_use_v2_model_runner: bool | None = None
    default_worker_decision = False
    supports_sid_stage_vocab = False
    supports_unconstrained = False
    supports_dynamic_width = False

    def get_gr_worker_cls(self) -> str:
        raise NotImplementedError(f"{self.backend_id} has no GR Worker")

    def check_environment(self) -> dict[str, str]:
        from .compat import check_vllm_runtime

        return check_vllm_runtime()

    def prepare_gr_engine(self) -> int:
        return 0

    def check_and_update_gr_config(self, config: VllmConfig) -> None:
        """Validate platform-specific settings after native configuration."""

    def get_beam_limits(self, config: VllmConfig) -> BeamLimits:
        from .admission import BeamLimits
        from .identity import qualified_class_name

        return BeamLimits(
            device_type=self.device_type,
            platform_class=qualified_class_name(type(self)),
            max_decode_rows=None,
            retain_candidate_widths=False,
            constraint_backend=self.canonical_constraint_backend,
            runner_generation="v2" if getattr(config, "use_v2_model_runner", False) else "v1",
            local_kv_heads=None,
            head_size=None,
            supports_unconstrained=self.supports_unconstrained,
            supports_dynamic_width=self.supports_dynamic_width,
            supports_sid_stage_vocab=self.supports_sid_stage_vocab,
        )

    def validate_gr_request(self, config: VllmConfig, request: BeamBatchRequest | None) -> None:
        """Additional device checks, run by the authoritative EngineCore."""

    @classmethod
    def get_attn_backend_cls(
        cls,
        selected_backend,
        attn_selector_config,
        num_heads: int | None = None,
    ) -> str:
        """The single Beam attention selection seam (native Platform contract).

        The Beam backend is answered for the CUSTOM backend only while vLLM is
        building an engine whose GR settings select it; everything else defers
        to the vendor platform through ``super()``. ``CUSTOM`` is also vLLM's
        public slot for separately registered native backends, so the backend
        alone cannot tell a GR engine from an ordinary one. vLLM exposes the
        engine being built through its current configuration, which it sets for
        the duration of model construction. The GR Worker writes the CUSTOM
        field from the engine's GR settings right before building its runner.
        The shared ``AttentionBackendEnum.CUSTOM`` registry slot is never
        claimed, and the resolved class (not an ``AscendAttentionBackend``
        subclass) also keeps vllm-ascend's graph manager on the plain replay
        path.
        """
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        if selected_backend is AttentionBackendEnum.CUSTOM and _building_gr_attention_engine():
            if cls.beam_attention_backend_cls is None:
                raise NotImplementedError(f"{cls.__name__} has no Beam attention backend")
            return cls.beam_attention_backend_cls
        return super().get_attn_backend_cls(
            selected_backend, attn_selector_config=attn_selector_config, num_heads=num_heads
        )

    def get_attention_execution(self) -> BeamAttentionExecution:
        raise NotImplementedError(f"{self.backend_id} has no Beam attention implementation")

    def create_beam_context(
        self, runner: Any, gr_cfg: GRConfig, *, max_batch: int = 1
    ) -> BeamAttentionContext:
        """Construct the runner-owned Beam KV and decision buffers."""
        raise NotImplementedError(f"{self.backend_id} has no Beam context")

    def get_beam_decode_metadata_builder(self, runner: Any) -> BeamDecodeMetadataBuilder:
        """Select the metadata builder for the persistent Decode path."""
        raise NotImplementedError(f"{self.backend_id} has no Beam decode metadata builder")

    def create_constraint_backend(self, table, *, device, dtype, max_rows, max_top_k):
        """Build a worker-owned canonical constraint operator from a validated table."""
        raise NotImplementedError(f"{self.backend_id} has no canonical constraint backend")

    def get_prefill_graph_runner_class(self) -> type:
        raise NotImplementedError(f"{self.backend_id} has no GR prefill graph runner")


class UnspecifiedGRPlatform(GRPlatform):
    """Import and CLI support without an available GR execution platform."""

    device_type = "cpu"
