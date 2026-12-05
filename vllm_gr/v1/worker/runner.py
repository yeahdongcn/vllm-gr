# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Model-owned GR attention and execute/sample lifecycle helpers."""

import logging
from functools import wraps
from typing import Any

from vllm_gr.config import GRAttentionBackend, GRConfig

logger = logging.getLogger(__name__)


def close_gr_attention(runner: Any) -> None:
    """Clear model readiness; buffers and graphs belong to the concrete runner."""
    runner._gr_ready = False
    runner._gr_loaded_config = None
    runner._gr_attention_layers = ()


def initialize_gr_attention(runner: Any) -> None:
    """Validate the Backend/Impl pairs that native model construction selected."""
    from vllm.v1.attention.backend import AttentionBackend, AttentionType

    from vllm_gr.v1.attention.backends.beam_attn import (
        BeamAttentionBackend,
        BeamAttentionImpl,
    )

    close_gr_attention(runner)
    gr = GRConfig.from_vllm_config(runner.vllm_config)
    layers = []
    if gr.attention_backend is GRAttentionBackend.CUSTOM:
        model = runner.get_model() if callable(getattr(runner, "get_model", None)) else runner.model
        for layer in model.modules():
            backend = getattr(layer, "attn_backend", None)
            if not isinstance(backend, type) or not issubclass(backend, AttentionBackend):
                continue
            if not issubclass(backend, BeamAttentionBackend):
                # Native encoder and cross-attention layers do not use Beam decoder KV.
                if getattr(layer, "attn_type", None) in (
                    AttentionType.ENCODER,
                    AttentionType.ENCODER_ONLY,
                    AttentionType.ENCODER_DECODER,
                ):
                    continue
                raise RuntimeError(
                    "GR CUSTOM attention misrouted a layer to a native attention backend"
                )
            impl_cls = backend.get_impl_cls()
            if impl_cls is BeamAttentionImpl:
                raise RuntimeError(
                    "GR Beam attention backend must declare a concrete implementation"
                )
            if not isinstance(getattr(layer, "impl", None), impl_cls):
                raise RuntimeError(
                    "GR Beam attention layer does not match its selected Backend/Impl"
                )
            layers.append(layer)
        if not layers:
            raise RuntimeError(
                "GR attention backend CUSTOM selected but no Beam attention layers were "
                "constructed: the platform attention seam misrouted this engine to native attention"
            )
    runner._gr_loaded_config = gr
    runner._gr_attention_layers = tuple(layers)
    runner._gr_pending_stage_sample = False
    runner._gr_ready = True


def load_gr_model(original, *, close_runtime=None):
    """Initialize model-owned resources and unwind a failed load."""

    @wraps(original)
    def load(self, *args, **kwargs):
        if getattr(self, "_gr_pending_stage_sample", False) is not False:
            raise RuntimeError("GR sampling must consume the previous dispatch before model reload")
        if close_runtime is not None:
            close_runtime(self)
        close_gr_attention(self)
        expected_gr = GRConfig.from_vllm_config(self.vllm_config)
        try:
            result = original(self, *args, **kwargs)
            if GRConfig.from_vllm_config(self.vllm_config) != expected_gr:
                raise RuntimeError("GR configuration changed while loading the model")
            initialize_gr_attention(self)
            return result
        except BaseException:
            from vllm_gr.v1.worker.model_runner_patch import close_constraint_backend

            try:
                if close_runtime is not None:
                    close_runtime(self)
            except Exception:
                logger.exception("Failed to release runtime after model load failure")
            try:
                close_constraint_backend(self)
            except Exception:
                logger.exception("Failed to release constraints after model load failure")
            raise
        finally:
            # Model construction resolved this engine's attention classes.
            # vLLM's selector cache does not key on the engine and CUSTOM is
            # shared with native custom backends, so a later engine in this
            # process must not be answered from these entries. This runs for
            # a failed load too, which may have constructed some layers.
            from vllm_gr.platforms import fence_attention_selection_cache

            fence_attention_selection_cache()

    return load


def sample_gr_tokens(original):
    """Preserve the native BatchQueue execute/sample error boundary."""

    @wraps(original)
    def sample(self, *args, **kwargs):
        pending = getattr(self, "_gr_pending_stage_sample", False)
        if pending is False:
            return original(self, *args, **kwargs)
        self._gr_pending_stage_sample = False
        if isinstance(pending, Exception):
            raise pending
        return self.sample_gr_stage(*args, **kwargs)

    return sample


def require_gr_runner(runner):
    if not getattr(runner, "_gr_ready", False):
        raise RuntimeError("GR stage received before model initialization")
