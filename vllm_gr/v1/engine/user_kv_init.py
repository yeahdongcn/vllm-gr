# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Bind the opt-in User KV directory to the ready EngineCore."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from vllm.v1.kv_cache_interface import FullAttentionSpec

from vllm_gr.v1.core.user_kv_cache import UserKVCache

if TYPE_CHECKING:
    from vllm_gr.config.models import GRConfig


def init_user_kv_cache(engine: Any, config: GRConfig) -> None:
    """Validate native storage before probing captured graphs or binding the directory."""
    from vllm_gr.platforms import get_current_gr_platform

    manager = engine.scheduler.kv_cache_manager
    groups = manager.kv_cache_config.kv_cache_groups
    spec = groups[0].kv_cache_spec if len(groups) == 1 else None
    if (
        type(spec) is not FullAttentionSpec
        or spec.sliding_window is not None
        or spec.attention_chunk_size is not None
        or spec.non_causal
        or spec.block_size != engine.scheduler.cache_config.block_size
        or not manager.enable_caching
    ):
        raise ValueError("gr.user_kv requires one dense KV group with native prefix caching")
    max_blocks = config.user_kv.max_blocks
    assert max_blocks is not None
    if max_blocks >= manager.block_pool.num_gpu_blocks - 1:
        raise ValueError("gr.user_kv.max_blocks must leave native KV capacity available")
    platform = get_current_gr_platform(required=False)
    policy = platform.get_user_kv_graph_policy(engine.model_executor)
    engine.scheduler._gr_user_kv_cache = UserKVCache(
        manager, config.user_kv, spec.block_size, policy
    )
