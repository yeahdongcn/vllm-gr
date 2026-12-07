# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="misc"
"""User KV history validation and page references in the native block pool."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, cast
from unittest.mock import Mock

import msgspec
import pytest
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager

from tests.helpers.beam_requests import make_batch_request
from vllm_gr.config.models import UserKVConfig
from vllm_gr.user_kv import UserKVRef, history_token_digest
from vllm_gr.v1.core.user_kv_cache import UserKVCache, UserKVGraphPolicy

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_utils import KVCacheBlock
    from vllm.v1.engine import EngineCoreRequest

    from vllm_gr.v1.core.user_kv_cache import UserKVSessionState

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


@pytest.fixture
def directory() -> tuple[UserKVCache, SimpleNamespace]:
    empty = KVCacheBlocks(([],))
    manager = SimpleNamespace(
        block_pool=BlockPool(num_gpu_blocks=8, enable_caching=True, hash_block_size=2),
        empty_kv_cache_blocks=empty,
        create_kv_cache_blocks=KVCacheBlocks,
        live_blocks=empty,
    )
    manager.get_blocks = lambda _: manager.live_blocks
    cache = UserKVCache(
        cast(KVCacheManager, manager),
        UserKVConfig(True, "test", 1, 1),
        2,
        Mock(spec=UserKVGraphPolicy),
    )
    return cache, manager


def _stage_history(
    cache: UserKVCache,
    manager: SimpleNamespace,
    request: EngineCoreRequest,
    ref: UserKVRef,
    blocks: list[KVCacheBlock],
) -> UserKVSessionState:
    manager.live_blocks = KVCacheBlocks((blocks,))
    state = cache.admit(request, ref.to_wire(), 4)
    assert request.prompt_token_ids is not None
    cache.plan_prefill(state, len(request.prompt_token_ids))
    cache.stage(state, request.request_id, tuple(block.block_id for block in blocks))
    return state


def test_user_kv_validates_full_history_and_pins_complete_pages(
    directory: tuple[UserKVCache, SimpleNamespace],
) -> None:
    cache, manager = directory
    pool = manager.block_pool
    history, tail = pool.get_new_blocks(2)
    request = make_batch_request().items[0].request
    digest = history_token_digest([1, 2, 3])
    bad = UserKVRef("a", "v1", 3, "0" * 64, "populate")
    with pytest.raises(ValueError, match="history_digest"):
        cache.admit(request, bad.to_wire(), 4)

    populate = UserKVRef("a", "v1", 3, digest, "populate")
    state = _stage_history(cache, manager, request, populate, [history, tail])
    cache.release(state)
    assert state.pending is None
    assert (history.ref_cnt, tail.ref_cnt) == (1, 1)
    reuse = UserKVRef("a", "v1", 3, digest, "reuse")
    query = cache.admit(request, reuse.to_wire(), 4)
    cache.plan_prefill(query, 3)
    assert cache.computed_blocks(query) == (manager.empty_kv_cache_blocks, 0, 0)

    cache.stage(state, request.request_id, (history.block_id, tail.block_id))
    pool.free_blocks((history, tail))
    assert (history.ref_cnt, tail.ref_cnt) == (1, 0)
    assert cache.publish(state)
    cache.release(state)
    cache.plan_prefill(query, 3)
    blocks, computed, boundary = cache.computed_blocks(query)
    assert (blocks.blocks, computed, boundary) == (([history],), 2, 0)

    different_tail = msgspec.structs.replace(request, prompt_token_ids=[1, 2, 4])
    changed = UserKVRef("a", "v1", 3, history_token_digest([1, 2, 4]), "reuse")
    with pytest.raises(ValueError, match="without a new history_version"):
        cache.admit(different_tail, changed.to_wire(), 4)


def test_user_kv_duplicate_publish_releases_its_pin_and_capacity_evicts_idle_history(
    directory: tuple[UserKVCache, SimpleNamespace],
) -> None:
    cache, manager = directory
    pool = manager.block_pool
    history, duplicate, other = pool.get_new_blocks(3)
    request = make_batch_request().items[0].request
    digest = history_token_digest([1, 2, 3])
    populate = UserKVRef("a", "v1", 3, digest, "populate")
    state = _stage_history(cache, manager, request, populate, [history])
    pool.free_blocks((history,))
    assert cache.publish(state)

    duplicate_state = _stage_history(cache, manager, request, populate, [duplicate])
    pool.free_blocks((duplicate,))
    assert (history.ref_cnt, duplicate.ref_cnt) == (1, 1)
    assert cache.publish(duplicate_state)
    assert duplicate_state.pending is None
    assert (history.ref_cnt, duplicate.ref_cnt) == (1, 0)
    cache.release(duplicate_state)
    assert (history.ref_cnt, duplicate.ref_cnt) == (1, 0)

    reuse = UserKVRef("a", "v1", 3, digest, "reuse")
    query = cache.admit(request, reuse.to_wire(), 4)
    cache.plan_prefill(query, 3)
    assert query.source is not None
    assert not cache.evict_idle(query.source)

    other_ref = UserKVRef("b", "v1", 3, digest, "populate")
    other_state = _stage_history(cache, manager, request, other_ref, [other])
    pool.free_blocks((other,))
    assert cache.publish(other_state)
    assert (history.ref_cnt, other.ref_cnt) == (0, 1)
    cache.plan_prefill(query, 3)
    assert cache.computed_blocks(query) == (manager.empty_kv_cache_blocks, 0, 0)


def test_user_kv_reset_restores_pins_on_native_failure(
    directory: tuple[UserKVCache, SimpleNamespace],
) -> None:
    cache, manager = directory
    pool = manager.block_pool
    (history,) = pool.get_new_blocks(1)
    request = make_batch_request().items[0].request
    digest = history_token_digest([1, 2])
    populate = UserKVRef("a", "v1", 2, digest, "populate")
    state = _stage_history(cache, manager, request, populate, [history])
    pool.free_blocks((history,))
    assert cache.publish(state)

    native_calls = []
    outcomes = Mock(side_effect=[False, RuntimeError("native reset failed"), True])

    def native_reset() -> bool:
        native_calls.append(history.ref_cnt)
        if outcomes():
            return bool(pool.reset_prefix_cache())
        return False

    ordinary = pool.get_new_blocks(1)
    assert not cache.reset(native_reset)
    pool.free_blocks(ordinary)
    pool.touch((history,))
    assert not cache.reset(native_reset)
    pool.free_blocks((history,))
    assert native_calls == []

    assert not cache.reset(native_reset)
    assert cache.epoch == 0 and history.ref_cnt == 1
    with pytest.raises(RuntimeError, match="native reset failed"):
        cache.reset(native_reset)
    assert cache.epoch == 0 and history.ref_cnt == 1
    reuse = UserKVRef("a", "v1", 2, digest, "reuse")
    query = cache.admit(request, reuse.to_wire(), 4)
    cache.plan_prefill(query, 3)
    blocks, computed, boundary = cache.computed_blocks(query)
    assert (blocks.blocks, computed, boundary) == (([history],), 2, 0)

    assert cache.reset(native_reset)
    assert native_calls == [0, 0, 0]
    assert cache.epoch == 1 and history.ref_cnt == 0
    cache.plan_prefill(query, 3)
    assert cache.computed_blocks(query) == (manager.empty_kv_cache_blocks, 0, 0)
