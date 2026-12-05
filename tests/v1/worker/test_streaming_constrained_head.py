# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Host coverage for shared CUDA projection eligibility and planning."""

from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from vllm import envs
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod,
    VocabParallelEmbedding,
)

from tests.helpers.gr_config import engine_config
from vllm_gr.constraints.cuda_backend import CUDAConstraintBackend
from vllm_gr.v1.worker.cuda.head_projection import (
    ProjectionSliceWorkspace,
    close_head_slice_workspace,
    eligible_head,
    head_slice_plan,
)
from vllm_gr.v1.worker.cuda.streaming_constrained_head import StreamingConstrainedHead

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def plain_head(weight: torch.Tensor) -> Any:
    """Use the production embedding method without initializing distributed groups."""
    head = VocabParallelEmbedding.__new__(VocabParallelEmbedding)
    torch.nn.Module.__init__(head)
    head.weight = torch.nn.Parameter(weight, requires_grad=False)
    head.quant_method = UnquantizedEmbeddingMethod()
    return head


def test_shared_slice_budget_includes_legal_candidates() -> None:
    rows, vocab, itemsize = 1024, 65536, 2
    budget = rows * 16384 * itemsize
    assert head_slice_plan(rows, vocab, itemsize, 16384, 1024, budget) == (True, 16384)
    assert head_slice_plan(rows, vocab, itemsize, 16384, 1024, budget, extra_bytes_per_row=512) == (
        False,
        0,
    )
    assert head_slice_plan(
        rows, vocab, itemsize, 32768, 1024, budget + rows * 512, extra_bytes_per_row=512
    ) == (True, 16384)


def test_explicit_width_can_fit_a_medium_constraint_window() -> None:
    kwargs = {"alignment": 2048, "extra_bytes_per_row": 8192 * 2 + 8}
    assert head_slice_plan(1024, 24576, 2, -1, 1024, 128 * 2**20, **kwargs) == (False, 0)
    assert head_slice_plan(128, 24576, 2, 8192, 1024, 128 * 2**20, min_cols=2048, **kwargs) == (
        True,
        8192,
    )


def test_workspace_reuses_capacity_until_a_larger_trie_would_exceed_budget() -> None:
    workspace = ProjectionSliceWorkspace(torch.device("cpu"))
    budget = 16 * ((8 + 4) * 2 + 8)
    large = workspace.acquire_constrained(16, 8, 4, torch.bfloat16, budget)
    small = workspace.acquire_constrained(4, 8, 4, torch.bfloat16, budget)
    assert [t.shape[0] for t in small] == [4, 4, 4]
    assert [t.data_ptr() for t in large] == [t.data_ptr() for t in small]
    assert workspace.workspace_bytes == budget

    expanded = workspace.acquire_constrained(4, 8, 16, torch.bfloat16, budget)
    assert expanded[0].data_ptr() != large[0].data_ptr()
    assert expanded[1].shape == (4, 16)
    assert workspace.workspace_bytes == 4 * ((8 + 16) * 2 + 8) < budget


def test_projection_workspace_cleanup_is_independent_of_constraints() -> None:
    from vllm_gr.v1.worker.model_runner_patch import close_constraint_backend

    backend, workspace = Mock(), Mock()
    runner = SimpleNamespace(constraint_backend=backend, _gr_head_slice_workspace=workspace)
    close_constraint_backend(runner)
    backend.close.assert_called_once()
    workspace.release.assert_not_called()
    close_head_slice_workspace(runner)
    close_head_slice_workspace(runner)
    workspace.release.assert_called_once()
    assert not hasattr(runner, "_gr_head_slice_workspace")


def test_prewarm_oom_rejects_publication_and_closes_candidate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.helpers.gr_config import update_worker_config
    from vllm_gr.constraints.versioned_table import INITIAL_CONSTRAINT_VERSION
    from vllm_gr.v1.worker import hot_update
    from vllm_gr.v1.worker.cuda import streaming_constrained_head

    old, candidate = Mock(vocab_slice=None), Mock(vocab_slice=None)
    old.info.table_metadata.trie_count = candidate.info.table_metadata.trie_count = 2
    worker = SimpleNamespace(device="cuda", vllm_config=engine_config(head_slice=8192))
    update_worker_config(worker, beam_max_width=4)
    prewarm = Mock(side_effect=torch.OutOfMemoryError("prewarm out of memory"))
    monkeypatch.setattr(streaming_constrained_head, "prewarm_streaming_constrained_head", prewarm)
    monkeypatch.setattr(hot_update, "_load_trie", Mock(return_value=candidate))
    manager = hot_update.versioned_constraint_table(worker, old)

    with pytest.raises(torch.OutOfMemoryError, match="prewarm out of memory"):
        manager.reload("candidate", "new")
    prewarm.assert_called_once_with(worker, candidate, 4)
    candidate.close.assert_called_once()
    old.close.assert_not_called()
    assert manager.version == INITIAL_CONSTRAINT_VERSION and manager.get() is old


@pytest.mark.parametrize(  # type: ignore[misc]
    "head_dtype,batch_invariant,eligible",
    [
        (None, False, True),
        (torch.bfloat16, False, True),
        (torch.float16, False, False),
        (torch.float32, False, False),
        (None, True, False),
    ],
)
def test_streaming_uses_shared_native_projection_guard(
    monkeypatch: pytest.MonkeyPatch,
    head_dtype: torch.dtype | None,
    batch_invariant: bool,
    eligible: bool,
) -> None:
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", batch_invariant)
    vocab = 24576
    with FakeTensorMode():
        backend = Mock(spec=CUDAConstraintBackend, projected_vocab_window=(0, vocab))
        backend.candidate_capacity.return_value = 4
        processor = LogitsProcessor.__new__(LogitsProcessor)
        torch.nn.Module.__init__(processor)
        processor.org_vocab_size = vocab
        processor.head_dtype = head_dtype
        processor.logits_as_input = False
        processor.soft_cap = None
        processor.scale = 1.0
        worker = SimpleNamespace(
            vllm_config=engine_config(head_slice=16384),
            parallel_config=SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1),
            model_config=SimpleNamespace(),
            model=SimpleNamespace(
                lm_head=plain_head(torch.empty((vocab, 32), device="cuda", dtype=torch.bfloat16)),
                logits_processor=processor,
            ),
        )
        assert (eligible_head(worker) is not None) == eligible
        assert (StreamingConstrainedHead.for_worker(worker, backend, 4, 4) is not None) == eligible
