# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="misc"

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from tests.constraints.test_table import make_table
from vllm_gr.config import ConstraintBackendKind, ConstraintTableSpec
from vllm_gr.constraints import loader
from vllm_gr.constraints.artifact import save_constraint_table_artifact
from vllm_gr.constraints.artifact_compiler import ConstraintTableArtifactCompiler
from vllm_gr.constraints.backend import (
    INVALID_LOGIT,
    ConstraintBackendInfo,
    ConstraintMetadata,
    HostRoots,
    SelectionRequest,
)
from vllm_gr.constraints.json_compiler import compile_relations_json
from vllm_gr.constraints.loader import load_constraint_backend
from vllm_gr.constraints.npu_backend import NPUConstraintBackend
from vllm_gr.constraints.table import CONSTRAINT_TABLE_TENSOR_NAMES
from vllm_gr.ops.rec_constrained_topk import rec_constrained_topk_torch


def _backend(op: Callable[..., tuple[torch.Tensor, torch.Tensor]]) -> NPUConstraintBackend:
    table = make_table()
    tensors = {
        name: torch.from_numpy(np.array(getattr(table, name), copy=True))
        for name in CONSTRAINT_TABLE_TENSOR_NAMES
    }
    return NPUConstraintBackend(
        **tensors,
        info=ConstraintBackendInfo(
            table_metadata=table.metadata,
            backend=ConstraintBackendKind.NPU,
            max_top_k=4,
            max_rows=2,
            host_memory_bytes=0,
            device_memory_bytes=table.total_bytes,
        ),
        op=op,
    )


def _reference_op(*args: object) -> tuple[torch.Tensor, torch.Tensor]:
    tokens, logprobs = rec_constrained_topk_torch(*args)
    return tokens.to(torch.int32), logprobs


def _metadata(step: int = 0, top_k: int = 2) -> ConstraintMetadata:
    return ConstraintMetadata(
        prefix_token_ids=torch.tensor([[1, 2, 0]], dtype=torch.int32),
        temperatures=torch.ones(1, dtype=torch.float32),
        current_step=step,
        top_k=top_k,
    )


@pytest.mark.cpu_test
@pytest.mark.l1
def test_npu_backend_is_not_publicly_callable_until_ready() -> None:
    backend = _backend(_reference_op)
    with pytest.raises(RuntimeError, match="not ready"):
        backend.select(torch.zeros(1, 6), _metadata())

    backend.select_for_readiness(torch.zeros(1, 6), _metadata())
    backend.mark_ready()
    output = backend.select(torch.zeros(1, 6), _metadata())
    assert output.token_ids.dtype == torch.int32


@pytest.mark.cpu_test
@pytest.mark.l1
def test_npu_backend_derives_validity_without_reading_logprob_values() -> None:
    def op(*args: object) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.tensor([[4, 2, 0]], dtype=torch.int32),
            torch.tensor([[0.0, INVALID_LOGIT, INVALID_LOGIT]]),
        )

    output = _backend(op).select_for_readiness(
        torch.zeros(1, 6),
        _metadata(step=1, top_k=3),
    )

    assert output.valid_mask.is_contiguous()
    assert output.valid_mask.tolist() == [[True, True, False]]


@pytest.mark.cpu_test
@pytest.mark.l1
@pytest.mark.parametrize(
    ("bad_op", "message"),
    [
        (lambda *args: (torch.zeros(1, 1, dtype=torch.int32), torch.zeros(1, 1)), "shape"),
        (lambda *args: (torch.zeros(1, 2, dtype=torch.int64), torch.zeros(1, 2)), "int32"),
        (
            lambda *args: (
                torch.zeros(1, 2, dtype=torch.int32),
                torch.zeros(1, 2, dtype=torch.float16),
            ),
            "float32",
        ),
        (
            lambda *args: (
                torch.zeros(1, 4, dtype=torch.int32)[:, ::2],
                torch.zeros(1, 2),
            ),
            "contiguous",
        ),
        (
            lambda *args: (
                torch.zeros(1, 2, dtype=torch.int32, device="meta"),
                torch.zeros(1, 2, device="meta"),
            ),
            "device",
        ),
    ],
)
def test_npu_backend_rejects_raw_operator_contract_errors(
    bad_op: Callable[..., tuple[torch.Tensor, torch.Tensor]],
    message: str,
) -> None:
    backend = _backend(bad_op)
    with pytest.raises(RuntimeError, match=message):
        backend.select_for_readiness(torch.zeros(1, 6), _metadata())


@pytest.mark.cpu_test
@pytest.mark.l1
def test_npu_backend_passes_the_six_tensors_and_exact_attributes() -> None:
    captured: dict[str, tuple[object, ...]] = {}

    def op(*args: object) -> tuple[torch.Tensor, torch.Tensor]:
        captured["args"] = args
        return torch.zeros(1, 2, dtype=torch.int32), torch.zeros(1, 2)

    backend = _backend(op)
    backend.select_for_readiness(torch.zeros(1, 6), _metadata(step=2))
    args = captured["args"]
    assert len(args) == 13
    prefixes = args[1]
    assert isinstance(prefixes, torch.Tensor)
    assert tuple(prefixes.shape) == (1, 1, 3)
    assert args[9:] == (2, 2, 2, 2)


@pytest.mark.cpu_test
@pytest.mark.l1
def test_select_request_keeps_host_roots_out_of_device_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_gr.constraints import npu_backend as npu_backend_module

    def forbidden(request: object) -> object:
        raise AssertionError("HostRoots must not be converted into device trie_ids")

    backend = _backend(_reference_op)
    backend.mark_ready()
    request = SelectionRequest(
        prefixes=torch.tensor([[1, 2, 0]], dtype=torch.int32),
        temperatures=torch.ones(1, dtype=torch.float32),
        step=0,
        top_k=2,
        routing=HostRoots((0,)),
    )
    monkeypatch.setattr(npu_backend_module, "metadata_from_request", forbidden)
    result = backend.select_request(torch.zeros(1, 6), request)
    assert tuple(result.token_ids.shape) == (1, 2)
    assert result.token_ids.dtype == torch.int32


@pytest.mark.cpu_test
@pytest.mark.l1
def test_npu_close_is_idempotent_preserves_info_and_releases_owned_state() -> None:
    backend = _backend(_reference_op)
    info = backend.info
    backend.close()
    backend.close()
    assert backend.info == info
    assert backend._op is None  # noqa: SLF001
    assert backend._first_token_ids is None  # noqa: SLF001
    with pytest.raises(RuntimeError, match="closed"):
        backend.select(torch.zeros(1, 6), _metadata())


@pytest.fixture
def execution_tokenizer() -> MagicMock:
    result = MagicMock()
    result.convert_tokens_to_ids.side_effect = lambda values: [int(value) for value in values]
    result.get_vocab.return_value = {str(i): i for i in range(100)}
    return result


@pytest.mark.npu_test
@pytest.mark.l2
@pytest.mark.usefixtures("require_npu_constrained_topk")
@pytest.mark.parametrize(
    "dtype",
    [
        torch.float16,
        pytest.param(
            torch.bfloat16,
            marks=pytest.mark.skip(
                reason=(
                    "BF16 top_k=256 readiness precision needs revalidation; "
                    "https://github.com/vllm-project/vllm-gr/issues/639"
                )
            ),
        ),
        torch.float32,
    ],
)
def test_real_npu_loader_passes_step_zero_one_two_at_top_k_256(
    tmp_path: Path,
    dtype: torch.dtype,
) -> None:
    """The fused-op readiness gate must accept all three constraint steps."""
    path = tmp_path / "table.safetensors"
    digest = save_constraint_table_artifact(make_table(), path)
    config = ConstraintTableSpec(
        enabled=True,
        backend=ConstraintBackendKind.NPU,
        path=str(path),
        artifact_digest=digest,
        tokenizer_digest="sha256:" + "b" * 64,
        max_top_k=256,
    )
    backend = load_constraint_backend(
        config,
        device=torch.device("npu"),
        vocab_size=6,
        dtype=dtype,
        max_rows=2,
    )
    assert backend is not None
    assert backend.info.max_top_k == 256
    backend.close()


@pytest.mark.npu_test
@pytest.mark.l2
@pytest.mark.usefixtures("require_npu_constrained_topk")
def test_real_npu_keeps_low_legal_logprob_separate_from_padding(tmp_path: Path) -> None:
    path = tmp_path / "table.safetensors"
    digest = save_constraint_table_artifact(make_table(), path)
    backend = load_constraint_backend(
        ConstraintTableSpec(
            enabled=True,
            backend=ConstraintBackendKind.NPU,
            path=str(path),
            artifact_digest=digest,
            tokenizer_digest="sha256:" + "b" * 64,
            max_top_k=3,
        ),
        device=torch.device("npu"),
        vocab_size=6,
        dtype=torch.float32,
        max_rows=1,
    )
    assert backend is not None
    try:
        logits = torch.tensor(
            [[0.0, 0.0, 0.0, 0.0, 1.0e20, 0.0]],
            dtype=torch.float32,
            device="npu",
        )
        output = backend.select(
            logits,
            ConstraintMetadata(
                prefix_token_ids=torch.tensor([[1, 0, 0]], dtype=torch.int32, device="npu"),
                temperatures=torch.ones(1, dtype=torch.float32, device="npu"),
                current_step=1,
                top_k=3,
            ),
        )

        assert output.valid_mask.is_contiguous()
        assert output.valid_mask.cpu().tolist() == [[True, True, False]]
        assert set(output.token_ids[0][output.valid_mask[0]].cpu().tolist()) == {2, 4}
        legal_logprobs = output.logprobs[0][output.valid_mask[0]]
        assert bool(torch.isfinite(legal_logprobs).all())
        assert bool((legal_logprobs < (INVALID_LOGIT / 2)).any())
    finally:
        backend.close()


@pytest.mark.npu_test
@pytest.mark.l2
@pytest.mark.usefixtures("require_npu_constrained_topk")
def test_real_npu_readiness_failure_closes_unpublished_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed fused-op readiness gate must release the uploaded tables."""
    path = tmp_path / "table.safetensors"
    digest = save_constraint_table_artifact(make_table(), path)
    uploaded: list[NPUConstraintBackend] = []
    original_upload = loader._upload_npu_backend  # noqa: SLF001

    def record_upload(*args: object, **kwargs: object) -> object:
        result = original_upload(*args, **kwargs)
        uploaded.append(result[0])
        return result

    def fail_readiness(*args: object, **kwargs: object) -> None:
        raise RuntimeError("readiness failed")

    monkeypatch.setattr(loader, "_upload_npu_backend", record_upload)
    monkeypatch.setattr(NPUConstraintBackend, "verify", fail_readiness)
    with pytest.raises(RuntimeError, match="readiness failed"):
        load_constraint_backend(
            ConstraintTableSpec(
                enabled=True,
                backend=ConstraintBackendKind.NPU,
                path=str(path),
                artifact_digest=digest,
                tokenizer_digest="sha256:" + "b" * 64,
                max_top_k=4,
            ),
            device=torch.device("npu"),
            vocab_size=6,
            dtype=torch.float16,
            max_rows=2,
        )
    assert len(uploaded) == 1
    backend = uploaded[0]
    assert backend._op is None  # noqa: SLF001
    with pytest.raises(RuntimeError, match="closed"):
        backend.tables()
    logits = torch.zeros((1, 6), dtype=torch.float16, device="npu")
    metadata = ConstraintMetadata(
        prefix_token_ids=torch.zeros((1, 3), dtype=torch.int32, device="npu"),
        temperatures=torch.ones(1, dtype=torch.float32, device="npu"),
        current_step=0,
        top_k=1,
    )
    with pytest.raises(RuntimeError, match="closed"):
        backend.select(logits, metadata)
    with pytest.raises(RuntimeError, match="closed"):
        backend.select_for_rows(logits, metadata, (0,))


@pytest.mark.npu_test
@pytest.mark.l2
@pytest.mark.usefixtures("require_npu_constrained_topk")
def test_real_npu_backend_runs_fused_op(tmp_path: Path, execution_tokenizer: MagicMock) -> None:
    """A loaded NPU backend must run the real operator on its own tables.

    The fused operator always receives the complete table vocabulary, so the
    public ``select`` must reject any other logits width before dispatching.
    """
    device = torch.device("npu")
    tokenizer_digest = "sha256:" + "b" * 64
    compiler = ConstraintTableArtifactCompiler(
        execution_tokenizer, 32, tokenizer_digest=tokenizer_digest
    )
    for start in (3, 19):
        document = compile_relations_json([[str(start + step) for step in range(3)]])
        path = tmp_path / f"table_{start}.safetensors"
        digest = save_constraint_table_artifact(compiler.compile(document), path)
        backend = load_constraint_backend(
            ConstraintTableSpec(
                enabled=True,
                backend=ConstraintBackendKind.NPU,
                path=str(path),
                artifact_digest=digest,
                tokenizer_digest=tokenizer_digest,
                max_top_k=1,
            ),
            device=device,
            vocab_size=32,
            dtype=torch.float16,
            max_rows=1,
        )
        assert backend is not None
        try:
            tables = backend.tables()
            assert all(table.device.type == "npu" for table in tables)
            assert all(table.is_contiguous() for table in tables)
            logits = torch.zeros((1, 32), dtype=torch.float16, device=device)
            metadata = ConstraintMetadata(
                prefix_token_ids=torch.zeros((1, 3), dtype=torch.int32, device=device),
                temperatures=torch.ones(1, dtype=torch.float32, device=device),
                current_step=0,
                top_k=1,
            )
            result = backend.select(logits, metadata)
            assert result.token_ids.dtype == torch.int32
            assert result.logprobs.dtype == torch.float32
            assert int(result.token_ids.item()) == start
            assert result.valid_mask.tolist() == [[True]]
            with pytest.raises(ValueError, match="vocab_size"):
                backend.select(logits[:, :2], metadata)
        finally:
            backend.close()
