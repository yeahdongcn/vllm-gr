# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disallow-untyped-decorators=False

import builtins
import sys
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch

from vllm_gr.platforms.musa.attention import EAGER_BEAM_ATTENTION

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


class MUSAQuery:
    device = SimpleNamespace(type="musa")

    def __init__(self, tensor: torch.Tensor) -> None:
        self.tensor = tensor
        self.dtype = tensor.dtype
        self.shape = tensor.shape

    def __getitem__(self, rows: slice) -> torch.Tensor:
        return self.tensor[rows]


def _prefill_inputs(dtype: torch.dtype) -> SimpleNamespace:
    query = torch.zeros(4, 4, 128, dtype=dtype)
    key_cache = torch.zeros(3, 64, 2, 128, dtype=dtype)
    value_cache = torch.empty_like(key_cache)
    value_cache[:2].fill_(2)
    value_cache[2].fill_(5)
    return SimpleNamespace(
        query=MUSAQuery(query),
        key_cache=key_cache,
        value_cache=value_cache,
        output=torch.full_like(query, -1),
        metadata=SimpleNamespace(
            # One cached request, one cold request, and one empty padded row.
            query_start_loc=torch.tensor([0, 1, 2, 2], dtype=torch.int32),
            seq_lens=torch.tensor([65, 1, 0], dtype=torch.int32),
            block_table=torch.tensor([[0, 1], [2, -1], [-1, -1]], dtype=torch.int32),
            max_query_len=1,
            max_seq_len=65,
            causal=True,
        ),
    )


def _run_prefill(inputs: SimpleNamespace) -> None:
    EAGER_BEAM_ATTENTION.prefill_attention(
        output=inputs.output,
        query=inputs.query,
        key_cache=inputs.key_cache,
        value_cache=inputs.value_cache,
        attn_metadata=inputs.metadata,
        sliding_window_size=None,
        scale=0.125,
        logits_soft_cap=0,
        vllm_flash_attn_version=None,
    )


@pytest.mark.parametrize(
    ("capturing", "dtype"),
    [
        pytest.param(False, torch.bfloat16, id="eager"),
        pytest.param(True, torch.float16, id="capture"),
    ],
)
def test_musa_prefill_forwards_paged_metadata(
    capturing: bool, dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_current_stream_capturing=lambda: capturing), raising=False
    )
    inputs = _prefill_inputs(dtype)
    metadata = inputs.metadata
    if capturing:
        metadata.max_query_len = 4
        metadata.max_seq_len = 128

    def store_attention_output(**kwargs: Any) -> None:
        kwargs["out"][:2].fill_(3)

    flash_attn = Mock(side_effect=store_attention_output)
    monkeypatch.setitem(
        sys.modules, "flash_attn_interface", SimpleNamespace(flash_attn_varlen_func=flash_attn)
    )

    _run_prefill(inputs)

    flash_attn.assert_called_once_with(
        q=inputs.query,
        k=inputs.key_cache,
        v=inputs.value_cache,
        out=inputs.output,
        cu_seqlens_q=metadata.query_start_loc,
        max_seqlen_q=metadata.max_query_len,
        seqused_k=metadata.seq_lens,
        max_seqlen_k=metadata.max_seq_len,
        block_table=metadata.block_table,
        softmax_scale=0.125,
        causal=True,
    )
    torch.testing.assert_close(inputs.output[:2], torch.full_like(inputs.output[:2], 3))
    torch.testing.assert_close(inputs.output[2:], torch.full_like(inputs.output[2:], -1))


@pytest.mark.parametrize("missing_provider", [True, False], ids=["missing-provider", "mixed-dtype"])
def test_musa_prefill_eager_fallback(
    missing_provider: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_current_stream_capturing=lambda: False), raising=False
    )
    inputs = _prefill_inputs(torch.bfloat16)
    flash_attn = Mock()
    if missing_provider:
        monkeypatch.setitem(sys.modules, "flash_attn_interface", None)
    else:
        inputs.value_cache = inputs.value_cache.to(torch.float16)
        monkeypatch.setitem(
            sys.modules, "flash_attn_interface", SimpleNamespace(flash_attn_varlen_func=flash_attn)
        )

    _run_prefill(inputs)

    flash_attn.assert_not_called()
    expected = torch.full_like(inputs.output, -1)
    expected[0].fill_(2)
    expected[1].fill_(5)
    torch.testing.assert_close(inputs.output, expected)


def test_musa_prefill_surfaces_missing_provider_dependency(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_current_stream_capturing=lambda: False), raising=False
    )
    inputs = _prefill_inputs(torch.bfloat16)
    original_import = builtins.__import__

    def import_with_missing_dependency(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "flash_attn_interface":
            raise ModuleNotFoundError("No module named 'mate'", name="mate")
        return original_import(name, *args, **kwargs)

    with monkeypatch.context() as import_patch:
        import_patch.setattr(builtins, "__import__", import_with_missing_dependency)
        with pytest.raises(ModuleNotFoundError, match="No module named 'mate'"):
            _run_prefill(inputs)
