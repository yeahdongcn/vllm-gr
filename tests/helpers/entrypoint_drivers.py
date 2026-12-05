# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Shared public-entrypoint assertions for CUDA and Ascend smoke tests."""

from pathlib import Path
from typing import Any

import pytest

ROWS = [[7, 8, 9], [10, 11, 12]]
TRIE_ADMISSION_ERROR = "trie_id is outside the loaded constraint table"
RESULT_WIDTH_ERROR = "result_width must be an integer in [1, 1]"


def check_offline(model: str, config: str, *, memory_utilization: float = 0.1) -> None:
    from vllm.exceptions import VLLMValidationError

    from vllm_gr.entrypoints.gr import GRLLM
    from vllm_gr.outputs import CompactBeamSearchOutput
    from vllm_gr.plugin import initialize_runtime
    from vllm_gr.sampling_params import BeamSearchParams

    # GRLLM calls initialize_runtime again before building EngineArgs.
    initialize_runtime()
    with GRLLM(
        model=model,
        config=config,
        dtype="float16",
        enforce_eager=True,
        async_scheduling=True,
        max_model_len=64,
        max_num_batched_tokens=128,
        max_num_seqs=16,
        gpu_memory_utilization=memory_utilization,
        enable_prefix_caching=False,
        enable_chunked_prefill=False,
    ) as llm:
        prompts = [{"prompt_token_ids": row} for row in ROWS]

        def submit(
            steps: int, trie_ids: list[int] | None = None, *, result_width: int | None = None
        ) -> list[CompactBeamSearchOutput]:
            params = BeamSearchParams(
                beam_width=4,
                max_tokens=steps,
                temperature=0.0,
                ignore_eos=True,
                dynamic_beam_widths=[4, 2, 1] if result_width is not None else None,
                result_width=result_width,
            )
            outputs: list[CompactBeamSearchOutput] = llm.beam_search(
                prompts, params, trie_ids=trie_ids, output_mode="compact"
            )
            return outputs

        with pytest.raises(ValueError, match="step|token"):
            submit(4)
        with pytest.raises(VLLMValidationError) as invalid_width:
            submit(3, result_width=2)
        assert RESULT_WIDTH_ERROR in str(invalid_width.value)
        assert all(len(item.sequences) == 1 for item in submit(3, result_width=1))
        with pytest.raises(VLLMValidationError, match=TRIE_ADMISSION_ERROR):
            submit(3, [0, 1])
        assert not llm.llm_engine.has_unfinished_requests()
        result = submit(3)
        assert [item.prompt_token_ids for item in result] == list(map(tuple, ROWS))
        assert all(len(item.sequences) == 4 for item in result)
        assert all(len(beam.token_ids) == 3 for item in result for beam in item.sequences)
        assert submit(3) == result


def check_http(address: str, model: Path) -> None:
    import requests

    body = dict(
        model=str(model),
        request_id="trie-admission",
        prompt=ROWS,
        use_beam_search=True,
        n=4,
        temperature=0.0,
        ignore_eos=True,
        return_token_ids=True,
    )

    def submit(
        steps: int, trie_ids: list[int] | None = None, *, result_width: int | None = None
    ) -> requests.Response:
        payload = {**body, "max_tokens": steps}
        xargs: dict[str, object] = {}
        if trie_ids is not None:
            xargs["trie_ids"] = trie_ids
        if result_width is not None:
            xargs["dynamic_beam_widths"] = [4, 2, 1]
            xargs["result_width"] = result_width
        if xargs:
            payload["vllm_xargs"] = xargs
        return requests.post(f"http://{address}/v1/completions", json=payload, timeout=90)

    invalid = submit(4)
    assert invalid.status_code == 400, invalid.text
    invalid_width = submit(3, result_width=2)
    assert invalid_width.status_code == 400, invalid_width.text
    assert RESULT_WIDTH_ERROR in invalid_width.json()["error"]["message"]
    narrowed = submit(3, result_width=1)
    assert narrowed.status_code == 200, narrowed.text
    assert len(narrowed.json()["choices"]) == len(ROWS)
    rejected = submit(3, [0, 1])
    assert rejected.status_code == 400, rejected.text
    assert TRIE_ADMISSION_ERROR in rejected.json()["error"]["message"]

    def choices() -> list[dict[str, Any]]:
        response = submit(3)
        assert response.status_code == 200, response.text
        items: list[dict[str, Any]] = response.json()["choices"]
        return items

    result = choices()
    assert [item["index"] for item in result] == list(range(8))
    assert [item["prompt_token_ids"] for item in result[::4]] == ROWS
    assert all(len(item["token_ids"]) == 3 for item in result)
    assert choices() == result


def check_grpc(address: str) -> None:
    import grpc

    from examples.online_serving.grpc.client import generate
    from vllm_gr.entrypoints.grpc.generated import vllm_engine_pb2 as pb
    from vllm_gr.entrypoints.grpc.generated import vllm_engine_pb2_grpc as rpc

    with grpc.insecure_channel(address) as channel:
        grpc.channel_ready_future(channel).result(timeout=30)
        stub = rpc.VllmEngineStub(channel)
        with pytest.raises(grpc.RpcError) as exc:
            generate(stub, ROWS, max_new_tokens=4)
        assert exc.value.code() == grpc.StatusCode.INVALID_ARGUMENT
        batch = pb.BatchGenerateRequest(
            batch_id="trie-admission",
            requests=[
                pb.GenerateRequest(
                    request_id=f"trie-admission-{index}",
                    trie_id=index,
                    tokenized=pb.TokenizedInput(input_ids=row),
                    sampling_params=pb.SamplingParams(
                        max_tokens=3, temperature=0.0, ignore_eos=True, n=4
                    ),
                    beam_search=pb.BeamSearchOptions(beam_width=4),
                )
                for index, row in enumerate(ROWS)
            ],
        )
        with pytest.raises(grpc.RpcError) as rejected:
            stub.GenerateBatch(batch, timeout=90)
        assert rejected.value.code() == grpc.StatusCode.INVALID_ARGUMENT
        assert TRIE_ADMISSION_ERROR in rejected.value.details()
        # Retry the same request IDs so a stale frontend registration is observable.
        batch.requests[1].trie_id = 0
        retried = stub.GenerateBatch(batch, timeout=90)
        assert retried.batch_id == batch.batch_id
        assert [item.request_id for item in retried.items] == [
            item.request_id for item in batch.requests
        ]
        result = generate(stub, ROWS)["items"]
        assert len(result) == len(ROWS)
        assert all(len(item["token_ids"]) == 4 for item in result)
        assert all(len(beam) == 3 for item in result for beam in item["token_ids"])
        for item, expected in zip(retried.items, result, strict=True):
            assert list(item.beams.output_ids) == [
                token for beam in expected["token_ids"] for token in beam
            ]

        for request in batch.requests:
            request.beam_search.dynamic_beam_widths.extend([4, 2, 1])
            request.beam_search.result_width = 2
        with pytest.raises(grpc.RpcError) as invalid_width:
            stub.GenerateBatch(batch, timeout=90)
        assert invalid_width.value.code() == grpc.StatusCode.INVALID_ARGUMENT
        assert RESULT_WIDTH_ERROR in invalid_width.value.details()

        for request in batch.requests:
            request.beam_search.result_width = 1
        narrowed = stub.GenerateBatch(batch, timeout=90)
        assert len(narrowed.items) == len(ROWS)
        assert all(len(item.beams.output_ids) == 3 for item in narrowed.items)
