# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="misc,no-untyped-call,no-any-return"
"""GR and ordinary engines in one process keep their own attention backends.

The Worker of a GR engine installs the GR platform in its process and leaves
it there. An ordinary engine that starts later in the same process must still
resolve the vendor's attention backend, and a GR engine that starts after an
ordinary one must still resolve Beam. This holds because the Beam intent
travels in ``attention_config.backend``, which is part of vLLM's selector
cache key, and because the GR Worker and the GR model load clear that cache
around each GR engine.

Run with VLLM_GR_TEST_MODEL and pytest --run-slow on an NPU worker. The
engines run in-process (``VLLM_ENABLE_V1_MULTIPROCESSING=0``) so that all of
them share one platform slot and one selector cache.
"""

from __future__ import annotations

import gc
import os
import signal
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch

from tests.helpers.npu import require_npu
from tests.helpers.onerec_npu import (
    build_constraint_artifact as _build_constraint_artifact,
)
from tests.helpers.onerec_npu import prompt_tokens as _prompt_tokens
from tests.helpers.paths import REPO_ROOT

require_npu(allow_module_level=True)

from vllm_gr.ops.npu import beam_ops  # noqa: E402

assert beam_ops.is_available(), f"NPU Beam operators are required: {beam_ops.unavailable_reason()}"

pytestmark = pytest.mark.npu_test

_WIDTH = 32
_MODULE = "tests.e2e.test_engine_sequence_npu"


def _attention_report(model: Any) -> list[str]:
    """``<family>::<implementation>`` for every attention layer of a model.

    vLLM derives dynamic backend subclasses per layer, so the family is read
    from the inheritance chain rather than from the class name.
    """
    from vllm_ascend.attention.attention_v1 import AscendAttentionBackend

    from vllm_gr.v1.attention.backends.beam_attn import BeamAttentionBackend

    def family(backend: type) -> str:
        if issubclass(backend, BeamAttentionBackend):
            return "beam"
        if issubclass(backend, AscendAttentionBackend):
            return "ascend"
        return "other"

    return sorted(
        f"{family(layer.attn_backend)}::{type(layer.impl).__module__}.{type(layer.impl).__name__}"
        for layer in model.modules()
        if hasattr(layer, "attn_backend") and hasattr(layer, "impl")
    )


def _make_probe(index: int) -> tuple[str, str]:
    """Build a worker extension whose RPC name belongs to one engine only.

    vLLM adds a worker extension to the Worker class itself as a base class.
    The GR Worker extends the vendor Worker, so a later engine would find an
    earlier engine's extension method inherited and vLLM would refuse to
    inject. Each engine therefore gets its own class and method.
    """
    import importlib

    method = f"probe_attention_layers_{index}"
    class_name = f"AttentionProbeWorkerExtension{index}"
    extension = type(
        class_name, (), {method: lambda self: _attention_report(self.model_runner.get_model())}
    )
    setattr(importlib.import_module(_MODULE), class_name, extension)
    return f"{_MODULE}.{class_name}", method


def _greedy(llm: Any, prompt: list[int], *, cache_salt: str) -> list[int]:
    """Greedy Decode for eight tokens through the public generate entry."""
    from vllm.inputs import tokens_input
    from vllm.sampling_params import SamplingParams

    outputs = llm.generate(
        [tokens_input(prompt, cache_salt=cache_salt)],
        SamplingParams(temperature=0.0, max_tokens=8, ignore_eos=True),
        use_tqdm=False,
    )
    return list(outputs[0].outputs[0].token_ids)


def _release_device_memory() -> None:
    """Hand the previous engine's memory back before the next one starts."""
    gc.collect()
    torch.npu.empty_cache()
    torch.npu.synchronize()


def _shutdown(llm: Any) -> None:
    """Shut the engine down the way its own entry point does.

    ``GRLLM`` owns a ``shutdown`` method; an ordinary ``vLLM.LLM`` is closed
    through its engine core, which owns the in-process Worker.
    """
    shutdown = getattr(llm, "shutdown", None)
    if callable(shutdown):
        shutdown()
        return
    engine = llm.llm_engine
    shutdown = getattr(engine, "shutdown", None)
    if callable(shutdown):
        shutdown()
    else:
        engine.engine_core.shutdown()


def _run_engine(
    build: Callable[[str], Any],
    prompt: list[int],
    label: str,
    index: int,
    *,
    expect_beam: bool,
) -> tuple[list[str], list[int]]:
    """Start one engine with its own probe, generate, and shut it down."""
    extension, rpc = _make_probe(index)
    llm = build(extension)
    try:
        report = llm.collective_rpc(rpc)[0]
        tokens = _greedy(llm, prompt, cache_salt=f"engine-sequence-{label}")
    finally:
        _shutdown(llm)
    _release_device_memory()

    assert report, f"{label}: no attention layer was probed"
    expected_family = "beam" if expect_beam else "ascend"
    strays = [entry for entry in report if not entry.startswith(f"{expected_family}::")]
    assert not strays, f"{label}: expected only {expected_family} attention, found: {strays}"
    assert len(tokens) == 8, f"{label}: expected eight Decode tokens, got {tokens}"
    print(f"{label}: attention={report} tokens={tokens}", flush=True)
    return report, tokens


def _run_sequence(work_dir: Path) -> None:
    """Ordinary, GR, ordinary, GR: each engine keeps its own backend."""
    from vllm import LLM

    from tests.helpers.gr_config import npu_dynamic_engine_args
    from vllm_gr.entrypoints.gr import GRLLM

    model = os.environ.get("VLLM_GR_TEST_MODEL", "OpenOneRec/OneRec-1.7B")
    artifact = work_dir / "dynamic-beam.safetensors"
    tokenizer, digest, tokenizer_digest, _legal = _build_constraint_artifact(
        model, artifact, beam_width=_WIDTH
    )
    prompt = _prompt_tokens(tokenizer, 127)

    def build_gr(extension: str) -> Any:
        args = npu_dynamic_engine_args(
            model,
            artifact,
            digest,
            tokenizer_digest,
            beam_width=_WIDTH,
            graph=False,
            explicit_widths=False,
        )
        args["worker_extension_cls"] = extension
        return GRLLM(**args)

    def build_plain(extension: str) -> Any:
        return LLM(
            model=model,
            trust_remote_code=True,
            dtype="float16",
            seed=0,
            max_model_len=512,
            max_num_batched_tokens=512,
            max_num_seqs=64,
            enforce_eager=True,
            gpu_memory_utilization=0.5,
            worker_extension_cls=extension,
            shutdown_timeout=10,
        )

    plain_report, plain_tokens = _run_engine(
        build_plain, prompt, "ordinary-first", 0, expect_beam=False
    )
    gr_report, gr_tokens = _run_engine(build_gr, prompt, "gr-after-ordinary", 1, expect_beam=True)

    # The ordinary engine that follows a GR engine shares the platform slot
    # and the selector cache with it; both must still answer the vendor way.
    after_report, after_tokens = _run_engine(
        build_plain, prompt, "ordinary-after-gr", 2, expect_beam=False
    )
    assert after_report == plain_report, (plain_report, after_report)
    assert after_tokens == plain_tokens, (plain_tokens, after_tokens)

    again_report, again_tokens = _run_engine(
        build_gr, prompt, "gr-after-ordinary-after-gr", 3, expect_beam=True
    )
    assert again_report == gr_report, (gr_report, again_report)
    assert again_tokens == gr_tokens, (gr_tokens, again_tokens)


@pytest.mark.l3
@pytest.mark.slow
@pytest.mark.timeout(2400)
def test_npu_gr_and_ordinary_engines_in_one_process(tmp_path: Path) -> None:
    """Both engine kinds resolve their own attention in one process."""
    env = dict(os.environ)
    env.update(
        USE_TF="0",
        VLLM_USE_V2_MODEL_RUNNER="0",
        VLLM_ENABLE_V1_MULTIPROCESSING="0",
    )
    command = [sys.executable, "-m", "tests.e2e.test_engine_sequence_npu", str(tmp_path)]
    with subprocess.Popen(command, cwd=REPO_ROOT, env=env, start_new_session=True) as process:
        try:
            assert process.wait(timeout=2300) == 0, "NPU engine sequence subprocess failed"
        finally:
            if process.poll() is None:
                if os.name == "posix":
                    getattr(os, "killpg")(process.pid, getattr(signal, "SIGKILL"))
                else:
                    process.kill()
                process.wait()


if __name__ == "__main__":
    _run_sequence(Path(sys.argv[1]))
