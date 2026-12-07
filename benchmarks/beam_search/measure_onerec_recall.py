# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Measure fixed-sample OneRec Recall@32 with native GPU Beam V1 batches."""

import argparse
import copy
import hashlib
import json
import logging
import math
import os
import platform
import subprocess
import tempfile
import time
from bisect import bisect_left
from collections import Counter
from contextlib import nullcontext
from importlib.metadata import version
from pathlib import Path

from benchmarks.beam_search.compare_latency_ab import artifact_workload_digest
from benchmarks.beam_search.recall_diagnostics import (
    model_file_manifest,
    prefix_environment,
    prompt_workload_digest,
    token_digest,
)
from benchmarks.beam_search.sid_validation import validate_sid_tokens

os.environ.setdefault("USE_TF", "0")
logger = logging.getLogger(__name__)
TASKS = ("video", "ad", "product", "label_cond", "interactive")

# Preserve the calibrated grid for the summed B=4 tokens, including long prompts.
RECALL_PREFILL_BUCKETS = (
    *range(16, 257, 16),
    *range(320, 1025, 64),
    *range(1152, 4097, 128),
    *range(4352, 16385, 256),
    *range(16896, 32769, 512),
)
RECALL_PREFILL_KV_BOUND = 8192


def recall_prefill_buckets(token_budget: int) -> list[int]:
    end = bisect_left(RECALL_PREFILL_BUCKETS, token_budget)
    if end == len(RECALL_PREFILL_BUCKETS):
        raise ValueError(f"prefill graph buckets do not cover {token_budget} tokens")
    return list(RECALL_PREFILL_BUCKETS[: end + 1])


def recall_gr_config(
    *,
    beam_width: int,
    batch_size: int,
    buckets: list[int],
    artifact: Path,
    artifact_digest: str,
    tokenizer_digest: str,
) -> dict[str, object]:
    return {
        "beam_width": [beam_width] * 3,
        "candidate_width": [beam_width] * 3,
        "max_decode_steps": 3,
        "beam_graph_enabled": True,
        "worker_decision": True,
        "beam_batch_sizes": [batch_size],
        "prefill_token_buckets": buckets,
        "prefill_kv_bound": RECALL_PREFILL_KV_BOUND,
        "constraint_mode": "table",
        "constraint_table": {
            "backend": "cuda",
            "max_top_k": beam_width,
            "path": str(artifact.resolve()),
            "format": "constraint_table_v1",
            "digests": {"artifact": artifact_digest, "tokenizer": tokenizer_digest},
        },
    }


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def memory_utilization_for_budget(free_bytes, total_bytes, requested=None):
    """vLLM's utilization is a fraction of total VRAM, not currently free VRAM."""
    if not 0 < free_bytes <= total_bytes:
        raise ValueError("invalid or exhausted CUDA memory snapshot")
    if requested is not None:
        if not 0 < requested < 1:
            raise ValueError("GPU memory utilization must be in (0, 1)")
        if math.ceil(total_bytes * requested) > free_bytes:
            raise ValueError(
                f"Requested GPU budget {total_bytes * requested / 2**30:.2f} GiB "
                f"exceeds free memory {free_bytes / 2**30:.2f} GiB. "
                "Unset GPU_MEMORY_UTILIZATION to use the automatic budget, "
                "or choose a lower value."
            )
        return requested
    # OneRec-1.7B does not need most of a 140 GiB card for B<=4. Cap at 30%
    # and leave room for CUDA/NCCL initialization and changes in other jobs.
    headroom = max(4 * 2**30, free_bytes * 0.1)
    utilization = math.floor(min(0.3, (free_bytes - headroom) / total_bytes) * 1000) / 1000
    if utilization <= 0:
        raise ValueError("Not enough free GPU memory after reserving startup headroom")
    return utilization


def resolve_memory_utilization(requested):
    import torch

    # Logical cuda:0 follows CUDA_VISIBLE_DEVICES, including UUID selections.
    free_bytes, total_bytes = torch.cuda.mem_get_info(0)
    utilization = memory_utilization_for_budget(free_bytes, total_bytes, requested)
    logger.info(
        "CUDA_VISIBLE_DEVICES=%s cuda:0 (%s): free=%.2f GiB total=%.2f GiB; "
        "gpu_memory_utilization=%.3f budget=%.2f GiB (%s)",
        os.environ.get("CUDA_VISIBLE_DEVICES", "all"),
        torch.cuda.get_device_name(0),
        free_bytes / 2**30,
        total_bytes / 2**30,
        utilization,
        total_bytes * utilization / 2**30,
        "auto" if requested is None else "explicit",
    )
    return utilization


def batch_ranges(count, batch_size, supported_sizes=(1, 2, 4)):
    """Cover every sample once, using smaller supported batches for the tail."""
    if batch_size not in supported_sizes:
        raise ValueError(f"unsupported batch size {batch_size}: {supported_sizes}")
    start = 0
    while start < count:
        size = max(size for size in supported_sizes if size <= min(batch_size, count - start))
        yield start, start + size
        start += size


def infer_batch(llm, tokenizer, token_rows, params, diagnostics=None):
    """Submit one native batch and decode only generated SID tokens."""
    outputs = llm.beam_search(
        [{"prompt_token_ids": row} for row in token_rows], params, output_mode="full"
    )
    if len(outputs) != len(token_rows):
        raise RuntimeError(f"expected {len(token_rows)} outputs, got {len(outputs)}")
    predictions = []
    for tokens, output in zip(token_rows, outputs, strict=True):
        beams = output.sequences
        if len(beams) != params.beam_width:
            raise RuntimeError(f"expected {params.beam_width} beams, got {len(beams)}")
        suffixes = []
        beam_details = [] if diagnostics is not None else None
        for beam in beams:
            full_tokens = list(beam.tokens)
            if full_tokens[: len(tokens)] != tokens:
                raise RuntimeError("output prompt/order mismatch within the batch")
            suffix = full_tokens[len(tokens) :]
            validate_sid_tokens(tokenizer, suffix, "Recall beam")
            suffixes.append(suffix)
            if beam_details is not None:
                score = getattr(beam, "cum_logprob", None)
                score = float(score) if score is not None else None
                beam_details.append(
                    {
                        "token_ids": [int(token) for token in suffix],
                        "score": score if score is None or math.isfinite(score) else None,
                    }
                )
        if diagnostics is not None:
            diagnostics.append(beam_details)
        predictions.append(
            tokenizer.batch_decode(
                suffixes, skip_special_tokens=False, clean_up_tokenization_spaces=False
            )
        )
    return predictions


def graph_stats(llm):
    stats = llm.llm_engine.collective_rpc("get_gr_beam_graph_runtime_stats")
    if not stats or any("gr_prefill_dispatches" not in worker for worker in stats):
        raise RuntimeError("prefill graph runtime statistics are unavailable")
    return stats


def graph_delta(before, after, expected_batches):
    if len(before) != len(after):
        raise RuntimeError("prefill graph worker count changed during Recall run")
    captures = []
    effective_profiles = []
    dispatches = Counter()
    for previous, current in zip(before, after, strict=True):
        captures.append(current.get("gr_prefill_captures", []))
        effective_profiles.append(
            {
                "runner": current["runner"],
                "buckets": current.get("gr_prefill_buckets", []),
                "kv_bounds": current.get("gr_prefill_kv_bounds", {}),
            }
        )
        for key, value in current["gr_prefill_dispatches"].items():
            change = value - previous["gr_prefill_dispatches"].get(key, 0)
            if change < 0:
                raise RuntimeError("prefill graph counters moved backwards")
            dispatches[key] += change
    if not all(any(width == 4 for _, width in worker) for worker in captures):
        raise RuntimeError("Recall run did not capture a B=4 prefill graph on every worker")
    expected_replays = expected_batches * len(after)
    if dispatches["replay:4"] != expected_replays or any(
        key.startswith("fallback:4:") and value for key, value in dispatches.items()
    ):
        raise RuntimeError(
            f"Recall B=4 graph replay/fallback policy failed: "
            f"expected {expected_replays} replays, got {dict(dispatches)}"
        )
    return {
        "captures": captures,
        "effective_profiles": effective_profiles,
        "dispatches": dict(dispatches),
        "expected_b4_replays": expected_replays,
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--model-revision", help="Immutable model snapshot commit")
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--catalog-path", type=Path, required=True, help="Constraint triples JSON")
    parser.add_argument(
        "--constraint-artifact",
        type=Path,
        help="Stable artifact path shared by repeats for this constraint group",
    )
    task_group = parser.add_mutually_exclusive_group(required=True)
    task_group.add_argument("--task-type", choices=TASKS)
    task_group.add_argument("--task-types", choices=TASKS, nargs="+")
    parser.add_argument("--num-prompts", type=int, help="Omit to run the full test Parquet")
    parser.add_argument("--batch-size", type=int, choices=(4,), default=4)
    parser.add_argument("--n", type=int, default=128, help="Beam width")
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=None,
        help="Fraction of total VRAM; default auto: cap at 0.3 and reserve free-memory headroom",
    )
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument(
        "--validate-only", action="store_true", help="Load/tokenize data without an engine"
    )
    args = parser.parse_args()
    if args.task_types is not None and len(set(args.task_types)) != len(args.task_types):
        parser.error("--task-types must not contain duplicates")
    if args.num_prompts is not None and args.num_prompts <= 0:
        parser.error("--num-prompts must be positive")
    if not 1 <= args.n <= 256:
        parser.error("--n must be in [1, 256]")
    if args.max_model_len <= 5 or (
        args.gpu_memory_utilization is not None and not 0 < args.gpu_memory_utilization < 1
    ):
        parser.error("invalid model length or GPU memory utilization")
    for path in (args.model, args.dataset_path, args.catalog_path):
        if not path.exists():
            parser.error(f"missing path: {path}")
    if args.model_revision and args.model.resolve().name != args.model_revision:
        parser.error("--model must resolve to the requested immutable snapshot revision")
    return args


def main():
    args = parse_args()
    diagnostics_enabled = os.getenv("V1_RECALL_DIAGNOSTICS") == "1"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    import pandas as pd
    import pyarrow.parquet as pq
    import torch
    from tqdm import tqdm
    from transformers import AutoTokenizer

    from benchmarks.open_one_rec.open_one_rec_loader import (
        TASK_REGISTRY,
        DataLoaderWrapper,
    )

    tasks = args.task_types or [args.task_type]
    grouped = args.task_types is not None
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model_manifest = model_file_manifest(args.model) if diagnostics_enabled else None
    loader = DataLoaderWrapper(tokenizer=tokenizer, data_dir=str(args.dataset_path))
    prepared = []
    for task in tasks:
        task_reg = TASK_REGISTRY[task]
        task_config = copy.deepcopy(task_reg.config)
        gen_config = task_config["generation_config"]
        gen_config.update(
            num_beams=args.n, num_return_sequences=args.n, temperature=args.temperature
        )
        split = task_config.get("splits", ["test"])[0]
        parquet = args.dataset_path / task / f"{task}_{split}.parquet"
        full_count = pq.read_metadata(parquet).num_rows
        expected_count = args.num_prompts if args.num_prompts is not None else full_count
        if expected_count > full_count:
            raise ValueError(f"requested {expected_count} samples but {task} has {full_count}")
        # Select original row IDs; sampled parquet files discard their source indices.
        source_ids = (
            pd.DataFrame(index=range(full_count))
            .sample(n=expected_count, random_state=42)
            .index.tolist()
            if expected_count < full_count
            else list(range(full_count))
        )
        dataset = loader.load_data(task, split=split, sample_ids=source_ids)
        if len(dataset) != expected_count:
            raise RuntimeError(
                f"loaded {len(dataset)} valid {task} samples, expected {expected_count}"
            )
        sample_ids = list(dataset)
        token_rows = [
            tokenizer.encode(dataset[sid]["prompt"], add_special_tokens=False)
            for sid in tqdm(sample_ids, desc=f"Tokenize {task}")
        ]
        max_tokens = gen_config["max_new_tokens"]
        if max_tokens != 5:
            raise ValueError("this recommendation runner expects three SID tokens plus begin/end")
        tailcut_count = 0
        for index, (sid, tokens) in enumerate(zip(sample_ids, token_rows, strict=True)):
            if task == "interactive" and len(tokens) + max_tokens > args.max_model_len:
                token_rows[index] = tokens[-(args.max_model_len - max_tokens) :]
                tokens = token_rows[index]
                tailcut_count += 1
            if not tokens or len(tokens) + max_tokens > args.max_model_len:
                raise ValueError(
                    f"{task} sample {sid}: {len(tokens)} prompt tokens plus {max_tokens} "
                    f"output tokens exceed model limit {args.max_model_len}"
                )
        batches = list(batch_ranges(len(sample_ids), args.batch_size))
        histogram = dict(sorted(Counter(end - start for start, end in batches).items()))
        # The scheduled prefill holds all B prompt rows and one SID begin per row.
        prefill_budget = max(
            sum(len(row) + 1 for row in token_rows[start:end]) for start, end in batches
        )
        result_dir = args.result_dir / task if grouped else args.result_dir
        prepared.append(
            {
                "task": task,
                "registry": task_reg,
                "config": task_config,
                "parquet": parquet,
                "source_ids": source_ids,
                "dataset": dataset,
                "sample_ids": sample_ids,
                "token_rows": token_rows,
                "batches": batches,
                "histogram": histogram,
                "prefill_budget": prefill_budget,
                "tailcut_count": tailcut_count,
                "result_dir": result_dir,
            }
        )
        logger.info(
            "task=%s samples=%d batch_size=%d batch_counts=%s max_prompt_tokens=%d "
            "prefill_budget=%d",
            task,
            len(sample_ids),
            args.batch_size,
            histogram,
            max(map(len, token_rows)),
            prefill_budget,
        )
    max_prefill_budget = max(item["prefill_budget"] for item in prepared)
    buckets = recall_prefill_buckets(max_prefill_budget)
    logger.info("Recall prefill graph buckets: %s", buckets)
    # Keep report fields and value types compatible with the calibrated baseline.
    graph_profile = {
        "prefill_bucket_grid": ",".join(map(str, RECALL_PREFILL_BUCKETS)),
        "prefill_capture_num_reqs": str(args.batch_size),
        "prefill_kv_bound": str(RECALL_PREFILL_KV_BOUND),
        "v1_startup_capture_batch_size": str(args.batch_size),
    }
    engine_config = {
        "async_scheduling": True,
        "enable_prefix_caching": True,
        "enable_chunked_prefill": False,
        "max_model_len": args.max_model_len,
        "max_num_batched_tokens": max(args.max_model_len, max_prefill_budget),
        "max_num_seqs": max(args.n, args.batch_size),
        "max_logprobs": args.n * 2,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "enforce_eager": False,
        "dtype": "auto",
        "seed": 0,
    }
    logger.info("engine_config=%s", engine_config)
    if args.validate_only:
        print("Data, prompt lengths and batch plan validated; no GPU inference started.")
        return

    from vllm_gr.constraints.artifact_builder import build_single_trie_artifact
    from vllm_gr.entrypoints.gr import GRLLM
    from vllm_gr.sampling_params import BeamSearchParams
    from vllm_gr.v1.beam.batch_contracts import SUPPORTED_BEAM_BATCH_SIZES

    for item in prepared:
        if any(size not in SUPPORTED_BEAM_BATCH_SIZES for size in item["histogram"]):
            raise ValueError(
                f"runtime supports {SUPPORTED_BEAM_BATCH_SIZES}, planned {item['histogram']}"
            )
        item["result_dir"].mkdir(parents=True, exist_ok=True)
    params = BeamSearchParams(
        beam_width=args.n,
        max_tokens=max_tokens,
        temperature=args.temperature,
        ignore_eos=True,
        begin_token="<|sid_begin|>",
        end_token="<|sid_end|>",
        include_stop_str_in_output=True,
        length_penalty=1.0,
    )
    artifact_scope = (
        nullcontext(args.constraint_artifact.resolve())
        if args.constraint_artifact is not None
        else tempfile.TemporaryDirectory(prefix="onerec-multibatch-")
    )
    with artifact_scope as artifact_location:
        artifact = (
            Path(artifact_location) / "constraints.safetensors"
            if args.constraint_artifact is None
            else artifact_location
        )
        artifact.parent.mkdir(parents=True, exist_ok=True)
        artifact_digest, tokenizer_digest = build_single_trie_artifact(
            args.model.resolve(), args.catalog_path.resolve(), artifact
        )
        logger.info("constraint_artifact=%s digest=%s", artifact, artifact_digest)
        constraint_identity = artifact_workload_digest(
            artifact.parent,
            {"artifact_digest": artifact_digest, "tokenizer_digest": tokenizer_digest},
            artifact_path=artifact,
        )
        config = recall_gr_config(
            beam_width=args.n,
            batch_size=args.batch_size,
            buckets=buckets,
            artifact=artifact,
            artifact_digest=artifact_digest,
            tokenizer_digest=tokenizer_digest,
        )
        engine_config["gpu_memory_utilization"] = resolve_memory_utilization(
            args.gpu_memory_utilization
        )
        init_start = time.perf_counter()
        with GRLLM(
            model=str(args.model),
            trust_remote_code=True,
            attention_config={"backend": "CUSTOM"},
            gr=config,
            **engine_config,
        ) as llm:
            logger.info(
                "Initialized one GRLLM for %s in %.1f s", tasks, time.perf_counter() - init_start
            )
            for item in prepared:
                task = item["task"]
                task_start = time.perf_counter()
                graph_before = graph_stats(llm)
                samples = {}
                diagnostic_samples = [] if diagnostics_enabled else None
                elapsed = 0.0
                for start, end in tqdm(item["batches"], desc=f"{task} B={args.batch_size}"):
                    begin = time.perf_counter()
                    details = [] if diagnostics_enabled else None
                    predictions = infer_batch(
                        llm, tokenizer, item["token_rows"][start:end], params, diagnostics=details
                    )
                    elapsed += time.perf_counter() - begin
                    for sid, generations in zip(
                        item["sample_ids"][start:end], predictions, strict=True
                    ):
                        original = item["dataset"][sid]
                        samples[sid] = {
                            "prompt": original["prompt"],
                            "generations": generations,
                            "ground_truth": original["ground_truth"],
                            "metadata": original.get("metadata", {}),
                        }
                    if diagnostic_samples is not None:
                        for sid, tokens, beams in zip(
                            item["sample_ids"][start:end],
                            item["token_rows"][start:end],
                            details,
                            strict=True,
                        ):
                            diagnostic_samples.append(
                                {
                                    "sample_id": str(sid),
                                    "prompt_token_count": len(tokens),
                                    "prompt_token_sha256": token_digest(tokens),
                                    "beams": beams,
                                }
                            )
                graph_runtime = graph_delta(
                    graph_before,
                    graph_stats(llm),
                    sum(end - start == 4 for start, end in item["batches"]),
                )

                # Preserve the existing per-task evaluator and SID/PID definitions.
                evaluator = item["registry"].evaluator_class(
                    samples=samples,
                    task_name=task,
                    task_config=item["config"],
                    data_dir=str(args.dataset_path),
                    predictions_dir=str(item["result_dir"]),
                    debug=False,
                )
                metrics, _ = evaluator.evaluate()
                repo = Path(__file__).resolve().parents[2]
                metrics.update(
                    model=str(args.model),
                    model_revision=args.model_revision,
                    task=task,
                    beam_width=args.n,
                    temperature=args.temperature,
                    batch_size=args.batch_size,
                    sample_ids=item["source_ids"],
                    source_sha256=sha256_file(item["parquet"]),
                    interactive_tailcut_count=item["tailcut_count"],
                    batch_counts=item["histogram"],
                    api="GRLLM.beam_search",
                    commit=subprocess.check_output(
                        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
                    ).strip(),
                    dataset_path=str(args.dataset_path),
                    catalog_path=str(args.catalog_path),
                    engine_config=engine_config,
                    runtime_provenance={
                        "accelerator": torch.cuda.get_device_name(0),
                        "cuda": torch.version.cuda,
                        "torch": torch.__version__,
                        "vllm": version("vllm"),
                        "python": platform.python_version(),
                    },
                    graph_runtime=graph_runtime,
                    graph_profile=graph_profile,
                    prefill_graph_buckets=",".join(map(str, buckets)),
                    prefill_graph_capture_num_reqs=graph_profile["prefill_capture_num_reqs"],
                    v1_startup_capture_batch_size=graph_profile["v1_startup_capture_batch_size"],
                    elapsed_time=elapsed,
                    time_per_sample=elapsed / len(samples),
                    artifact_digest=artifact_digest,
                    tokenizer_digest=tokenizer_digest,
                    constraint_workload_digest=constraint_identity,
                    prompt_workload_digest=prompt_workload_digest(
                        (token_digest(tokens) for tokens in item["token_rows"]),
                        tokenizer.convert_tokens_to_ids(params.begin_token),
                        tokenizer.convert_tokens_to_ids(params.end_token),
                    ),
                )
                output = item["result_dir"] / (
                    f"{args.model.name}_{task}_bw{args.n}_bs{args.batch_size}_{len(samples)}.json"
                )
                output.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n")
                if diagnostic_samples is not None:
                    from vllm_gr.config import GRConfig, gr_config_to_mapping

                    resolved = GRConfig.from_vllm_config(llm.llm_engine.vllm_config)
                    diagnostic = {
                        "schema_version": 1,
                        "task": task,
                        "token_hash_format": "sha256 of compact JSON integer array",
                        "model_files": model_manifest,
                        "model_revision": args.model_revision,
                        "commit": metrics["commit"],
                        "source_sha256": metrics["source_sha256"],
                        "artifact_digest": artifact_digest,
                        "tokenizer_digest": tokenizer_digest,
                        "runtime_provenance": metrics["runtime_provenance"],
                        "engine_config": engine_config,
                        "gr_config": gr_config_to_mapping(resolved)["gr"],
                        "prefix_environment": prefix_environment(resolved.deployment),
                        "graph_runtime": graph_runtime,
                        "samples": diagnostic_samples,
                    }
                    (item["result_dir"] / "diagnostic_samples.json").write_text(
                        json.dumps(diagnostic, ensure_ascii=False, allow_nan=False) + "\n",
                        encoding="utf-8",
                    )
                (item["result_dir"] / "wall_seconds.txt").write_text(
                    str(round(time.perf_counter() - task_start)) + "\n"
                )
                logger.info("Saved %s metrics to %s", task, output)


if __name__ == "__main__":
    main()
