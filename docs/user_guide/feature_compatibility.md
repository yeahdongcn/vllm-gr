# Feature compatibility

To run Beam search, use the [offline quickstart](../getting_started/quickstart.md)
or send an [HTTP Beam request](../serving/completions.md#request). Use the
matrix to choose settings for your device.

The [ModelRunner selection reference](../configuration/README.md#modelrunner-selection)
describes how to configure the runner for a Python integration or server.
CPU packages support packaging and host checks only.

## Support matrix

| Feature | CUDA | Ascend NPU | Details |
| --- | --- | --- | --- |
| vLLM ModelRunner for Beam | V2 when compatible, with automatic V1 fallback | V1 required and selected by default | [ModelRunner selection](../configuration/README.md#modelrunner-selection) |
| Catalog-constrained Beam (constraint table) | Supported | Supported | [Configure a constraint table](../configuration/README.md#constraint-table) |
| Full-vocabulary Beam without a catalog | Supported | Supported within the NPU execution limits | [Ascend execution limits](../configuration/README.md#ascend-npu-execution-limits) |
| Dynamic Beam widths | Supported | Supported with or without a table | [Beam settings](../configuration/README.md#beam-settings), [Ascend execution limits](../configuration/README.md#ascend-npu-execution-limits) |
| Independent per-parent candidate widths | Supported | Supported with a constraint table | [Beam settings](../configuration/README.md#beam-settings) |
| Beam Decode graphs | Supported | FULL replay for eligible captures | [CUDA ModelRunner V2](../design/module/model_runner_v2.md), [Ascend capture and fallback](../design/feature/npu_decode_execution.md#decode-graph-capture) |
| Prefill graphs | Supported; explicit capture configuration | Opt-in BSND Prefill graphs | [Prefill capture](../design/feature/cuda_prefill_graph.md), [BSND Prefill](../design/feature/npu_prefill_bsnd.md) |
| Asynchronous scheduling | Supported | Supported | [Configuration](../configuration/README.md#asynchronous-scheduling) |
| Multi-Trie selection per request | Supported | Supported | [Constraint tables](../configuration/constraint_tables.md) |
| gRPC transport | Experimental, requires the `grpc` extra | Ascend-specific validation remains to be documented | [gRPC token inputs and CUDA example](../serving/grpc.md) |
| Checkpoint updates on running instances | Drain the instance; requires gRPC and an admin listener | Drain the instance; gRPC deployment validation remains undocumented | [Serving prerequisites](weight_update.md#serving-prerequisites) |
| Online catalog replacement | Asynchronous Beam with gRPC and an admin listener | Compile and load the new table at startup | [Serving prerequisites](weight_update.md#serving-prerequisites) |
| NPU decode execution modes (`xllm`, `cascade`) | Not applicable | Supported | [Decode execution](../design/feature/npu_decode_execution.md) |
| SID stage projection for catalog-free generation | Not applicable | Supported | [SID token families](../configuration/README.md#sid-token-families-without-a-catalog) |
| Caller-owned XAttention output binding | Not applicable | Optional, separate build | [XAttention output](../design/feature/npu_decode_execution.md#caller-owned-xattention-output) |

## Moore Threads MUSA

The [OneRec on MUSA quickstart](musa_quickstart.md) uses vLLM-MUSA 0.32.0,
ModelRunner V1, and one S5000 with CUSTOM attention and asynchronous scheduling.

Use fixed widths, unchunked Prefill, and asynchronous scheduling on this
path. MUSA rejects request-level `dynamic_beam_widths` and `gr.result_width`.
Radix Top-K, LM head slicing, and the CUDA Beam attention fast paths apply on
CUDA. Use CUSTOM attention for MUSA and omit per-token `logprobs` from GR Beam
HTTP requests.

| Feature | Validated configuration |
| --- | --- |
| Full-vocabulary Beam | OneRec-1.7B, fixed width 2, offline and eager HTTP |
| Catalog-constrained Beam | OneRec-1.7B, fixed width 2, three SID components, offline and eager HTTP with a single catalog. Two concurrent clients used a single-request execution bucket. |
| Atomic HTTP batches | Two prompts in one request, in either input order, for full-vocabulary and catalog Beam |
| Wider Beam graphs | OneRec-1.7B full-vocabulary Beam, width 8, with Decode-only and combined Prefill and Decode graphs. Validated offline and over HTTP with execution buckets 1 and 2. |
| Experimental gRPC | OneRec-1.7B token-input `GenerateBatch` smoke at width 2, with full-vocabulary and single-catalog eager Beam |
| GR decode and prefill graphs | OneRec-1.7B offline, full-vocabulary Beam, width 2 and execution bucket 1 |
| Eager tensor parallelism | OneRec-1.7B on two S5000s, ModelRunner V1, one node, multiprocessing, and custom all-reduce disabled. See the [TP2 configuration and numerical results](musa_quickstart.md#eager-tensor-parallelism). |
| TP2 Beam graphs | Experimental on two S5000s with ModelRunner V1. Offline width-2 coverage includes full-vocabulary Beam and a four-entry catalog. See [TP2 graph settings and numerical results](musa_quickstart.md#experimental-tp2-beam-graphs). |
| ModelRunner V2 | Validation pending in this stack |

Set `gr.prefill_token_buckets` to cover the scheduled Prefill token counts.
Close scores can change Beam ranking across execution modes. Offline V1
Beam smoke-tested two disjoint v2 tries with per-prompt routing, including
reversed two-prompt batches. Eager and Decode graph both passed at width 4
with startup `candidate_width` schedules `[4, 4, 4]` and `[4, 2, 1]`.
The OpenAI-compatible completions route also passed mixed-trie atomic
batches and concurrent clients in eager and Decode graph modes with
`candidate_width=[4,2,1]`. Checkpoint updates need S5000 validation. The
[MUSA roadmap](https://github.com/vllm-project/vllm-gr/issues/894) tracks
separate changes for ModelRunner V2, distributed Beam, and synchronous scheduling.

## How to read this matrix

- "Supported" describes a documented execution path. The linked guides record
  the validation scope, including model and graph configurations where applicable.
- A feature can be supported on a device and still be excluded for a specific
  model geometry or execution mode. Check the linked page before relying on a
  combination that is not listed here.
- Startup and request validation reject unsupported configurations. A valid
  request can still fall back to native dispatch when it misses a graph capture.

<a id="related"></a>

## See also

- [GR platform integration](../design/module/platform_backend.md) for how GR matches the
  native vLLM platform to a built-in or independently installed implementation.
- [Supported models](README.md#models) for the model list.
