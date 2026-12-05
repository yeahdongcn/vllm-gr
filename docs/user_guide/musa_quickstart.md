# OneRec on Moore Threads MUSA

The initial configuration uses one S5000, ModelRunner V1, eager execution,
asynchronous scheduling, and CUSTOM attention. The validated runtime is
vLLM 0.32.0 with MUSA 5.2.0 and PyTorch 2.13.0.post1. The image used for validation has digest
`sha256:3bd17e280acd003685a88a337cde333022c713449bfd59a0a7ab6936619fa889`.
Expose one S5000 to the prepared vLLM-MUSA environment. From the GR checkout,
install GR using the runtime dependencies provided by the image.

```bash
VLLM_GR_TARGET_DEVICE=musa python -m pip install --no-deps .
```

Set `ONEREC_MODEL` to the local directory of
[OpenOneRec/OneRec-1.7B](https://huggingface.co/OpenOneRec/OneRec-1.7B/tree/cc4d0b5b7294ecf75e40be1c77fa6b7d284bb84b).
Launch the server from this environment. The examples use a local HTTP endpoint and the pinned model snapshot.

```bash
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_V2_MODEL_RUNNER=0
python -c 'import torchada; from vllm_gr.entrypoints.cli.main import dispatch_main; dispatch_main()' serve "$ONEREC_MODEL" --gr \
  --host 127.0.0.1 --port 18094 --served-model-name onerec --trust-remote-code \
  --enforce-eager --async-scheduling --enable-prefix-caching --no-enable-chunked-prefill \
  --attention-config '{"backend":"CUSTOM"}' --max-model-len 128 --max-num-batched-tokens 128 \
  --max-num-seqs 2 --max-logprobs 4 --gpu-memory-utilization 0.3 \
  --gr.beam_width '[2,2,2,2]' --gr.candidate_width '[2,2,2,2]' --gr.max_decode_steps 4 \
  --gr.beam_batch_sizes '[1]' --gr.constraint_mode none --gr.worker_decision true \
  --gr.beam_graph_enabled false --gr.prefill_graph_enabled false
```

After the health endpoint responds, run the same token prompt used in
the offline and HTTP smoke:

```bash
curl --fail-with-body -sS --max-time 90 http://127.0.0.1:18094/v1/completions \
  -H 'Content-Type: application/json' \
  --data '{"model":"onerec","prompt":[67644,458,1509,13],"use_beam_search":true,"n":2,"temperature":0.0,"ignore_eos":true,"max_tokens":4,"vllm_xargs":{"begin_token":"<|sid_begin|>","end_token":"<|sid_end|>"}}'
```

The response should contain two ranked choices with `finish_reason=length`.
The pinned smoke returned `<s_a_5719><s_b_324>` followed by
`<s_a_4695><s_b_5383>` inside SID boundary markers.

Run the checked-in HTTP smoke with the pinned model snapshot.

```bash
bash examples/online_serving/beam_search/musa_smoke.sh full-vocabulary
bash examples/online_serving/beam_search/musa_smoke.sh catalog
bash examples/online_serving/beam_search/musa_smoke.sh full-vocabulary --atomic-batch
bash examples/online_serving/beam_search/musa_smoke.sh catalog --atomic-batch
```

The smoke requires the MUSA GR backend and a visible MUSA device. Both
modes check ranked SIDs and finish reasons. Catalog mode also runs two
concurrent requests. The optional atomic check sends two different prompts
in a single request, checks both input orders against individual responses,
and verifies atomic dispatch. Atomic batches use a shared generation budget.

| Feature | S5000 validation |
| --- | --- |
| Offline full-vocabulary Beam | Width 2, two scored SID tokens, CPU FP32 reference ordering |
| HTTP full-vocabulary Beam | HTTP 200, same ordering as offline |
| Canonical catalog | Four-entry table, width 2, three SID components |
| Concurrent catalog HTTP | Two concurrent clients with a single-request Beam bucket |
| Atomic Beam HTTP | Two prompts in one batch, in both input orders, for full-vocabulary and catalog modes |
| Decode graph and combined prefill/decode graphs | Validated offline on one S5000 with full-vocabulary Beam, width 8 and execution buckets 1 and 2 |
| Eager TP2 | Catalog and full-vocabulary Beam with ModelRunner V1 and multiprocessing |
| TP2 Beam graphs | Experimental for full-vocabulary and catalog Beam with ModelRunner V1 |
| ModelRunner V2 | Pending in this stack |

See [MUSA feature compatibility](feature_compatibility.md#moore-threads-musa) for
execution limits and validated serving modes.

For table format and catalog preparation, see the [OneRec model guide](../models/onerec.md).

## Eager tensor parallelism

With two visible MUSA devices on one node, add these flags to the eager
serving command:

```bash
--tensor-parallel-size 2 --distributed-executor-backend mp --disable-custom-all-reduce
```

Keep `--enforce-eager` and ModelRunner V1, with Prefill graph capture disabled.
vLLM uses MCCL for the worker collectives. The GR executor waits for both
workers to finish each Beam stage and to release state after cancellation.

On OneRec-1.7B, width-2 catalog results matched the CPU FP32 reference in both
atomic prompt orders. In six width-2 full-vocabulary prompts, TP2 matched all
six CPU FP32 top results and four complete top-two rankings. In the other two,
the TP2 BF16 logits tied at the candidate cutoff and the lower token ID won.
Single and atomic batches agreed within each TP setting.

### Experimental TP2 Beam graphs

On the same single-node TP2 setup, drop `--enforce-eager` and pass
`--gr.beam_graph_enabled true` for Decode graph capture. For combined Prefill
and Decode graphs, also set `--gr.prefill_graph_enabled true`. The
OneRec-1.7B width-2 smokes use `--gr.prefill_token_buckets '[16,32]'` and
`--gr.prefill_kv_bound 128`.

Both ranks agree before replay. If their replay plans differ, both use eager.
In the full-vocabulary smoke, combined graphs preserved the eager ranking.
Decode-only graphs reversed the order of the same two SIDs on one prompt
after the BF16 logits changed.

With a four-entry catalog, eager, Decode-only and combined execution all
matched the CPU FP32 SID rankings for single prompts and both atomic prompt
orders. The catalog check used the offline API with execution buckets 1 and 2
and observed replays on both ranks for each enabled stage. The maximum
cumulative score differences from TP2 eager were 0.211 for Decode-only and
0.284 for combined execution.
