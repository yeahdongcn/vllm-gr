#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
set -euo pipefail
: "${ONEREC_MODEL:?Set ONEREC_MODEL to the pinned OneRec-1.7B snapshot}"
port=${ONEREC_SMOKE_PORT:-18094}
mode=${1:-full-vocabulary}
case "$mode" in
    full-vocabulary|catalog) ;;
    *) echo "Usage: $0 [full-vocabulary|catalog]" >&2; exit 2 ;;
esac
workdir=$(mktemp -d)
server=
cleanup() {
    local status=$?
    if [[ -n "$server" ]]; then
        kill "$server" 2>/dev/null || true
        wait "$server" 2>/dev/null || true
    fi
    if ((status != 0)) && [[ -f "$workdir/server.log" ]]; then
        tail -80 "$workdir/server.log"
    fi
    rm -r -- "$workdir"
}
trap cleanup EXIT
url="http://127.0.0.1:$port"
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_V2_MODEL_RUNNER=0
beam_args=(--gr.beam_width '[2,2,2,2]' --gr.candidate_width '[2,2,2,2]'
    --gr.max_decode_steps 4 --gr.constraint_mode none)
if [[ "$mode" == catalog ]]; then
    python - "$ONEREC_MODEL" "$workdir" <<'PYTHON'
import json
import sys
from pathlib import Path

import torchada  # noqa: F401

from vllm_gr.constraints.artifact_builder import build_single_trie_artifact

model, directory = map(Path, sys.argv[1:])
catalog = directory / "catalog.json"
triples = [(5719, 324, 0), (5719, 324, 1), (4695, 5383, 0), (4695, 5383, 1)]
catalog.write_text(json.dumps({
    "triples": [
        {stage: f"<s_{stage}_{sid}>" for stage, sid in zip("abc", row, strict=True)}
        for row in triples
    ]
}))
artifact = directory / "constraint-table"
artifact_digest, tokenizer_digest = build_single_trie_artifact(model, catalog, artifact)
(directory / "constraint-config.json").write_text(json.dumps({
    "path": str(artifact),
    "format": "constraint_table_v1",
    "backend": "auto",
    "max_top_k": 2,
    "digests": {"artifact": artifact_digest, "tokenizer": tokenizer_digest},
}))
PYTHON
    table=$(cat "$workdir/constraint-config.json")
    beam_args=(--gr.beam_width '[2,2,2]' --gr.candidate_width '[2,2,2]'
        --gr.max_decode_steps 3 --gr.constraint_mode table --gr.constraint_table "$table")
fi
python -c 'import torchada; from vllm_gr.entrypoints.cli.main import dispatch_main; dispatch_main()' serve "$ONEREC_MODEL" --gr \
  --host 127.0.0.1 --port "$port" --served-model-name onerec --trust-remote-code \
  --enforce-eager --async-scheduling --enable-prefix-caching --no-enable-chunked-prefill \
  --attention-config '{"backend":"CUSTOM"}' --max-model-len 128 --max-num-batched-tokens 128 \
  --max-num-seqs 2 --max-logprobs 4 --gpu-memory-utilization 0.3 \
  "${beam_args[@]}" --gr.beam_batch_sizes '[1]' --gr.worker_decision true \
  --gr.beam_graph_enabled false --gr.prefill_graph_enabled false > "$workdir/server.log" 2>&1 &
server=$!
for ((i=0;i<120;i++)); do
    kill -0 "$server"
    if curl -fsS "$url/health" >/dev/null 2>&1; then break; fi
    sleep 2
done
curl -fsS "$url/health"
request() {
    curl --fail-with-body -sS --max-time 90 "$url/v1/completions" \
      -H 'Content-Type: application/json' \
      --data '{"model":"onerec","prompt":[67644,458,1509,13],"use_beam_search":true,"n":2,"temperature":0.0,"ignore_eos":true,"max_tokens":'"$1"',"vllm_xargs":{"begin_token":"<|sid_begin|>","end_token":"<|sid_end|>"}}'
}
if [[ "$mode" == catalog ]]; then
    request 5 > "$workdir/a.json" &
    first=$!
    request 5 > "$workdir/b.json" &
    second=$!
    wait "$first"
    wait "$second"
    results=("$workdir/a.json" "$workdir/b.json")
else
    request 4 > "$workdir/result.json"
    results=("$workdir/result.json")
fi

python - "$mode" "${results[@]}" <<'PYTHON'
import json
import sys
from pathlib import Path

mode, *paths = sys.argv[1:]
expected_sids = {
    "full-vocabulary": ("<s_a_5719><s_b_324>", "<s_a_4695><s_b_5383>"),
    "catalog": ("<s_a_5719><s_b_324><s_c_0>", "<s_a_4695><s_b_5383><s_c_1>"),
}
expected = [(f"<|sid_begin|>{sid}<|sid_end|>", "length") for sid in expected_sids[mode]]
for path in paths:
    response = json.loads(Path(path).read_text())
    actual = [(choice["text"], choice["finish_reason"]) for choice in response["choices"]]
    if actual != expected:
        raise SystemExit(f"Unexpected ranked OneRec response in {path}: {actual!r}")

print(f"OneRec MUSA HTTP smoke passed ({mode}, {len(paths)} requests)")
PYTHON
