#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
set -euo pipefail
usage() {
    echo "Usage: $0 [full-vocabulary|catalog [--atomic-batch]]" >&2
    exit 2
}
if (( $# > 2 )); then
    usage
fi
mode=${1:-full-vocabulary}
case "$mode" in
    full-vocabulary|catalog) ;;
    *) usage ;;
esac
case "${2:-}" in
    "") batch_sizes='[1]' ;;
    --atomic-batch)
        batch_sizes='[1,2]'
        export VLLM_LOGGING_LEVEL=INFO
        ;;
    *) usage ;;
esac
: "${ONEREC_MODEL:?Set ONEREC_MODEL to the pinned OneRec-1.7B snapshot}"
port=${ONEREC_SMOKE_PORT:-18094}

python - <<'PYTHON'
import torchada  # noqa: F401
import torch

from vllm_gr.platforms import get_current_gr_platform

platform = get_current_gr_platform(required=False)
if platform.backend_id != "musa":
    raise SystemExit(
        f"OneRec MUSA smoke requires the GR MUSA platform, got {platform.backend_id!r}"
    )
if not hasattr(torch, "musa") or not torch.musa.is_available():
    raise SystemExit("OneRec MUSA smoke requires a visible MUSA device")
platform.check_environment()
PYTHON

if [[ -n ${ONEREC_SMOKE_ARTIFACTS:-} ]]; then
    workdir=$ONEREC_SMOKE_ARTIFACTS
    mkdir -- "$workdir"
else
    workdir=$(mktemp -d)
fi
server=
cleanup() {
    local status=$? i
    trap - EXIT
    if [[ -n "$server" ]]; then
        kill "$server" 2>/dev/null || true
        for ((i = 0; i < 15; i++)); do
            if ! kill -0 "$server" 2>/dev/null; then break; fi
            sleep 1
        done
        if kill -0 "$server" 2>/dev/null; then
            echo "OneRec server did not exit after SIGTERM" >&2
            kill -KILL "$server" 2>/dev/null || true
            if ((status == 0)); then status=1; fi
        fi
        wait "$server" 2>/dev/null || true
    fi
    if ((status != 0)) && [[ -f "$workdir/server.log" ]]; then
        tail -80 "$workdir/server.log"
    fi
    if [[ -z ${ONEREC_SMOKE_ARTIFACTS:-} ]]; then
        rm -r -- "$workdir"
    fi
    exit "$status"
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
    if [[ -n ${ONEREC_SMOKE_ARTIFACTS:-} ]]; then
        # The catalog writer uses a private temporary file. Make the fixed
        # smoke fixture readable to the host-side artifact uploader.
        chmod 0644 -- "$workdir/constraint-table"
    fi
    table=$(cat "$workdir/constraint-config.json")
    beam_args=(--gr.beam_width '[2,2,2]' --gr.candidate_width '[2,2,2]'
        --gr.max_decode_steps 3 --gr.constraint_mode table --gr.constraint_table "$table")
fi
python -c 'import torchada; from vllm_gr.entrypoints.cli.main import dispatch_main; dispatch_main()' serve "$ONEREC_MODEL" --gr \
  --host 127.0.0.1 --port "$port" --served-model-name onerec --trust-remote-code \
  --enforce-eager --async-scheduling --enable-prefix-caching --no-enable-chunked-prefill \
  --attention-config '{"backend":"CUSTOM"}' --max-model-len 128 --max-num-batched-tokens 128 \
  --max-num-seqs 2 --max-logprobs 4 --gpu-memory-utilization 0.3 \
  "${beam_args[@]}" --gr.beam_batch_sizes "$batch_sizes" --gr.worker_decision true \
  --gr.beam_graph_enabled false --gr.prefill_graph_enabled false > "$workdir/server.log" 2>&1 &
server=$!
for ((i=0;i<120;i++)); do
    kill -0 "$server"
    if curl --max-time 2 -fsS "$url/health" >/dev/null 2>&1; then break; fi
    sleep 2
done
curl --max-time 2 -fsS "$url/health"
first_prompt='[67644,458,1509,13]'
max_tokens=4
request() {
    curl --fail-with-body -sS --max-time 90 "$url/v1/completions" \
      -H 'Content-Type: application/json' \
      --data '{"model":"onerec","prompt":'"$1"',"use_beam_search":true,"n":2,"temperature":0.0,"ignore_eos":true,"max_tokens":'"$max_tokens"',"vllm_xargs":{"begin_token":"<|sid_begin|>","end_token":"<|sid_end|>"}}'
}
if [[ "$mode" == catalog ]]; then
    max_tokens=5
    request "$first_prompt" > "$workdir/a.json" &
    first=$!
    request "$first_prompt" > "$workdir/b.json" &
    second=$!
    wait "$first"
    wait "$second"
    results=("$workdir/a.json" "$workdir/b.json")
else
    request "$first_prompt" > "$workdir/result.json"
    results=("$workdir/result.json")
fi
if [[ "$batch_sizes" == '[1,2]' ]]; then
    second_prompt='[50,3799,458,1509,369,419,93203,13]'
    request "$second_prompt" > "$workdir/second.json"
    request "[$first_prompt,$second_prompt]" > "$workdir/forward.json"
    request "[$second_prompt,$first_prompt]" > "$workdir/reverse.json"
fi

python - "$mode" "$batch_sizes" "$workdir" "${results[@]}" <<'PYTHON'
import json
import re
import sys
from pathlib import Path

mode, batch_sizes, workdir, *paths = sys.argv[1:]
directory = Path(workdir)


def ranked_choices(response: dict) -> list[tuple[str, str]]:
    return [(choice["text"], choice["finish_reason"]) for choice in response["choices"]]


expected_sids = {
    "full-vocabulary": ("<s_a_5719><s_b_324>", "<s_a_4695><s_b_5383>"),
    "catalog": ("<s_a_5719><s_b_324><s_c_0>", "<s_a_4695><s_b_5383><s_c_1>"),
}
expected = [(f"<|sid_begin|>{sid}<|sid_end|>", "length") for sid in expected_sids[mode]]
for path in paths:
    response = json.loads(Path(path).read_text())
    actual = ranked_choices(response)
    if actual != expected:
        raise SystemExit(f"Unexpected ranked OneRec response in {path}: {actual!r}")

print(f"OneRec MUSA HTTP smoke passed ({mode}, {len(paths)} requests)")
if batch_sizes == "[1,2]":
    second = ranked_choices(json.loads((directory / "second.json").read_text()))
    sid_pattern = r"<\|sid_begin\|><s_a_\d+><s_b_\d+>"
    if mode == "catalog":
        sid_pattern += r"<s_c_\d+>"
    sid_pattern += r"<\|sid_end\|>"
    if len(second) != 2 or any(
        not re.fullmatch(sid_pattern, text) or reason != "length" for text, reason in second
    ):
        raise SystemExit(f"Unexpected second single-prompt OneRec response: {second!r}")
    if second == expected:
        raise SystemExit("Single-prompt results must differ to verify batch ordering")

    server_log = (directory / "server.log").read_text()
    for order, reference in (("forward", expected + second), ("reverse", second + expected)):
        response = json.loads((directory / f"{order}.json").read_text())
        actual = ranked_choices(response)
        if actual != reference:
            raise SystemExit(f"Unexpected {order} OneRec batch: {actual!r}. Expected {reference!r}")
        # A list handled as separate sessions has the same HTTP response shape.
        request_id = response["id"]
        if f"Beam batch session request_id={request_id} prompts=2" not in server_log:
            raise SystemExit(f"OneRec request {request_id} did not start a two-prompt Beam session")

    print(f"OneRec MUSA atomic HTTP smoke passed ({mode}, both prompt orders)")
PYTHON
