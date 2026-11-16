#!/usr/bin/env bash
# Run the serving client against a running server: uncounted warm-up passes, then measured passes over the eval file,
# then bench_result.py writes <out>/result.json and <out>/outputs.jsonl.
set -euo pipefail
source "$(dirname "$0")/common.sh"

usage() {
  cat <<'EOF'
usage: measure.sh --kind chat|generate --url URL --python PY --target MODEL --eval FILE --out DIR [options]
  --concurrency C       requests in flight (default 1)
  --warmup-passes W     full passes over the eval file before the measured ones, not counted (default 0)
  --passes P            measured passes (default 1); tok/s = their tokens / their summed wall time
  --eval-repeat R       send every eval row R times per pass, each copy with its own id (default 1)
  --max-tokens T        tokens per request (default 128)
  --disable-thinking    chat: chat template with thinking off
  --contract FILE       chat: check the eval file against this contract before sending
  --trace FILE          chat: the server's acceptance.jsonl (AL)
  --draft PATH          generate: recorded in the summary
  --no-spec             generate: target-only server
  --spec-algorithm A    generate: recorded in the summary (default DFLASH)
  --warmup-prompts N    generate: an uncounted pass over the first N prompts before the measured passes
  --flush-before        generate: POST /flush_cache before each measured pass, which then has no warm-up requests
  --meta JSON           merged into result.json
Every pass also starts with 10 uncounted warm-up requests (inside the client), unless --flush-before is given.
EOF
}
[[ ${1:-} == -h || ${1:-} == --help ]] && { usage; exit 0; }
KIND="" URL="" PY="" TARGET_M="" EVAL="" OUT="" CONC=1 WARM=0 PASSES=1 REPEAT=1 MAXTOK=128 CONTRACT="" TRACE="" DRAFT_M=none NOSPEC=0 META='{}'
NOTHINK=0 ALGO=DFLASH WARM_PROMPTS=0 FLUSH=0
while [[ $# -gt 0 ]]; do
  case $1 in
    --kind) KIND=$2; shift 2 ;; --url) URL=$2; shift 2 ;; --python) PY=$2; shift 2 ;;
    --target) TARGET_M=$2; shift 2 ;; --eval) EVAL=$2; shift 2 ;; --out) OUT=$2; shift 2 ;;
    --concurrency) CONC=$2; shift 2 ;; --warmup-passes) WARM=$2; shift 2 ;; --passes) PASSES=$2; shift 2 ;;
    --eval-repeat) REPEAT=$2; shift 2 ;; --max-tokens) MAXTOK=$2; shift 2 ;; --contract) CONTRACT=$2; shift 2 ;;
    --trace) TRACE=$2; shift 2 ;; --draft) DRAFT_M=$2; shift 2 ;; --no-spec) NOSPEC=1; shift ;;
    --disable-thinking) NOTHINK=1; shift ;; --spec-algorithm) ALGO=$2; shift 2 ;;
    --warmup-prompts) WARM_PROMPTS=$2; shift 2 ;; --flush-before) FLUSH=1; shift ;;
    --meta) META=$2; shift 2 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done
[[ -n $KIND && -n $URL && -n $PY && -n $TARGET_M && -n $EVAL && -n $OUT ]] || { usage >&2; exit 2; }
mkdir -p "$OUT"
if (( REPEAT > 1 )); then
  "$PY" - "$EVAL" "$REPEAT" > "$OUT/eval.jsonl" <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
for k in range(int(sys.argv[2])):
    for r in rows:
        print(json.dumps(dict(r, id=f"{r['id']}-r{k}"), ensure_ascii=False))
PY
  EVAL=$OUT/eval.jsonl
fi

run_pass() {   # <subdir> [extra client arguments]
  local d=$OUT/$1 log=$OUT/$1.log; shift
  if [[ $KIND == chat ]]; then
    local extra=(); [[ -n $CONTRACT ]] && extra+=(--contract "$CONTRACT"); (( NOTHINK )) && extra+=(--disable-thinking)
    "${PIN[@]}" "$PY" "$SERVING_DIR/clients/record_chat_serving.py" --server-url "$URL" --model "$TARGET_M" \
      --eval "$EVAL" "${extra[@]}" --output-dir "$d" --max-tokens "$MAXTOK" --temperature 0 --warmup-count 10 \
      --concurrency "$CONC" > "$log" 2>&1
  else
    local extra=(); (( NOSPEC )) && extra=(--no-spec --spec-algorithm NONE --spec-num-draft-tokens 0) \
      || extra=(--spec-algorithm "$ALGO" --spec-num-draft-tokens "${TOKENS_PER_STEP:-16}")
    "${PIN[@]}" "$PY" "$SERVING_DIR/clients/record_generate_serving.py" --server-url "$URL" --target "$TARGET_M" \
      --draft "$DRAFT_M" --eval "$EVAL" --out "$d" --max-tokens "$MAXTOK" --concurrency "$CONC" \
      --spec-num-steps 0 --spec-eagle-topk 0 "${extra[@]}" "$@" > "$log" 2>&1
  fi
}

if [[ $KIND == chat ]]; then
  for ((i = 1; i <= WARM; i++)); do run_pass "warmup$i"; done
  P=()
  for ((i = 1; i <= PASSES; i++)); do run_pass "pass$i"; P+=("pass$i"); done
else
  (( WARM_PROMPTS > 0 )) && run_pass warmup-prompts --limit "$WARM_PROMPTS" --warmup-count 10
  for ((i = 1; i <= WARM; i++)); do run_pass "warmup$i" --warmup-count 10; done
  P=()
  for ((i = 1; i <= PASSES; i++)); do
    if (( FLUSH )); then run_pass "pass$i" --warmup-count 0 --flush-before; else run_pass "pass$i" --warmup-count 10; fi
    P+=("pass$i")
  done
fi
# chat: two short greedy requests after the last pass, then wait until the server's trace holds every prompt
if [[ $KIND == chat && -n $TRACE ]]; then
  for _ in 1 2; do
    curl -fsS -X POST "$URL/v1/chat/completions" -H 'Content-Type: application/json' \
      -d '{"model":"default","messages":[{"role":"user","content":"ok"}],"max_tokens":8,"temperature":0}' >/dev/null 2>&1 || true
    sleep 2
  done
  for _ in $(seq 1 30); do
    n=$("$PY" -c "import json,sys; print(len({json.loads(l)['prompt_id'] for l in open(sys.argv[1])}))" "$TRACE" 2>/dev/null || echo 0)
    (( n >= $(grep -c . "$EVAL") )) && break; sleep 2
  done
fi
"$PY" "$SERVING_DIR/bench_result.py" --kind "$KIND" --dir "$OUT" --passes "${P[@]}" ${TRACE:+--trace "$TRACE"} \
  --eval "$EVAL" --meta "$META"
