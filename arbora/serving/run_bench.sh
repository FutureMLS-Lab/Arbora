#!/usr/bin/env bash
# One measurement cell: start the server of (model, method), run the client passes, stop the server.
# Results: <out>/result.json, <out>/outputs.jsonl, <out>/server.log; per concurrency level <out>/c<C>/ when several
# levels are given.
set -euo pipefail
source "$(dirname "$0")/common.sh"
source "$SERVING_DIR/methods.sh"

usage() {
  cat <<'EOF'
usage: run_bench.sh MODEL METHOD --eval FILE --out DIR [options]
  --concurrency "C ..."   one or more concurrency levels served by the same server, in order (default 1)
  --warmup-passes W       uncounted full passes before the first level (default: 1 on Qwen3-8B and Qwen3.8-27B with a
                          drafter, else 0)
  --passes P              measured passes per level (default 1)
  --eval-repeat R         every eval row R times per pass, own ids (default 1)
  --max-tokens T          tokens per request (default 128; public sets 512)
  --disable-thinking      Qwen3-8B: chat template with thinking off (swe_table.py)
  --plain-chain           qwen3-8b dflash2: the drafter's most probable token per position as one chain (swe_table.py)
  --contract FILE         Qwen3-8B: check the eval file against this contract (optional; arbora/data/public/make_public_contract.py)
  --port P                server port (default 31000)
  --temperature T         target sampling at temperature T on the server; the client still sends temperature 0
  --seed S                seed of the target sampling (default 0)
  --tokens-per-step N, --experts LIST, --max-running K   passed to launch_server.sh
Environment: CUDA_VISIBLE_DEVICES, BENCH_CPUS, and the variables of common.sh / methods.sh.
EOF
}
if [[ ${1:-} == -h || ${1:-} == --help ]]; then usage; exit 0; fi
[[ $# -ge 2 ]] || { usage >&2; exit 2; }
MODEL=$1 METHOD=$2; shift 2
EVAL="" OUT="" LEVELS=1 WARM="" PASSES=1 REPEAT=1 MAXTOK=128 CONTRACT="" PORT=31000 LARGS=() NOTHINK=0
while [[ $# -gt 0 ]]; do
  case $1 in
    --eval) EVAL=$2; shift 2 ;; --out) OUT=$2; shift 2 ;; --concurrency) LEVELS=$2; shift 2 ;;
    --warmup-passes) WARM=$2; shift 2 ;; --passes) PASSES=$2; shift 2 ;; --eval-repeat) REPEAT=$2; shift 2 ;;
    --max-tokens) MAXTOK=$2; shift 2 ;; --contract) CONTRACT=$2; shift 2 ;; --port) PORT=$2; shift 2 ;;
    --disable-thinking) NOTHINK=1; shift ;;
    --plain-chain) export PLAIN_CHAIN=1; LARGS+=("$1"); shift ;;
    --temperature) export SAMPLE_TEMP=$2; LARGS+=("$1" "$2"); shift 2 ;;
    --seed) export SAMPLE_SEED=$2; LARGS+=("$1" "$2"); shift 2 ;;
    --tokens-per-step) export TOKENS_PER_STEP=$2; LARGS+=("$1" "$2"); shift 2 ;;
    --experts) export EXPERTS=$2; LARGS+=("$1" "$2"); shift 2 ;;
    --max-running) export MAX_RUNNING=$2; LARGS+=("$1" "$2"); shift 2 ;;
    *) echo "unknown option $1" >&2; usage >&2; exit 2 ;;
  esac
done
[[ -n $EVAL && -n $OUT ]] || { usage >&2; exit 2; }
[[ -e $OUT/result.json || -e $OUT/server.log ]] && { echo "output exists: $OUT" >&2; exit 3; }
mkdir -p "$OUT"
read -ra LV <<< "$LEVELS"
MAXC=$(printf '%s\n' "${LV[@]}" | sort -n | tail -1)
[[ -z $WARM ]] && { WARM=0; [[ ($MODEL == qwen3.8-27b || $MODEL == qwen3-8b) && $METHOD != target ]] && WARM=1; }

export MAX_CONCURRENCY=$MAXC
configure_method "$MODEL" "$METHOD"
PY=$(python_of "$PYENV")
(( NOTHINK == 0 )) || [[ $CLIENT == chat ]] || { echo "--disable-thinking is set up for the chat client (qwen3-8b)" >&2; exit 2; }
TRACE=""; [[ $CLIENT == chat && $METHOD != target ]] && TRACE=$OUT/server-trace
trap 'stop_server "$OUT/server.pid"' EXIT
URL=$(bash "$SERVING_DIR/launch_server.sh" "$MODEL" "$METHOD" --port "$PORT" --max-concurrency "$MAXC" "${LARGS[@]}" \
      ${TRACE:+--trace-dir "$TRACE"} --log "$OUT/server.log" --pid-file "$OUT/server.pid")
for i in "${!LV[@]}"; do
  c=${LV[$i]}; d=$OUT; (( ${#LV[@]} > 1 )) && d=$OUT/c$c
  w=0; (( i == 0 )) && w=$WARM
  meta=$(printf '{"model": "%s", "method": "%s", "target": "%s", "concurrency": %s, "tokens_per_step": %s, "experts": "%s", "temperature": "%s", "seed": "%s", "thinking": %s}' \
         "$MODEL" "$METHOD" "$TARGET_PATH" "$c" "${TOKENS_PER_STEP:-16}" "${EXPERTS:-}" "${SAMPLE_TEMP:-0}" "${SAMPLE_SEED:-}" \
         "$( (( NOTHINK )) && echo false || echo true )")
  args=(--kind "$CLIENT" --url "$URL" --python "$PY" --target "$TARGET_PATH" --eval "$EVAL" --out "$d"
        --concurrency "$c" --warmup-passes "$w" --passes "$PASSES" --eval-repeat "$REPEAT" --max-tokens "$MAXTOK"
        --meta "$meta")
  [[ -n $CONTRACT ]] && args+=(--contract "$CONTRACT")
  [[ -n $TRACE ]] && args+=(--trace "$TRACE/acceptance.jsonl")
  (( NOTHINK )) && args+=(--disable-thinking)
  if [[ $CLIENT == generate ]]; then
    if [[ $METHOD == target ]]; then args+=(--no-spec); else args+=(--draft "${DRAFT_PATH:-none}"); fi
    [[ $METHOD == ngram ]] && args+=(--spec-algorithm NGRAM)
    (( i == 0 && WARM_PROMPTS > 0 )) && args+=(--warmup-prompts "$WARM_PROMPTS")
    (( FLUSH_BEFORE )) && args+=(--flush-before)
  fi
  bash "$SERVING_DIR/measure.sh" "${args[@]}"
done
