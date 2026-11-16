#!/usr/bin/env bash
# Rotated rounds (the paper's appendix section Parameter Settings): every round runs each method once, one server per run, all on the
# same GPU(s); the order of the methods rotates by one position per round (round k starts with method k).
# Results: <out>/<method>/r<k>/ (run_bench.sh layout). Summarize with summarize_rounds.py.
set -euo pipefail
source "$(dirname "$0")/common.sh"

usage() {
  cat <<'EOF'
usage: run_rounds.sh MODEL --methods "M1 M2 ..." --rounds R --eval FILE --out DIR [--first-round K] [run_bench options]
  --rounds R        the last round: rounds K .. R run (R is a round number, not a count; run_server_rounds.sh differs)
  --first-round K   start at round K (default 1; resume; the rotation and round numbers stay those of a full sequence)
  --temperature T   target sampling at temperature T on the server (*-samp stack); every method of round k uses seed k
  --seed S          fixed seed instead of the round number
Any other option is passed to run_bench.sh for every run (e.g. --concurrency, --passes, --max-tokens, --contract).
A run whose output already holds a result.json is skipped.
EOF
}
if [[ ${1:-} == -h || ${1:-} == --help ]]; then usage; exit 0; fi
[[ $# -ge 1 ]] || { usage >&2; exit 2; }
MODEL=$1; shift
METHODS="" ROUNDS="" OUT="" EVAL="" FIRST=1 TEMP="" SEED="" PASS=()
while [[ $# -gt 0 ]]; do
  case $1 in
    --methods) METHODS=$2; shift 2 ;; --rounds) ROUNDS=$2; shift 2 ;; --out) OUT=$2; shift 2 ;;
    --eval) EVAL=$2; shift 2 ;; --first-round) FIRST=$2; shift 2 ;;
    --temperature) TEMP=$2; shift 2 ;; --seed) SEED=$2; shift 2 ;;
    --disable-thinking|--plain-chain) PASS+=("$1"); shift ;;
    *) PASS+=("$1" "$2"); shift 2 ;;
  esac
done
[[ -n $METHODS && -n $ROUNDS && -n $OUT && -n $EVAL ]] || { usage >&2; exit 2; }
read -ra M <<< "$METHODS"; n=${#M[@]}
mkdir -p "$OUT"
failed=0
for ((k = FIRST; k <= ROUNDS; k++)); do
  S=(); [[ -n $TEMP ]] && S=(--temperature "$TEMP" --seed "${SEED:-$k}")
  for ((j = 0; j < n; j++)); do
    m=${M[$(( (j + k - 1) % n ))]}; d=$OUT/$m/r$k
    [[ -e $d/result.json ]] && continue
    echo "$(date -u +%FT%TZ) START $MODEL $m round $k" | tee -a "$OUT/rounds.log"
    if bash "$SERVING_DIR/run_bench.sh" "$MODEL" "$m" --eval "$EVAL" --out "$d" "${S[@]}" "${PASS[@]}"; then rc=0; else rc=$?; failed=1; fi
    echo "$(date -u +%FT%TZ) END $MODEL $m round $k rc=$rc" | tee -a "$OUT/rounds.log"
  done
done
exit $failed
