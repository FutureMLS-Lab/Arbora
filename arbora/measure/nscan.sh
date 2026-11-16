#!/usr/bin/env bash
# Tokens verified per step N = 32, 64, 128 at one request (N = 16 is the fixed-500 row): Arbora w/o experts and Arbora
# at every N, Arbora w/o path scorer at N = 64; fixed-500, 128 tokens per request, T=0, the methods alternating over
# 3 rounds of 1 pass per N.
# Reporting rule (nscan_read.py): every cell is the round with the highest tok/s (its tok/s and AL).
#   bash nscan.sh <qwen3-8b|qwen3.8-27b>
# Environment:
#   ARBORA_ROOT   the arbora/ directory of the release checkout (required)
#   FIXED500      the 500-prompt evaluation file (required)
#   OUT           output root (required); runs go to $OUT/nscan/<target>[-mr1]/N<N>/<method>/r<k>
#   GPUS          CUDA_VISIBLE_DEVICES (default: 0 for Qwen3-8B, 0,1 for Qwen3.8-27B)
#   CPUS          CPU list the servers and clients are pinned to (default: no pinning)
#   PORT          server port (default 31000)
#   TARGET        the target model, as in arbora/serving/methods.sh
#   ARBORA_MODELS, ARBORA_BUILD, ARBORA_ENVS, CUDA_DRIVER_LIB_DIR   as in arbora/serving/common.sh
: "${ARBORA_ROOT:?set ARBORA_ROOT to the arbora/ directory of the release checkout}"
: "${FIXED500:?set FIXED500 to the 500-prompt evaluation file}"
: "${OUT:?set OUT to the output root}"
T=${1:?usage: nscan.sh <qwen3-8b|qwen3.8-27b>}
S=$ARBORA_ROOT/serving; WU=()
case $T in
  qwen3.8-27b) export CUDA_VISIBLE_DEVICES=${GPUS:-0,1} ;;
  # Qwen3-8B is measured after one uncounted pass over the file, the default that run_bench.sh applies to Qwen3-8B and Qwen3.8-27B (passed here explicitly)
  qwen3-8b)    export CUDA_VISIBLE_DEVICES=${GPUS:-0}; WU=(--warmup-passes 1) ;;
  *) echo "unknown target $T" >&2; exit 2 ;;
esac
unset PYTHONPATH PYTORCH_CUDA_ALLOC_CONF
[ -n "${CPUS:-}" ] && export BENCH_CPUS=$CPUS || unset BENCH_CPUS
# Qwen3.8-27B: with 16 running requests the server cannot size its caches for N > 16 ("no GPU memory for the KV
# cache"); these cells are one-request cells, so the server is started for one running request, and since the paper
# reports only their AL (deterministic at T=0) one round is measured.
ROUNDS=3; XA=(); SUF=""
[ $T = qwen3.8-27b ] && { ROUNDS=1; XA=(--max-running 1); SUF=-mr1; }
O=$OUT/nscan/$T$SUF; mkdir -p "$O"; rc=0
for N in 64 32 128; do
  MS="arbora-no-experts arbora"; [ $N = 64 ] && MS="arbora-no-experts arbora-no-scorer arbora"
  bash "$S/run_rounds.sh" $T --methods "$MS" --rounds $ROUNDS --eval "$FIXED500" --out "$O/N$N" --passes 1 --max-tokens 128 --tokens-per-step $N \
    --port ${PORT:-31000} "${XA[@]}" "${WU[@]}" >> "$O/N$N.log" 2>&1 || rc=1
done
exit $rc
