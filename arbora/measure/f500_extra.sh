#!/usr/bin/env bash
# fixed-500 rows besides the greedy main rows, 128 tokens per request, one request at a time, 16 tokens verified per
# step: (1) Arbora w/o path scorer at T=0 (Arbora experts, tree scored by their own probabilities), 2 rounds of
# 2 passes as the other greedy rows; (2) the four rows at T=1: DFlash2, Arbora w/o experts, Arbora w/o path scorer,
# Arbora, alternating over 4 rounds of 1 pass (round k samples with seed k).
# Reporting rule (collect_rows.py): T=0 tok/s = mean of the fastest 3 of the 4 passes, AL = mean of the 4 passes;
# T=1 tok/s = mean of the fastest 3 of the 4 rounds, AL = mean of the 4 rounds.
#   bash f500_extra.sh <qwen3-8b|qwen3.8-27b|glm-5.3-flash|minimax-m3.1-flash>
# Environment:
#   ARBORA_ROOT   the arbora/ directory of the release checkout (required)
#   FIXED500      the 500-prompt evaluation file (required)
#   OUT           output root (required); runs go to $OUT/f500/<target>/<t0|t1>/<method>/r<k>
#   GPUS          CUDA_VISIBLE_DEVICES (default: 0 for Qwen3-8B, 0,1 for Qwen3.8-27B, 0-7 for the other two)
#   CPUS          CPU list the servers and clients are pinned to (default: no pinning)
#   PORT          server port (default 31000)
#   TARGET, RELEASED_DRAFTER   the target model and its released DFlash2 drafter, as in arbora/serving/methods.sh
#   ARBORA_MODELS, ARBORA_BUILD, ARBORA_ENVS, CUDA_DRIVER_LIB_DIR   as in arbora/serving/common.sh
: "${ARBORA_ROOT:?set ARBORA_ROOT to the arbora/ directory of the release checkout}"
: "${FIXED500:?set FIXED500 to the 500-prompt evaluation file}"
: "${OUT:?set OUT to the output root}"
T=${1:?usage: f500_extra.sh <qwen3-8b|qwen3.8-27b|glm-5.3-flash|minimax-m3.1-flash>}
S=$ARBORA_ROOT/serving; WU=()
case $T in
  qwen3.8-27b) export CUDA_VISIBLE_DEVICES=${GPUS:-0,1} ;;
  minimax-m3.1-flash|glm-5.3-flash) export CUDA_VISIBLE_DEVICES=${GPUS:-0,1,2,3,4,5,6,7} ;;
  # Qwen3-8B rows with a drafter are measured after one uncounted pass over the file, the default that run_bench.sh
  # applies to Qwen3-8B and Qwen3.8-27B (passed here explicitly)
  qwen3-8b)    export CUDA_VISIBLE_DEVICES=${GPUS:-0}; WU=(--warmup-passes 1) ;;
  *) echo "unknown target $T" >&2; exit 2 ;;
esac
unset PYTHONPATH PYTORCH_CUDA_ALLOC_CONF
[ -n "${CPUS:-}" ] && export BENCH_CPUS=$CPUS || unset BENCH_CPUS
O=$OUT/f500/$T; mkdir -p "$O"
bash "$S/run_rounds.sh" $T --methods arbora-no-scorer --rounds 2 --eval "$FIXED500" --out "$O/t0" --passes 2 --max-tokens 128 \
  --port ${PORT:-31000} "${WU[@]}" >> "$O/t0.log" 2>&1
rc1=$?
bash "$S/run_rounds.sh" $T --methods "dflash2 arbora-no-experts arbora-no-scorer arbora" --rounds 4 --temperature 1.0 --eval "$FIXED500" --out "$O/t1" --passes 1 --max-tokens 128 \
  --port ${PORT:-31000} "${WU[@]}" >> "$O/t1.log" 2>&1
exit $(( rc1 || $? ))
