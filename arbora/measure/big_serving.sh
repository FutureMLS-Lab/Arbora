#!/usr/bin/env bash
# GLM-5.3-Flash or MiniMax-M3.1-Flash greedy main rows: fixed-500, 128 tokens per request, one request at a time,
# 16 tokens verified per step, T = 0, eight GPUs. DFlash2 (the released drafter with its own path selector), Arbora w/o
# experts and Arbora alternate over 2 rounds of 2 passes, every run on a new server; the target alone runs 1 round of
# 2 passes.
# Reporting rule (collect_rows.py): tok/s = mean of the fastest 3 of the 4 passes (target alone: mean of its 2 passes),
# AL = mean of the 4 passes.
#   bash big_serving.sh <glm-5.3-flash|minimax-m3.1-flash>
# Environment:
#   ARBORA_ROOT   the arbora/ directory of the release checkout (required)
#   FIXED500      the 500-prompt evaluation file (required)
#   OUT           output root (required); runs go to $OUT/<target>-serving/<method>/r<k>
#   GPUS          CUDA_VISIBLE_DEVICES (default 0,1,2,3,4,5,6,7)
#   CPUS          CPU list the servers and clients are pinned to (default: no pinning)
#   PORT          server port (default 31000)
#   TARGET, RELEASED_DRAFTER   the target model and its released drafter (defaults in arbora/serving/methods.sh)
#   ARBORA_MODELS, ARBORA_BUILD, ARBORA_ENVS, CUDA_DRIVER_LIB_DIR   as in arbora/serving/common.sh
T=${1:?usage: big_serving.sh <glm-5.3-flash|minimax-m3.1-flash>}
case $T in glm-5.3-flash|minimax-m3.1-flash) ;; *) echo "big_serving.sh is set up for glm-5.3-flash and minimax-m3.1-flash" >&2; exit 2 ;; esac
: "${ARBORA_ROOT:?set ARBORA_ROOT to the arbora/ directory of the release checkout}"
: "${FIXED500:?set FIXED500 to the 500-prompt evaluation file}"
: "${OUT:?set OUT to the output root}"
S=$ARBORA_ROOT/serving
export CUDA_VISIBLE_DEVICES=${GPUS:-0,1,2,3,4,5,6,7}
unset PYTHONPATH PYTORCH_CUDA_ALLOC_CONF
[ -n "${CPUS:-}" ] && export BENCH_CPUS=$CPUS || unset BENCH_CPUS
O=$OUT/$T-serving
bash "$S/run_rounds.sh" $T --methods "dflash2 arbora-no-experts arbora" --rounds 2 --eval "$FIXED500" --out "$O" --passes 2 --max-tokens 128 --port ${PORT:-31000}
rc1=$?
bash "$S/run_rounds.sh" $T --methods "target" --rounds 1 --eval "$FIXED500" --out "$O" --passes 2 --max-tokens 128 --port ${PORT:-31000}
exit $(( rc1 || $? ))
