#!/usr/bin/env bash
# Qwen3.8-27B greedy main rows: fixed-500, 128 tokens per request, one request at a time, 16 tokens verified per step,
# T = 0, TP2 on two GPUs. DFlash2 (the Qwen3.8-27B drafter with its own path selector), Arbora w/o experts and Arbora
# alternate over 2 rounds of 2 passes; the target alone runs 1 round of 2 passes.
# Reporting rule (collect_rows.py): tok/s = mean of the fastest 3 of the 4 passes (target alone: mean of its 2 passes),
# AL = mean of the 4 passes.
#   bash q27_serving.sh
# Environment:
#   ARBORA_ROOT   the arbora/ directory of the release checkout (required)
#   FIXED500      the 500-prompt evaluation file (required)
#   OUT           output root (required); runs go to $OUT/q27-serving/<method>/r<k>
#   GPUS          CUDA_VISIBLE_DEVICES (default 0,1)
#   CPUS          CPU list the servers and clients are pinned to (default: no pinning)
#   PORT          server port (default 31000)
#   TARGET        the target model (default Qwen/Qwen3.8-27B, arbora/serving/methods.sh)
#   ARBORA_MODELS, ARBORA_BUILD, ARBORA_ENVS, CUDA_DRIVER_LIB_DIR   as in arbora/serving/common.sh
: "${ARBORA_ROOT:?set ARBORA_ROOT to the arbora/ directory of the release checkout}"
: "${FIXED500:?set FIXED500 to the 500-prompt evaluation file}"
: "${OUT:?set OUT to the output root}"
S=$ARBORA_ROOT/serving
export CUDA_VISIBLE_DEVICES=${GPUS:-0,1}
unset PYTHONPATH PYTORCH_CUDA_ALLOC_CONF
[ -n "${CPUS:-}" ] && export BENCH_CPUS=$CPUS || unset BENCH_CPUS
O=$OUT/q27-serving
bash "$S/run_rounds.sh" qwen3.8-27b --methods "dflash2 arbora-no-experts arbora" --rounds 2 --eval "$FIXED500" --out "$O" --passes 2 --max-tokens 128 --port ${PORT:-31000}
rc1=$?
bash "$S/run_rounds.sh" qwen3.8-27b --methods "target" --rounds 1 --eval "$FIXED500" --out "$O" --passes 2 --max-tokens 128 --port ${PORT:-31000}
exit $(( rc1 || $? ))
