#!/usr/bin/env bash
# Qwen3-8B fixed-500 rows: 128 tokens per request, one request at a time, 16 tokens verified per step, one GPU.
# T=0: DFlash2, Arbora w/o experts, Arbora w/o path scorer and Arbora alternate over 2 rounds of 2 passes; then the
# target alone, 1 round of 2 passes. T=1: the four rows alternate over 4 rounds of 1 pass (round k samples with seed k).
# Reporting rule (collect_rows.py): T=0 tok/s = mean of the fastest 3 of the 4 passes (target alone: mean of its
# 2 passes), AL = mean of the 4 passes; T=1 tok/s = mean of the fastest 3 of the 4 rounds, AL = mean of the 4 rounds.
#   bash q8_serving.sh
# Environment:
#   ARBORA_ROOT   the arbora/ directory of the release checkout (required)
#   FIXED500      the 500-prompt evaluation file (required)
#   OUT           output root (required); runs go to $OUT/q8-serving/<t0|t1>/<method>/r<k>
#   GPUS          CUDA_VISIBLE_DEVICES (default 0)
#   CPUS          CPU list the servers and clients are pinned to (default: no pinning)
#   PORT          server port (default 31000)
#   TARGET        the target model (default Qwen/Qwen3-8B, arbora/serving/methods.sh)
#   ARBORA_MODELS, ARBORA_BUILD, ARBORA_ENVS, CUDA_DRIVER_LIB_DIR   as in arbora/serving/common.sh
: "${ARBORA_ROOT:?set ARBORA_ROOT to the arbora/ directory of the release checkout}"
: "${FIXED500:?set FIXED500 to the 500-prompt evaluation file}"
: "${OUT:?set OUT to the output root}"
S=$ARBORA_ROOT/serving
export CUDA_VISIBLE_DEVICES=${GPUS:-0}; P=${PORT:-31000}
[ -n "${CPUS:-}" ] && export BENCH_CPUS=$CPUS || unset BENCH_CPUS
unset PYTHONPATH PYTORCH_CUDA_ALLOC_CONF
O=$OUT/q8-serving; mkdir -p "$O"
# the rows with a drafter are measured after one uncounted pass over the file, the default that run_bench.sh applies
# to Qwen3-8B and Qwen3.8-27B (passed here explicitly)
bash "$S/run_rounds.sh" qwen3-8b --methods "dflash2 arbora-no-experts arbora-no-scorer arbora" --rounds 2 --eval "$FIXED500" --out "$O/t0" --passes 2 --max-tokens 128 --port $P --warmup-passes 1 >> "$O/t0.log" 2>&1
rc1=$?
bash "$S/run_rounds.sh" qwen3-8b --methods "target" --rounds 1 --eval "$FIXED500" --out "$O/t0" --passes 2 --max-tokens 128 --port $P >> "$O/t0.log" 2>&1
rc2=$?
bash "$S/run_rounds.sh" qwen3-8b --methods "dflash2 arbora-no-experts arbora-no-scorer arbora" --rounds 4 --temperature 1.0 --eval "$FIXED500" --out "$O/t1" --passes 1 --max-tokens 128 --port $P --warmup-passes 1 >> "$O/t1.log" 2>&1
exit $(( rc1 || rc2 || $? ))
