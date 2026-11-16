#!/usr/bin/env bash
# High load (table of concurrent requests): DFlash2, Arbora w/o experts and Arbora with 8 / 4 / 2 Arbora experts at
# several numbers of concurrent requests (Qwen3.8-27B: 4, 8, 16; Qwen3-8B: 4, 8, 16, 32); fixed-500 served three times
# per cell (1,500 requests, 128 tokens), T=0, 16 tokens verified per step. One server per method and round serves the
# levels in order; 5 rounds, the methods' order rotating by one per round. One request is the fixed-500 row.
# Reporting rule (merge_load.py): every cell (method x number of concurrent requests) is the round with the highest
# tok/s (its tok/s and AL).
#   bash load.sh <qwen3-8b|qwen3.8-27b>
# Environment:
#   ARBORA_ROOT   the arbora/ directory of the release checkout (required)
#   FIXED500      the 500-prompt evaluation file (required)
#   OUT           output root (required); runs go to $OUT/load/<target>/<name>/r<k>/c<level>, <name> = dflash2,
#                 arbora-no-experts, arbora-e8, arbora-e4, arbora-e2
#   GPUS          CUDA_VISIBLE_DEVICES (default: 0 for Qwen3-8B, 0,1 for Qwen3.8-27B); the server port is
#                 31000 + 10 x the first GPU
#   CPUS          CPU list the servers and clients are pinned to (default: no pinning)
#   TARGET        the target model, as in arbora/serving/methods.sh
#   ARBORA_MODELS, ARBORA_BUILD, ARBORA_ENVS, CUDA_DRIVER_LIB_DIR   as in arbora/serving/common.sh
: "${ARBORA_ROOT:?set ARBORA_ROOT to the arbora/ directory of the release checkout}"
: "${FIXED500:?set FIXED500 to the 500-prompt evaluation file}"
: "${OUT:?set OUT to the output root}"
T=${1:?usage: load.sh <qwen3-8b|qwen3.8-27b>}
S=$ARBORA_ROOT/serving; EXTRA=()
case $T in
  qwen3.8-27b) LEVELS="4 8 16"; export CUDA_VISIBLE_DEVICES=${GPUS:-0,1} ;;
  # Qwen3-8B: the first level starts after one uncounted pass over the file, the default that run_bench.sh applies
  # to Qwen3-8B and Qwen3.8-27B (passed here explicitly)
  qwen3-8b)    LEVELS="4 8 16 32"; EXTRA=(--max-running 32 --warmup-passes 1); export CUDA_VISIBLE_DEVICES=${GPUS:-0} ;;
  *) echo "unknown target $T" >&2; exit 2 ;;
esac
unset PYTHONPATH PYTORCH_CUDA_ALLOC_CONF
[ -n "${CPUS:-}" ] && export BENCH_CPUS=$CPUS || unset BENCH_CPUS
O=$OUT/load/$T; mkdir -p "$O"; rc=0
CFG=(dflash2: arbora-no-experts: arbora:e8 arbora:e4 arbora:e2)
for k in 1 2 3 4 5; do
  for j in 0 1 2 3 4; do
    c=${CFG[$(( (j + k - 1) % 5 ))]}; m=${c%%:*}; e=${c#*:}; name=$m${e:+-$e}; d=$O/$name/r$k
    [ -e "$d/c${LEVELS##* }/result.json" ] && continue
    ex=(); case $e in e4) ex=(--experts 0,1,2,3) ;; e2) ex=(--experts 0,1) ;; esac
    bash "$S/run_bench.sh" $T $m --eval "$FIXED500" --out "$d" --port $((31000 + ${CUDA_VISIBLE_DEVICES%%,*} * 10)) --concurrency "$LEVELS" --eval-repeat 3 --passes 1 --max-tokens 128 \
      "${ex[@]}" "${EXTRA[@]}" >> "$O/$name.log" 2>&1 || { rc=1; echo "load $T $name round $k failed" >&2; }
  done
done
exit $rc
