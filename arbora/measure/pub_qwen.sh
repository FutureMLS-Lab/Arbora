#!/usr/bin/env bash
# Public-benchmark main table on Qwen3-8B and / or Qwen3.8-27B: DFlash2 and Arbora alternating over 3 rounds per set,
# one request at a time, 512 tokens per request; greedy (t0), then T=1 (t1; round k samples with seed k).
# Every set has its own run directory and its own servers. Sets are measured side by side in streams, every stream on
# its own GPUs with its processes pinned to the CPUs of those GPUs' NUMA node: Qwen3-8B in two streams of one GPU,
# Qwen3.8-27B in three streams of two GPUs. The row target is not part of these runs (merge_pub.py reads its cells from a separate file).
# Reporting rule (collect_pub.py): at T=0 every cell is its fastest round (tok/s and AL of that round); at T=1 the
# tok/s of the fastest round and the mean AL of the 3 rounds.
#   bash pub_qwen.sh "<8b 27b>" [t0 t1]
# Environment:
#   ARBORA_ROOT   the arbora/ directory of the release checkout (required)
#   OUT           output root (required); runs go to $OUT/pub/<target>/public-<t0|t1>/<set>/<method>/r<k>
#   PUBLIC_BUILT  directory with the built public sets gsm8k, math500, mbpp_full, humaneval, mt_bench_turn1 and
#                 mt_bench_turn2_<target> (.jsonl; default $ARBORA_ROOT/data/public/built)
#   TARGET_8B, TARGET_27B   the target models (default Qwen/Qwen3-8B and Qwen/Qwen3.8-27B)
#   GPUS_8B, CPUS_8B        GPUs of the two Qwen3-8B streams (default "0 1") and the CPU list each is pinned to, e.g.
#                           "8-15 16-23" (default: no pinning)
#   GPUS_27B, CPUS_27B      GPUs of the three Qwen3.8-27B streams (default "2,3 4,5 6,7") and their CPU lists, e.g.
#                           "24-47 68-89 90-111" (default: no pinning)
#   ARBORA_MODELS, ARBORA_BUILD, ARBORA_ENVS, CUDA_DRIVER_LIB_DIR   as in arbora/serving/common.sh
: "${ARBORA_ROOT:?set ARBORA_ROOT to the arbora/ directory of the release checkout}"
: "${OUT:?set OUT to the output root}"
WHICH=${1:?usage: pub_qwen.sh \"<8b 27b>\" [t0 t1]}; shift; STAGES=${*:-t0 t1}
S=$ARBORA_ROOT/serving; B=${PUBLIC_BUILT:-$ARBORA_ROOT/data/public/built}
T8=${TARGET_8B:-Qwen/Qwen3-8B}; T27=${TARGET_27B:-Qwen/Qwen3.8-27B}
read -ra G8 <<< "${GPUS_8B:-0 1}"; read -ra C8 <<< "${CPUS_8B:-}"
read -ra G27 <<< "${GPUS_27B:-2,3 4,5 6,7}"; read -ra C27 <<< "${CPUS_27B:-}"
unset PYTHONPATH PYTORCH_CUDA_ALLOC_CONF
stream() {   # <8b|27b> <stage> <gpus> <cpus> <port> <set ...>
  local w=$1 st=$2 gpus=$3 cpus=$4 port=$5; shift 5
  local temp=(); [[ $st == t1 ]] && temp=(--temperature 1.0)
  local model=qwen3-8b target=$T8; [[ $w == 27b ]] && { model=qwen3.8-27b; target=$T27; }
  mkdir -p "$OUT/pub/$model"
  for set in "$@"; do
    CUDA_VISIBLE_DEVICES=$gpus BENCH_CPUS=$cpus TARGET=$target \
      bash "$S/run_rounds.sh" $model --methods "dflash2 arbora" --rounds 3 "${temp[@]}" --max-tokens 512 \
      --warmup-passes 0 --eval "$B/$set.jsonl" --out "$OUT/pub/$model/public-$st/$set" --port $port \
      >> "$OUT/pub/$model-$st-$set.log" 2>&1
    echo "pub $model $st $set rc=$?"
  done
}
for st in $STAGES; do
  if [[ " $WHICH " == *" 8b "* ]]; then
    stream 8b $st "${G8[0]}" "${C8[0]:-}" 31010 gsm8k &
    stream 8b $st "${G8[1]}" "${C8[1]:-}" 31011 math500 mbpp_full humaneval mt_bench_turn1 mt_bench_turn2_qwen3-8b &
  fi
  if [[ " $WHICH " == *" 27b "* ]]; then
    stream 27b $st "${G27[0]}" "${C27[0]:-}" 31020 gsm8k &
    stream 27b $st "${G27[1]}" "${C27[1]:-}" 31021 math500 humaneval &
    stream 27b $st "${G27[2]}" "${C27[2]:-}" 31022 mbpp_full mt_bench_turn1 mt_bench_turn2_qwen3.8-27b &
  fi
  wait
done
