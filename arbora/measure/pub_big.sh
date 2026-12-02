#!/usr/bin/env bash
# Public-benchmark main table on GLM-5.3-Flash or MiniMax-M3.1-Flash: DFlash2 and Arbora alternating over 3 rounds,
# one request at a time, 512 tokens per request; greedy (t0), then T=1 (t1; round k samples with seed k). The six
# sets are in one evaluation file and are served in order; the cells are split by the rows' domain. The row target is
# not part of these runs (merge_pub.py reads its cells from a separate file).
# Reporting rule (collect_pub.py): at T=0 every cell is its fastest round (tok/s and AL of that round); at T=1 the
# tok/s of the fastest round and the mean AL of the 3 rounds.
#   bash pub_big.sh <glm-5.3-flash|minimax-m3.1-flash> [t0 t1]
# Environment:
#   ARBORA_ROOT   the arbora/ directory of the release checkout (required)
#   OUT           output root (required); runs go to $OUT/pub/<target>/public-<t0|t1>/<method>/r<k>
#   EVAL          the six public sets of this target in one file, domain = set name (pub6_<target>.jsonl of the
#                 dataset FutureMLS-Lab/arbora-public-benchmarks; default $PUBLIC_BUILT/pub6_<target>.jsonl,
#                 PUBLIC_BUILT default $ARBORA_ROOT/data/public/built)
#   GPUS          CUDA_VISIBLE_DEVICES (default 0,1,2,3,4,5,6,7)
#   TARGET, RELEASED_DRAFTER   the target model and its released DFlash2 drafter, as in arbora/serving/methods.sh
#   ARBORA_MODELS, ARBORA_BUILD, ARBORA_ENVS, CUDA_DRIVER_LIB_DIR   as in arbora/serving/common.sh
: "${ARBORA_ROOT:?set ARBORA_ROOT to the arbora/ directory of the release checkout}"
: "${OUT:?set OUT to the output root}"
T=${1:?usage: pub_big.sh <glm-5.3-flash|minimax-m3.1-flash> [t0 t1]}; shift; STAGES=${*:-t0 t1}
case $T in glm-5.3-flash|minimax-m3.1-flash) ;; *) echo "unknown target $T" >&2; exit 2 ;; esac
S=$ARBORA_ROOT/serving
EVAL=${EVAL:-${PUBLIC_BUILT:-$ARBORA_ROOT/data/public/built}/pub6_$T.jsonl}
export CUDA_VISIBLE_DEVICES=${GPUS:-0,1,2,3,4,5,6,7}
unset PYTHONPATH PYTORCH_CUDA_ALLOC_CONF BENCH_CPUS
O=$OUT/pub/$T; mkdir -p "$O"; rc=0
for st in $STAGES; do
  case $st in
    t0) bash "$S/run_rounds.sh" $T --methods "dflash2 arbora" --rounds 3 --max-tokens 512 --warmup-passes 0 \
          --eval "$EVAL" --out "$O/public-t0" --port 31000 >> "$O/t0.log" 2>&1 || rc=1 ;;
    t1) bash "$S/run_rounds.sh" $T --methods "dflash2 arbora" --rounds 3 --temperature 1.0 --max-tokens 512 --warmup-passes 0 \
          --eval "$EVAL" --out "$O/public-t1" --port 31000 >> "$O/t1.log" 2>&1 || rc=1 ;;
  esac
done
exit $rc
