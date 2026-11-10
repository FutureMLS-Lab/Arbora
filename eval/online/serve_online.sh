#!/usr/bin/env bash
# One SGLang server of the online-learning runs on the stack qwen3-8b-online (the Qwen3-8B stack plus the in-place weight
# reload; without a reload request it serves as qwen3-8b). Runs in the foreground and logs to stdout.
set -euo pipefail
source "$(dirname "$0")/../serving/common.sh"

usage() {
  cat <<'USAGE'
usage: GPU=g ROW=row DRAFT=dir SELECTOR=file serve_online.sh
  ROW         dflash2   DFlash2: the drafter and the chain of its path selector (SELECTOR)
              arbora8   Arbora with the 8 Arbora experts (the path scorer in SELECTOR)
              arbora9   Arbora with the 8 Arbora experts and the new one (DRAFT holds 9 experts), unfused expert path
                        unless EXTRA_ENV=ARBORA_DFLASH_EXD_FUSED_MLP=1 selects the fused kernel of nine experts
              arbora2   two draft passes: the frozen drafter alone and the new Arbora expert (NEW_EXPERT, default 8)
  GPU         the GPU to serve on; the port is 31000 + GPU unless PORT is set
  TARGET      target model (default Qwen/Qwen3-8B)
  MEM         --mem-fraction-static (default 0.70)
  EXTRA_ENV   "VAR=value ..." appended after the row's switches, which it overrides
  BENCH_CPUS  CPU list for taskset (see ../serving/common.sh)
USAGE
}
if [[ ${1:-} == -h || ${1:-} == --help ]]; then usage; exit 0; fi
: "${GPU:?}" "${ROW:?}" "${DRAFT:?}" "${SELECTOR:?}"
PY=$(python_of aurora)
# the rows with the fused expert kernels compile .cu files at start (tvm_ffi.cpp.load): ninja comes from the environment's bin directory
export PATH="$(dirname "$PY"):$PATH"
export PYTHONPATH=$ARBORA_BUILD/serving/qwen3-8b-online SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1 PYTHONNOUSERSITE=1 \
  TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 SGLANG_DFLASH_BENCH_ROUTE_TRACE=0 CUDA_VISIBLE_DEVICES=$GPU
B0=(ARBORA_DFLASH_FUSED_SHARED=0 ARBORA_DFLASH_FUSE_NORM=0 ARBORA_DFLASH_ROUTER_KERNEL=0 ARBORA_DFLASH_FIXED_VERIFY=1
    ARBORA_DFLASH_GRAPH_SAMPLE=1)
BM=(ARBORA_DFLASH_FUSED_SHARED=1 ARBORA_DFLASH_FUSE_NORM=0 ARBORA_DFLASH_ROUTER_KERNEL=1 ARBORA_DFLASH_ROUTER_GEMV=1
    ARBORA_DFLASH_EXPERT_QUANT=int4 ARBORA_DFLASH_QUANT_KERNEL=marlin ARBORA_DFLASH_FIXED_VERIFY=1
    ARBORA_DFLASH_GRAPH_SAMPLE=1 ARBORA_DFLASH_EXPERT_STREAM=1 ARBORA_DFLASH_ROUTER_SPLIT=1 ARBORA_DFLASH_MARLIN_PACK=1
    ARBORA_DFLASH_ROUTER_PACK=1 ARBORA_DFLASH_MARLIN_ATOMIC=1 ARBORA_DFLASH_ACT_TRITON=1
    ARBORA_DFLASH_ROUTER_SPLIT_BLOCK_H=64 ARBORA_DFLASH_QUANT_MAX_ROWS=0 ARBORA_DFLASH_PATHS_L0_OFFICIAL=1
    ARBORA_DFLASH_HEAD_FULLBLOCK=1 ARBORA_DFLASH_HEAD_LMH_TRITON=1)
SEL=(ARBORA_TREE_FUSED=2 ARBORA_DFLASH_TREE_SCORE=selector ARBORA_DFLASH_TREE_RANKS=15 ARBORA_DFLASH_TREE_N=16
     ARBORA_DFLASH_SELECTOR=$SELECTOR)
case $ROW in
  dflash2) ENVS=("${B0[@]}" ARBORA_DFLASH_TREE_SCORE=selector ARBORA_DFLASH_TREE_RANKS=15 ARBORA_DFLASH_TREE_N=16
                 ARBORA_DFLASH_SELECTOR_CHAIN=1 ARBORA_DFLASH_SELECTOR=$SELECTOR) ;;
  arbora8) ENVS=("${BM[@]}" ARBORA_DFLASH_EXD_FUSED_MLP=1 ARBORA_DFLASH_PATHS_L0=1 ARBORA_DFLASH_PATH0=none
                 ARBORA_DFLASH_TREE_PATHS=8 ARBORA_DFLASH_TREE_EXPERTS=0,1,2,3,4,5,6,7 ARBORA_DFLASH_FORCED_FAST=1
                 "${SEL[@]}") ;;
  arbora9) ENVS=("${BM[@]}" ARBORA_DFLASH_EXD_FUSED_MLP=0 ARBORA_DFLASH_PATHS_L0=1 ARBORA_DFLASH_PATH0=none
                 ARBORA_DFLASH_TREE_PATHS=9 ARBORA_DFLASH_TREE_EXPERTS=0,1,2,3,4,5,6,7,8 ARBORA_DFLASH_FORCED_FAST=1
                 "${SEL[@]}") ;;
  arbora2) ENVS=("${BM[@]}" ARBORA_DFLASH_EXD_FUSED_MLP=0 ARBORA_DFLASH_PATH0=dense ARBORA_DFLASH_TREE_PATHS=2
                 ARBORA_DFLASH_TREE_EXPERTS=${NEW_EXPERT:-8} ARBORA_DFLASH_FORCED_FAST=1 "${SEL[@]}") ;;
  *) echo "unknown ROW $ROW" >&2; exit 2 ;;
esac
read -ra EXTRA <<< "${EXTRA_ENV:-}"
PORT=${PORT:-$((31000 + GPU))}
echo "row $ROW gpu $GPU port $PORT draft $DRAFT selector $SELECTOR"
exec env "${ENVS[@]}" "${EXTRA[@]}" "${PIN[@]}" "$PY" -m sglang.launch_server --model-path "${TARGET:-Qwen/Qwen3-8B}" \
  --host 127.0.0.1 --port "$PORT" --tp-size 1 --dtype bfloat16 --attention-backend fa4 \
  --mem-fraction-static "${MEM:-0.70}" --speculative-algorithm DFLASH --speculative-draft-model-path "$DRAFT" \
  --speculative-dflash-block-size 16 --speculative-num-draft-tokens 16 --speculative-draft-attention-backend fa4 \
  --disable-radix-cache --skip-server-warmup --enable-metrics
