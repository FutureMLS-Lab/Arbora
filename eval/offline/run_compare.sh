#!/usr/bin/env bash
# Run compare_drafts.py (Qwen3-8B drafter candidate dump) on one GPU with the environment the paper runs used.
set -euo pipefail

usage() {
  cat <<'EOF'
usage: run_compare.sh <out dir> [compare_drafts.py arguments]

Writes <out dir>/{meta.json,phase_a.npz,summary.json,compare.log}; refuses an existing <out dir>.
Environment:
  PYTHON_AURORA         python of the training env (default: ${ARBORA_ENVS:-<repo>/envs}/aurora/bin/python)
  ARBORA_TRAINING_TREE  directory with the torchspec package (default: <repo>/training/aurora)
  ARBORA_FA_SITE        optional extra site directory holding flash_attn (cute) and the CUTLASS DSL, if they are not
                        installed in the env itself
  ARBORA_CACHE          compile caches (default: ${XDG_CACHE_HOME:-$HOME/.cache}/arbora-compare-drafts)
  CUDA_VISIBLE_DEVICES  the GPU to use (one H100 is enough)
Example (frozen drafter plus the 8 Arbora experts, top 8 per position; trace layout of eval/serving/run_bench.sh):
  run_compare.sh dumps/experts-s11000 --eval eval.jsonl --ref-trace traces/qwen3-8b-chain/pass1 \
    --ref-acceptance traces/qwen3-8b-chain/server-trace/acceptance.jsonl \
    --draft frozen=ckpt/drafter --draft q=ckpt/experts-s11000 --paths q --topk frozen \
    --topk q@e0 --topk q@e1 --topk q@e2 --topk q@e3 --topk q@e4 --topk q@e5 --topk q@e6 --topk q@e7 --topk-k 8
EOF
}

case "${1:-}" in -h|--help|"") usage; [[ -n "${1:-}" ]] && exit 0 || exit 2;; esac
OUT=$1
shift
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
PY=${PYTHON_AURORA:-${ARBORA_ENVS:-$REPO/envs}/aurora/bin/python}
TREE=${ARBORA_TRAINING_TREE:-$REPO/training/aurora}
CACHE=${ARBORA_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/arbora-compare-drafts}
PP=$TREE
if [[ -n "${ARBORA_FA_SITE:-}" ]]; then
  PP="$PP:$ARBORA_FA_SITE:$ARBORA_FA_SITE/nvidia_cutlass_dsl/python_packages"
fi
export PYTHONPATH="$PP${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8
export TORCHINDUCTOR_CACHE_DIR=$CACHE/inductor CUDA_CACHE_PATH=$CACHE/cuda CUTE_DSL_CACHE_DIR=$CACHE/cute
export CUBLAS_WORKSPACE_CONFIG=:4096:8
if [[ -e "$OUT" ]]; then echo "output exists: $OUT" >&2; exit 2; fi
mkdir -p "$OUT" "$CACHE"
"$PY" "$HERE/compare_drafts.py" --tree "$TREE" --out "$OUT" "$@" 2>&1 | tee "$OUT/compare.log"
