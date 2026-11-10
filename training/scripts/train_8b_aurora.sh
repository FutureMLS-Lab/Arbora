#!/usr/bin/env bash
# Train a Qwen3-8B drafter or its Arbora experts with Aurora/TorchSpec on one 8-GPU node
# (6 training GPUs + 2 GPUs running the target in SGLang, as set in the config; the e4 configs: 3 + 1).
set -euo pipefail

usage() {
  cat <<'EOF'
usage: train_8b_aurora.sh <config.yaml> <run dir> [key=value ...]

Fills the @...@ placeholders of a training/configs/qwen3-8b-*.yaml config, writes the resolved config to
<run dir>/config.yaml and runs `python -m torchspec.train_entry`. Extra key=value arguments are passed to the
trainer as config overrides (e.g. training.num_train_steps=20 for a smoke test; the paper's second-seed run of the
Arbora experts: qwen3-8b-arbora-experts.yaml with training.seed=43 training.num_train_steps=2000).

Required environment:
  TARGET_MODEL   local directory of Qwen/Qwen3-8B
  TRAIN_DATA     training JSONL (data/README.md; SWE configs: the SWE training JSONL; qwen3-8b-drafter-lr1e4: the
                 response file with only the evaluation prompts removed, training/README.md)
  EVAL_DATA      evaluation prompt file (JSONL) used during training
  WARMSTART      directory with model.safetensors to start from:
                   qwen3-8b-drafter / -drafter-lr6e4    the z-lab Qwen3-8B DFlash block-16 drafter
                   qwen3-8b-arbora-experts              build_8b_expert_init.sh experts output
                   qwen3-8b-arbora-experts-decay        <constant-LR run>/checkpoints/iter_0010000/hf
                   qwen3-8b-arbora-experts-random       build_8b_expert_init.sh experts output
                   qwen3-8b-arbora-experts-e4-eighth    build_8b_expert_init.sh e4-eighth output
                   qwen3-8b-arbora-experts-e4-quarter   build_8b_expert_init.sh e4-quarter output
                   qwen3-8b-wide-mlp                    build_8b_wide_mlp_init.py output
                   qwen3-8b-wide-mlp-decay              <constant-LR run>/checkpoints/iter_0006000/hf
                   qwen3-8b-drafter-scratch             build_8b_scratch_init.py output
                   qwen3-8b-drafter-lr1e4               the z-lab Qwen3-8B DFlash block-16 drafter
                   qwen3-8b-drafter-cont                <qwen3-8b-drafter run>/checkpoints/iter_0066625/hf
                   qwen3-8b-drafter-more-stage1         <qwen3-8b-drafter run>/checkpoints/iter_0066625/hf
                   qwen3-8b-drafter-more-stage2         <stage-1 run>/checkpoints/iter_0006662/hf
                   qwen3-8b-swe-retrain                 <qwen3-8b-drafter-lr6e4 run>/checkpoints/iter_0066625/hf
                   qwen3-8b-swe-expert                  build_8b_expert_init.sh swe output
Optional environment:
  RESUME_FROM    checkpoint directory <run>/checkpoints/iter_NNNNNNN of a constant-LR run (decay stage only).
                 Model, optimizer, RNG and data position are hard-linked into <run dir>/checkpoints/ without the
                 LR scheduler state, so the trainer builds the config's new schedule from that step.
  CACHE_DIR      tokenized-data cache (default <run dir>/cache)
  AURORA_SRC     training source tree (default training/aurora; the SWE configs need the tree made by
                 training/scripts/swe/add_multiturn_template.py)
  SGLANG_TARGET  directory holding the patched sglang/ package for the target server
                 (default ${ARBORA_BUILD:-build}/serving/train-target)
  PYTHON_AURORA  python of the Aurora env (default envs/aurora/bin/python under ${ARBORA_ENVS:-<repo>/envs})
  GPUS           CUDA_VISIBLE_DEVICES for the 8 GPUs, 4 for the e4 configs (default: all visible)
EOF
}
[ "${1:-}" = -h ] || [ "${1:-}" = --help ] && { usage; exit 0; }
[ $# -ge 2 ] || { usage >&2; exit 2; }

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
CONFIG=$(realpath "$1"); RUN=$(realpath -m "$2"); shift 2
: "${TARGET_MODEL:?set TARGET_MODEL}" "${TRAIN_DATA:?set TRAIN_DATA}" "${EVAL_DATA:?set EVAL_DATA}" "${WARMSTART:?set WARMSTART}"
ENVS=${ARBORA_ENVS:-$ROOT/envs}
PY=${PYTHON_AURORA:-$ENVS/aurora/bin/python}
SRC=$(realpath "${AURORA_SRC:-$ROOT/training/aurora}")
SG=$(realpath "${SGLANG_TARGET:-${ARBORA_BUILD:-$ROOT/build}/serving/train-target}")
CACHE=$(realpath -m "${CACHE_DIR:-$RUN/cache}")
DRAFT_MODELS=$ROOT/training/configs/draft_models

command -v "$PY" >/dev/null || { echo "missing python: $PY" >&2; exit 3; }
for p in "$CONFIG" "$SRC/torchspec/train_entry.py" "$SG/sglang/__init__.py" "$TARGET_MODEL/config.json" \
         "$TRAIN_DATA" "$EVAL_DATA" "$WARMSTART/model.safetensors"; do
  [ -e "$p" ] || { echo "missing: $p" >&2; exit 3; }
done
if grep -q "qwen3-8b-target-trajectory-mt-v1" "$CONFIG"; then
  grep -q "qwen3-8b-target-trajectory-mt-v1" "$SRC/torchspec/data/template.py" \
    || { echo "$SRC lacks the multi-turn template; run training/scripts/swe/add_multiturn_template.py" >&2; exit 3; }
fi

mkdir -p "$RUN/logs"
RESOLVED=$RUN/config.yaml
"$PY" - "$CONFIG" "$RESOLVED" \
  TARGET_MODEL="$(realpath "$TARGET_MODEL")" TRAIN_DATA="$(realpath "$TRAIN_DATA")" EVAL_DATA="$(realpath "$EVAL_DATA")" \
  WARMSTART="$(realpath "$WARMSTART")" DRAFT_MODELS="$DRAFT_MODELS" CACHE_DIR="$CACHE" RUN_DIR="$RUN" <<'EOF'
import re
import sys
text = open(sys.argv[1]).read()
for kv in sys.argv[3:]:
    key, val = kv.split("=", 1)
    text = text.replace(f"@{key}@", val)
left = re.findall(r"@[A-Z_]+@", "".join(l for l in text.splitlines(True) if not l.lstrip().startswith("#")))
if left:
    sys.exit(f"unfilled placeholders in {sys.argv[1]}: {left}")
open(sys.argv[2], "w").write(text)
EOF

field() { sed -n "s/^  $1: //p" "$RESOLVED"; }
if [ "$(field load_path)" = null ]; then
  [ -z "${RESUME_FROM:-}" ] || { echo "RESUME_FROM is set but the config starts from step 0" >&2; exit 3; }
  [ -d "$RUN/checkpoints" ] && { echo "$RUN/checkpoints exists; refusing to overwrite" >&2; exit 3; }
else
  : "${RESUME_FROM:?the config resumes from a checkpoint: set RESUME_FROM}"
  CK=$(realpath "$RESUME_FROM"); IT=$(basename "$CK")
  [ "$((10#${IT#iter_}))" = "$(field ckpt_step)" ] || { echo "$CK is not step $(field ckpt_step)" >&2; exit 3; }
  for p in "$CK/meta.json" "$CK/model" "$CK/optimizer"; do [ -e "$p" ] || { echo "missing: $p" >&2; exit 3; }; done
  DST=$RUN/checkpoints/$IT
  [ -e "$DST" ] && { echo "$DST exists; refusing to overwrite" >&2; exit 3; }
  mkdir -p "$DST"
  # hard links: no extra space; lr_scheduler/ is left out on purpose (see usage)
  (cd "$CK" && cp -al model optimizer meta.json rng_rank_* state_fingerprint_rank_* "$DST/")
fi

export PYTHONPATH="$SG:$SRC"
[ -n "${GPUS:-}" ] && export CUDA_VISIBLE_DEVICES=$GPUS
export PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false RAY_ADDRESS=local RAY_memory_monitor_refresh_ms=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1
export TORCHSPEC_LOG_LEVEL=INFO TORCHSPEC_LOG_DIR=$RUN/logs/actors
export TORCHSPEC_ONLINE_SERVING_METRICS_PATH=$RUN/online_serving_metrics.jsonl
export TORCHSPEC_EVAL_METRICS_PATH=$RUN/eval_metrics.jsonl
export TORCHSPEC_EVAL_BASELINE_METRICS_PATH=$RUN/eval_baseline_metrics.jsonl

echo "training $(basename "$CONFIG") -> $RUN (log: $RUN/logs/train.log)"
cd "$SRC"
"$PY" -m torchspec.train_entry --config "$RESOLVED" "$@" >> "$RUN/logs/train.log" 2>&1
