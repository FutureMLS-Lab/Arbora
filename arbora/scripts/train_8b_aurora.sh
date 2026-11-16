#!/usr/bin/env bash
# Train a Qwen3-8B drafter or its Arbora experts with Aurora/TorchSpec on one 8-GPU node
# (6 training GPUs + 2 GPUs running the target in SGLang, as set in the config).
set -euo pipefail

usage() {
  cat <<'EOF'
usage: train_8b_aurora.sh <config.yaml> <run dir> [key=value ...]

Fills the @...@ placeholders of an arbora/configs/qwen3-8b-*.yaml config, writes the resolved config to
<run dir>/config.yaml and runs `python -m torchspec.train_entry`. Extra key=value arguments are passed to the
trainer as config overrides (e.g. training.num_train_steps=20 for a smoke test).

Required environment:
  TARGET_MODEL   local directory of Qwen/Qwen3-8B
  TRAIN_DATA     training JSONL (arbora/docs/details.md, "Data")
  EVAL_DATA      evaluation prompt file (JSONL) used during training
  WARMSTART      directory with model.safetensors to start from:
                   qwen3-8b-drafter                     a DFlash block-16 drafter of Qwen3-8B (e.g. z-lab/Qwen3-8B-DFlash-b16)
                   qwen3-8b-arbora-experts              build_8b_expert_init.sh experts output
                   qwen3-8b-arbora-experts-decay        <constant-LR run>/checkpoints/iter_0010000/hf
Optional environment:
  RESUME_FROM    checkpoint directory <run>/checkpoints/iter_NNNNNNN of a constant-LR run (decay stage only).
                 Model, optimizer and RNG state are hard-linked into <run dir>/checkpoints/ without the LR scheduler
                 state, so the trainer builds the config's new schedule from that step; the data position is
                 recomputed from the step number.
  CACHE_DIR      tokenized-data cache (default <run dir>/cache)
  AURORA_SRC     directory holding the torchspec package (default: this repository)
  SGLANG_TARGET  directory holding the patched sglang/ package for the target server; "none" for runs with the vLLM
                 engine (inference.inference_engine_type=vllm): the SGLang tree must then stay off PYTHONPATH, its
                 triton stub replaces triton.next_power_of_2 inside the vLLM workers
                 (default ${ARBORA_BUILD:-build}/serving/train-target)
  PYTHON_AURORA  python of the Aurora env (default envs/aurora/bin/python under ${ARBORA_ENVS:-<repo>/envs})
  GPUS           CUDA_VISIBLE_DEVICES for the 8 GPUs (default: all visible)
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
SRC=$(realpath "${AURORA_SRC:-$ROOT}")
if [ "${SGLANG_TARGET:-}" = none ]; then SG=; else SG=$(realpath "${SGLANG_TARGET:-${ARBORA_BUILD:-$ROOT/build}/serving/train-target}"); fi
CACHE=$(realpath -m "${CACHE_DIR:-$RUN/cache}")
DRAFT_MODELS=$ROOT/arbora/configs/draft_models

command -v "$PY" >/dev/null || { echo "missing python: $PY" >&2; exit 3; }
for p in "$CONFIG" "$SRC/torchspec/train_entry.py" ${SG:+"$SG/sglang/__init__.py"} "$TARGET_MODEL/config.json" \
         "$TRAIN_DATA" "$EVAL_DATA" "$WARMSTART/model.safetensors"; do
  [ -e "$p" ] || { echo "missing: $p" >&2; exit 3; }
done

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

export PYTHONPATH="${SG:+$SG:}$SRC"
[ -n "${GPUS:-}" ] && export CUDA_VISIBLE_DEVICES=$GPUS
# RAY_ADDRESS: a running Ray cluster (two nodes: the target on one, the trainer on the other); default a local one
export PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false RAY_ADDRESS=${RAY_ADDRESS:-local} RAY_memory_monitor_refresh_ms=0
# expandable segments unless the caller sets PYTORCH_CUDA_ALLOC_CONF (the vLLM engine needs it empty: its Mooncake
# hidden-states connector refuses expandable segments)
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF-expandable_segments:True}
export SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1
export TORCHSPEC_LOG_LEVEL=INFO TORCHSPEC_LOG_DIR=$RUN/logs/actors
export TORCHSPEC_ONLINE_SERVING_METRICS_PATH=$RUN/online_serving_metrics.jsonl
export TORCHSPEC_EVAL_METRICS_PATH=$RUN/eval_metrics.jsonl
export TORCHSPEC_EVAL_BASELINE_METRICS_PATH=$RUN/eval_baseline_metrics.jsonl

echo "training $(basename "$CONFIG") -> $RUN (log: $RUN/logs/train.log)"
cd "$SRC"
"$PY" -m torchspec.train_entry --config "$RESOLVED" "$@" >> "$RUN/logs/train.log" 2>&1
