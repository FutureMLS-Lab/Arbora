#!/usr/bin/env bash
# Train Arbora's parts for one target, one step at a time, on one 8-GPU node (GLM-5.3-Flash: two nodes, see the header of
# arbora/configs/targets/glm-5.3-flash.sh).
#
#   arbora/run.sh TARGET STEP OUT [key=value ...]
#
#   TARGET   qwen3-8b | qwen3.8-27b | minimax-m3.1-flash | qwen3.6-35b-a3b | muse-glimmer-30b | gemma-4-31b-it |
#            glm-5.3-flash (two nodes)                  (settings: arbora/configs/targets/TARGET.sh)
#   STEP     dflash2        Qwen3-8B only: one epoch of DFlash2 from a DFlash drafter (DRAFTER)
#            path-scorer    the DFlash2 drafter DRAFTER frozen, its selector trained for the tree it builds
#            experts        eight Arbora experts on the frozen DFlash2 drafter DRAFTER (multiple-choice training)
#            serving-files  OUT/drafter-path-scorer and OUT/experts-path-scorer, the files the serving scripts load,
#                           from DRAFTER and the runs PATH_SCORER_RUN and EXPERTS_RUN (their last checkpoints)
#   OUT      run directory (written by this step)
#   key=value  config overrides passed to the trainer, e.g. training.num_train_steps=20 for a short check
#
# Environment: TARGET_MODEL (local target directory), DRAFTER (DFlash2 drafter: a released one or the hf/ export of a
# run here), TRAIN_DATA, EVAL_DATA (arbora/docs/details.md, "Data"); environments under ${ARBORA_ENVS:-envs} (arbora/setup.sh),
# serving stacks under ${ARBORA_BUILD:-build}.
set -euo pipefail
[[ ${1:-} == -h || ${1:-} == --help || $# -lt 3 ]] && { sed -n '2,/^set /{/^#/p}' "$0"; [[ $# -ge 3 ]] || exit 2; exit 0; }
TARGET=$1 STEP=$2 OUT=$(realpath -m "$3"); shift 3
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$HERE/.." && pwd)
ENVS=${ARBORA_ENVS:-$ROOT/envs}
PRESET=$HERE/configs/targets/$TARGET.sh
[[ -f $PRESET ]] || { echo "unknown target $TARGET (arbora/configs/targets/)" >&2; exit 2; }
source "$PRESET"
: "${DRAFTER:?set DRAFTER}"
DRAFTER=$(realpath "$DRAFTER")
LAUNCH="$HERE/scripts/train_8b_aurora.sh"
CFG=$HERE/configs

# the trainer starts from a directory with model.safetensors; hf/ exports of DFlash2 runs hold pytorch_model.bin
safetensors_dir() {
  if [[ -e $1/model.safetensors ]]; then echo "$1"
  else [[ -e $2 ]] || "$PYTHON" "$HERE/scripts/bin_to_safetensors.py" "$1" "$2" >&2; echo "$2"; fi
}
last_hf() {  # <run dir> -> checkpoints/iter_NNNNNNN/hf of its last checkpoint
  printf '%s/checkpoints/iter_%07d/hf' "$1" "$(cat "$1/checkpoints/latest_checkpointed_iteration.txt")"
}

if [[ $TARGET != qwen3-8b ]]; then
  # the vLLM engine: no SGLang tree on PYTHONPATH (its triton stub breaks vLLM's kernels); vLLM's V2 model runner does
  # not support extract_hidden_states; its Mooncake hidden-state connector refuses expandable segments
  export SGLANG_TARGET=none VLLM_USE_V2_MODEL_RUNNER=0 PYTORCH_CUDA_ALLOC_CONF=
fi
export PYTHON_AURORA=$PYTHON

case $STEP in
  dflash2)
    [[ $TARGET == qwen3-8b ]] || { echo "dflash2 is set up for qwen3-8b (the other targets use released drafters)" >&2; exit 2; }
    WARMSTART=$DRAFTER bash "$LAUNCH" "$CFG/qwen3-8b-dflash2.yaml" "$OUT" logging.wandb_dir="$OUT" "$@" ;;
  path-scorer)
    mkdir -p "$OUT"; W=$(safetensors_dir "$DRAFTER" "$OUT/init")
    DC=()
    if [[ $TARGET != qwen3-8b ]]; then
      # a released drafter says 8 positions per block in its config; Arbora drafts 16 with the same weights
      if [[ $("$PYTHON" -c "import json,sys; print(json.load(open(sys.argv[1]))['dflash_config']['block_size'])" "$W/config.json") != 16 ]]; then
        "$PYTHON" "$HERE/scripts/drafter_block16.py" "$W" "$OUT/init-b16" >&2; W=$OUT/init-b16
      fi
      DC=(model.draft_model_config="$W/config.json")
    fi
    WARMSTART=$W bash "$LAUNCH" "$CFG/qwen3-8b-path-scorer.yaml" "$OUT" "${DC[@]}" "${ENGINE_ARGS[@]}" \
      "${PATH_SCORER_ARGS[@]}" logging.wandb_dir="$OUT" "$@" ;;
  experts)
    mkdir -p "$OUT"; INIT=$OUT/init
    [[ -e $INIT ]] || "$PYTHON" "$HERE/scripts/build_dflash2_expert_init.py" --src "$DRAFTER" --dst "$INIT" \
      --width "$EXPERT_WIDTH" --block-size 16
    WARMSTART=$INIT bash "$LAUNCH" "$CFG/qwen3-8b-dflash2-arbora-experts.yaml" "$OUT" "${ENGINE_ARGS[@]}" \
      "${EXPERTS_ARGS[@]}" logging.wandb_dir="$OUT" "$@" ;;
  serving-files)
    : "${PATH_SCORER_RUN:?set PATH_SCORER_RUN}" "${EXPERTS_RUN:?set EXPERTS_RUN}"
    mkdir -p "$OUT"
    "$PYTHON" "$HERE/path_scorer/extract_selector.py" "$(last_hf "$PATH_SCORER_RUN")" "$OUT/path-scorer.safetensors"
    "$PYTHON" "$HERE/path_scorer/build_scorer_export.py" "$DRAFTER" "$OUT/path-scorer.safetensors" "$OUT/drafter-path-scorer"
    "$PYTHON" "$HERE/path_scorer/build_scorer_export.py" "$(last_hf "$EXPERTS_RUN")" "$OUT/path-scorer.safetensors" \
      "$OUT/experts-path-scorer" ;;
  *) echo "unknown step $STEP (dflash2, path-scorer, experts, serving-files)" >&2; exit 2 ;;
esac
