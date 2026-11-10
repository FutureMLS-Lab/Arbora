#!/usr/bin/env bash
# The hidden-state server of the speculators trainer: vLLM on the target, writing the hidden states of the drafter's
# layers and of the last layer to a directory the trainer reads. Runs in the foreground until stopped.
set -euo pipefail

usage() {
  cat <<'USAGE'
usage: run_verifier.sh <qwen3.8-27b|glm-5.3-flash|minimax-m3.1-flash|custom>

train_speculators.sh starts it unless VERIFIER_HOST is set. Start it yourself on the other node when training on two nodes
(glm-5.3-flash: the target takes 8 GPUs, the trainer 4 on another node), or for check_verifier.py.

Required environment:
  TARGET          local directory of the target; for glm-5.3-flash also the path the trainer uses as its verifier name
                  (the view directory of make_verifier_view.py; it need not exist on this node) with VERIFIER_MODEL set
  VERIFIER_MODEL  local directory of the target weights when TARGET is a view
  HS_DIR          hidden-state exchange directory (default /dev/shm/hidden_states; on storage both nodes see when the
                  trainer is on another node)
Optional environment:
  PORT (8000), VERIFIER_GPUS, TARGET_LAYERS, VERIFIER_LAST (defaults per target in speculators_targets.sh)
  qwen3.8-27b, custom: SPECULATORS (speculators checkout, default ${ARBORA_BUILD:-build}/training/speculators/arbora-experts),
    PYTHON_VLLM (default envs/vllm/bin/python), PROVENANCE_DIR (default <HS_DIR>/provenance)
  glm-5.3-flash, minimax-m3.1-flash: PYTHON_VLLM_NIGHTLY (default envs/vllm-nightly/bin/python)
  minimax-m3.1-flash: VERIFIER_BIND (listen address, default 127.0.0.1)

The vLLM server of qwen3.8-27b runs data parallel, one rank per GPU; the nightly vLLM of the other two targets runs tensor
parallel on all of VERIFIER_GPUS, FP8 target and bf16 hidden states.
USAGE
}
[ "${1:-}" = -h ] || [ "${1:-}" = --help ] && { usage; exit 0; }
[ $# -eq 1 ] || { usage >&2; exit 2; }

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
# shellcheck source=speculators_targets.sh
. "$HERE/speculators_targets.sh"
PRESET=$1
speculators_target "$PRESET"
: "${TARGET:?set TARGET}"
ENVS=${ARBORA_ENVS:-$ROOT/envs}
HS=${HS_DIR:-/dev/shm/hidden_states}
PORT=${PORT:-8000}
N=$(echo "$VERIFIER_GPUS" | tr ',' '\n' | wc -l)
mkdir -p "$HS"
export CUDA_VISIBLE_DEVICES=$VERIFIER_GPUS

if [ -z "$VERIFIER_LAST" ]; then
  SPEC=${SPECULATORS:-${ARBORA_BUILD:-$ROOT/build}/training/speculators/arbora-experts}
  VPY=${PYTHON_VLLM:-$ENVS/vllm/bin/python}
  # shellcheck disable=SC2086
  exec "$VPY" "$SPEC/scripts/launch_vllm.py" "$TARGET" \
    --target-layer-ids $TARGET_LAYERS --hidden-states-path "$HS" --no-hash-checkpoints \
    --provenance-dir "${PROVENANCE_DIR:-$HS/provenance}" \
    -- --port "$PORT" --max-model-len 12288 --enforce-eager --gpu-memory-utilization 0.95 \
       --data-parallel-size "$N"
fi

VLLM=$(dirname "${PYTHON_VLLM_NIGHTLY:-$ENVS/vllm-nightly/bin/python}")/vllm
slots=$(echo $TARGET_LAYERS $VERIFIER_LAST | sed 's/ /, /g')
SPEC_CONFIG='{"method": "extract_hidden_states", "num_speculative_tokens": 1, "kv_cache_dtype": "auto",
  "draft_model_config": {"hf_config": {"eagle_aux_hidden_state_layer_ids": ['$slots']}}}'
KV_CONFIG='{"kv_connector": "ExampleHiddenStatesConnector", "kv_role": "kv_producer",
  "kv_connector_extra_config": {"shared_storage_path": "'$HS'"}}'
unset PYTHONPATH
case $PRESET in
  glm-5.3-flash)
    : "${VERIFIER_MODEL:?glm-5.3-flash: set VERIFIER_MODEL to the target weights and TARGET to the trainer view path}"
    # the trainer asks for the model by its verifier path (the view) and checks the server's first model id against it
    exec "$VLLM" serve "$VERIFIER_MODEL" --served-model-name "$TARGET" "$VERIFIER_MODEL" --host 0.0.0.0 --port "$PORT" \
      --tensor-parallel-size "$N" --max-model-len 12288 --enforce-eager --gpu-memory-utilization 0.90 \
      --limit-mm-per-prompt '{"image": 0, "video": 0}' --speculative-config "$SPEC_CONFIG" --kv-transfer-config "$KV_CONFIG" ;;
  minimax-m3.1-flash)
    exec "$VLLM" serve "${VERIFIER_MODEL:-$TARGET}" --trust-remote-code --host "${VERIFIER_BIND:-127.0.0.1}" --port "$PORT" \
      --tensor-parallel-size "$N" --block-size 128 --kv-cache-dtype fp8 --attention-config '{"indexer_kv_dtype": "fp8"}' \
      --moe-backend marlin --max-model-len 12288 --enforce-eager --limit-mm-per-prompt '{"video": 0}' \
      --gpu-memory-utilization 0.90 --disable-hybrid-kv-cache-manager \
      --speculative-config "$SPEC_CONFIG" --kv-transfer-config "$KV_CONFIG" ;;
  *)
    echo "target $PRESET with VERIFIER_LAST: add its vLLM arguments here" >&2; exit 2 ;;
esac
