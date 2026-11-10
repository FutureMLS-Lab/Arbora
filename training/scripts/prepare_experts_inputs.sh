#!/usr/bin/env bash
# Inputs of the Arbora expert training on a released DFlash2 drafter (GLM-5.3-Flash, MiniMax-M3.1-Flash), CPU only: the
# drafter in the trainer layout, its 8 x 1,536 expert init, a tokenizer-only copy of the target and the prepared dataset.
set -euo pipefail

usage() {
  cat <<'USAGE'
usage: prepare_experts_inputs.sh <glm-5.3-flash|minimax-m3.1-flash> <target dir> <released drafter dir> <trajectory jsonl> <out dir>

Writes under <out dir>:
  view/       glm-5.3-flash only: the trainer's view of the target (make_verifier_view.py)
  drafter/    the released drafter in the trainer layout: block size 16, target layer ids + 1 (vLLM's slot k is the residual
              stream entering layer k, the drafter's id k is the output of layer k)
  init/       the frozen drafter + 8 random experts per layer (build_expert_init.py): INIT of train_speculators.sh experts
  tokenizer/  the target's tokenizer files
  prepared/   the prepared dataset of <trajectory jsonl> (data/regenerate/gen_traj.py): PREP of train_speculators.sh
Environment: PYTHON_SPECULATORS (default envs/speculators/bin/python under ${ARBORA_ENVS:-<repo>/envs}),
  SPECULATORS (default ${ARBORA_BUILD:-build}/training/speculators/arbora-experts)
USAGE
}
[ "${1:-}" = -h ] || [ "${1:-}" = --help ] && { usage; exit 0; }
[ $# -eq 5 ] || { usage >&2; exit 2; }

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
# shellcheck source=speculators_targets.sh
. "$HERE/speculators_targets.sh"
PRESET=$1; T=$(realpath "$2"); DRAFTER=$(realpath "$3"); TRAJ=$(realpath "$4"); OUT=$(realpath -m "$5")
speculators_target "$PRESET"
PY=${PYTHON_SPECULATORS:-${ARBORA_ENVS:-$ROOT/envs}/speculators/bin/python}
SPEC=${SPECULATORS:-${ARBORA_BUILD:-$ROOT/build}/training/speculators/arbora-experts}
for p in "$T/config.json" "$DRAFTER/config.json" "$TRAJ" "$SPEC/scripts/prepare_data.py"; do
  [ -e "$p" ] || { echo "missing: $p" >&2; exit 3; }
done
mkdir -p "$OUT"
TV=$T
if [ "$PRESET" = glm-5.3-flash ]; then
  TV=$OUT/view
  [ -e "$TV/config.json" ] || "$PY" "$HERE/make_verifier_view.py" "$T" "$TV"
fi
[ -e "$OUT/drafter/config.json" ] || \
  "$PY" "$HERE/import_zlab_dflash2.py" "$DRAFTER" "$OUT/drafter" --block-size 16 --target "$TV" --layer-offset 1
want=$(echo "$TARGET_LAYERS" | tr ' ' ',')
got=$("$PY" -c "import json, sys; print(','.join(map(str, json.load(open(sys.argv[1]))['aux_hidden_state_layer_ids'])))" "$OUT/drafter/config.json")
[ "$got" = "$want" ] || { echo "aux ids of $OUT/drafter are $got, expected $want" >&2; exit 3; }
[ -e "$OUT/init/config.json" ] || \
  "$PY" "$HERE/build_expert_init.py" --src "$OUT/drafter" --dst "$OUT/init" --width "$EXPERT_WIDTH" --experts 8
if [ ! -e "$OUT/tokenizer" ]; then
  mkdir -p "$OUT/tokenizer"
  for f in tokenizer.json tokenizer_config.json special_tokens_map.json added_tokens.json vocab.json merges.txt chat_template.jinja; do
    [ ! -e "$T/$f" ] || cp "$T/$f" "$OUT/tokenizer/"
  done
fi
[ -e "$OUT/prepared" ] || "$PY" "$SPEC/scripts/prepare_data.py" --model "$OUT/tokenizer" --data "$TRAJ" --output "$OUT/prepared" \
  --seq-length 8192 --seed 42 --num-preprocessing-workers 16
echo "done: INIT=$OUT/init PREP=$OUT/prepared TARGET=$TV"
