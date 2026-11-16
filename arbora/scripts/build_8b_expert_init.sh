#!/usr/bin/env bash
# Initial weights of the Qwen3-8B Arbora experts (CPU only, about 10 GB of RAM).
set -euo pipefail

usage() {
  cat <<'EOF'
usage: build_8b_expert_init.sh <experts|e4-eighth|e4-quarter|swe> <drafter hf dir> <out dir>

  experts     the trained drafter + 8 random eighth-width (1,536) experts per layer, for qwen3-8b-arbora-experts.yaml:
                1. build_8b_random_expert_init.py --experts 4 --seed 1   4 random full-width experts (+ token_router)
                2. slice_8b_experts.py --width 1536                      keep the first 1,536 hidden units
                3. add_8b_experts.py --experts 8 --seed 2                4 more random eighth-width experts
              <drafter hf dir>: <qwen3-8b-drafter run>/checkpoints/iter_0066625/hf
  e4-eighth   the trained drafter + 4 random eighth-width experts per layer (arbora/configs/ has no training
              config for it):
                steps 1 and 2 above
  e4-quarter  the trained drafter + 4 random quarter-width (3,072) experts per layer (arbora/configs/ has no
              training config for it):
                steps 1 and 2 above   3. widen_8b_experts.py --width 3072 --seed 3   new draws for the other 1,536 units
  swe         the LR-6e-4 drafter + 2 quarter-width (3,072) experts per layer (only expert 0 is ever
              used; arbora/configs/ has no training config for it):
                1. as above   2. slice_8b_experts.py --width 3072 --experts 2
              <drafter hf dir>: <qwen3-8b-drafter-lr6e4 run>/checkpoints/iter_0066625/hf
Intermediate directories are written next to <out dir> and removed at the end.
Environment: PYTHON_AURORA (default envs/aurora/bin/python under ${ARBORA_ENVS:-<repo>/envs}).
EOF
}
[ "${1:-}" = -h ] || [ "${1:-}" = --help ] && { usage; exit 0; }
[ $# -eq 3 ] || { usage >&2; exit 2; }

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
PY=${PYTHON_AURORA:-${ARBORA_ENVS:-$ROOT/envs}/aurora/bin/python}
MODE=$1; DRAFTER=$2; OUT=$(realpath -m "$3")
case $MODE in experts|e4-eighth|e4-quarter|swe) ;; *) usage >&2; exit 2 ;; esac
[ -e "$OUT" ] && { echo "$OUT exists" >&2; exit 3; }
X4=$OUT.tmp-x4
"$PY" "$HERE/build_8b_random_expert_init.py" --drafter "$DRAFTER" --out "$X4" --experts 4 --seed 1
case $MODE in
  experts)
    "$PY" "$HERE/slice_8b_experts.py" --src "$X4" --dst "$OUT.tmp-x4-eighth" --width 1536
    "$PY" "$HERE/add_8b_experts.py" --src "$OUT.tmp-x4-eighth" --dst "$OUT" --experts 8 --seed 2
    rm -rf "$OUT.tmp-x4-eighth" ;;
  e4-eighth)
    "$PY" "$HERE/slice_8b_experts.py" --src "$X4" --dst "$OUT" --width 1536 ;;
  e4-quarter)
    "$PY" "$HERE/slice_8b_experts.py" --src "$X4" --dst "$OUT.tmp-x4-eighth" --width 1536
    "$PY" "$HERE/widen_8b_experts.py" --src "$OUT.tmp-x4-eighth" --dst "$OUT" --width 3072 --seed 3
    rm -rf "$OUT.tmp-x4-eighth" ;;
  swe)
    "$PY" "$HERE/slice_8b_experts.py" --src "$X4" --dst "$OUT" --width 3072 --experts 2 ;;
esac
rm -rf "$X4"
echo "init written to $OUT"
