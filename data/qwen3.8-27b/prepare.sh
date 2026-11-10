#!/usr/bin/env bash
# Clean a Qwen3.8-27B response file and write the prepared dataset of the speculators trainer (CPU only).
set -euo pipefail

usage() {
  cat <<'EOF'
usage: prepare.sh <responses jsonl> <evaluation prompt file> <work dir> <prepared dir>

Steps (each skipped when its output exists):
  1. scan_public_overlap.py     -> <work dir>/public-overlap.json
  2. clean_trajectory.py        -> <work dir>/{train.jsonl,traj.jsonl,manifest.json,removed-rows.jsonl,
                                   effective_counts.json,loader-check.json}
  3. write_prepared_from_traj.py  traj.jsonl -> <prepared dir> (seq length 8192, seed 42, 80 shards)
  4. token_freq_from_traj.py      -> <prepared dir>/token_freq.pt
<work dir>/traj.jsonl is the trajectory file and <prepared dir> the prepared dataset that
training/scripts/train_speculators.sh takes as DATA and PREP (passed to train.py as --data-path).
Needs the built public sets (data/public/build_public_sets.sh) for step 1.
Environment:
  PYTHON_SPECULATORS  python of the speculators env (default: <repo>/envs/speculators/bin/python)
  TARGET              Qwen3.8-27B tokenizer, HF id or local directory (default: Qwen/Qwen3.8-27B)
  PUBLIC_BUILT        built public sets (default: <repo>/data/public/built)
  WORKERS             CPU worker processes (default: 32)
Hardware: CPU only; 32 cores, 64 GiB RAM is enough.
EOF
}

case "${1:-}" in -h|--help|"") usage; [[ -n "${1:-}" ]] && exit 0 || exit 2;; esac
[[ $# -eq 4 ]] || { usage; exit 2; }
IN=$1; EVAL=$2; D=$3; PREP=$4
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
PY=${PYTHON_SPECULATORS:-${ARBORA_ENVS:-$REPO/envs}/speculators/bin/python}
TARGET=${TARGET:-Qwen/Qwen3.8-27B}
PUBLIC_BUILT=${PUBLIC_BUILT:-$REPO/data/public/built}
WORKERS=${WORKERS:-32}
export TOKENIZERS_PARALLELISM=false
[[ -s "$IN" && -s "$EVAL" ]] || { echo "missing input" >&2; exit 3; }
mkdir -p "$D" "$(dirname "$PREP")"

if [[ ! -s "$D/public-overlap.json" ]]; then
  echo "--- public overlap scan"
  "$PY" "$REPO/data/common/scan_public_overlap.py" "$IN" "$D/public-overlap.json" --built-dir "$PUBLIC_BUILT"
fi
if [[ ! -s "$D/traj.jsonl" ]]; then
  echo "--- filter, trajectories, check"
  "$PY" "$HERE/clean_trajectory.py" --input "$IN" --out-dir "$D" --model "$TARGET" \
    --known-overlap-json "$D/public-overlap.json" --eval-prompts "$EVAL" --workers "$WORKERS"
fi
if [[ ! -d "$PREP" ]]; then
  echo "--- prepared dataset"
  "$PY" "$HERE/write_prepared_from_traj.py" "$D/traj.jsonl" "$PREP" --seq-length 8192 --seed 42 --shards 80
fi
if [[ ! -s "$PREP/token_freq.pt" ]]; then
  echo "--- token frequencies"
  "$PY" "$HERE/token_freq_from_traj.py" "$D/traj.jsonl" "$PREP/token_freq.pt" --workers "$WORKERS"
fi
echo "done: trajectories $D/traj.jsonl, prepared dataset $PREP"
