#!/usr/bin/env bash
# Clean a Qwen3-8B response file into the training file train.jsonl (CPU only).
set -euo pipefail

usage() {
  cat <<'EOF'
usage: prepare.sh <responses jsonl> <evaluation prompt file> <out dir>

Steps (each skipped when its output exists):
  1. scan_public_overlap.py   training prompts containing a public evaluation question -> public-overlap.json
  2. filter_rows.py           drop overlaps, evaluation prompts, duplicates, empty rows -> train.jsonl, manifest.json,
                              removed-rows.jsonl
  3. check_loader.py          sample check of the training-sequence construction -> loader-check.json
  4. pretokenize.py           only with PRETOKENIZE_CACHE=<dir>: loader row count and tokenized cache
                              -> effective_counts.json
<out dir>/train.jsonl is the file the Qwen3-8B training config reads as dataset.train_data_path.
Step 1 runs only when PUBLIC_BUILT exists (public test sets as <set>.jsonl, see scan_public_overlap.py).
Environment:
  PYTHON_AURORA       python of the training env (default: <repo>/envs/aurora/bin/python)
  TARGET              Qwen3-8B tokenizer, HF id or local directory (default: Qwen/Qwen3-8B)
  PUBLIC_BUILT        built public sets (default: <repo>/arbora/data/public/built)
  PRETOKENIZE_CACHE   optional cache_dir for step 4
Hardware: CPU only; 32 cores; RAM grows with the size of the response file.
EOF
}

case "${1:-}" in -h|--help|"") usage; [[ -n "${1:-}" ]] && exit 0 || exit 2;; esac
[[ $# -eq 3 ]] || { usage; exit 2; }
SRC=$1; EVAL=$2; OUT=$3
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../../.." && pwd)
PY=${PYTHON_AURORA:-${ARBORA_ENVS:-$REPO/envs}/aurora/bin/python}
TARGET=${TARGET:-Qwen/Qwen3-8B}
PUBLIC_BUILT=${PUBLIC_BUILT:-$REPO/arbora/data/public/built}
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
[[ -s "$SRC" && -s "$EVAL" ]] || { echo "missing input" >&2; exit 3; }
mkdir -p "$OUT"

if [[ ! -s "$OUT/public-overlap.json" && ! -d "$PUBLIC_BUILT" ]]; then
  echo "--- no public sets in $PUBLIC_BUILT: skipping the public overlap scan"
  echo '{"sets": {}}' > "$OUT/public-overlap.json"
fi
if [[ ! -s "$OUT/public-overlap.json" ]]; then
  echo "--- public overlap scan"
  "$PY" "$REPO/arbora/data/common/scan_public_overlap.py" "$SRC" "$OUT/public-overlap.json" --built-dir "$PUBLIC_BUILT"
fi
if [[ ! -s "$OUT/manifest.json" ]]; then
  echo "--- row filter"
  "$PY" "$HERE/filter_rows.py" --input "$SRC" --output "$OUT/train.jsonl" --manifest "$OUT/manifest.json" \
    --known-overlap-json "$OUT/public-overlap.json" --eval-prompts "$EVAL"
fi
echo "--- loader check"
"$PY" "$HERE/check_loader.py" --train "$OUT/train.jsonl" --eval "$EVAL" --target "$TARGET" \
  --output "$OUT/loader-check.json"
if [[ -n "${PRETOKENIZE_CACHE:-}" && ! -s "$OUT/effective_counts.json" ]]; then
  echo "--- pretokenize"
  "$PY" "$HERE/pretokenize.py" --train "$OUT/train.jsonl" --cache-dir "$PRETOKENIZE_CACHE" --target "$TARGET" \
    --output "$OUT/effective_counts.json" --num-proc 32
fi
echo "done: $OUT/train.jsonl ($(wc -l < "$OUT/train.jsonl") rows)"
