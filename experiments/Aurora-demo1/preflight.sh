#!/bin/bash
# Phase 0d: no-GPU sanity checks. Run before any sbatch.
# Verifies: aurora vendor + env / datasets / draft configs / leakage / disk space.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
EXP_DIR="$REPO_ROOT/experiments/Aurora-demo1"
VENDOR_DIR="$EXP_DIR/vendor/aurora"

cd "$REPO_ROOT"
fail() { echo "FATAL: $*" >&2; exit 1; }
warn() { echo "WARN: $*" >&2; }

# 1. Aurora source present
[[ -f "$VENDOR_DIR/examples/qwen3-4b-external-with-draft/run.sh" ]] \
    || fail "vendor/aurora not set up; run setup_aurora.sh first"
[[ -f "$VENDOR_DIR/examples/qwen3-4b-external-with-draft/config.yaml" ]] \
    || fail "vendor/aurora config.yaml missing"
[[ -f "$VENDOR_DIR/examples/qwen3-4b-external-with-draft/draft_config.json" ]] \
    || fail "vendor/aurora draft_config.json missing"

# 2. Architecture sanity: Aurora draft_config has 20/4 heads (anchor for retrain)
AURORA_HEADS=$(python -c "import json; c=json.load(open('$VENDOR_DIR/examples/qwen3-4b-external-with-draft/draft_config.json')); print(c['num_attention_heads'], c['num_key_value_heads'])")
if [[ "$AURORA_HEADS" != "20 4" ]]; then
    warn "Aurora draft_config heads != '20 4' (got '$AURORA_HEADS'); plan assumes 20/4 — re-verify before retrain"
fi

# 3. Datasets present and non-trivially sized
for d in chat mixed math; do
    F="$REPO_ROOT/cache/dataset/onlinesd_${d}_50k_with_resp.jsonl"
    [[ -f "$F" ]] || fail "missing $F (demo2 should have generated it via generate_responses.sh)"
    N=$(wc -l < "$F")
    [[ "$N" -ge 49000 ]] || fail "$F only has $N lines, expect ~50K"
    echo "OK $F ($N lines)"
done
EVAL_F="$REPO_ROOT/cache/dataset/onlinesd_eval_math.jsonl"
[[ -f "$EVAL_F" ]] || fail "missing $EVAL_F"
EN=$(wc -l < "$EVAL_F")
[[ "$EN" -ge 100 ]] || fail "$EVAL_F too short ($EN lines)"
echo "OK $EVAL_F ($EN lines)"

# 4. Data leakage check: traffic (math train) vs eval split
TMP=$(mktemp -d)
python "$EXP_DIR/tools/stable_id.py" --in "$REPO_ROOT/cache/dataset/onlinesd_math_50k_with_resp.jsonl" --out "$TMP/traffic_ids.txt"
python "$EXP_DIR/tools/stable_id.py" --in "$EVAL_F" --out "$TMP/eval_ids.txt"
N_OVERLAP=$(comm -12 <(sort "$TMP/traffic_ids.txt") <(sort "$TMP/eval_ids.txt") | wc -l)
if [[ "$N_OVERLAP" -gt 0 ]]; then
    fail "$N_OVERLAP samples overlap between math traffic and math eval — leakage!"
fi
echo "OK leakage check: 0 overlap between math traffic and math eval"
rm -rf "$TMP"

# 5. HF cache prewarmed for Qwen3-4B
HF_CACHE_HINT="$REPO_ROOT/cache/models--Qwen--Qwen3-4B"
if ls -d ~/.cache/huggingface/hub/models--Qwen--Qwen3-4B 2>/dev/null \
    || ls -d "$HF_CACHE_HINT" 2>/dev/null; then
    echo "OK Qwen3-4B HF cache present"
else
    warn "Qwen3-4B HF cache not found in either ~/.cache/huggingface/hub or $HF_CACHE_HINT"
    warn "Compute nodes may fail without prewarm; rerun setup_aurora.sh on a networked node"
fi

# 6. Disk space (need ~30GB for vendor + checkpoints + outputs)
DISK_FREE=$(df -BG "$REPO_ROOT" | awk 'NR==2 {gsub(/G/, "", $4); print $4}')
if [[ "${DISK_FREE:-0}" -lt 50 ]]; then
    warn "only ${DISK_FREE}G free in $REPO_ROOT; plan needs ~30G"
fi

# 7. SpecForge train_eagle3.py exists (Phase 0.5 needs it)
[[ -f "$REPO_ROOT/scripts/train_eagle3.py" ]] || fail "scripts/train_eagle3.py missing"

# 8. SpecForge bench_eagle3.py exists (Phase 1 + Phase 6)
[[ -f "$REPO_ROOT/benchmarks/bench_eagle3.py" ]] || fail "benchmarks/bench_eagle3.py missing"

echo
echo "=============================================="
echo "Preflight OK. Ready for Phase 0.5 (retrain init drafts)."
echo "=============================================="
