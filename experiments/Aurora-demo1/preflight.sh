#!/bin/bash
# Phase 0d: no-GPU sanity. Run before any sbatch.
# Verifies aurora vendor + datasets + leakage check + arch + disk space.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
EXP_DIR="$REPO_ROOT/experiments/Aurora-demo1"
VENDOR_DIR="$EXP_DIR/vendor/aurora"

cd "$REPO_ROOT"
fail() { echo "FATAL: $*" >&2; exit 1; }
warn() { echo "WARN: $*" >&2; }

DOMAINS=(chat code commonsense finance math)

# Phase 7: target-aware. TARGET env var selects which vendor example dir +
# expected draft heads to validate. Default qwen3-4b preserves Phase 6 behavior.
TARGET="${TARGET:-qwen3-4b}"
case "$TARGET" in
    qwen3-4b)
        TARGET_EXAMPLE_DIR="qwen3-4b-external-with-draft"
        TARGET_EXPECTED_HEADS="20 4"
        TARGET_HF_CACHE_DIR="$HOME/.cache/huggingface/hub/models--Qwen--Qwen3-4B"
        TARGET_DISPLAY="Qwen3-4B"
        ;;
    llama3.1-8b)
        TARGET_EXAMPLE_DIR="llama3.1-8b-external-with-draft"
        TARGET_EXPECTED_HEADS="32 8"
        TARGET_HF_CACHE_DIR="$HOME/.cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct"
        TARGET_DISPLAY="Llama-3.1-8B (unsloth mirror)"
        ;;
    *)
        fail "unknown TARGET=$TARGET (expected qwen3-4b | llama3.1-8b)"
        ;;
esac
echo "Preflight TARGET=$TARGET (vendor example: $TARGET_EXAMPLE_DIR)"

# 1. Aurora source present
[[ -f "$VENDOR_DIR/examples/$TARGET_EXAMPLE_DIR/run.sh" ]] \
    || fail "vendor/aurora not set up for TARGET=$TARGET; run setup_aurora.sh first"
[[ -f "$VENDOR_DIR/examples/$TARGET_EXAMPLE_DIR/config.yaml" ]] \
    || fail "vendor/aurora $TARGET_EXAMPLE_DIR/config.yaml missing"
[[ -f "$VENDOR_DIR/examples/$TARGET_EXAMPLE_DIR/draft_config.json" ]] \
    || fail "vendor/aurora $TARGET_EXAMPLE_DIR/draft_config.json missing"
[[ -d "$VENDOR_DIR/_sglang/python" ]] \
    || fail "vendor/aurora/_sglang fork missing; rerun setup_aurora.sh"

# 2. Architecture sanity: target-specific draft head counts
AURORA_HEADS=$(python -c "import json; c=json.load(open('$VENDOR_DIR/examples/$TARGET_EXAMPLE_DIR/draft_config.json')); print(c['num_attention_heads'], c['num_key_value_heads'])")
if [[ "$AURORA_HEADS" != "$TARGET_EXPECTED_HEADS" ]]; then
    warn "Aurora draft_config heads != '$TARGET_EXPECTED_HEADS' (got '$AURORA_HEADS'); plan assumes $TARGET_EXPECTED_HEADS for TARGET=$TARGET"
fi

# 3. Per-domain training pools (used by Phase 0.5 baseline + Aurora segment slicer).
# demo2 generated cache/dataset/onlinesd_<domain>_50k_with_resp.jsonl (50K samples each).
# build_traffic_segments.py slices each pool into round1/round2 (default 24K/segment).
echo "Checking per-domain pools (cache/dataset/onlinesd_<domain>_50k_with_resp.jsonl) ..."
for d in "${DOMAINS[@]}"; do
    F="$REPO_ROOT/cache/dataset/onlinesd_${d}_50k_with_resp.jsonl"
    [[ -f "$F" ]] || fail "missing $F (demo2 should have generated it)"
    N=$(wc -l < "$F")
    [[ "$N" -ge 48000 ]] || fail "$F only has $N lines (need ≥48K for 2×24K rounds)"
    echo "  OK $F ($N lines)"
done

# 4. Per-domain eval splits
echo "Checking per-domain eval splits ..."
for d in "${DOMAINS[@]}"; do
    F="$REPO_ROOT/cache/dataset/onlinesd_eval_${d}.jsonl"
    [[ -f "$F" ]] || fail "missing $F"
    N=$(wc -l < "$F")
    [[ "$N" -ge 100 ]] || fail "$F too short ($N lines)"
    echo "  OK $F ($N lines)"
done

# 5. Leakage check: each domain's training pool ∩ eval = 0
echo "Leakage checks (sha1 canonical conversation hash) ..."
TMP=$(mktemp -d)
trap "rm -rf $TMP" EXIT
for d in "${DOMAINS[@]}"; do
    python "$EXP_DIR/tools/stable_id.py" \
        --in "$REPO_ROOT/cache/dataset/onlinesd_${d}_50k_with_resp.jsonl" \
        --out "$TMP/train_${d}.txt"
    python "$EXP_DIR/tools/stable_id.py" \
        --in "$REPO_ROOT/cache/dataset/onlinesd_eval_${d}.jsonl" \
        --out "$TMP/eval_${d}.txt"
    N_OVERLAP=$(comm -12 <(sort "$TMP/train_${d}.txt") <(sort "$TMP/eval_${d}.txt") | wc -l)
    if [[ "$N_OVERLAP" -gt 0 ]]; then
        fail "$d: $N_OVERLAP samples overlap between training pool and eval split"
    fi
    echo "  OK $d: 0 overlap"
done

# 6. HF cache prewarmed for target
if [[ -d "$TARGET_HF_CACHE_DIR/snapshots" ]] && \
   [[ -n "$(find "$TARGET_HF_CACHE_DIR/snapshots" -name '*.safetensors' -size +100M 2>/dev/null)" ]]; then
    SZ=$(du -sh "$TARGET_HF_CACHE_DIR" 2>/dev/null | cut -f1)
    echo "  OK $TARGET_DISPLAY HF cache present ($SZ at $TARGET_HF_CACHE_DIR)"
else
    warn "$TARGET_DISPLAY HF cache not found at $TARGET_HF_CACHE_DIR; rerun setup_aurora.sh on a networked node"
fi

# 7. Disk space
DISK_FREE=$(df -BG "$REPO_ROOT" | awk 'NR==2 {gsub(/G/, "", $4); print $4}')
if [[ "${DISK_FREE:-0}" -lt 100 ]]; then
    warn "only ${DISK_FREE}G free in $REPO_ROOT; baseline + sequential run + bench wave needs ~80G"
fi

# 8. Required scripts in main repo
[[ -f "$REPO_ROOT/scripts/train_eagle3.py" ]] || fail "scripts/train_eagle3.py missing"
[[ -f "$REPO_ROOT/benchmarks/bench_eagle3.py" ]] || fail "benchmarks/bench_eagle3.py missing"
[[ -f "$REPO_ROOT/benchmarks/benchmarker/onlinesd.py" ]] || \
    fail "benchmarks/benchmarker/onlinesd.py missing (needed for onlinesd:N:domain bench)"

# 9. Traffic segments + 2-tier baseline + bootstrap (built by build_traffic_segments.py)
SEG_DIR="$REPO_ROOT/cache/dataset/aurora_segments"
BASELINE_R1="$REPO_ROOT/cache/dataset/aurora_baseline_round1_shuffled.jsonl"
BASELINE_R1_2="$REPO_ROOT/cache/dataset/aurora_baseline_round1_2_shuffled.jsonl"
BOOTSTRAP="$REPO_ROOT/cache/dataset/aurora_bootstrap_seed_1k.jsonl"
for path in "$BASELINE_R1" "$BASELINE_R1_2" "$BOOTSTRAP"; do
    if [[ ! -f "$path" ]]; then
        warn "  not yet built: $path"
        warn "  → run: python experiments/Aurora-demo1/tools/build_traffic_segments.py"
    fi
done
if [[ ! -d "$SEG_DIR/round1" || ! -d "$SEG_DIR/round2" ]]; then
    warn "  traffic segments not yet built; run build_traffic_segments.py before Phase 3"
fi

echo
echo "=============================================="
echo "Preflight OK. Next:"
echo "  1. python experiments/Aurora-demo1/tools/build_traffic_segments.py"
echo "  2. sbatch --nodelist=gpuh2001 experiments/Aurora-demo1/train_baseline.sh round1_2"
echo "  3. sbatch --nodelist=gpuh2002 --cpus-per-task=24 --mem=800G \\"
echo "         experiments/Aurora-demo1/train_baseline.sh round1"
echo "=============================================="
