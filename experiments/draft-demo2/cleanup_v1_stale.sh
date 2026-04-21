#!/bin/bash
# ============================================================================
# Safely audit + clean stale demo2 artifacts.
# Default: DRY-RUN only (prints what would be removed, removes nothing).
# Add --force to actually remove.
#
# What we keep:
#   - results_v1/matrix/               valid bench accept_length (6 files)
#   - results_v1/matrix-all/           valid 180-cell convergence bench
#   - checkpoints_v1/                  trained ckpts (6 × 6 = 36 dirs)
#   - figures_v1/matrix.png/.csv       main 6×5 heatmap
#   - figures_v1/diag_vs_offdiag.png   specialist signal
#   - figures_v1/asymmetry.png         M[A→B]−M[B→A]
#   - figures_v1/convergence_*         180-cell convergence
#   - cache/dataset/onlinesd_*.jsonl   training + eval jsonls
#   - cache/vocab_mapping/*.pt         shared mapping + existing ones
#
# What we remove:
#   - figures_v1/alpha_k_*.png         stale α_k plots (from buggy P1 run)
#   - figures_v1/bootstrap_ci.png      stale α_k CI
#   - figures_v1/alpha_k_sanity.csv    stale sanity CSV
#   - logs/train_<oldprefix>_*.log     logs older than 7 days
#   - results_v1/alpha_k/*.json        ALREADY EMPTY (user cleaned earlier)
# ============================================================================

set -euo pipefail

FORCE=0
[[ "${1:-}" == "--force" ]] && FORCE=1

DEMO=experiments/draft-demo2
echo "================================================================"
echo "  demo2 cleanup audit   mode=$([[ $FORCE -eq 1 ]] && echo REMOVE || echo DRY-RUN)"
echo "================================================================"

# --- 1. Keep-list (print sizes, don't touch) ---
echo ""
echo "── KEEP ──"
for p in \
    "$DEMO/results_v1/matrix" \
    "$DEMO/results_v1/matrix-all" \
    "$DEMO/checkpoints_v1" \
    "$DEMO/figures_v1/matrix.png" \
    "$DEMO/figures_v1/matrix.csv" \
    "$DEMO/figures_v1/diag_vs_offdiag.png" \
    "$DEMO/figures_v1/asymmetry.png" \
    "$DEMO/figures_v1/convergence_curves.png" \
    "$DEMO/figures_v1/convergence_curves.csv" \
    "$DEMO/figures_v1/convergence_summary.csv" \
; do
    if [[ -e "$p" ]]; then
        sz=$(du -sh "$p" 2>/dev/null | cut -f1)
        echo "  KEEP  $sz  $p"
    else
        echo "  MISS  ----  $p (not present)"
    fi
done

# --- 2. Remove-list ---
echo ""
echo "── REMOVE (stale α_k artifacts from buggy runs) ──"
TO_REMOVE=()
for p in \
    "$DEMO/figures_v1/alpha_k_uncond.png" \
    "$DEMO/figures_v1/alpha_k_cond.png" \
    "$DEMO/figures_v1/bootstrap_ci.png" \
    "$DEMO/figures_v1/alpha_k_sanity.csv" \
; do
    if [[ -e "$p" ]]; then
        TO_REMOVE+=("$p")
        echo "  RM    $p"
    fi
done

echo ""
echo "── REMOVE (SLURM/job logs older than 7 days) ──"
OLD_LOGS=$(find "$DEMO/logs" -name "*.log" -mtime +7 2>/dev/null || true)
if [[ -n "$OLD_LOGS" ]]; then
    echo "$OLD_LOGS" | sed 's/^/  RM    /'
fi

if [[ $FORCE -eq 1 ]]; then
    echo ""
    echo "── EXECUTING REMOVE ──"
    for p in "${TO_REMOVE[@]}"; do
        rm -f "$p"
        echo "  removed $p"
    done
    if [[ -n "$OLD_LOGS" ]]; then
        echo "$OLD_LOGS" | xargs -r rm -f
        echo "  removed $(echo "$OLD_LOGS" | wc -l) old logs"
    fi
else
    echo ""
    echo "── DRY RUN ONLY ── re-run with --force to actually remove"
fi
echo "================================================================"
