#!/bin/bash
#SBATCH --job-name=mos_finalize
#SBATCH --account=hmt03
#SBATCH --partition=h200
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --output=experiments/Aurora-demo1/logs/mos_finalize_%j.log
#SBATCH --error=experiments/Aurora-demo1/logs/mos_finalize_%j.log

# Belt-and-suspenders finalize job — runs aggregate + plot after both MoS
# bench jobs terminate (any state, including FAILED/TIMEOUT). This makes the
# pipeline robust to session death — even if no human/Claude is watching, the
# aggregator runs as soon as benches terminate.
#
# Submit with:
#   sbatch --dependency=afterany:<MOS_JID>:<B2_JID> \
#          experiments/Aurora-demo1/finalize_mos_bench.sh
#
# What it does (idempotent — safe to re-run):
#  1. Verify cell counts per variant; warn if < 20/20
#  2. Run aggregate_mos_bench.py for each variant (writes aggregate.csv)
#  3. Run plot_mos_comparison.py (B1 vs B2 vs MoS-Oracle figure + summary CSV)
#  4. Print per-domain mean AL summary to log
# Does NOT auto-update Outline §6.2 — leaves that for human review.

set -euo pipefail

REPO_ROOT="/data/home/chuyi2024/rw/speculative-decoding/SpecForge"
EXP_DIR="$REPO_ROOT/experiments/Aurora-demo1"
RESULTS_ROOT="$EXP_DIR/results"

cd "$REPO_ROOT"

eval "$(/data/home/chuyi2024/miniconda3/bin/conda shell.bash hook)"
conda activate specforge

echo "==================================================================="
echo " MoS finalize: aggregate + plot"
echo " timestamp: $(date)"
echo "==================================================================="

for v in mos_oracle b2_mix; do
    bench_dir="$RESULTS_ROOT/mos_bench_${v}"
    if [[ ! -d "$bench_dir" ]]; then
        echo "[skip] $v: $bench_dir does not exist"
        continue
    fi
    n_cells=$(ls "$bench_dir"/*__rep*/*_results_*.jsonl 2>/dev/null | wc -l)
    echo
    echo "--- variant: $v"
    echo "    cells with results: $n_cells / 20"
    if [[ "$n_cells" -lt 20 ]]; then
        echo "    WARN: incomplete bench data ($n_cells/20 cells)" >&2
    fi
    if [[ "$n_cells" -gt 0 ]]; then
        python "$EXP_DIR/tools/aggregate_mos_bench.py" \
            --results-root "$bench_dir" \
            --variant "$v" \
            --out "$bench_dir/aggregate.csv"
    fi
done

# Comparison plot needs both variants' aggregate.csv. Will skip if either missing.
mos_csv="$RESULTS_ROOT/mos_bench_mos_oracle/aggregate.csv"
b2_csv="$RESULTS_ROOT/mos_bench_b2_mix/aggregate.csv"
if [[ -f "$mos_csv" && -f "$b2_csv" ]]; then
    echo
    echo "--- comparison plot"
    python "$EXP_DIR/analysis/plot_mos_comparison.py" \
        --mos-csv "$mos_csv" \
        --b2-csv "$b2_csv"
else
    echo "WARN: skipping comparison plot — need both aggregates" >&2
    [[ ! -f "$mos_csv" ]] && echo "  missing: $mos_csv" >&2
    [[ ! -f "$b2_csv" ]] && echo "  missing: $b2_csv" >&2
fi

echo
echo "==================================================================="
echo " MoS finalize done. Results:"
echo "   $RESULTS_ROOT/mos_bench_mos_oracle/aggregate.csv"
echo "   $RESULTS_ROOT/mos_bench_b2_mix/aggregate.csv"
echo "   $EXP_DIR/figures/mos_bench/comparison_3way.png"
echo "   $EXP_DIR/figures/mos_bench/comparison_summary.csv"
echo "==================================================================="
