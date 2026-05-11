#!/bin/bash
#SBATCH --job-name=mos_train_all
#SBATCH --account=hmt03
#SBATCH --partition=h200
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=72
#SBATCH --mem=1200G
#SBATCH --time=20:00:00
#SBATCH --output=experiments/Aurora-demo1/logs/mos_train_all_%j.log
#SBATCH --error=experiments/Aurora-demo1/logs/mos_train_all_%j.log

# §6 MoS retrain — full 6-variant serial recovery wrapper.
#
# Triggered by 94641 incident (2026-05-12 02:15-02:31): all 6 specialist_train_*
# ckpt directories vanished externally (cluster cleanup / tmpwatch / FS hiccup
# suspected; internal code audit confirmed SAFE). This script:
#
#  1. Trains 5 single-domain specialists + 1 B2 mix (serial, ~2.5h total)
#  2. tar.gz backup all final ckpts to specialist_ckpt_backup/  (independent path)
#  3. chmod -R a-w to mark final ckpt dirs read-only (best-effort)
#  4. Final manifest print for the dependency-chained bench jobs
#
# Usage:
#   JID=$(sbatch --parsable experiments/Aurora-demo1/train_all_mos_with_backup.sh)
#   sbatch --dependency=afterok:$JID experiments/Aurora-demo1/bench_mos.sh mos_oracle
#   sbatch --dependency=afterok:$JID experiments/Aurora-demo1/bench_mos.sh b2_mix
#   sbatch --dependency=afterany:<MOS_JID>:<B2_JID> experiments/Aurora-demo1/finalize_mos_bench.sh
#
# Walltime breakdown (3 epoch, Qwen 3-4B on 8 H200):
#   5 specialists × ~25min  =  ~2h
#   1 b2_mix     × ~78min   =  ~1.3h
#   tar backup + chmod      =  ~5min
#   total                   =  ~3.5h, plenty of buffer in 20h.

set -euo pipefail

REPO=/data/home/chuyi2024/rw/speculative-decoding/SpecForge
EXP_DIR="$REPO/experiments/Aurora-demo1"
cd "$REPO"

VARIANTS=(math code commonsense finance chat b2_mix)

echo "==================================================================="
echo " MoS retrain (all 6 variants) — job $SLURM_JOB_ID"
echo " host:      $(hostname)"
echo " timestamp: $(date)"
echo " variants:  ${VARIANTS[*]}"
echo "==================================================================="

# --- Phase 1: serial train ---
for V in "${VARIANTS[@]}"; do
    echo
    echo ">>> [phase 1] training variant: $V"
    echo ">>> $(date)"
    bash "$EXP_DIR/train_specialist.sh" "$V" 3
    # Sanity check: final ckpt landed
    FINAL=$(ls -d "$EXP_DIR/specialist_train_${V}/epoch_"*"_step_"* 2>/dev/null | sort -V | tail -1 || true)
    if [[ -z "$FINAL" || ! -f "$FINAL/config.json" || ! -f "$FINAL/model.safetensors" ]]; then
        echo "FATAL: variant $V finished but no valid final ckpt under $EXP_DIR/specialist_train_${V}/" >&2
        exit 1
    fi
    echo "[ok] variant $V final ckpt: $FINAL ($(du -sh "$FINAL" | awk '{print $1}'))"
done

# --- Phase 2: tar backup (independent path, resistant to specialist_train_* deletion) ---
echo
echo ">>> [phase 2] tar backup all final ckpts"
echo ">>> $(date)"
BACKUP_DIR="$EXP_DIR/specialist_ckpt_backup"
mkdir -p "$BACKUP_DIR"
TS=$(date +%Y%m%d_%H%M%S)
BACKUP_TAR="$BACKUP_DIR/all_specialists_${SLURM_JOB_ID}_${TS}.tar.gz"

# Only tar the final epoch dirs (not intermediate), to keep size manageable
declare -a FINAL_CKPTS=()
for V in "${VARIANTS[@]}"; do
    FINAL=$(ls -d "$EXP_DIR/specialist_train_${V}/epoch_"*"_step_"* | sort -V | tail -1)
    FINAL_CKPTS+=("${FINAL#$REPO/}")
done

cd "$REPO"
tar czf "$BACKUP_TAR" "${FINAL_CKPTS[@]}"
echo "[ok] backup: $BACKUP_TAR ($(du -sh "$BACKUP_TAR" | awk '{print $1}'))"

# --- Phase 3: read-only freeze (best-effort defense) ---
echo
echo ">>> [phase 3] chmod -R a-w on final ckpt dirs"
echo ">>> $(date)"
for V in "${VARIANTS[@]}"; do
    FINAL=$(ls -d "$EXP_DIR/specialist_train_${V}/epoch_"*"_step_"* | sort -V | tail -1)
    chmod -R a-w "$FINAL" || echo "[warn] chmod failed for $FINAL"
    echo "  frozen: $FINAL"
done

# --- Manifest for downstream bench jobs ---
echo
echo "==================================================================="
echo " MoS retrain DONE. Final ckpt manifest:"
echo "==================================================================="
for V in "${VARIANTS[@]}"; do
    FINAL=$(ls -d "$EXP_DIR/specialist_train_${V}/epoch_"*"_step_"* | sort -V | tail -1)
    echo "  $V: $FINAL"
done
echo
echo "Backup tarball: $BACKUP_TAR"
echo
echo "Next steps (dependency chain):"
echo "  JID_MOS=\$(sbatch --parsable --dependency=afterok:$SLURM_JOB_ID experiments/Aurora-demo1/bench_mos.sh mos_oracle)"
echo "  JID_B2=\$(sbatch --parsable --dependency=afterok:$SLURM_JOB_ID experiments/Aurora-demo1/bench_mos.sh b2_mix)"
echo "  sbatch --dependency=afterany:\$JID_MOS:\$JID_B2 experiments/Aurora-demo1/finalize_mos_bench.sh"
echo "==================================================================="
