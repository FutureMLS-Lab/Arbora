#!/bin/bash
#SBATCH --job-name=gen-resp-demo2
#SBATCH --account=hmt03
#SBATCH --partition=h200
#SBATCH --nodelist=gpuh2002
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=192
#SBATCH --mem=1900G
#SBATCH --time=8:00:00
#SBATCH --output=experiments/draft-demo2/logs/gen_%j.log
#SBATCH --error=experiments/draft-demo2/logs/gen_%j.log

# ============================================================================
# Pre-generate Qwen3-4B greedy responses for onlinesd user prompts.
#
# Usage (from SpecForge/ root):
#   sbatch experiments/draft-demo2/generate_responses.sh full    # 6×50K
#   sbatch experiments/draft-demo2/generate_responses.sh smoke   # 6×5K (Path A)
#
# Outputs:
#   cache/dataset/onlinesd_<d>_50k_with_resp.jsonl      (full mode)
#   cache/dataset/onlinesd_<d>_5k_smoke.jsonl           (smoke mode)
#
# 8 GPU × 1 process each; each processes 1/8 of every input file in parallel
# (sharded by row index). Uses sglang offline Engine. Resume-friendly: if
# output part files already exist, already-generated ids are skipped.
# ============================================================================

set -euo pipefail

MODE="${1:-smoke}"
case "$MODE" in
    smoke|full) ;;
    *) echo "Usage: sbatch $0 {smoke|full}"; exit 1 ;;
esac

eval "$(/data/home/chuyi2024/miniconda3/bin/conda shell.bash hook)"
conda activate specforge
export CUDA_HOME=/usr/local/cuda-12.8
export PATH=$CUDA_HOME/bin:$PATH
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}    # gpuh2002 DNS flaky; rely on cache

cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge

ROOT=$(pwd)
TARGET="Qwen/Qwen3-4B"
DOMAINS=(chat code commonsense finance math mixed)
SHARDS=8
LOG_DIR="experiments/draft-demo2/logs"
mkdir -p "$LOG_DIR"

# -- Smoke: subsample each input to 5K before generation -------------------
if [[ "$MODE" == "smoke" ]]; then
    OUT_SUFFIX="5k_smoke"
    MAX_NEW=512
    N_SAMPLE=5000
    mkdir -p cache/dataset
    for d in "${DOMAINS[@]}"; do
        src="cache/dataset/onlinesd_${d}_50k.jsonl"
        small="cache/dataset/onlinesd_${d}_5k_smoke.src.jsonl"
        head -n $N_SAMPLE "$src" > "$small"
        echo "smoke input: $small ($(wc -l <"$small") lines)"
    done
else
    OUT_SUFFIX="50k_with_resp"
    MAX_NEW=1024
fi

echo "================================================================"
echo " demo2 response generation | mode=$MODE | target=$TARGET"
echo " max_new_tokens=$MAX_NEW | shards=$SHARDS | start=$(date)"
echo "================================================================"

# -- Run one worker per (domain, shard). For each domain we launch 8 GPUs.
# -- Process domains sequentially; each domain uses all 8 GPUs at once.
for d in "${DOMAINS[@]}"; do
    if [[ "$MODE" == "smoke" ]]; then
        INPUT="cache/dataset/onlinesd_${d}_5k_smoke.src.jsonl"
    else
        INPUT="cache/dataset/onlinesd_${d}_50k.jsonl"
    fi
    OUT_BASE="cache/dataset/onlinesd_${d}_${OUT_SUFFIX}"

    echo ""
    echo "──── domain: $d ────  $(date)"
    PIDS=()
    for g in $(seq 0 $((SHARDS - 1))); do
        PART="${OUT_BASE}.part${g}.jsonl"
        CUDA_VISIBLE_DEVICES=$g python experiments/draft-demo2/generate_responses.py \
            --input "$INPUT" \
            --output "$PART" \
            --num-shards $SHARDS \
            --shard-id $g \
            --target "$TARGET" \
            --max-new-tokens $MAX_NEW \
            --batch-size 64 \
            > "${LOG_DIR}/gen_${d}_shard${g}.log" 2>&1 &
        PIDS+=($!)
    done
    for pid in "${PIDS[@]}"; do wait "$pid" || true; done

    # Concatenate the 8 part files into one final jsonl for this domain.
    FINAL="${OUT_BASE}.jsonl"
    cat "${OUT_BASE}".part*.jsonl > "$FINAL"
    n=$(wc -l < "$FINAL")
    echo "$d: wrote $FINAL (N=$n)  $(date)"
done

echo "================================================================"
echo " all domains done: $(date)"
ls -lh cache/dataset/onlinesd_*_${OUT_SUFFIX}.jsonl
echo "================================================================"
