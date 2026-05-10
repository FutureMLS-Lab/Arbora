#!/bin/bash
#SBATCH --job-name=mos-gen-resp
#SBATCH --account=hmt03
#SBATCH --partition=h200
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=72
#SBATCH --mem=1200G
# 24h: actual ~1-2h (5×24K reqs Qwen 3-4B greedy on 8 H200 sharded)
# leaves 22h+ buffer for queue stalls + slow gen.
#SBATCH --time=24:00:00
#SBATCH --output=experiments/Aurora-demo1/logs/mos_gen_resp_%j.log
#SBATCH --error=experiments/Aurora-demo1/logs/mos_gen_resp_%j.log

# Generate Qwen3-4B greedy responses for §6 MoS specialist + B2 mix data.
#
# Inputs (must already exist; produced by tools/build_specialist_data.py):
#   cache/dataset/specialist_data/onlinesd_<domain>_specialist_24k.jsonl  (5 files)
#   cache/dataset/specialist_data/onlinesd_b2_mix_115k.jsonl              (1 file)
#
# Outputs:
#   cache/dataset/specialist_data/onlinesd_<domain>_specialist_24k_with_resp.jsonl
#   cache/dataset/specialist_data/onlinesd_b2_mix_115k_with_resp.jsonl
#
# Walltime estimate: ~2h per 24K specialist file, ~10h for 115K b2_mix on
# 8 H200 (max_new=1024). Total ~20h sequential; sbatch caps at 14h so this
# script runs SPECIALIST + B2_MIX in two SBATCH passes (call w/ --variant).
#
# Usage:
#   sbatch experiments/Aurora-demo1/generate_specialist_responses.sh specialists
#   sbatch experiments/Aurora-demo1/generate_specialist_responses.sh b2_mix

set -euo pipefail

VARIANT="${1:?missing arg: specialists | b2_mix}"
case "$VARIANT" in
    specialists|b2_mix) ;;
    *) echo "FATAL: bad variant '$VARIANT'"; exit 1 ;;
esac

eval "$(/data/home/chuyi2024/miniconda3/bin/conda shell.bash hook)"
conda activate specforge
export CUDA_HOME=/usr/local/cuda-12.8
export PATH=$CUDA_HOME/bin:$PATH
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}

cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge

TARGET="Qwen/Qwen3-4B"
DATA_DIR="cache/dataset/specialist_data"
SHARDS=8
LOG_DIR="experiments/Aurora-demo1/logs"
MAX_NEW=1024
mkdir -p "$LOG_DIR"

# Build input list per variant.
declare -a INPUTS=()
if [[ "$VARIANT" == "specialists" ]]; then
    for d in chat code commonsense finance math; do
        INPUTS+=("$DATA_DIR/onlinesd_${d}_specialist_24k.jsonl")
    done
else
    # b2_mix file name has total K count; pick the matching one (build script
    # writes onlinesd_b2_mix_<N>k.jsonl).
    bm=$(ls "$DATA_DIR"/onlinesd_b2_mix_*k.jsonl 2>/dev/null | head -1)
    [[ -n "$bm" ]] || { echo "FATAL: no b2_mix file under $DATA_DIR"; exit 1; }
    INPUTS+=("$bm")
fi

for INPUT in "${INPUTS[@]}"; do
    [[ -f "$INPUT" ]] || { echo "FATAL: missing $INPUT"; exit 1; }
done

echo "================================================================"
echo " mos response generation | variant=$VARIANT | target=$TARGET"
echo " max_new_tokens=$MAX_NEW | shards=$SHARDS | start=$(date)"
for INPUT in "${INPUTS[@]}"; do
    echo "  input: $INPUT  ($(wc -l < "$INPUT") rows)"
done
echo "================================================================"

for INPUT in "${INPUTS[@]}"; do
    base=$(basename "$INPUT" .jsonl)
    OUT_BASE="$DATA_DIR/${base}_with_resp"
    echo ""
    echo "──── input: $INPUT  →  ${OUT_BASE}.jsonl  $(date)"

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
            > "${LOG_DIR}/mos_gen_${base}_shard${g}.log" 2>&1 &
        PIDS+=($!)
    done
    for pid in "${PIDS[@]}"; do wait "$pid" || true; done

    FINAL="${OUT_BASE}.jsonl"
    cat "${OUT_BASE}".part*.jsonl > "$FINAL"
    n=$(wc -l < "$FINAL")
    echo "wrote $FINAL  (N=$n)  $(date)"
done

echo "================================================================"
echo " variant=$VARIANT done: $(date)"
ls -lh "$DATA_DIR"/*_with_resp.jsonl 2>/dev/null
echo "================================================================"
