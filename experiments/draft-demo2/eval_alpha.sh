#!/bin/bash
#SBATCH --job-name=alpha-draft-demo2
#SBATCH --account=hmt03
#SBATCH --partition=h200
#SBATCH --nodelist=gpuh2002
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=192
#SBATCH --mem=1900G
#SBATCH --time=6:00:00
#SBATCH --output=experiments/draft-demo2/logs/alpha_%j.log
#SBATCH --error=experiments/draft-demo2/logs/alpha_%j.log

# ============================================================================
# Offline α_k measurement — fixes demo1's per-token accept-rate bug.
# Produces per-cell JSON files at ./experiments/draft-demo2/results/alpha_k/
#   alpha_k/<train>__<eval>.json  with alpha_k_uncond / alpha_k_cond / theo AL.
# ============================================================================

set -euo pipefail

eval "$(/data/home/chuyi2024/miniconda3/bin/conda shell.bash hook)"
conda activate specforge
export CUDA_HOME=/usr/local/cuda-12.8
export PATH=$CUDA_HOME/bin:$PATH
export HF_ENDPOINT=https://hf-mirror.com
# gpuh2002 can't resolve external DNS (blocks hf-mirror.com). Force offline —
# all models already in local HF cache from training.
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge
ROOT_DIR=$(pwd)

TARGET_MODEL="Qwen/Qwen3-4B"
CKPT_ROOT="./experiments/draft-demo2/checkpoints"
OUT_ROOT="./experiments/draft-demo2/results/alpha_k"
LOG_DIR="./experiments/draft-demo2/logs"
mkdir -p "$OUT_ROOT" "$LOG_DIR"

TRAIN_DOMAINS=(chat code commonsense finance math mixed mix_no_math)
EVAL_DOMAINS=(chat code commonsense finance math)
NUM_GPUS=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)

# Per-domain α_k prompt counts — deliberately fixed to 200 per domain
# (NOT the full eval-split sizes from plan §2.3 of 200/364/400/200/400) so
# every α_k cell uses a comparable sample budget. When doing the sanity check
# against bench accept_length, note that bench uses the full split sizes
# (200/364/400/200/400) — the two metrics share the first 200 prompts only.
declare -A NPROMPTS=(
    [chat]=200
    [code]=200
    [commonsense]=200
    [finance]=200
    [math]=200
)

find_final_ckpt() {
    # SpecForge ckpts are named epoch_<e>_step_<s>/. Glob that exact pattern
    # and sort with `sort -V` (robust to any underscores in parent paths).
    local domain="$1"
    local root="${CKPT_ROOT}/${domain}"
    local last=""
    for d in $(ls -d "$root"/epoch_*_step_* 2>/dev/null | sort -V); do
        [[ -f "$d/config.json" ]] && last="$d"
    done
    echo "$last"
}

run_cell() {
    local GPU_ID=$1
    local TRAIN=$2
    local EVAL=$3
    local CKPT=$4
    local OUT="${OUT_ROOT}/${TRAIN}__${EVAL}.json"
    local NP=${NPROMPTS[$EVAL]}

    # [codex P1 fix] Schema-aware skip: the file must contain all expected
    # α_k fields from the current eval_per_token_accept.py output contract
    # AND n_prompts_used > 0. Old/broken jsons from previous bug versions
    # (missing cond_tf / cond_fr_parallel, or n_prompts_used=0 from
    # short-circuit runs) are NOT treated as "done" and will be regenerated.
    if [[ -f "$OUT" ]] && python - <<PY 2>/dev/null
import json, sys
try:
    d = json.load(open("$OUT"))
    required = [
        "alpha_k_uncond", "alpha_k_cond_tf", "alpha_k_cond_fr_parallel",
        "theoretical_accept_length_fr_parallel",
    ]
    for k in required:
        assert k in d, f"missing {k}"
    assert d.get("n_prompts_used", 0) > 0, "n_prompts_used is 0"
    sys.exit(0)
except Exception:
    sys.exit(1)
PY
    then
        echo "[skip] ${TRAIN}→${EVAL} (schema-valid cache at $OUT)"
        return 0
    fi

    echo "[GPU${GPU_ID}] ${TRAIN}→${EVAL}  nprompts=${NP}  @ $(date '+%H:%M:%S')"
    # Must use torchrun: HFEagle3TargetModel.from_pretrained calls get_tp_group()
    # unconditionally, which only exists after init_distributed().
    # Each bench process has its own master port to avoid collisions.
    local MASTER_PORT=$((29500 + GPU_ID))
    CUDA_VISIBLE_DEVICES=${GPU_ID} \
    torchrun --standalone --nproc_per_node 1 --master_port ${MASTER_PORT} \
        "${ROOT_DIR}/experiments/draft-demo2/analysis/eval_per_token_accept.py" \
        --target "$TARGET_MODEL" \
        --draft "$CKPT" \
        --eval-jsonl "./cache/dataset/onlinesd_eval_${EVAL}.jsonl" \
        --train-domain "$TRAIN" \
        --eval-domain "$EVAL" \
        --num-prompts "$NP" \
        --max-new-tokens 256 \
        --ttt-length 7 \
        --seed 42 \
        --out "$OUT" \
        > "${LOG_DIR}/alpha_${TRAIN}__${EVAL}.log" 2>&1
}

echo "================================================================"
echo " draft-demo2 α_k offline measurement | ${#TRAIN_DOMAINS[@]}×${#EVAL_DOMAINS[@]} cells"
echo " GPUs    : ${NUM_GPUS}"
echo " out dir : ${OUT_ROOT}"
echo " start   : $(date)"
echo "================================================================"

# Build job list (train, eval, ckpt) tuples, skipping missing ckpts.
JOBS=()
for t in "${TRAIN_DOMAINS[@]}"; do
    ckpt=$(find_final_ckpt "$t")
    if [[ -z "$ckpt" ]]; then
        echo "[warn] missing ckpt for ${t}, skipping its whole row"
        continue
    fi
    for e in "${EVAL_DOMAINS[@]}"; do
        JOBS+=("${t}|${e}|${ckpt}")
    done
done
echo "total jobs: ${#JOBS[@]}"

# Dispatch in waves of NUM_GPUS
i=0
while [[ $i -lt ${#JOBS[@]} ]]; do
    PIDS=()
    for g in $(seq 0 $((NUM_GPUS - 1))); do
        idx=$((i + g))
        [[ $idx -ge ${#JOBS[@]} ]] && break
        IFS='|' read -r T E C <<< "${JOBS[$idx]}"
        run_cell "$g" "$T" "$E" "$C" &
        PIDS+=($!)
    done
    for pid in "${PIDS[@]}"; do wait "$pid" || true; done
    i=$((i + NUM_GPUS))
done

echo "================================================================"
echo " α_k done | $(date)"
ls -lh "$OUT_ROOT"/*.json 2>/dev/null || true
echo "================================================================"
