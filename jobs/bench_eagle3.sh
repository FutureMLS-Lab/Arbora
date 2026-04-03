#!/bin/bash
#SBATCH --job-name=bench-eagle3
#SBATCH --account=hmt03
#SBATCH --partition=h200
#SBATCH --nodelist=gpuh2001
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --output=jobs/bench_eagle3_%j.log
#SBATCH --error=jobs/bench_eagle3_%j.log

# ── Environment ──
eval "$(/data/home/chuyi2024/miniconda3/bin/conda shell.bash hook)"
conda activate specforge
export CUDA_HOME=/usr/local/cuda-12.8
export PATH=$CUDA_HOME/bin:$PATH

# GPU nodes have no internet
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1

cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge

# ── Copy benchmark data to where scripts expect them ──
# mtbench: bench runs from benchmarks/, sglang downloads to CWD
cp -f mtbench.jsonl benchmarks/mtbench.jsonl 2>/dev/null

# gsm8k: sglang downloads to /tmp/test.jsonl, but /tmp is node-local
# so copy from shared filesystem to GPU node's /tmp
cp -f cache/bench_data/gsm8k_test.jsonl /tmp/test.jsonl 2>/dev/null

echo "=== Checking benchmark data ==="
echo "mtbench: $(ls -lh benchmarks/mtbench.jsonl 2>/dev/null || echo 'MISSING')"
echo "gsm8k:   $(ls -lh /tmp/test.jsonl 2>/dev/null || echo 'MISSING')"
echo ""

TARGET_MODEL="Qwen/Qwen3-4B"
DRAFT_MODEL="./outputs/qwen3-4b-eagle3-flex/epoch_9_step_86200"
PORT=30000

echo "=== Starting SGLang Server ==="
python3 -m sglang.launch_server \
    --model ${TARGET_MODEL} \
    --speculative-algorithm EAGLE3 \
    --speculative-draft-model-path ${DRAFT_MODEL} \
    --speculative-num-steps 3 \
    --speculative-eagle-topk 1 \
    --speculative-num-draft-tokens 4 \
    --dtype bfloat16 \
    --port ${PORT} &

SERVER_PID=$!
echo "Waiting for server to start..."
sleep 120

if ! kill -0 ${SERVER_PID} 2>/dev/null; then
    echo "ERROR: Server failed to start"
    exit 1
fi

echo "=== Running Benchmark ==="
cd benchmarks

python bench_eagle3.py \
    --model-path ${TARGET_MODEL} \
    --speculative-draft-model-path ${DRAFT_MODEL} \
    --port ${PORT} \
    --tp-size 1 \
    --config-list "4,3,1,4" "4,5,1,6" "4,7,1,8" \
    --benchmark-list mtbench gsm8k math500

echo "=== Benchmark complete ==="
kill ${SERVER_PID}
wait ${SERVER_PID} 2>/dev/null
