#!/bin/bash
# Shared core invoked by run_aurora_{unseen,included,oracle}.sh.
# Sourced, not executed directly.
#
# Required variables set by caller before sourcing:
#   RUN_NAME       e.g. "unseen"  / "included" / "oracle"
#   INIT_DRAFT_KEY e.g. "chat"    / "mixed"    / "math"
#   MODE           "smoke" or "full" (controls --time + train.num_epochs override)
#   SEED           42 / 1337 / ...
#
# This function expects the SLURM environment + REPO_ROOT to be set.

run_aurora_core() {
    local repo_root="$1"

    local exp_dir="$repo_root/experiments/Aurora-demo1"
    local vendor="$exp_dir/vendor/aurora"
    local example="$vendor/examples/qwen3-4b-external-with-draft"
    local init_draft="$exp_dir/init_drafts/$INIT_DRAFT_KEY"
    local run_tag="${RUN_NAME}_seed${SEED}"
    [[ "$MODE" == "smoke" ]] && run_tag="${RUN_NAME}_smoke"
    local out_dir="$exp_dir/checkpoints/${run_tag}"
    local results_dir="$exp_dir/results/${run_tag}"
    local log_file="$exp_dir/logs/aurora_${run_tag}_${SLURM_JOB_ID:-$$}.log"

    mkdir -p "$out_dir" "$results_dir"
    cd "$repo_root"

    # --- Env (training node — Aurora env, NOT specforge) ---
    eval "$(/data/home/chuyi2024/miniconda3/bin/conda shell.bash hook)"
    conda activate aurora
    export CUDA_HOME=/usr/local/cuda-12.8
    export PATH=$CUDA_HOME/bin:$PATH
    local host
    host=$(hostname)
    if [[ "$host" == gpuh2002* ]]; then
        export HF_HUB_OFFLINE=1
        export HF_DATASETS_OFFLINE=1
        export TRANSFORMERS_OFFLINE=1
    else
        export HF_ENDPOINT=https://hf-mirror.com
    fi

    # --- Sanity ---
    [[ -d "$init_draft" ]] || { echo "FATAL: init_draft $init_draft missing"; exit 1; }
    [[ -f "$init_draft/config.json" ]] || { echo "FATAL: $init_draft/config.json missing"; exit 1; }
    [[ -f "$example/run.sh" ]] || { echo "FATAL: $example/run.sh missing — run setup_aurora.sh"; exit 1; }

    # --- Drop run_meta.json ---
    python "$exp_dir/tools/dump_run_meta.py" \
        --run-name "$run_tag" \
        --seed "$SEED" \
        --init-draft "$init_draft" \
        --traffic-jsonl "$repo_root/cache/dataset/onlinesd_math_50k_with_resp.jsonl" \
        --eval-jsonl "$repo_root/cache/dataset/onlinesd_eval_math.jsonl" \
        --aurora-vendor "$vendor" \
        --specforge-root "$repo_root" \
        --spec-config 1 5 1 6 \
        --out "$results_dir/run_meta.json"

    # --- 8-GPU partition: 4 train + 4 sglang TP=4 ---
    export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
    export TRAIN_GPUS=4
    export SGLANG_GPUS="4,5,6,7"
    export SGLANG_TP_SIZE=4
    export SGLANG_PORT=$((30000 + (SLURM_JOB_ID % 100) * 10))   # collision-safe across concurrent jobs
    export CALLBACK_PORT=$((18080 + (SLURM_JOB_ID % 100) * 10))
    export MOONCAKE_GRPC_PORT=$((50052 + (SLURM_JOB_ID % 100) * 10))
    export MOONCAKE_META_PORT=$((8090 + (SLURM_JOB_ID % 100) * 10))
    export RAY_PORT=$((6380 + (SLURM_JOB_ID % 100) * 10))
    export DRAFT_MODEL="$init_draft"
    export TARGET_MODEL=Qwen/Qwen3-4B
    export AURORA_LOG_LEVEL=INFO

    # OmegaConf overrides:
    local overrides=(
        "output_dir=$out_dir"
        "cache_dir=$repo_root/cache"
        "dataset.train_data_path=$repo_root/cache/dataset/onlinesd_math_50k_with_resp.jsonl"
        "training.seed=$SEED"
        "decode.speculative_num_steps=5"
        "decode.speculative_eagle_topk=1"
        "decode.speculative_num_draft_tokens=6"
    )
    if [[ "$MODE" == "smoke" ]]; then
        overrides+=( "training.num_epochs=1" )    # already 1; explicit
    fi

    echo "=============================================="
    echo "Aurora run: $run_tag"
    echo "  host:        $host"
    echo "  init draft:  $init_draft"
    echo "  output dir:  $out_dir"
    echo "  results dir: $results_dir"
    echo "  log file:    $log_file"
    echo "  sglang port: $SGLANG_PORT (callback=$CALLBACK_PORT, mooncake=$MOONCAKE_GRPC_PORT)"
    echo "  mode:        $MODE  seed=$SEED"
    echo "=============================================="

    cd "$vendor"
    bash examples/qwen3-4b-external-with-draft/run.sh "${overrides[@]}" \
        > "$log_file" 2>&1 &
    local training_pid=$!
    echo "Aurora training PID: $training_pid"

    # Wait for SGLang to be healthy (run.sh does this internally), then start traffic driver.
    # Give it 90s to bring everything up; abort if dead.
    local waited=0
    while ! curl -s "http://localhost:${SGLANG_PORT}/health" > /dev/null 2>&1; do
        sleep 5
        waited=$((waited + 5))
        if [[ $waited -ge 600 ]]; then
            echo "FATAL: sglang not healthy after 600s; killing training" >&2
            kill "$training_pid" 2>/dev/null || true
            exit 1
        fi
        kill -0 "$training_pid" 2>/dev/null || { echo "FATAL: training died early"; exit 1; }
    done
    echo "sglang ready after ${waited}s; starting traffic driver"

    bash "$example/send_requests.sh" \
        --server-url "http://localhost:${SGLANG_PORT}" \
        --num-workers 12 --max-tokens 512 --temperature 0 --no-shuffle \
        > "$exp_dir/logs/send_requests_${run_tag}_${SLURM_JOB_ID:-$$}.log" 2>&1 &
    local reqs_pid=$!
    echo "Traffic driver PID: $reqs_pid"

    # Watchdog: emit early-stop alert every 30 min (no auto-kill — soft alert only).
    (
        local last_check=$(date +%s)
        while kill -0 "$training_pid" 2>/dev/null; do
            sleep 1800
            local now=$(date +%s)
            local elapsed_min=$(( (now - last_check) / 60 ))
            local recent_iters
            recent_iters=$(ls -1d "$out_dir"/iter_* 2>/dev/null | sort -V | tail -6 | wc -l || echo 0)
            echo "[watchdog ${elapsed_min}min] recent_snapshots=$recent_iters" >> "$exp_dir/logs/watchdog_${run_tag}.log"
        done
    ) &
    local watchdog_pid=$!

    wait "$training_pid"
    local exit_code=$?
    kill "$reqs_pid" "$watchdog_pid" 2>/dev/null || true

    echo "Aurora run $run_tag finished with exit code $exit_code"
    return $exit_code
}
