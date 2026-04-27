#!/bin/bash
# Shared core invoked by run_aurora_{unseen,included,oracle}.sh.
# Sourced, not executed directly.
#
# Required variables set by caller before sourcing:
#   RUN_NAME       e.g. "unseen"  / "included" / "oracle"
#   INIT_DRAFT_KEY e.g. "chat"    / "mixed"    / "math"
#   MODE           "smoke" or "full" (controls --time + train.num_epochs override)
#   SEED           42 / 1337 / ...
#   FORCE          (optional) "1" to allow rerun into existing non-empty out_dir
#
# This function expects the SLURM environment + REPO_ROOT to be set.

# Find a free TCP port starting from $1, scanning up to 100 candidates in steps of 10.
_pick_free_port() {
    local base="$1" max=100 i=0 candidate
    while [[ $i -lt $max ]]; do
        candidate=$((base + i * 10))
        if ! ss -ltn 2>/dev/null | awk '{print $4}' | grep -q ":${candidate}\$"; then
            echo "$candidate"
            return 0
        fi
        i=$((i + 1))
    done
    echo "$base"  # fallback
}

run_aurora_core() {
    local repo_root="$1"

    local exp_dir="$repo_root/experiments/Aurora-demo1"
    local vendor="$exp_dir/vendor/aurora"
    local example="$vendor/examples/qwen3-4b-external-with-draft"
    local init_draft="$exp_dir/init_drafts/$INIT_DRAFT_KEY"
    local run_tag="${RUN_NAME}_seed${SEED}"
    [[ "$MODE" == "smoke" ]] && run_tag="${RUN_NAME}_smoke_seed${SEED}_${SLURM_JOB_ID:-$$}"
    local out_dir="$exp_dir/checkpoints/${run_tag}"
    local results_dir="$exp_dir/results/${run_tag}"
    local log_file="$exp_dir/logs/aurora_${run_tag}_${SLURM_JOB_ID:-$$}.log"

    # --- Idempotence guard: refuse to mix old + new artifacts in same out_dir ---
    if [[ -d "$out_dir" ]]; then
        # Aurora writes to $out_dir/checkpoints/; treat that as the "has prior output" signal
        if [[ -d "$out_dir/checkpoints" ]] && [[ -n "$(ls -A "$out_dir/checkpoints" 2>/dev/null)" ]]; then
            if [[ "${FORCE:-0}" != "1" ]]; then
                echo "FATAL: $out_dir/checkpoints already has artifacts. Re-run will mix old+new and corrupt the trajectory." >&2
                echo "  - rename or remove the dir, OR" >&2
                echo "  - re-submit with FORCE=1 (your call): sbatch ... --export=ALL,FORCE=1 ..." >&2
                exit 1
            fi
            echo "WARN: FORCE=1 set; archiving old artifacts under $out_dir.bak.$(date +%s)" >&2
            mv "$out_dir" "$out_dir.bak.$(date +%s)"
        fi
    fi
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

    # Per-job inductor cache to avoid concurrent-compile lock contention
    export TORCHINDUCTOR_CACHE_DIR="$repo_root/cache/compiled_kernels/${SLURM_JOB_ID:-local}_${run_tag}"
    mkdir -p "$TORCHINDUCTOR_CACHE_DIR"

    # --- Sanity ---
    [[ -d "$init_draft" ]] || { echo "FATAL: init_draft $init_draft missing"; exit 1; }
    [[ -f "$init_draft/config.json" ]] || { echo "FATAL: $init_draft/config.json missing"; exit 1; }
    [[ -f "$example/run.sh" ]] || { echo "FATAL: $example/run.sh missing — run setup_aurora.sh"; exit 1; }
    [[ -f "$repo_root/cache/dataset/onlinesd_math_50k_with_resp.jsonl" ]] \
        || { echo "FATAL: math traffic jsonl missing"; exit 1; }

    # --- 8-GPU partition: 4 train + 4 sglang TP=4 ---
    export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
    export SGLANG_GPUS="4,5,6,7"
    export SGLANG_TP_SIZE=4
    # Port allocation: probe for free port near a JOB_ID-derived base (low collision rate).
    # Reserve 5 contiguous ports per service so concurrent jobs don't overlap.
    local port_seed=$((SLURM_JOB_ID % 1000))
    export SGLANG_PORT=$(_pick_free_port $((30000 + port_seed * 10)))
    export CALLBACK_PORT=$(_pick_free_port $((18000 + port_seed * 10)))
    export MOONCAKE_GRPC_PORT=$(_pick_free_port $((50000 + port_seed * 10)))
    export MOONCAKE_META_PORT=$(_pick_free_port $((8000 + port_seed * 10)))
    export RAY_PORT=$(_pick_free_port $((6300 + port_seed * 10)))
    export DRAFT_MODEL="$init_draft"
    export TARGET_MODEL=Qwen/Qwen3-4B
    export AURORA_LOG_LEVEL=INFO

    # --- Drop run_meta.json AFTER ports/devices are exported ---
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

    # OmegaConf overrides. Defense-in-depth: explicitly set training.training_num_gpus_per_node=4
    # because Aurora's run.sh hardcodes TRAIN_GPUS=2 (not env-overridable). OmegaConf last-wins,
    # so our override at the end of "$@" beats run.sh's earlier explicit assignment.
    # save_interval=500 chosen to give ~25 snapshots in 4h (will tune post-smoke).
    local save_interval=500
    [[ "$MODE" == "smoke" ]] && save_interval=100
    local overrides=(
        "output_dir=$out_dir"
        "cache_dir=$repo_root/cache"
        "dataset.train_data_path=$repo_root/cache/dataset/onlinesd_math_50k_with_resp.jsonl"
        "training.seed=$SEED"
        "training.training_num_gpus_per_node=4"
        "training.save_interval=$save_interval"
        "decode.speculative_num_steps=5"
        "decode.speculative_eagle_topk=1"
        "decode.speculative_num_draft_tokens=6"
    )

    echo "=============================================="
    echo "Aurora run: $run_tag"
    echo "  host:           $host"
    echo "  init draft:     $init_draft"
    echo "  output dir:     $out_dir"
    echo "  results dir:    $results_dir"
    echo "  log file:       $log_file"
    echo "  sglang port:    $SGLANG_PORT (callback=$CALLBACK_PORT, mooncake=$MOONCAKE_GRPC_PORT, ray=$RAY_PORT)"
    echo "  mode:           $MODE  seed=$SEED"
    echo "  save_interval:  $save_interval steps"
    echo "  inductor cache: $TORCHINDUCTOR_CACHE_DIR"
    echo "=============================================="

    # --- Trap-based cleanup so watchdog/traffic don't leak on early termination ---
    local training_pid="" reqs_pid="" watchdog_pid=""
    _aurora_cleanup() {
        echo "[cleanup] killing aurora subprocesses" >&2
        for pid in "$reqs_pid" "$watchdog_pid" "$training_pid"; do
            [[ -n "$pid" ]] && kill -TERM "$pid" 2>/dev/null || true
        done
        sleep 2
        for pid in "$reqs_pid" "$watchdog_pid" "$training_pid"; do
            [[ -n "$pid" ]] && kill -KILL "$pid" 2>/dev/null || true
        done
    }
    trap _aurora_cleanup EXIT INT TERM

    cd "$vendor"
    bash examples/qwen3-4b-external-with-draft/run.sh "${overrides[@]}" \
        > "$log_file" 2>&1 &
    training_pid=$!
    echo "Aurora training PID: $training_pid"

    # Wait for SGLang to be healthy (run.sh does this internally), then start traffic driver.
    local waited=0
    while ! curl -s "http://localhost:${SGLANG_PORT}/health" > /dev/null 2>&1; do
        sleep 5
        waited=$((waited + 5))
        if [[ $waited -ge 600 ]]; then
            echo "FATAL: sglang not healthy after 600s; killing training" >&2
            exit 1
        fi
        kill -0 "$training_pid" 2>/dev/null || { echo "FATAL: training died early"; exit 1; }
    done
    echo "sglang ready after ${waited}s; starting traffic driver"

    # CRITICAL: pin DATASET to our math jsonl. send_requests.sh defaults to Aurora's
    # bundled merged_train_data.jsonl which would invalidate the entire experiment.
    # Use --loop because 4h × 12 workers will likely exhaust the 50K pool once.
    export DATASET="$repo_root/cache/dataset/onlinesd_math_50k_with_resp.jsonl"
    export PROMPT_KEY=conversations
    export NUM_WORKERS=12
    export MAX_TOKENS=512
    bash "$example/send_requests.sh" --loop \
        > "$exp_dir/logs/send_requests_${run_tag}_${SLURM_JOB_ID:-$$}.log" 2>&1 &
    reqs_pid=$!
    echo "Traffic driver PID: $reqs_pid (DATASET=$DATASET)"

    # Liveness check: if traffic driver dies within 60s, abort the whole run.
    sleep 60
    if ! kill -0 "$reqs_pid" 2>/dev/null; then
        echo "FATAL: traffic driver died within 60s. Last 20 log lines:" >&2
        tail -20 "$exp_dir/logs/send_requests_${run_tag}_${SLURM_JOB_ID:-$$}.log" >&2
        exit 1
    fi

    # Watchdog: emit snapshot count every 30 min (soft alert; no auto-kill).
    (
        local start_ts=$(date +%s)
        while kill -0 "$training_pid" 2>/dev/null; do
            sleep 1800
            local now=$(date +%s)
            local elapsed_min=$(( (now - start_ts) / 60 ))
            local n_ckpts
            # Aurora dumps to $out_dir/checkpoints/<subdir>/; subdir name pattern unknown,
            # so just count subdirs containing config.json
            n_ckpts=$(find "$out_dir/checkpoints" -mindepth 1 -maxdepth 2 -name config.json 2>/dev/null | wc -l)
            echo "[watchdog ${elapsed_min}min] snapshots_with_config=$n_ckpts" \
                >> "$exp_dir/logs/watchdog_${run_tag}.log"
        done
    ) &
    watchdog_pid=$!

    wait "$training_pid"
    local exit_code=$?

    # Disarm trap; cleanup explicitly to ensure flushes
    trap - EXIT INT TERM
    _aurora_cleanup

    echo "Aurora run $run_tag finished with exit code $exit_code"
    return $exit_code
}
