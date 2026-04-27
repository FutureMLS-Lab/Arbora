#!/bin/bash
# Shared core invoked by run_aurora_sequential.sh.
# Sourced, not executed directly.
#
# Required variables set by caller before sourcing:
#   RUN_NAME         e.g. "sequential"
#   MODE             "smoke" or "full"
#   SEED             42 / 1337 / ...
#   FORCE            (optional) "1" to allow rerun into existing non-empty out_dir
#   TRAFFIC_SEQ      space-separated list of "round{R}/{domain}" segments,
#                    e.g. "round1/math round1/code round1/commonsense ..."
#   PER_SEGMENT      requests per segment (default 30000; smoke override 1000)

# --- Helpers -----------------------------------------------------------------

_pick_free_port() {
    # Probe up to 100 candidates in steps of 10 starting from $1.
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

_patch_aurora_runsh() {
    # Aurora's run.sh hardcodes `--log-requests-level 0`. We need level 2 to
    # capture per-request accept_length for the live-AL trajectory plot.
    # Make a per-job copy so we don't pollute vendor/aurora.
    local src="$1" dst="$2"
    sed 's/--log-requests-level 0/--log-requests-level 2/' "$src" > "$dst"
    chmod +x "$dst"
    if ! grep -q -- "--log-requests-level 2" "$dst"; then
        echo "FATAL: failed to patch SGLang log level in $dst" >&2
        return 1
    fi
}

# --- Main --------------------------------------------------------------------

run_aurora_core() {
    local repo_root="$1"

    local exp_dir="$repo_root/experiments/Aurora-demo1"
    local vendor="$exp_dir/vendor/aurora"
    local example="$vendor/examples/qwen3-4b-external-with-draft"
    local segments_dir="$repo_root/cache/dataset/aurora_segments"

    local run_tag="${RUN_NAME}_seed${SEED}"
    [[ "$MODE" == "smoke" ]] && run_tag="${RUN_NAME}_smoke_seed${SEED}_${SLURM_JOB_ID:-$$}"
    local out_dir="$exp_dir/checkpoints/${run_tag}"
    local results_dir="$exp_dir/results/${run_tag}"
    local log_file="$exp_dir/logs/aurora_${run_tag}_${SLURM_JOB_ID:-$$}.log"

    # --- Idempotence guard ---
    if [[ -d "$out_dir/checkpoints" ]] && [[ -n "$(ls -A "$out_dir/checkpoints" 2>/dev/null)" ]]; then
        if [[ "${FORCE:-0}" != "1" ]]; then
            echo "FATAL: $out_dir/checkpoints already populated; rerun would mix old+new artifacts." >&2
            echo "  - rename/remove $out_dir, OR" >&2
            echo "  - resubmit with sbatch --export=ALL,FORCE=1 ..." >&2
            exit 1
        fi
        echo "WARN: FORCE=1 — archiving old artifacts at $out_dir.bak.$(date +%s)" >&2
        mv "$out_dir" "$out_dir.bak.$(date +%s)"
    fi
    mkdir -p "$out_dir" "$results_dir"
    cd "$repo_root"

    # --- Conda + HF + inductor cache ---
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
    export TORCHINDUCTOR_CACHE_DIR="$repo_root/cache/compiled_kernels/${SLURM_JOB_ID:-local}_${run_tag}"
    mkdir -p "$TORCHINDUCTOR_CACHE_DIR"

    # --- Sanity ---
    [[ -f "$example/run.sh" ]] || { echo "FATAL: $example/run.sh missing — run setup_aurora.sh"; exit 1; }
    local seg_paths=()
    for seg in $TRAFFIC_SEQ; do
        local p="$segments_dir/$seg.jsonl"
        [[ -f "$p" ]] || { echo "FATAL: traffic segment $p missing — run build_traffic_segments.py first"; exit 1; }
        seg_paths+=("$p")
    done
    [[ "${#seg_paths[@]}" -ge 1 ]] || { echo "FATAL: TRAFFIC_SEQ empty"; exit 1; }

    # --- Patch run.sh: log level 0 -> 2 (per-request accept_length) ---
    local patched_runsh="$repo_root/cache/aurora_runsh_patched_${SLURM_JOB_ID:-$$}.sh"
    _patch_aurora_runsh "$example/run.sh" "$patched_runsh" \
        || { echo "FATAL: log-level patch failed"; exit 1; }

    # --- 8-GPU partition: 4 train + 4 sglang TP=4 ---
    export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
    export SGLANG_GPUS="4,5,6,7"
    export SGLANG_TP_SIZE=4

    # Port allocation: probe-and-claim near a JOB_ID-derived base
    local port_seed=$((${SLURM_JOB_ID:-$$} % 1000))
    export SGLANG_PORT=$(_pick_free_port $((30000 + port_seed * 10)))
    export CALLBACK_PORT=$(_pick_free_port $((18000 + port_seed * 10)))
    export MOONCAKE_GRPC_PORT=$(_pick_free_port $((50000 + port_seed * 10)))
    export MOONCAKE_META_PORT=$(_pick_free_port $((8000 + port_seed * 10)))
    export RAY_PORT=$(_pick_free_port $((6300 + port_seed * 10)))

    # Scratch / random-init mode: do NOT export DRAFT_MODEL.
    # Aurora's run.sh sets DRAFT_MODEL=$OUTPUT_DIR/scratch_draft_model when env unset,
    # then waits for the trainer to materialize the random-init draft from
    # draft_config.json. Trajectory will start from AL≈1.0.
    unset DRAFT_MODEL
    export TARGET_MODEL=Qwen/Qwen3-4B
    export AURORA_LOG_LEVEL=INFO

    # --- run_meta.json (after exports so ports/devices are captured) ---
    python "$exp_dir/tools/dump_run_meta.py" \
        --run-name "$run_tag" \
        --seed "$SEED" \
        --init-draft "scratch_random_init" \
        --traffic-jsonl "$segments_dir" \
        --eval-jsonl "$repo_root/cache/dataset" \
        --aurora-vendor "$vendor" \
        --specforge-root "$repo_root" \
        --spec-config 1 5 1 6 \
        --extra "traffic_sequence=$TRAFFIC_SEQ" \
        --extra "per_segment=$PER_SEGMENT" \
        --out "$results_dir/run_meta.json"

    # --- OmegaConf overrides for Aurora trainer ---
    # save_interval=500 → ~50 snapshots in a 250-300K request run.
    # smoke override goes to 100 → ~10 snapshots in a 5K-10K smoke.
    local save_interval=500
    [[ "$MODE" == "smoke" ]] && save_interval=100
    local overrides=(
        "output_dir=$out_dir"
        "cache_dir=$repo_root/cache"
        "dataset.train_data_path=${seg_paths[0]}"   # seed jsonl; live traffic provides the real signal
        "training.seed=$SEED"
        "training.training_num_gpus_per_node=4"     # defense against run.sh hardcoded TRAIN_GPUS=2
        "training.save_interval=$save_interval"
        "decode.speculative_num_steps=5"
        "decode.speculative_eagle_topk=1"
        "decode.speculative_num_draft_tokens=6"
    )

    echo "=============================================="
    echo "Aurora sequential run: $run_tag"
    echo "  host:           $host"
    echo "  init mode:      RANDOM (Aurora scratch, AL starts at 1.0)"
    echo "  output dir:     $out_dir"
    echo "  results dir:    $results_dir"
    echo "  log file:       $log_file"
    echo "  sglang port:    $SGLANG_PORT  callback=$CALLBACK_PORT  mooncake=$MOONCAKE_GRPC_PORT  ray=$RAY_PORT"
    echo "  mode:           $MODE  seed=$SEED  save_interval=$save_interval"
    echo "  inductor cache: $TORCHINDUCTOR_CACHE_DIR"
    echo "  traffic seq:    $TRAFFIC_SEQ"
    echo "  per segment:    $PER_SEGMENT requests"
    echo "  patched run.sh: $patched_runsh (log-level 2)"
    echo "=============================================="

    # --- Trap-based cleanup ---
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

    # --- Launch Aurora trainer + SGLang serving (using patched run.sh) ---
    cd "$vendor"
    bash "$patched_runsh" "${overrides[@]}" > "$log_file" 2>&1 &
    training_pid=$!
    echo "Aurora training PID: $training_pid"

    # Wait for SGLang health
    local waited=0
    while ! curl -s "http://localhost:${SGLANG_PORT}/health" > /dev/null 2>&1; do
        sleep 5
        waited=$((waited + 5))
        if [[ $waited -ge 1200 ]]; then
            echo "FATAL: sglang not healthy after 1200s" >&2
            exit 1
        fi
        kill -0 "$training_pid" 2>/dev/null || { echo "FATAL: training died early"; exit 1; }
    done
    echo "sglang ready after ${waited}s; starting watchdog and traffic sequencer"

    # --- Watchdog (snapshot count every 30 min) ---
    (
        local start_ts=$(date +%s)
        while kill -0 "$training_pid" 2>/dev/null; do
            sleep 1800
            local now=$(date +%s)
            local elapsed_min=$(( (now - start_ts) / 60 ))
            local n_ckpts
            n_ckpts=$(find "$out_dir/checkpoints" -mindepth 1 -maxdepth 2 -name config.json 2>/dev/null | wc -l)
            echo "[watchdog ${elapsed_min}min] snapshots_with_config=$n_ckpts" \
                >> "$exp_dir/logs/watchdog_${run_tag}.log"
        done
    ) &
    watchdog_pid=$!

    # --- Sequential traffic driver: one send_requests.sh invocation per segment ---
    # Each segment runs to completion (--num-samples = $PER_SEGMENT, no --loop)
    # before the next starts. Aurora trainer keeps running across all segments.
    export NUM_WORKERS=12
    export MAX_TOKENS=512
    export NUM_SAMPLES="$PER_SEGMENT"
    export SGLANG_URL="http://localhost:${SGLANG_PORT}"
    export PROMPT_KEY=conversations

    local seg_idx=0 seg_log_dir="$exp_dir/logs/send_requests_${run_tag}_${SLURM_JOB_ID:-$$}"
    mkdir -p "$seg_log_dir"

    # Mark traffic transitions in a single timeline file consumed by analysis/.
    local timeline_file="$results_dir/traffic_timeline.csv"
    echo "seg_idx,segment,jsonl,start_unix,end_unix,exit_code,n_samples" > "$timeline_file"

    for seg in $TRAFFIC_SEQ; do
        local seg_path="$segments_dir/${seg}.jsonl"
        local seg_safe="${seg//\//_}"
        local start_ts=$(date +%s)
        echo "[traffic] segment ${seg_idx}: $seg → $seg_path"
        export DATASET="$seg_path"

        # Run send_requests.sh in foreground; exits when NUM_SAMPLES reached
        bash "$example/send_requests.sh" \
            > "$seg_log_dir/seg${seg_idx}_${seg_safe}.log" 2>&1
        local exit_code=$?
        local end_ts=$(date +%s)

        echo "${seg_idx},${seg},${seg_path},${start_ts},${end_ts},${exit_code},${PER_SEGMENT}" \
            >> "$timeline_file"
        echo "[traffic] segment ${seg_idx} done: exit=${exit_code}, dt=$((end_ts - start_ts))s"

        # Liveness check: training process still alive?
        if ! kill -0 "$training_pid" 2>/dev/null; then
            echo "FATAL: training process died during segment $seg_idx" >&2
            exit 1
        fi

        seg_idx=$((seg_idx + 1))
    done

    echo "[traffic] all $seg_idx segments done; signaling trainer to drain and exit"

    # send_requests.sh has finished its last segment; tell Aurora trainer to wrap up.
    # Aurora trainer typically exits when its dataset.train_data_path finishes;
    # but with online callback-driven training, we just SIGTERM after a grace.
    sleep 60   # let trainer flush final snapshot
    if kill -0 "$training_pid" 2>/dev/null; then
        echo "[shutdown] sending SIGTERM to trainer"
        kill -TERM "$training_pid" 2>/dev/null || true
        wait "$training_pid" 2>/dev/null || true
    fi
    local exit_code=$?

    trap - EXIT INT TERM
    _aurora_cleanup
    rm -f "$patched_runsh"

    echo "Aurora sequential run $run_tag finished (trainer exit code: $exit_code)"
    echo "Timeline: $timeline_file"
    return 0
}
