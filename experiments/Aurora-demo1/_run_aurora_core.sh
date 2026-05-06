#!/bin/bash
# Shared core invoked by run_aurora_sequential.sh.
# Sourced, not executed directly.
#
# What this does, end-to-end:
#   1. Patches Aurora's run.sh (env-overridable OUTPUT_DIR/LOG_DIR/LOG_FILE/
#      SGLANG_LOG + log-level 0→2) into a per-job temp file.
#   2. Asserts no stale artifacts (idempotence guard).
#   3. Sets up env: aurora conda env, HF cache, port allocation, OUTPUT_DIR,
#      SGLANG_LOG, TORCHINDUCTOR_CACHE_DIR. Does NOT export DRAFT_MODEL — that
#      triggers Aurora's scratch random-init mode.
#   4. Drops run_meta.json + sglang_log_path.txt (analysis reads these later).
#   5. Launches Aurora trainer + SGLang serving via the patched run.sh.
#   6. Waits for SGLang health, then drives sequential traffic via 10
#      independent send_requests.sh calls (one per segment, each with
#      DATASET= pointing at the correct round/domain jsonl).
#   7. Records a row to traffic_timeline.csv per segment (always, even on
#      segment failure).
#   8. After all segments done, sleep 60s for trainer flush, send SIGTERM,
#      capture trainer exit code (treats 143 as success since we sent the term).
#
# Required variables set by caller before sourcing:
#   RUN_NAME         e.g. "sequential"
#   MODE             "smoke" or "full" (smoke shrinks PER_SEGMENT; tag becomes
#                                       <run>_smoke_seed<S>_<jobid> to never
#                                       collide with full tags)
#   SEED             42 / 1337 / ...
#   FORCE            (optional) "1" to allow rerun; archives any existing
#                                artifacts to <dir>.bak.<unix_ts>/
#   TRAFFIC_SEQ      space-separated list of "round{R}/{domain}" segments,
#                    e.g. "round1/math round1/code round1/commonsense ..."
#   PER_SEGMENT      requests per segment (default 24000 in run_aurora_sequential.sh;
#                                          smoke override 1000)

# --- Helpers -----------------------------------------------------------------

_pick_free_port() {
    # Probe up to 100 candidates in steps of 10 starting from $1.
    # Fail (return 1) if all 100 are busy or if `ss` itself is unavailable.
    if ! command -v ss >/dev/null 2>&1; then
        echo "FATAL: 'ss' command not available — cannot probe free ports" >&2
        return 1
    fi
    local base="$1" max=100 i=0 candidate
    while [[ $i -lt $max ]]; do
        candidate=$((base + i * 10))
        if ! ss -ltn 2>/dev/null | awk '{print $4}' | grep -q ":${candidate}\$"; then
            echo "$candidate"
            return 0
        fi
        i=$((i + 1))
    done
    echo "FATAL: _pick_free_port could not find free port in [$base, $((base + max*10)))" >&2
    return 1
}

_pick_free_port_range() {
    if ! command -v ss >/dev/null 2>&1; then
        echo "FATAL: 'ss' command not available — cannot probe free port ranges" >&2
        return 1
    fi
    local base="$1" width="$2" max=20 i=0 candidate end busy
    while [[ $i -lt $max ]]; do
        candidate=$((base + i * width))
        end=$((candidate + width - 1))
        if [[ $end -gt 65535 ]]; then
            break
        fi
        busy=$(ss -ltn 2>/dev/null | awk '{print $4}' | grep -Eo ':[0-9]+$' | cut -c2- | awk -v lo="$candidate" -v hi="$end" '$1 >= lo && $1 <= hi {print; exit}')
        if [[ -z "$busy" ]]; then
            echo "$candidate"
            return 0
        fi
        i=$((i + 1))
    done
    echo "FATAL: _pick_free_port_range could not find free range width=$width from base=$base" >&2
    return 1
}

_kill_port_owners() {
    local port="$1" label="${2:-port}"
    # Best effort: clear stale listeners (e.g., orphaned sglang scheduler) before launch.
    if command -v fuser >/dev/null 2>&1; then
        fuser -k "${port}"/tcp >/dev/null 2>&1 || true
        return 0
    fi
    if command -v ss >/dev/null 2>&1; then
        local pids
        pids=$(ss -ltnp 2>/dev/null | awk -v p=":${port}" '$4 ~ p"$" {print $NF}' \
            | sed -n 's/.*pid=\([0-9]\+\).*/\1/p' | sort -u)
        if [[ -n "$pids" ]]; then
            echo "WARN: killing stale listener(s) on ${label} ${port}: $pids" >&2
            # shellcheck disable=SC2086
            kill -TERM $pids 2>/dev/null || true
            sleep 1
            # shellcheck disable=SC2086
            kill -KILL $pids 2>/dev/null || true
        fi
    fi
}

_pick_node_ip() {
    # Prefer cluster fabric IPs, avoid docker bridge addresses when possible.
    local ip
    for ip in $(hostname -I 2>/dev/null); do
        [[ "$ip" == 172.16.* ]] && { echo "$ip"; return 0; }
    done
    for ip in $(hostname -I 2>/dev/null); do
        [[ "$ip" == 192.168.* ]] && { echo "$ip"; return 0; }
    done
    for ip in $(hostname -I 2>/dev/null); do
        [[ "$ip" == 127.* ]] && continue
        [[ "$ip" == 172.17.* ]] && continue
        echo "$ip"
        return 0
    done
    hostname -I 2>/dev/null | awk '{print $1}'
}

# Resolve target-specific config vars based on $TARGET env var.
# Backward-compat: TARGET=qwen3-4b (default) reproduces Phase 6 byte-identical behavior.
# Phase 7 adds llama3.1-8b. Adding a new target = add a case here + provide
# vendor/aurora/examples/<name>-external-with-draft/ + HF snapshot.
_resolve_target_config() {
    case "${TARGET:-qwen3-4b}" in
        qwen3-4b)
            TARGET_EXAMPLE_DIR_NAME="qwen3-4b-external-with-draft"
            TARGET_HF_SNAPSHOT_REL="models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c"
            TARGET_REQUIRED_FILES=(
                config.json
                tokenizer.json
                tokenizer_config.json
                model.safetensors.index.json
                model-00001-of-00003.safetensors
                model-00002-of-00003.safetensors
                model-00003-of-00003.safetensors
            )
            TARGET_EXPECTED_HEADS="20 4"
            ;;
        llama3.1-8b)
            TARGET_EXAMPLE_DIR_NAME="llama3.1-8b-external-with-draft"
            TARGET_HF_SNAPSHOT_REL="models--unsloth--Meta-Llama-3.1-8B-Instruct/snapshots/a2856192dd7c25b842431f39c179a6c2c2f627d1"
            TARGET_REQUIRED_FILES=(
                config.json
                tokenizer.json
                tokenizer_config.json
                model.safetensors.index.json
                model-00001-of-00004.safetensors
                model-00002-of-00004.safetensors
                model-00003-of-00004.safetensors
                model-00004-of-00004.safetensors
            )
            TARGET_EXPECTED_HEADS="32 8"
            ;;
        *)
            echo "FATAL: unknown TARGET=$TARGET (supported: qwen3-4b, llama3.1-8b)" >&2
            return 1
            ;;
    esac
    export TARGET="${TARGET:-qwen3-4b}"
    export TARGET_EXAMPLE_DIR_NAME TARGET_HF_SNAPSHOT_REL TARGET_EXPECTED_HEADS
}

_patch_aurora_runsh() {
    # Aurora's run.sh hardcodes 4 bash variables that we MUST be able to override
    # from outside, otherwise:
    #   * OUTPUT_DIR  →  SCRATCH_DRAFT_DIR points to vendor's outputs path while
    #                    the trainer (via OmegaConf override) writes to OUR
    #                    output_dir → run.sh waits forever for config.json,
    #                    times out → run dies in startup.
    #   * SGLANG_LOG  →  SGLang per-request log (level 2) goes to vendor's
    #                    running_logs/ instead of our results dir → parse_sglang_log
    #                    can't find it → live AL trace empty.
    # Plus the log-level switch we already had.
    #
    # Patches all four to use the `${VAR:-default}` form so env exports win.
    local src="$1" dst="$2"
    sed -e 's|^OUTPUT_DIR="\$ROOT_DIR/outputs/\([^"]*\)"|OUTPUT_DIR="${OUTPUT_DIR:-$ROOT_DIR/outputs/\1}"|' \
        -e 's|^LOG_DIR="\$ROOT_DIR/running_logs"|LOG_DIR="${LOG_DIR:-$ROOT_DIR/running_logs}"|' \
        -e 's|^LOG_FILE="\$LOG_DIR/\([^"]*\)_\${TIMESTAMP}.log"|LOG_FILE="${LOG_FILE:-$LOG_DIR/\1_${TIMESTAMP}.log}"|' \
        -e 's|^SGLANG_LOG="\$LOG_DIR/\([^"]*\)_\${TIMESTAMP}.log"|SGLANG_LOG="${SGLANG_LOG:-$LOG_DIR/\1_${TIMESTAMP}.log}"|' \
        -e 's/--log-requests-level 0/--log-requests-level 2/' \
        -e 's|ray start --head --num-gpus "$TOTAL_GPUS" --port "$RAY_PORT" --disable-usage-stats|ray start --head --num-gpus "$TOTAL_GPUS" --port "$RAY_PORT" --min-worker-port "$RAY_WORKER_MIN_PORT" --max-worker-port "$RAY_WORKER_MAX_PORT" --disable-usage-stats|' \
        "$src" > "$dst"
    python - "$dst" <<'PY'
import sys
from pathlib import Path
path = Path(sys.argv[1])
text = path.read_text()
lines = []
in_callback_wait_block = False
in_sglang_wait_block = False
callback_wait_rewrites = 0
sglang_wait_rewrites = 0
dist_init_injected = False
for line in text.splitlines():
    if line.startswith("export HF_HOME="):
        lines.append('export HF_HOME="${HF_HOME:-/scratch/shared/huggingface}"')
    elif line.startswith("export HF_DATASETS_CACHE="):
        lines.append('export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$ROOT_DIR/cache/hf_datasets}"')
    elif line.startswith("export TORCHINDUCTOR_CACHE_DIR="):
        lines.append('export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$ROOT_DIR/cache/compiled_kernels}"')
    elif line.startswith("export AURORA_LOG_LEVEL="):
        lines.append('export AURORA_LOG_LEVEL="${AURORA_LOG_LEVEL:-INFO}"')
    elif "Waiting for training callback server" in line:
        in_callback_wait_block = True
        in_sglang_wait_block = False
        lines.append(line)
    elif "Waiting for sglang server to be ready" in line:
        in_sglang_wait_block = True
        in_callback_wait_block = False
        lines.append(line)
    elif line.startswith("MAX_WAIT=") and in_callback_wait_block:
        lines.append('MAX_WAIT="${AURORA_CALLBACK_MAX_WAIT:-1800}"')
        callback_wait_rewrites += 1
        in_callback_wait_block = False
    elif line.startswith("MAX_WAIT=") and in_sglang_wait_block:
        lines.append('MAX_WAIT="${AURORA_SGLANG_MAX_WAIT:-900}"')
        sglang_wait_rewrites += 1
        in_sglang_wait_block = False
    elif line.startswith("LOCAL_IP="):
        lines.append('LOCAL_IP="${LOCAL_IP:-$(hostname -I)}"')
        lines.append('LOCAL_IP="${LOCAL_IP%% *}"')
    elif line.strip() == '--tp-size "$SGLANG_TP_SIZE" \\':
        lines.append(line)
        lines.append('    --dist-init-addr "${SGLANG_DIST_INIT_ADDR}" \\')
        dist_init_injected = True
    else:
        lines.append(line)
if callback_wait_rewrites != 1 or sglang_wait_rewrites != 1:
    raise SystemExit(
        f"timeout rewrite mismatch: callback={callback_wait_rewrites}, sglang={sglang_wait_rewrites}"
    )
if not dist_init_injected:
    raise SystemExit("dist-init-addr injection missed")
path.write_text("\n".join(lines) + "\n")
PY
    chmod +x "$dst"

    # Verify each patch landed (fail fast — silent regex misses are P0 footguns)
    local missing=0
    grep -q -- '${OUTPUT_DIR:-' "$dst" || { echo "FATAL: OUTPUT_DIR patch missed"  >&2; missing=1; }
    grep -q -- '${LOG_DIR:-'    "$dst" || { echo "FATAL: LOG_DIR patch missed"     >&2; missing=1; }
    grep -q -- '${LOG_FILE:-'   "$dst" || { echo "FATAL: LOG_FILE patch missed"    >&2; missing=1; }
    grep -q -- '${SGLANG_LOG:-' "$dst" || { echo "FATAL: SGLANG_LOG patch missed"  >&2; missing=1; }
    grep -q -- '${HF_HOME:-' "$dst" || { echo "FATAL: HF_HOME patch missed" >&2; missing=1; }
    grep -q -- '${HF_DATASETS_CACHE:-' "$dst" || { echo "FATAL: HF_DATASETS_CACHE patch missed" >&2; missing=1; }
    grep -q -- '${TORCHINDUCTOR_CACHE_DIR:-' "$dst" || { echo "FATAL: TORCHINDUCTOR_CACHE_DIR patch missed" >&2; missing=1; }
    grep -q -- '${AURORA_LOG_LEVEL:-' "$dst" || { echo "FATAL: AURORA_LOG_LEVEL patch missed" >&2; missing=1; }
    grep -q -- 'AURORA_CALLBACK_MAX_WAIT' "$dst" || { echo "FATAL: callback MAX_WAIT patch missed" >&2; missing=1; }
    grep -q -- 'AURORA_SGLANG_MAX_WAIT' "$dst" || { echo "FATAL: sglang MAX_WAIT patch missed" >&2; missing=1; }
    grep -q -- 'LOCAL_IP="${LOCAL_IP:-$(hostname -I)}"' "$dst" || { echo "FATAL: LOCAL_IP offline patch missed" >&2; missing=1; }
    grep -q -- '--min-worker-port "$RAY_WORKER_MIN_PORT"' "$dst" || { echo "FATAL: Ray worker port patch missed" >&2; missing=1; }
    grep -q -- '--dist-init-addr "${SGLANG_DIST_INIT_ADDR}"' "$dst" || { echo "FATAL: SGLang dist-init patch missed" >&2; missing=1; }
    grep -q -- '--log-requests-level 2' "$dst" \
                                       || { echo "FATAL: log-level patch missed"   >&2; missing=1; }
    [[ $missing -eq 0 ]]
}

# --- Main --------------------------------------------------------------------

run_aurora_core() {
    local repo_root="$1"

    # Resolve target-specific config (TARGET env var; default qwen3-4b for Phase 6 byte-compat)
    _resolve_target_config || return 1

    local exp_dir="$repo_root/experiments/Aurora-demo1"
    local vendor="$exp_dir/vendor/aurora"
    local example="$vendor/examples/$TARGET_EXAMPLE_DIR_NAME"
    local segments_dir="${AURORA_SEGMENTS_DIR:-$repo_root/cache/dataset/aurora_segments}"

    local run_tag="${RUN_NAME}_seed${SEED}"
    [[ "$MODE" == "smoke" ]] && run_tag="${RUN_NAME}_smoke_seed${SEED}_${SLURM_JOB_ID:-$$}"
    local out_dir="$exp_dir/checkpoints/${run_tag}"
    local results_dir="$exp_dir/results/${run_tag}"
    local log_file="$exp_dir/logs/aurora_${run_tag}_${SLURM_JOB_ID:-$$}.log"

    # --- Phase 7: optional RESUME mode ---
    # When RESUME_FROM_TIMELINE=1 AND traffic_timeline.csv exists with completed
    # rows (exit_code=0 in column 6), skip those segments and append-only to
    # existing artifacts — bypasses the idempotence guard / archive logic
    # entirely. Used by tools/auto_resubmit.sh to recover from SLURM walltime
    # / NODE_FAIL / preemption without throwing away done work.
    local resuming=0 resume_skip=0
    if [[ "${RESUME_FROM_TIMELINE:-0}" == "1" ]]; then
        resuming=1
        if [[ -f "$results_dir/traffic_timeline.csv" ]]; then
            resume_skip=$(awk -F, 'NR>1 && NF>=6 && $6==0 {c++} END {print c+0}' "$results_dir/traffic_timeline.csv")
        fi
        echo "[resume] RESUME_FROM_TIMELINE=1: $resume_skip completed segments found in $results_dir/traffic_timeline.csv" >&2
    fi

    # --- Idempotence guard: any prior artifact blocks rerun ---
    # CRITICAL: scratch_draft_model/ MUST be in this list. If a prior run died
    # AFTER trainer materialized the random-init scratch but BEFORE landing any
    # checkpoint, rerunning would silently REUSE that scratch as init — breaking
    # the "fresh random init from this seed" contract for every subsequent run.
    # Skipped entirely on RESUME (we want to keep existing checkpoints / scratch).
    if [[ "$resuming" -eq 0 ]]; then
    local stale_paths=()
    if [[ -d "$out_dir/checkpoints" ]] && [[ -n "$(ls -A "$out_dir/checkpoints" 2>/dev/null)" ]]; then
        stale_paths+=("$out_dir/checkpoints")
    fi
    if [[ -d "$out_dir/scratch_draft_model" ]] && [[ -n "$(ls -A "$out_dir/scratch_draft_model" 2>/dev/null)" ]]; then
        stale_paths+=("$out_dir/scratch_draft_model")
    fi
    [[ -f "$results_dir/run_meta.json" ]]         && stale_paths+=("$results_dir/run_meta.json")
    [[ -f "$results_dir/traffic_timeline.csv" ]]  && stale_paths+=("$results_dir/traffic_timeline.csv")
    [[ -f "$results_dir/sglang_log_path.txt" ]]   && stale_paths+=("$results_dir/sglang_log_path.txt")
    [[ -f "$log_file" ]]                          && stale_paths+=("$log_file")
    # NOTE: traffic_timeline_live.csv intentionally NOT in this list — it's a
    # monitoring artifact, always overwritten at start of every run.
    if [[ "${#stale_paths[@]}" -gt 0 ]]; then
        # Smart auto-FORCE: if the previous run was INCOMPLETE (segment count
        # in traffic_timeline.csv < expected number of segments), the partial
        # data is useless and almost certainly the user is just re-submitting
        # after a crash / timeout / scancel. Archive automatically without
        # making them remember the FORCE=1 flag. If the previous run was
        # COMPLETE (all expected segments + last segment exit=0), we still
        # require explicit FORCE=1 — that protects good data from accidental
        # overwrite.
        local _prev_complete=0
        local _prev_segs=0
        local _prev_expected=0
        local _prev_last_exit=""
        if [[ -f "$results_dir/traffic_timeline.csv" ]]; then
            _prev_segs=$(awk -F, 'NR > 1 && NF >= 6' "$results_dir/traffic_timeline.csv" | wc -l)
            _prev_expected=$(echo "$TRAFFIC_SEQ" | wc -w)
            _prev_last_exit=$(awk -F, 'NR > 1 && NF >= 6 {e=$6} END {print e}' "$results_dir/traffic_timeline.csv")
            if [[ "$_prev_segs" -ge "$_prev_expected" ]] \
               && [[ "${_prev_last_exit:-1}" -eq 0 ]]; then
                _prev_complete=1
            fi
        fi

        if [[ "${FORCE:-0}" != "1" ]]; then
            if [[ "$_prev_complete" -eq 1 ]]; then
                # Previous run is genuine completed data. Require explicit FORCE=1.
                echo "FATAL: previous run COMPLETED cleanly (timeline has $_prev_segs/$_prev_expected segments, last exit=$_prev_last_exit)." >&2
                echo "       Refusing to overwrite good data. Stale paths:" >&2
                printf '  %s\n' "${stale_paths[@]}" >&2
                echo "Options:" >&2
                echo "  - to keep old run, change RUN_NAME or seed, OR" >&2
                echo "  - to overwrite, resubmit with sbatch --export=ALL,FORCE=1 ..." >&2
                exit 1
            else
                # Previous run was incomplete (crash / timeout / scancel) —
                # auto-archive without forcing the operator to remember FORCE=1.
                echo "WARN: previous run was INCOMPLETE (timeline has $_prev_segs/$_prev_expected segments, last exit=${_prev_last_exit:-<none>})." >&2
                echo "      Auto-archiving partial artifacts (set FORCE=0 explicitly to disable this)." >&2
                FORCE=1
            fi
        fi

        local stamp
        stamp=$(date +%s)
        echo "WARN: FORCE=1 — archiving old artifacts:" >&2
        [[ -d "$out_dir" ]]      && mv "$out_dir"      "$out_dir.bak.$stamp"      && echo "  $out_dir → $out_dir.bak.$stamp" >&2
        [[ -d "$results_dir" ]]  && mv "$results_dir"  "$results_dir.bak.$stamp"  && echo "  $results_dir → $results_dir.bak.$stamp" >&2
        [[ -f "$log_file" ]]     && mv "$log_file"     "$log_file.bak.$stamp"     && echo "  $log_file → $log_file.bak.$stamp" >&2
    fi
    fi  # /resuming==0 (skip idempotence guard on resume)
    mkdir -p "$out_dir" "$results_dir"
    cd "$repo_root"

    # --- Live timeline / phase tracker --------------------------------------
    # Created BEFORE training launch so monitor commands (`tail -f $LIVE`) never
    # see "file not found" while startup is still in progress. Every milestone
    # appends a row, so a user just `tail -f`'s this file to see exactly where
    # the run is (or where it hung).
    local timeline_live="$results_dir/traffic_timeline_live.csv"
    if [[ "$resuming" -eq 0 ]] || [[ ! -f "$timeline_live" ]]; then
        : > "$timeline_live"
        echo "seg_idx,segment,jsonl,ts_unix,status,detail" > "$timeline_live"
    fi
    _emit_live_phase() {
        # Args: status (string), detail (string)
        # seg_idx=-1 means startup/teardown phase (not a traffic segment).
        local _ts; _ts=$(date +%s)
        echo "-1,_phase,_,${_ts},${1},${2}" >> "$timeline_live"
    }
    if [[ "$resuming" -eq 1 ]]; then
        _emit_live_phase "resume_begin" "host=$(hostname),resume_skip=$resume_skip,run_tag=$run_tag"
    else
        _emit_live_phase "startup_begin" "host=$(hostname),mode=$MODE,seed=$SEED,run_tag=$run_tag"
    fi

    # --- Conda + HF + inductor cache ---
    eval "$(/data/home/chuyi2024/miniconda3/bin/conda shell.bash hook)"
    conda activate aurora
    export CUDA_HOME=/usr/local/cuda-12.8
    export PATH=$CUDA_HOME/bin:$PATH
    export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
    export HF_HOME="/data/home/chuyi2024/.cache/huggingface"
    export HF_HUB_CACHE="$HF_HOME/hub"
    export TRANSFORMERS_CACHE="$HF_HOME/hub"
    export HF_DATASETS_CACHE="$repo_root/cache/hf_datasets"
    export HF_DATASETS_OFFLINE=1
    export HF_HUB_OFFLINE=1
    export TRANSFORMERS_OFFLINE=1
    local target_snapshot="$HF_HUB_CACHE/$TARGET_HF_SNAPSHOT_REL"
    local target_missing=0
    for rel in "${TARGET_REQUIRED_FILES[@]}"; do
        [[ -e "$target_snapshot/$rel" ]] || { echo "FATAL: local $TARGET snapshot missing $rel under $target_snapshot" >&2; target_missing=1; }
    done
    [[ $target_missing -eq 0 ]] || exit 1
    local host
    host=$(hostname)
    if [[ "$host" != gpu* ]]; then
        export HF_ENDPOINT=https://hf-mirror.com
    fi
    # Stable inductor cache across jobs — keyed by (mode, host, conda env), NOT
    # by SLURM_JOB_ID. Cold compile of Qwen3-4B + draft graphs costs several
    # minutes; reusing across jobs cuts that to seconds and significantly
    # shortens the callback-ready / sglang-ready wait windows.
    # Set via env to override (e.g. force a clean rebuild).
    export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$repo_root/cache/compiled_kernels/aurora_${MODE}_$(hostname -s)}"
    mkdir -p "$TORCHINDUCTOR_CACHE_DIR"

    # --- Sanity ---
    [[ -f "$example/run.sh" ]] || { echo "FATAL: $example/run.sh missing — run setup_aurora.sh"; exit 1; }
    [[ -f "$example/config.yaml" ]] || { echo "FATAL: $example/config.yaml missing — run setup_aurora.sh"; exit 1; }
    [[ -f "$example/draft_config.json" ]] || { echo "FATAL: $example/draft_config.json missing — run setup_aurora.sh"; exit 1; }
    local seg_paths=()
    for seg in $TRAFFIC_SEQ; do
        local p="$segments_dir/$seg.jsonl"
        [[ -f "$p" ]] || { echo "FATAL: traffic segment $p missing — run build_traffic_segments.py first"; exit 1; }
        seg_paths+=("$p")
    done
    [[ "${#seg_paths[@]}" -ge 1 ]] || { echo "FATAL: TRAFFIC_SEQ empty"; exit 1; }

    # Aurora trainer needs a non-empty `dataset.train_data_path` for offline-side
    # bootstrap dispatch (online callback feeds in parallel). We use a TINY
    # 1K-sample mixed seed (200 per domain from round1 head) — just enough for
    # trainer warmup. The online callback dominates within minutes.
    #
    # Why minimal (vs. e.g. 250K balanced): with a large bootstrap, Aurora's offline
    # dispatch contributes substantially to gradient updates throughout the run,
    # blurring the distinction between "online sequential learning" and
    # "offline shuffle pretraining". A 1K seed gives the trainer just enough
    # to start; everything beyond that is the online callback signal we want
    # to study.
    local bootstrap_seed="$repo_root/cache/dataset/aurora_bootstrap_seed_1k.jsonl"
    if [[ ! -f "$bootstrap_seed" ]]; then
        echo "FATAL: bootstrap seed jsonl not found: $bootstrap_seed" >&2
        echo "  Generated by tools/build_traffic_segments.py — run that first." >&2
        exit 1
    fi
    _emit_live_phase "sanity_done" "segments=${#seg_paths[@]},bootstrap=$(wc -l <"$bootstrap_seed" | tr -d ' ')"

    # --- Patch run.sh: log level 0 -> 2 (per-request accept_length) ---
    # Keep the patched script beside vendor run.sh so BASH_SOURCE-derived SCRIPT_DIR
    # still resolves config.yaml and draft_config.json in the Aurora example dir.
    local patched_runsh="$example/run_patched_${SLURM_JOB_ID:-$$}.sh"
    _patch_aurora_runsh "$example/run.sh" "$patched_runsh" \
        || { _emit_live_phase "fatal" "patch_runsh_failed"; echo "FATAL: log-level patch failed"; exit 1; }
    _emit_live_phase "patch_done" "patched=$patched_runsh"

    # --- Conservative default layout aligned with Aurora example ---
    # Training uses 2 GPUs in vendor run.sh by default; keep this for stability.
    # SGLANG defaults to one non-overlapping GPU unless caller overrides SGLANG_GPUS.
    export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
    export SGLANG_GPUS="${SGLANG_GPUS:-2}"
    if [[ -z "${SGLANG_TP_SIZE:-}" ]]; then
        IFS=',' read -ra _sg_arr <<< "$SGLANG_GPUS"
        export SGLANG_TP_SIZE="${#_sg_arr[@]}"
    fi

    # Port allocation: probe-and-claim near a JOB_ID-derived base
    local port_seed=$((${SLURM_JOB_ID:-$$} % 1000))
    export SGLANG_PORT=$(_pick_free_port $((30000 + port_seed * 10)))
    export CALLBACK_PORT=$(_pick_free_port $((18000 + port_seed * 10)))
    export MOONCAKE_GRPC_PORT=$(_pick_free_port $((50000 + port_seed * 10)))
    export MOONCAKE_META_PORT=$(_pick_free_port $((20000 + port_seed * 10)))
    export RAY_PORT=$(_pick_free_port $((25000 + port_seed * 10)))
    export LOCAL_IP="${LOCAL_IP:-$(_pick_node_ip)}"
    export SGLANG_DIST_INIT_HOST="${SGLANG_DIST_INIT_HOST:-$LOCAL_IP}"
    export SGLANG_DIST_INIT_ADDR="${SGLANG_DIST_INIT_HOST}:$(_pick_free_port $((42000 + port_seed * 10)))"
    export RAY_WORKER_PORT_SPAN="${RAY_WORKER_PORT_SPAN:-2000}"
    if ! [[ "$RAY_WORKER_PORT_SPAN" =~ ^[0-9]+$ ]] || [[ "$RAY_WORKER_PORT_SPAN" -lt 200 ]]; then
        echo "FATAL: RAY_WORKER_PORT_SPAN must be an integer >= 200 (got: $RAY_WORKER_PORT_SPAN)" >&2
        exit 1
    fi
    local ray_base=36000
    local ray_max_seed=$(( (65535 - ray_base + 1 - RAY_WORKER_PORT_SPAN) / RAY_WORKER_PORT_SPAN ))
    if [[ "$ray_max_seed" -lt 0 ]]; then
        echo "FATAL: RAY_WORKER_PORT_SPAN=$RAY_WORKER_PORT_SPAN too large for base=$ray_base within valid TCP range" >&2
        exit 1
    fi
    local ray_seed_slots=$((ray_max_seed + 1))
    local ray_worker_seed=$((port_seed % ray_seed_slots))
    local ray_worker_base=$((ray_base + ray_worker_seed * RAY_WORKER_PORT_SPAN))
    # Skip Ray's hardcoded dashboard_agent_http port 52365 if range includes it
    local _skip_attempts=0
    while [[ $ray_worker_base -le 52365 ]] && [[ $((ray_worker_base + RAY_WORKER_PORT_SPAN - 1)) -ge 52365 ]] && [[ $_skip_attempts -lt $ray_seed_slots ]]; do
        ray_worker_seed=$(( (ray_worker_seed + 1) % ray_seed_slots ))
        ray_worker_base=$((ray_base + ray_worker_seed * RAY_WORKER_PORT_SPAN))
        _skip_attempts=$((_skip_attempts + 1))
    done
    export RAY_WORKER_MIN_PORT=$(_pick_free_port_range "$ray_worker_base" "$RAY_WORKER_PORT_SPAN")
    if [[ -z "${RAY_WORKER_MIN_PORT:-}" ]]; then
        echo "FATAL: failed to allocate Ray worker port range (base=$ray_worker_base span=$RAY_WORKER_PORT_SPAN)" >&2
        exit 1
    fi
    export RAY_WORKER_MAX_PORT=$((RAY_WORKER_MIN_PORT + RAY_WORKER_PORT_SPAN - 1))
    _kill_port_owners "$SGLANG_PORT" "sglang"
    _kill_port_owners "$CALLBACK_PORT" "callback"
    _kill_port_owners "$RAY_PORT" "ray"
    _kill_port_owners "$MOONCAKE_GRPC_PORT" "mooncake grpc"
    _kill_port_owners "$MOONCAKE_META_PORT" "mooncake meta"
    _kill_port_owners "${SGLANG_DIST_INIT_ADDR##*:}" "sglang dist-init"
    _emit_live_phase "ports_allocated" \
        "sglang=${SGLANG_PORT},callback=${CALLBACK_PORT},ray=${RAY_PORT},dist=${SGLANG_DIST_INIT_ADDR},ray_workers=${RAY_WORKER_MIN_PORT}-${RAY_WORKER_MAX_PORT},local_ip=${LOCAL_IP}"

    # Scratch / random-init mode: do NOT export DRAFT_MODEL.
    # Aurora's run.sh sets DRAFT_MODEL=$OUTPUT_DIR/scratch_draft_model when env unset,
    # then waits for the trainer to materialize the random-init draft from
    # draft_config.json. Trajectory will start from AL≈1.0.
    unset DRAFT_MODEL
    export TARGET_MODEL="$target_snapshot"
    export AURORA_LOG_LEVEL=DEBUG
    export AURORA_CALLBACK_MAX_WAIT="${AURORA_CALLBACK_MAX_WAIT:-1800}"
    export AURORA_SGLANG_MAX_WAIT="${AURORA_SGLANG_MAX_WAIT:-900}"

    # CRITICAL exports (depend on the patched run.sh accepting these via ${VAR:-default}):
    #   OUTPUT_DIR  — must equal Aurora trainer's output_dir override, otherwise
    #                 SCRATCH_DRAFT_DIR (in run.sh) and trainer's actual scratch
    #                 write path diverge → run.sh times out waiting for config.json.
    #   SGLANG_LOG  — SGLang per-request log (level 2) location. parse_sglang_log
    #                 reads THIS, not the wrapper stdout.
    #   LOG_DIR     — keep run.sh's auxiliary log files inside our exp/logs tree.
    export OUTPUT_DIR="$out_dir"
    export LOG_DIR="$exp_dir/logs"
    # Deterministic trainer-log path keyed on run_tag (instead of the patched
    # run.sh's default ${TIMESTAMP} which is opaque to analysis tooling). The
    # patched run.sh honors LOG_FILE via its `${LOG_FILE:-...}` default — see
    # the sed command at the top of this script.
    export LOG_FILE="$LOG_DIR/aurora_${run_tag}_trainer.log"
    export SGLANG_LOG="$results_dir/sglang.log"
    # Persist log paths so analysis can find them without scraping or globbing.
    echo "$SGLANG_LOG" > "$results_dir/sglang_log_path.txt"
    echo "$LOG_FILE"   > "$results_dir/trainer_log_path.txt"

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
        --sglang-log "$SGLANG_LOG" \
        --extra "traffic_sequence=$TRAFFIC_SEQ" \
        --extra "per_segment=$PER_SEGMENT" \
        --out "$results_dir/run_meta.json"

    # --- OmegaConf overrides for Aurora trainer ---
    # save_interval default 500 (full → ~50 snapshots in 240K req) or 100
    # (smoke → ~10 snapshots in 5–10K). Env override SAVE_INTERVAL wins —
    # Phase 4 PER_SEGMENT=1000 needs save_interval=20 to keep ~6 ckpts/segment.
    local save_interval
    if [[ -n "${SAVE_INTERVAL:-}" ]]; then
        save_interval="$SAVE_INTERVAL"
    elif [[ "$MODE" == "smoke" ]]; then
        save_interval=100
    else
        save_interval=500
    fi
    local overrides=(
        "output_dir=$out_dir"
        "cache_dir=$repo_root/cache"
        "model.target_model_path=$target_snapshot"
        "model_download_dir=$HF_HUB_CACHE"
        "dataset.train_data_path=$bootstrap_seed"     # 5-domain shuffled, balanced bootstrap
        "training.seed=$SEED"
        "training.save_interval=$save_interval"
        "decode.speculative_num_steps=5"
        "decode.speculative_eagle_topk=1"
        "decode.speculative_num_draft_tokens=6"
    )

    if [[ -n "${AURORA_EXTRA_OVERRIDES:-}" ]]; then
        read -r -a _extra <<< "$AURORA_EXTRA_OVERRIDES"
        overrides+=( "${_extra[@]}" )
    fi

    echo "=============================================="
    echo "Aurora sequential run: $run_tag"
    echo "  host:           $host"
    echo "  init mode:      RANDOM (Aurora scratch, AL starts at 1.0)"
    echo "  output dir:     $out_dir"
    echo "  results dir:    $results_dir"
    echo "  log file:       $log_file"
    echo "  sglang port:    $SGLANG_PORT  callback=$CALLBACK_PORT  mooncake=$MOONCAKE_GRPC_PORT  ray=$RAY_PORT"
    echo "  sglang dist:    $SGLANG_DIST_INIT_ADDR"
    echo "  ray workers:    ${RAY_WORKER_MIN_PORT}-${RAY_WORKER_MAX_PORT}"
    echo "  mode:           $MODE  seed=$SEED  save_interval=$save_interval"
    echo "  wait timeouts:  callback=${AURORA_CALLBACK_MAX_WAIT}s  sglang=${AURORA_SGLANG_MAX_WAIT}s"
    echo "  inductor cache: $TORCHINDUCTOR_CACHE_DIR"
    echo "  traffic seq:    $TRAFFIC_SEQ"
    echo "  per segment:    $PER_SEGMENT requests"
    echo "  patched run.sh: $patched_runsh (log-level 2)"
    echo "=============================================="

    # --- Trap-based cleanup ---
    local training_pid="" reqs_pid="" watchdog_pid=""
    _dump_startup_diagnostics() {
        echo "==== startup diagnostics (sglang/callback) ====" >&2
        echo "[diag] host=$(hostname) time=$(date -Iseconds)" >&2
        echo "[diag] training_pid=${training_pid:-<none>}" >&2
        if [[ -n "${training_pid:-}" ]]; then
            ps -fp "$training_pid" >&2 || true
        fi
        echo "[diag] health endpoints:" >&2
        curl -sv --max-time 3 "http://localhost:${SGLANG_PORT}/health" >/dev/null 2>&1 || true
        curl -sv --max-time 3 "http://localhost:${CALLBACK_PORT}/health" >/dev/null 2>&1 || true
        echo "[diag] log tail: $log_file" >&2
        tail -n 120 "$log_file" >&2 || true
        local ray_session="/tmp/ray/session_latest/logs"
        if [[ -d "$ray_session" ]]; then
            echo "[diag] ray error tails from $ray_session" >&2
            find "$ray_session" -maxdepth 1 -type f \( -name "*.err" -o -name "*.out" \) \
                | sort | tail -n 8 | while read -r f; do
                    echo "--- $f (tail -n 40) ---" >&2
                    tail -n 40 "$f" >&2 || true
                done
        fi
        echo "==== end diagnostics ====" >&2
    }
    _aurora_cleanup() {
        echo "[cleanup] killing aurora subprocesses" >&2
        [[ -n "${patched_runsh:-}" ]] && rm -f "$patched_runsh"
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
    local launch_attempt=1
    local max_launch_attempts="${AURORA_SGLANG_START_RETRIES:-3}"
    local sglang_ready=0
    # Heartbeat cadence: emit a phase row + a stderr line every N seconds while
    # waiting for SGLang health. Bumping this beyond 60 makes monitoring laggy;
    # below 30 spams the live timeline.
    local _hb_interval="${AURORA_STARTUP_HEARTBEAT_SEC:-60}"
    while [[ "$launch_attempt" -le "$max_launch_attempts" ]]; do
        echo "[startup] launch attempt ${launch_attempt}/${max_launch_attempts} (sglang_port=${SGLANG_PORT})"
        _emit_live_phase "launch_attempt" \
            "n=${launch_attempt}/${max_launch_attempts},sglang_port=${SGLANG_PORT},dist=${SGLANG_DIST_INIT_ADDR}"
        : > "$SGLANG_LOG"
        bash "$patched_runsh" "${overrides[@]}" > "$log_file" 2>&1 &
        training_pid=$!
        echo "Aurora training PID: $training_pid"
        _emit_live_phase "trainer_launched" "training_pid=${training_pid},log=${log_file}"

        local waited=0
        local bind_conflict=0
        local _last_hb=0
        local _last_callback_seen=0
        while ! curl -s "http://localhost:${SGLANG_PORT}/health" > /dev/null 2>&1; do
            sleep 5
            waited=$((waited + 5))
            # one-shot phase markers: callback up + scratch draft seen
            if [[ "$_last_callback_seen" -eq 0 ]] && \
                curl -s "http://localhost:${CALLBACK_PORT}/health" > /dev/null 2>&1; then
                _emit_live_phase "callback_ready" "waited=${waited}s"
                _last_callback_seen=1
            fi
            if [[ "$_last_callback_seen" -eq 1 ]] \
                && [[ -f "$out_dir/scratch_draft_model/config.json" ]]; then
                # idempotent: only emit once
                if ! grep -q "scratch_draft_ready" "$timeline_live" 2>/dev/null; then
                    _emit_live_phase "scratch_draft_ready" "path=$out_dir/scratch_draft_model"
                fi
            fi
            # Periodic heartbeat: keeps `tail -f` informative even when nothing
            # is changing in the trainer log (e.g. silent torch.compile burn-in).
            if (( waited - _last_hb >= _hb_interval )); then
                _last_hb=$waited
                local _alive=0
                kill -0 "$training_pid" 2>/dev/null && _alive=1
                local _cb=0
                curl -s "http://localhost:${CALLBACK_PORT}/health" > /dev/null 2>&1 && _cb=1
                _emit_live_phase "heartbeat" \
                    "waited=${waited}s/max=${AURORA_SGLANG_MAX_WAIT}s,training_alive=${_alive},callback=${_cb}"
                echo "[startup ${waited}s/${AURORA_SGLANG_MAX_WAIT}s] training_alive=${_alive} callback=${_cb} sglang=0" >&2
            fi
            if [[ -f "$SGLANG_LOG" ]] && grep -q "address already in use" "$SGLANG_LOG"; then
                bind_conflict=1
                echo "WARN: detected sglang bind conflict on port ${SGLANG_PORT}" >&2
                _emit_live_phase "bind_conflict" "sglang_port=${SGLANG_PORT}"
                _dump_startup_diagnostics
                break
            fi
            if [[ $waited -ge "$AURORA_SGLANG_MAX_WAIT" ]]; then
                echo "FATAL: sglang not healthy after ${AURORA_SGLANG_MAX_WAIT}s" >&2
                _emit_live_phase "fatal" "sglang_timeout=${AURORA_SGLANG_MAX_WAIT}s"
                _dump_startup_diagnostics
                exit 1
            fi
            if ! kill -0 "$training_pid" 2>/dev/null; then
                echo "FATAL: training died early" >&2
                _emit_live_phase "fatal" "training_died_during_startup,waited=${waited}s"
                _dump_startup_diagnostics
                exit 1
            fi
        done

        if [[ "$bind_conflict" -eq 1 ]]; then
            kill -TERM "$training_pid" 2>/dev/null || true
            sleep 2
            kill -KILL "$training_pid" 2>/dev/null || true
            if [[ "$launch_attempt" -ge "$max_launch_attempts" ]]; then
                echo "FATAL: sglang bind conflict persisted after ${max_launch_attempts} attempts" >&2
                _emit_live_phase "fatal" "sglang_bind_conflict_persisted,attempts=${max_launch_attempts}"
                exit 1
            fi
            export SGLANG_PORT=$(_pick_free_port $((SGLANG_PORT + 1)))
            _kill_port_owners "$SGLANG_PORT" "sglang(retry)"
            local _dist_host="${SGLANG_DIST_INIT_HOST:-${SGLANG_DIST_INIT_ADDR%%:*}}"
            local _dist_next=$(_pick_free_port $(( ${SGLANG_DIST_INIT_ADDR##*:} + 1 )))
            export SGLANG_DIST_INIT_ADDR="${_dist_host}:${_dist_next}"
            _kill_port_owners "${SGLANG_DIST_INIT_ADDR##*:}" "sglang dist-init(retry)"
            _emit_live_phase "retry_rotated_ports" \
                "new_sglang_port=${SGLANG_PORT},new_dist=${SGLANG_DIST_INIT_ADDR}"
            launch_attempt=$((launch_attempt + 1))
            continue
        fi

        sglang_ready=1
        echo "sglang ready after ${waited}s; starting watchdog and traffic sequencer"
        _emit_live_phase "sglang_ready" "waited=${waited}s,attempt=${launch_attempt}"
        break
    done
    [[ "$sglang_ready" -eq 1 ]] || { echo "FATAL: failed to bring up sglang"; exit 1; }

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
    # NOTE: $timeline_live was already initialized at the top of run_aurora_core
    # so monitoring works during startup. Do NOT recreate it here — that would
    # erase startup phase rows and confuse `tail -f`.
    local timeline_file="$results_dir/traffic_timeline.csv"
    if [[ "$resuming" -eq 0 ]] || [[ ! -f "$timeline_file" ]]; then
        echo "seg_idx,segment,jsonl,start_unix,end_unix,exit_code,n_samples" > "$timeline_file"
    fi
    _emit_live_phase "traffic_loop_begin" "n_segments=$(echo "$TRAFFIC_SEQ" | wc -w),per_segment=${PER_SEGMENT},resume_skip=${resume_skip}"

    # We're under `set -euo pipefail`. To capture send_requests' exit code while
    # ALWAYS writing the timeline row (even on failure), wrap in if/then/else.
    # On RESUME, the loop fast-forwards past the first $resume_skip segments
    # (those are already exit_code=0 in $timeline_file).
    for seg in $TRAFFIC_SEQ; do
        if [[ "$seg_idx" -lt "$resume_skip" ]]; then
            echo "[resume] skipping seg $seg_idx ($seg) — already done"
            seg_idx=$((seg_idx + 1))
            continue
        fi
        local seg_path="$segments_dir/${seg}.jsonl"
        local seg_safe="${seg//\//_}"
        local start_ts=$(date +%s)
        echo "[traffic] segment ${seg_idx}: $seg → $seg_path"
        export DATASET="$seg_path"

        local seg_lines
        seg_lines=$(wc -l < "$seg_path")
        # Phase 8 backward-compat: AURORA_ALLOW_SHORT_SEGS=1 lets replay
        # segments (smaller than PER_SEGMENT) pass the guard. Default 0
        # preserves Phase 6/7 strict behavior (any short seg is a config bug).
        local seg_num_samples="$PER_SEGMENT"
        if [[ "$seg_lines" -lt "$PER_SEGMENT" ]]; then
            if [[ "${AURORA_ALLOW_SHORT_SEGS:-0}" == "1" ]]; then
                echo "[short-seg] $seg has $seg_lines reqs (< PER_SEGMENT=$PER_SEGMENT); sending all $seg_lines"
                seg_num_samples="$seg_lines"
            else
                echo "FATAL: traffic segment $seg_path has only $seg_lines lines; PER_SEGMENT=$PER_SEGMENT would truncate or under-send. Set AURORA_ALLOW_SHORT_SEGS=1 to opt in to variable-size segments (Phase 8 replay)." >&2
                exit 1
            fi
        fi
        # Override per-segment NUM_SAMPLES so send_requests sends the right count
        # for short replay segments without affecting subsequent base segments.
        export NUM_SAMPLES="$seg_num_samples"
        echo "${seg_idx},${seg},${seg_path},${start_ts},start,log=${seg_log_dir}/seg${seg_idx}_${seg_safe}.log" >> "$timeline_live"

        local seg_exit=0
        # Default 14400s = 4h. Big enough for full PER_SEG=24K segments
        # which run ~57 min @ 7 reqs/s (sequential / phase6 full ≈ 240K req
        # in 9-10h ⇒ 24K req in ~57 min ⇒ default 1800s would be a
        # guaranteed timeout). Smoke segments take ~5 min so 4h is harmless
        # overkill there. Override via env if a specific PER_SEGMENT pace is
        # known to be slower (e.g. Phase 4 had AURORA_SEGMENT_TIMEOUT_SEC=14400
        # baked into the sbatch --export command for this same reason; the
        # default is now baked in so future run scripts don't have to remember).
        local seg_timeout="${AURORA_SEGMENT_TIMEOUT_SEC:-14400}"
        if command -v timeout >/dev/null 2>&1; then
            if timeout "${seg_timeout}" bash "$example/send_requests.sh" > "$seg_log_dir/seg${seg_idx}_${seg_safe}.log" 2>&1; then
                seg_exit=0
            else
                seg_exit=$?
            fi
        else
            if bash "$example/send_requests.sh" > "$seg_log_dir/seg${seg_idx}_${seg_safe}.log" 2>&1; then
                seg_exit=0
            else
                seg_exit=$?
            fi
        fi
        local end_ts=$(date +%s)

        # Always write the timeline row, even on failure (so downstream analysis
        # can see exactly where the run died).
        # n_samples = actual reqs sent (= seg_num_samples, which equals
        # PER_SEGMENT for normal segs but seg_lines for AURORA_ALLOW_SHORT_SEGS=1
        # short replay segs). Phase 8 §11 needs accurate n_samples for replay
        # budget tracking.
        echo "${seg_idx},${seg},${seg_path},${start_ts},${end_ts},${seg_exit},${seg_num_samples}" \
            >> "$timeline_file"
        echo "${seg_idx},${seg},${seg_path},${end_ts},done,exit=${seg_exit}" >> "$timeline_live"
        echo "[traffic] segment ${seg_idx} done: exit=${seg_exit}, dt=$((end_ts - start_ts))s"

        if [[ $seg_exit -ne 0 ]]; then
            echo "FATAL: send_requests.sh failed on segment $seg_idx (exit=$seg_exit); aborting run" >&2
            _emit_live_phase "fatal" "send_requests_failed,seg_idx=${seg_idx},seg=${seg},exit=${seg_exit}"
            exit "$seg_exit"
        fi

        # Liveness check: training process still alive?
        if ! kill -0 "$training_pid" 2>/dev/null; then
            echo "FATAL: training process died during segment $seg_idx" >&2
            _emit_live_phase "fatal" "training_died_during_segment,seg_idx=${seg_idx},seg=${seg}"
            exit 1
        fi

        seg_idx=$((seg_idx + 1))
    done

    echo "[traffic] all $seg_idx segments done; signaling trainer to drain and exit"
    _emit_live_phase "draining" "n_segments_done=${seg_idx},sleep_before_term=60s"

    # All segments done. Let trainer flush its final snapshot, then SIGTERM if
    # still running. Capture the trainer's actual exit code (don't swallow with
    # `|| true` — silent failures are P0 footguns).
    sleep 60
    local trainer_exit=0
    # CAUTION: under `set -euo pipefail`, a bare `wait $pid` returning non-zero
    # (e.g. 143 from SIGTERM) trips errexit BEFORE we can capture $? with
    # `trainer_exit=$?`. Wrap in if/then/else so errexit ignores the non-zero
    # branch and we still get the code.
    if kill -0 "$training_pid" 2>/dev/null; then
        echo "[shutdown] sending SIGTERM to trainer"
        kill -TERM "$training_pid" 2>/dev/null || true
        if wait "$training_pid"; then
            trainer_exit=0
        else
            trainer_exit=$?
        fi
    else
        # Already exited on its own; idempotent wait to recover code.
        if wait "$training_pid" 2>/dev/null; then
            trainer_exit=0
        else
            trainer_exit=$?
        fi
    fi

    trap - EXIT INT TERM
    _aurora_cleanup

    echo "Aurora sequential run $run_tag finished (trainer exit code: $trainer_exit)"
    echo "Timeline: $timeline_file"

    # Auto-extract per-step acc_len trace into a stable path that analysis
    # scripts (al_segment_bins.py, plot_AL_vs_requests.py, compare_runs.py)
    # consume directly. KEEP the timestamp prefix from each line — downstream
    # parsers use it for per-step → segment mapping. (No `-o` flag.)
    if [[ -f "$LOG_FILE" ]]; then
        local acc_tsv="$results_dir/acc_len_per_step.tsv"
        # `set -o pipefail` makes a 0-match grep fail the pipeline — guard with
        # `|| true` so a no-match run still produces (an empty) tsv and a warning.
        grep -E 'acc=[0-9.]+, acc_len=[0-9.]+' "$LOG_FILE" | nl > "$acc_tsv" || true
        local n_acc
        n_acc=$(wc -l < "$acc_tsv" 2>/dev/null || echo 0)
        if [[ "$n_acc" -gt 0 ]]; then
            echo "[cleanup] extracted $n_acc acc_len rows → $acc_tsv"
        else
            echo "[cleanup] WARN: no acc_len lines matched in $LOG_FILE" >&2
        fi
    else
        echo "[cleanup] WARN: trainer LOG_FILE=$LOG_FILE not found; skipping acc_len extraction" >&2
    fi

    _emit_live_phase "trainer_exit" "exit_code=${trainer_exit}"

    # SIGTERM-induced exit codes 143 (128+15) is "expected" given we sent it.
    # Treat as success; everything else is a real failure.
    if [[ $trainer_exit -ne 0 && $trainer_exit -ne 143 ]]; then
        echo "FATAL: trainer exited abnormally (code $trainer_exit); failing job" >&2
        _emit_live_phase "fatal" "trainer_abnormal_exit=${trainer_exit}"
        return "$trainer_exit"
    fi
    _emit_live_phase "run_done" "exit_code=${trainer_exit}"
    return 0
}
