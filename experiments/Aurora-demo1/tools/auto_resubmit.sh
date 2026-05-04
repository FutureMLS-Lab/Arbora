#!/bin/bash
# Phase 7: SLURM auto-resubmit wrapper.
#
# Submits an Aurora sbatch script and watches its lifecycle. If the job dies
# from a non-COMPLETED terminal state (TIMEOUT, NODE_FAIL, OUT_OF_MEMORY,
# CANCELLED, FAILED), automatically resubmits with RESUME_FROM_TIMELINE=1 so
# the next run picks up after the last completed segment instead of starting
# from scratch. Caps total attempts at MAX_RESUBMITS (default 3) to prevent
# runaway loops.
#
# Designed to be invoked via nohup so it survives SSH disconnects:
#   nohup bash experiments/Aurora-demo1/tools/auto_resubmit.sh \
#       experiments/Aurora-demo1/run_phase7_llama_4round.sh full 42 \
#       > /tmp/auto_resubmit_phase7_llama_4round.log 2>&1 &
#   disown
#
# To pass extra --export env vars (e.g. PER_SEGMENT, RUN_NAME), prepend them
# as KEY=VAL CLI args (anything matching the X=Y pattern is collected into
# the SLURM --export comma list):
#   bash auto_resubmit.sh script.sh full 42 PER_SEGMENT=24000 RUN_NAME=foo
#
# IMPORTANT: this script ONLY submits jobs and watches sacct. It NEVER edits
# files, code, or training state. The RESUME_FROM_TIMELINE=1 mechanism in
# _run_aurora_core.sh handles "skip done segments" deterministically by
# reading traffic_timeline.csv exit codes. So worst-case resubmit re-runs
# the segment that was mid-flight at kill time (idempotent, since send_requests
# truncates output to PER_SEGMENT and the trainer overwrites checkpoints by
# step number).

set -euo pipefail

if [[ $# -lt 3 ]]; then
    echo "Usage: $0 <SBATCH_SCRIPT> <MODE> <SEED> [KEY=VAL ...]" >&2
    exit 2
fi

SBATCH_SCRIPT="$1"
MODE="$2"
SEED="$3"
shift 3

# Collect extra KEY=VAL env vars to pass via --export.
EXTRA_EXPORT=()
for arg in "$@"; do
    if [[ "$arg" =~ ^[A-Za-z_][A-Za-z0-9_]*=.*$ ]]; then
        EXTRA_EXPORT+=("$arg")
    else
        echo "WARN: ignoring non-KEY=VAL arg '$arg'" >&2
    fi
done

MAX_RESUBMITS="${MAX_RESUBMITS:-3}"
POLL_INTERVAL="${POLL_INTERVAL:-300}"  # seconds between sacct polls (5min default)
LOG_PREFIX="[auto_resubmit $(basename "$SBATCH_SCRIPT" .sh)/$MODE/seed${SEED}]"

build_export_str() {
    # Build --export=ALL,KEY1=V1,KEY2=V2,...
    local out="ALL"
    for kv in "${EXTRA_EXPORT[@]}"; do
        out="$out,$kv"
    done
    if [[ "${1:-0}" == "1" ]]; then
        out="$out,RESUME_FROM_TIMELINE=1"
    fi
    echo "$out"
}

attempt=1
while [[ $attempt -le $MAX_RESUBMITS ]]; do
    is_resume=0
    [[ $attempt -gt 1 ]] && is_resume=1
    export_str=$(build_export_str $is_resume)

    echo "$LOG_PREFIX attempt $attempt/$MAX_RESUBMITS — submitting with --export=$export_str"
    if [[ $is_resume -eq 1 ]]; then
        echo "$LOG_PREFIX     (RESUME mode: will skip segments with exit_code=0 in traffic_timeline.csv)"
    fi

    job_id=$(sbatch --parsable --export="$export_str" "$SBATCH_SCRIPT" "$MODE" "$SEED")
    if [[ -z "$job_id" ]]; then
        echo "$LOG_PREFIX ERROR: sbatch returned empty job id" >&2
        exit 1
    fi
    echo "$LOG_PREFIX submitted job_id=$job_id at $(date -Iseconds)"

    # Poll sacct until terminal state.
    while true; do
        sleep "$POLL_INTERVAL"
        # sacct may return e.g. "RUNNING\nCOMPLETED" if there are multiple
        # batch sub-steps; pick the canonical job state from the first row.
        state=$(sacct -j "$job_id" -X -n -o State 2>/dev/null | head -1 | tr -d '[:space:]' | sed 's/+$//')
        if [[ -z "$state" ]]; then
            # sacct doesn't yet see the job (very fresh submit); keep waiting.
            continue
        fi
        case "$state" in
            COMPLETED)
                echo "$LOG_PREFIX job $job_id state=COMPLETED at $(date -Iseconds)"
                exit 0
                ;;
            FAILED|TIMEOUT|CANCELLED|NODE_FAIL|OUT_OF_MEMORY|PREEMPTED|BOOT_FAIL)
                echo "$LOG_PREFIX job $job_id terminal state=$state at $(date -Iseconds) — will resubmit with RESUME"
                break
                ;;
            PENDING|RUNNING|COMPLETING|REQUEUED|SUSPENDED|RESIZING)
                # Still in progress; quietly continue polling.
                continue
                ;;
            *)
                # Unknown state — log it but keep polling rather than giving up.
                echo "$LOG_PREFIX job $job_id unknown state=$state — continuing to poll"
                continue
                ;;
        esac
    done

    attempt=$((attempt + 1))
done

echo "$LOG_PREFIX exhausted MAX_RESUBMITS=$MAX_RESUBMITS — manual intervention required" >&2
exit 1
