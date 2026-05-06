#!/usr/bin/env python3
"""Phase 7 multi-run health-check polling tool (read-only, JSON output).

Designed to be invoked by the autonomous Phase 7 polling loop (Claude in a
new session, calling via SSH). Combines:

  - SLURM state (squeue + sacct) for one or more job IDs
  - traffic_timeline.csv segment progress per run_tag
  - tail of trainer log for error grep

Emits a compact JSON document so callers can parse without scraping text.

Usage:
  # By job id(s):
  python tools/monitor_phase7.py --job-ids 84833,84834

  # By run_tag(s) (auto-discovers latest job id from squeue / sacct):
  python tools/monitor_phase7.py --run-tags phase7_llama_sequential_seed42,phase7_llama_codetwice_seed42

  # By auto-discovery of all phase7_* runs:
  python tools/monitor_phase7.py --auto

Exit codes:
  0 — at least one run is COMPLETED or RUNNING healthily
  1 — at least one run in alert state (FAILED / TIMEOUT / hung)
  2 — bad CLI / no runs found

This tool ONLY reads files and runs squeue/sacct. It NEVER touches training,
checkpoints, or job state.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

# Resolve repo root from this file's location.
REPO_ROOT = Path(__file__).resolve().parents[3]
RESULTS_DIR = REPO_ROOT / "experiments" / "Aurora-demo1" / "results"
LOGS_DIR = REPO_ROOT / "experiments" / "Aurora-demo1" / "logs"

# Known fatal patterns to grep in trainer log tails. Anything in this list
# escalates the run to ALERT state regardless of SLURM state.
ERROR_PATTERNS = [
    (r"CUDA out of memory", "oom"),
    (r"AssertionError", "assertion"),
    (r"RuntimeError: NCCL", "nccl_error"),
    (r"address already in use", "sglang_bind_conflict"),
    (r"FATAL:", "explicit_fatal"),
    (r"Traceback \(most recent call last\)", "python_traceback"),
]


def run_cmd(cmd: list[str], timeout: int = 30) -> tuple[int, str, str]:
    """Run a shell command, return (exit_code, stdout, stderr)."""
    try:
        p = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, check=False
        )
        return p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired:
        return 124, "", f"timeout after {timeout}s"
    except FileNotFoundError as e:
        return 127, "", str(e)


def slurm_state(job_id: str) -> dict[str, Any]:
    """Query squeue first (live), fall back to sacct (history)."""
    rc, out, _ = run_cmd(
        ["squeue", "-j", job_id, "-h", "-o", "%T|%M|%N|%R", "--noheader"]
    )
    if rc == 0 and out.strip():
        parts = out.strip().split("|")
        return {
            "source": "squeue",
            "state": parts[0] if len(parts) > 0 else "UNKNOWN",
            "elapsed": parts[1] if len(parts) > 1 else "",
            "node": parts[2] if len(parts) > 2 else "",
            "reason": parts[3] if len(parts) > 3 else "",
        }
    rc, out, _ = run_cmd(
        ["sacct", "-j", job_id, "-X", "-n", "-o", "State,Elapsed,NodeList"]
    )
    if rc == 0 and out.strip():
        line = out.strip().splitlines()[0]
        parts = line.split()
        return {
            "source": "sacct",
            "state": parts[0].rstrip("+") if len(parts) > 0 else "UNKNOWN",
            "elapsed": parts[1] if len(parts) > 1 else "",
            "node": parts[2] if len(parts) > 2 else "",
            "reason": "",
        }
    return {
        "source": "none",
        "state": "NOT_FOUND",
        "elapsed": "",
        "node": "",
        "reason": "",
    }


def auto_discover_run_tags() -> list[str]:
    """Find directories under results/ matching phase7_* pattern."""
    if not RESULTS_DIR.exists():
        return []
    return sorted(
        [
            d.name
            for d in RESULTS_DIR.iterdir()
            if d.is_dir() and d.name.startswith("phase7_")
        ]
    )


def find_job_id_for_run_tag(run_tag: str) -> str | None:
    """Try to locate the in-flight job id for a given run_tag from squeue."""
    rc, out, _ = run_cmd(
        [
            "squeue",
            "-u",
            os.environ.get("USER", "chuyi2024"),
            "-h",
            "-o",
            "%i|%j",
            "--noheader",
        ]
    )
    if rc != 0:
        return None
    for line in out.strip().splitlines():
        parts = line.split("|")
        if len(parts) < 2:
            continue
        # We can't perfectly map sbatch job_name → run_tag (job names truncate),
        # but we can substring-match common keywords.
        job_id, job_name = parts[0], parts[1]
        for keyword in run_tag.split("_"):
            if len(keyword) >= 4 and keyword in job_name:
                return job_id
    return None


def parse_timeline(run_tag: str) -> dict[str, Any]:
    """Read results/<run_tag>/traffic_timeline.csv segment progress."""
    timeline_csv = RESULTS_DIR / run_tag / "traffic_timeline.csv"
    if not timeline_csv.exists():
        return {
            "timeline_exists": False,
            "segments_done": 0,
            "segments_total": 0,
            "last_exit_code": None,
            "last_segment": None,
        }

    rows: list[dict[str, str]] = []
    with timeline_csv.open() as f:
        reader = csv.DictReader(f)
        for r in reader:
            if not r.get("seg_idx"):
                continue
            rows.append(r)

    if not rows:
        return {
            "timeline_exists": True,
            "segments_done": 0,
            "segments_total": 0,
            "last_exit_code": None,
            "last_segment": None,
        }

    completed = [r for r in rows if str(r.get("exit_code", "")).strip() == "0"]
    last = rows[-1]
    return {
        "timeline_exists": True,
        "segments_done": len(completed),
        "segments_total": len(rows),
        "last_exit_code": last.get("exit_code", "") or None,
        "last_segment": last.get("segment", "") or None,
        "last_start_unix": last.get("start_unix", "") or None,
        "last_end_unix": last.get("end_unix", "") or None,
    }


def grep_recent_errors(run_tag: str, lines: int = 200) -> list[dict[str, str]]:
    """Tail the most recent aurora_<run_tag>_<jobid>.log and grep for error patterns."""
    if not LOGS_DIR.exists():
        return []
    log_files = sorted(
        LOGS_DIR.glob(f"aurora_{run_tag}_*.log"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not log_files:
        return []
    latest = log_files[0]
    rc, out, _ = run_cmd(["tail", "-n", str(lines), str(latest)])
    if rc != 0:
        return []
    findings: list[dict[str, str]] = []
    for pat, label in ERROR_PATTERNS:
        m = re.search(pat, out)
        if m:
            findings.append(
                {
                    "label": label,
                    "pattern": pat,
                    "snippet": out[max(0, m.start() - 60) : m.end() + 60].strip(),
                    "log_file": str(latest.name),
                }
            )
    return findings


def status_for_run(run_tag: str, job_id: str | None) -> dict[str, Any]:
    """Compose full status entry for one run."""
    if job_id is None:
        job_id = find_job_id_for_run_tag(run_tag) or ""
    slurm = slurm_state(job_id) if job_id else {"state": "NO_JOB_ID"}
    timeline = parse_timeline(run_tag)
    errors = grep_recent_errors(run_tag)

    # Classify alert state.
    alert = False
    alert_reason = ""
    if slurm.get("state") in {
        "FAILED",
        "TIMEOUT",
        "OUT_OF_MEMORY",
        "NODE_FAIL",
        "BOOT_FAIL",
    }:
        alert = True
        alert_reason = f"slurm_state={slurm['state']}"
    elif errors:
        alert = True
        alert_reason = f"log_errors={','.join(e['label'] for e in errors)}"
    elif timeline.get("last_exit_code") and str(timeline["last_exit_code"]) not in {
        "0",
        "start",
    }:
        alert = True
        alert_reason = f"last_seg_exit={timeline['last_exit_code']}"

    return {
        "run_tag": run_tag,
        "job_id": job_id,
        "slurm": slurm,
        "timeline": timeline,
        "errors": errors,
        "alert": alert,
        "alert_reason": alert_reason,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job-ids", help="Comma-separated SLURM job IDs to query.")
    ap.add_argument("--run-tags", help="Comma-separated run_tag dirs to inspect.")
    ap.add_argument(
        "--auto",
        action="store_true",
        help="Auto-discover all phase7_* run_tags under results/.",
    )
    ap.add_argument(
        "--pretty", action="store_true", help="Pretty-print JSON with indent=2."
    )
    args = ap.parse_args()

    if not (args.job_ids or args.run_tags or args.auto):
        ap.print_help()
        return 2

    pairs: list[tuple[str, str | None]] = []  # (run_tag, job_id)
    if args.run_tags:
        for tag in args.run_tags.split(","):
            tag = tag.strip()
            if tag:
                pairs.append((tag, None))
    if args.auto:
        for tag in auto_discover_run_tags():
            if not any(p[0] == tag for p in pairs):
                pairs.append((tag, None))
    if args.job_ids:
        # job-ids without a known run_tag — emit slurm-only entry
        for jid in args.job_ids.split(","):
            jid = jid.strip()
            if jid and not any(p[1] == jid for p in pairs):
                pairs.append(("", jid))

    runs: list[dict[str, Any]] = []
    any_alert = False
    for tag, jid in pairs:
        status = status_for_run(tag, jid)
        if status["alert"]:
            any_alert = True
        runs.append(status)

    output = {
        "polled_at_unix": int(time.time()),
        "polled_at_iso": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "runs": runs,
        "any_alert": any_alert,
    }

    if args.pretty:
        print(json.dumps(output, indent=2, ensure_ascii=False))
    else:
        print(json.dumps(output, ensure_ascii=False))

    return 1 if any_alert else 0


if __name__ == "__main__":
    sys.exit(main())
