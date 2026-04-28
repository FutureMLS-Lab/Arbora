#!/usr/bin/env python3
"""One-shot phase monitor for an in-progress Aurora sequential run.

Reads `traffic_timeline_live.csv` (written by `_run_aurora_core.sh` from the
moment startup begins) and prints a compact status:

  PHASE        sglang_ready
  ELAPSED      00:08:32
  LAST_EVENT   sglang_ready waited=512s,attempt=1
  SEGMENTS     3/10  (last: round1/commonsense exit=0)
  HANG?        no   (last event 4s ago)

If `--watch` is given, prints status every N seconds (default 30s) until the
last event reaches a terminal phase (`run_done`, `fatal`, `trainer_exit`).

This tool ONLY reads files. It never touches the trainer, sglang, ckpts, or
results — safe to run while the job is live.

Why a separate file vs `track_sequential_job.py`:
  - `track_sequential_job.py` is SLURM-centric (squeue/sacct).
  - `monitor_aurora_run.py` is run-centric: it reads the live timeline so the
    user can see exactly which startup sub-phase the run is in (e.g. waiting
    for callback vs scratch_draft vs sglang) without grepping the main log.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path


TERMINAL_PHASES = {"run_done", "fatal", "trainer_exit"}


def find_latest_run_dir(repo_root: Path, mode: str) -> Path | None:
    pat = "sequential_smoke_seed*_*" if mode == "smoke" else "sequential_seed*"
    cands = sorted(
        (repo_root / "experiments" / "Aurora-demo1" / "results").glob(pat),
        key=lambda p: p.stat().st_mtime if p.exists() else 0,
        reverse=True,
    )
    return cands[0] if cands else None


def parse_timeline(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows: list[dict] = []
    with path.open() as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def fmt_elapsed(seconds: int) -> str:
    m, s = divmod(seconds, 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def status_line(rows: list[dict]) -> dict:
    if not rows:
        return {"phase": "<no events yet>", "ok": False}
    start_ts = int(rows[0]["ts_unix"])
    last = rows[-1]
    last_ts = int(last["ts_unix"])
    now = int(time.time())
    seg_done = sum(1 for r in rows if r["status"] == "done")
    seg_start = [r for r in rows if r["status"] == "start"]
    last_seg = seg_start[-1] if seg_start else None
    last_done = [r for r in rows if r["status"] == "done"]
    return {
        "phase": last["status"],
        "detail": last.get("detail", ""),
        "elapsed": now - start_ts,
        "since_last_event": now - last_ts,
        "n_segments_started": len(seg_start),
        "n_segments_done": len(last_done),
        "last_segment": last_seg["segment"] if last_seg else "<none>",
        "last_segment_exit": last_done[-1].get("detail", "") if last_done else "",
        "ok": last["status"] not in {"fatal"},
        "terminal": last["status"] in TERMINAL_PHASES,
    }


def render(timeline_path: Path, status: dict) -> None:
    print(f"timeline       {timeline_path}")
    if "<no events" in status["phase"]:
        print(f"PHASE          {status['phase']}")
        print("(file exists but no rows yet — startup just initialized?)")
        return
    print(f"PHASE          {status['phase']}")
    print(f"DETAIL         {status['detail']}")
    print(f"ELAPSED        {fmt_elapsed(status['elapsed'])}")
    print(f"LAST_EVENT     {status['since_last_event']}s ago")
    print(
        f"SEGMENTS       {status['n_segments_done']}/{status['n_segments_started']} "
        f"(last started: {status['last_segment']})"
    )
    if status["last_segment_exit"]:
        print(f"LAST_SEG_EXIT  {status['last_segment_exit']}")
    if status["since_last_event"] > 600 and not status["terminal"]:
        print("HANG?          *** WARNING: no events for >10 min — likely stuck ***")
    elif not status["ok"]:
        print("HANG?          *** FATAL phase reached ***")
    else:
        print(f"HANG?          no (terminal={status['terminal']})")


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Monitor an in-progress Aurora sequential run via traffic_timeline_live.csv"
    )
    ap.add_argument(
        "--run-dir",
        default=None,
        help="Path to results/sequential_*; default = newest one for the chosen mode.",
    )
    ap.add_argument("--mode", default="smoke", choices=["smoke", "full"])
    ap.add_argument(
        "--repo-root",
        default=None,
        help="SpecForge repo root (default: current working directory or git toplevel)",
    )
    ap.add_argument(
        "--watch",
        type=int,
        default=0,
        help="If >0, refresh every N seconds until terminal phase or interrupted.",
    )
    args = ap.parse_args()

    if args.run_dir:
        run_dir = Path(args.run_dir).resolve()
    else:
        if args.repo_root:
            repo_root = Path(args.repo_root).resolve()
        else:
            repo_root = Path.cwd()
        run_dir = find_latest_run_dir(repo_root, args.mode)
        if run_dir is None:
            print(
                f"ERROR: no run dir found under {repo_root}/experiments/Aurora-demo1/results "
                f"matching mode={args.mode}",
                file=sys.stderr,
            )
            return 2

    timeline_path = run_dir / "traffic_timeline_live.csv"
    if not timeline_path.exists():
        print(
            f"ERROR: {timeline_path} does not exist yet.\n"
            "  - If the job just started, wait a few seconds and retry.\n"
            "  - If it's been minutes, the wrapper may not have entered run_aurora_core.\n"
            "    Check `experiments/Aurora-demo1/logs/aurora_*.log` for early errors.",
            file=sys.stderr,
        )
        return 3

    interval = args.watch
    while True:
        rows = parse_timeline(timeline_path)
        status = status_line(rows)
        if interval > 0:
            print("\033[2J\033[H", end="")  # clear screen
        render(timeline_path, status)
        if interval <= 0 or status.get("terminal", False):
            break
        time.sleep(interval)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
