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


def list_run_dirs(repo_root: Path, mode: str) -> list[Path]:
    pat = "sequential_smoke_seed*_*" if mode == "smoke" else "sequential_seed*"
    return sorted(
        (repo_root / "experiments" / "Aurora-demo1" / "results").glob(pat),
        key=lambda p: p.stat().st_mtime if p.exists() else 0,
        reverse=True,
    )


def find_run_dir_by_job_id(repo_root: Path, mode: str, job_id: str) -> Path | None:
    """Resolve `--job-id 81502` to results/sequential_smoke_seed*_81502.

    smoke run dirs are named `sequential_smoke_seed<S>_<jobid>` (see
    `_run_aurora_core.sh`'s run_tag); full run dirs do NOT include the jobid,
    so for full mode we just return the unique dir if it exists.
    """
    results = repo_root / "experiments" / "Aurora-demo1" / "results"
    if mode == "smoke":
        cands = sorted(results.glob(f"sequential_smoke_seed*_{job_id}"))
        return cands[0] if cands else None
    # full mode: dir name doesn't carry job_id
    cands = sorted(results.glob("sequential_seed*"))
    return cands[0] if cands else None


def find_latest_run_dir(
    repo_root: Path, mode: str, *, prefer_with_timeline: bool = True
) -> tuple[Path | None, str]:
    """Pick the most relevant run dir.

    Default: prefer the newest dir that already has a `traffic_timeline_live.csv`
    — that's where the (post-observability-fix) wrapper is currently writing.
    A pre-fix dir without that file would otherwise hide a fresher live job.

    Returns (path, reason). `reason` is a short tag: "with_timeline_newest",
    "no_timeline_newest", or "" if no dirs at all.
    """
    cands = list_run_dirs(repo_root, mode)
    if not cands:
        return None, ""
    if prefer_with_timeline:
        with_tl = [c for c in cands if (c / "traffic_timeline_live.csv").exists()]
        if with_tl:
            return with_tl[0], "with_timeline_newest"
    return cands[0], "no_timeline_newest"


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
    ap.add_argument(
        "--job-id",
        default=None,
        help=(
            "SLURM job id (e.g. 81502) — picks results/sequential_smoke_seed*_<job_id>/. "
            "Use this when you just sbatch'd and the new run dir hasn't been created "
            "yet (avoids picking a stale older run dir by mtime)."
        ),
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

    repo_root = (
        Path(args.repo_root).resolve() if args.repo_root else Path.cwd()
    )

    pick_reason = ""
    if args.run_dir:
        run_dir: Path | None = Path(args.run_dir).resolve()
        pick_reason = "explicit_run_dir"
    elif args.job_id:
        run_dir = find_run_dir_by_job_id(repo_root, args.mode, args.job_id)
        if run_dir is None:
            existing = list_run_dirs(repo_root, args.mode)
            existing_str = "\n  ".join(str(p.name) for p in existing[:8]) or "<none>"
            print(
                f"ERROR: no run dir matches --job-id {args.job_id} for mode={args.mode}.\n"
                f"  Run dirs follow pattern sequential_smoke_seed<S>_<jobid>/\n"
                f"  This usually means the job is still queued or hasn't entered\n"
                f"  run_aurora_core yet. Check `squeue -j {args.job_id}` and the\n"
                f"  SLURM stdout at experiments/Aurora-demo1/logs/aurora_sequential_{args.job_id}.log.\n"
                f"  Known dirs (newest first):\n  {existing_str}",
                file=sys.stderr,
            )
            return 2
        pick_reason = "explicit_job_id"
    else:
        run_dir, pick_reason = find_latest_run_dir(repo_root, args.mode)
        if run_dir is None:
            print(
                f"ERROR: no run dir found under {repo_root}/experiments/Aurora-demo1/results "
                f"matching mode={args.mode}",
                file=sys.stderr,
            )
            return 2

    timeline_path = run_dir / "traffic_timeline_live.csv"

    def _missing_timeline_hint() -> str:
        existing = list_run_dirs(repo_root, args.mode)
        with_tl = [c for c in existing if (c / "traffic_timeline_live.csv").exists()]
        lines = [
            f"WAITING: {timeline_path} does not exist yet.",
            f"  pick_reason={pick_reason}",
            "",
            "  Likely causes (in order of probability):",
            "  - The job is still QUEUED in SLURM, or stuck in conda activate /",
            "    sanity check before run_aurora_core's function body runs. Check:",
            "      squeue -u $USER -o '%.10i %.20j %.8T %.10M %R'",
            f"      tail -n 80 experiments/Aurora-demo1/logs/aurora_sequential_*.log",
            "  - The selected run dir is from BEFORE the observability fix",
            "    landed. Pass --job-id <new_jobid> to monitor the fresh run",
            "    instead of an older mtime-newest dir.",
        ]
        if with_tl:
            lines += [
                "",
                "  Other run dirs that DO have a live timeline:",
                *(f"    {p.name}" for p in with_tl[:5]),
            ]
        return "\n".join(lines)

    interval = args.watch
    if not timeline_path.exists():
        if interval <= 0:
            print(_missing_timeline_hint(), file=sys.stderr)
            return 3
        # Watch mode: poll until file appears, with periodic stderr nudges.
        print(
            f"timeline       {timeline_path} (waiting for first write...)\n"
            f"  refresh interval: {interval}s — Ctrl-C to stop",
            file=sys.stderr,
        )
        elapsed = 0
        nudge_at = 60  # remind user once per minute that we're still waiting
        while not timeline_path.exists():
            time.sleep(interval)
            elapsed += interval
            if elapsed >= nudge_at:
                print(
                    f"\n[waited {elapsed}s] still no traffic_timeline_live.csv at\n"
                    f"  {timeline_path}\n"
                    f"  squeue -u $USER  /  ls -lh {run_dir.parent}",
                    file=sys.stderr,
                )
                nudge_at += 60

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
