#!/usr/bin/env python3
"""Join (a) Aurora trainer event_log.jsonl, (b) snapshot bench results, (c) run_meta.json
into a single wide CSV consumed by analysis/al_trajectory.py.

Output schema (one row per (run_tag, iter, eval, rep)):
    run_tag,seed,iter,t_unix,run_start_unix,wall_clock_min,n_samples_ingested,
    n_updates_done,accept_count,reject_count,eval,rep,AL_mean,AL_std,n_bench_samples,
    throughput_tok_s,latency_ms,init_draft_path,git_commit_specforge,git_commit_aurora

If event_log.jsonl is missing for a run (Aurora may not emit it natively in all
versions), fall back to file mtime + None for token / update counts (warn).
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import re
import sys
from pathlib import Path
from statistics import mean, stdev


ITER_RE = re.compile(r"iter_(\d+)")


def parse_iter_num(name: str) -> int | None:
    m = ITER_RE.search(name)
    return int(m.group(1)) if m else None


def parse_bench_jsonl(path: Path) -> dict | None:
    try:
        rec = json.loads(path.read_text())
    except Exception:
        return None
    als, lats = [], []
    for v in rec.values():
        if not isinstance(v, list):
            continue
        for entry in v:
            for m in entry.get("metrics") or []:
                if "accept_length" in m:
                    als.append(float(m["accept_length"]))
                if "latency" in m:
                    lats.append(float(m["latency"]))
    if not als:
        return None
    return {
        "AL_mean": mean(als),
        "AL_std": stdev(als) if len(als) > 1 else 0.0,
        "n_bench_samples": len(als),
        "latency_ms_mean": (mean(lats) if lats else None),
    }


def load_event_log(run_dir: Path) -> dict[int, dict]:
    """Returns iter -> event row, if event_log.jsonl exists.

    Search both locations: run_dir/event_log.jsonl and run_dir/checkpoints/event_log.jsonl
    (Aurora may place it under either depending on version).
    """
    out: dict[int, dict] = {}
    for candidate in (run_dir / "event_log.jsonl", run_dir / "checkpoints" / "event_log.jsonl"):
        if not candidate.exists():
            continue
        for line in candidate.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "iter" in rec:
                out[int(rec["iter"])] = rec
        break  # first match wins
    return out


def load_run_meta(results_dir: Path, run_tag: str) -> dict:
    p = results_dir / run_tag / "run_meta.json"
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text())
    except Exception:
        return {}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-root", type=Path, required=True,
                    help="experiments/Aurora-demo1/results")
    ap.add_argument("--checkpoints-root", type=Path, required=True,
                    help="experiments/Aurora-demo1/checkpoints")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    rows: list[dict] = []
    # exclude smoke runs from trajectory aggregation
    run_dirs = sorted(
        d for d in args.checkpoints_root.iterdir()
        if d.is_dir() and "smoke" not in d.name
    )

    for run_dir in run_dirs:
        run_tag = run_dir.name
        meta = load_run_meta(args.results_root, run_tag)
        event_log = load_event_log(run_dir)

        # group bench results: <results_root>/<run_tag>/<iter_name>__<eval>__rep<R>/results_*.jsonl
        cell_root = args.results_root / run_tag
        if not cell_root.exists():
            print(f"WARN: no bench cells for {run_tag}", file=sys.stderr)
            continue

        for cell in sorted(cell_root.iterdir()):
            if not cell.is_dir():
                continue
            parts = cell.name.split("__")
            if len(parts) != 3:
                continue
            iter_name, eval_name, rep_str = parts
            iter_num = parse_iter_num(iter_name)
            rep = int(rep_str.replace("rep", "")) if rep_str.startswith("rep") else 0

            jsonls = sorted(glob.glob(str(cell / "results_*.jsonl")))
            if not jsonls:
                continue
            parsed = parse_bench_jsonl(Path(jsonls[-1]))
            if parsed is None:
                continue

            ev = event_log.get(iter_num or -1, {})
            # Aurora writes ckpts under run_dir/checkpoints/<iter_name>/
            iter_dir = run_dir / "checkpoints" / iter_name
            t_unix = ev.get("t_unix") or (iter_dir.stat().st_mtime if iter_dir.exists() else None)
            run_start_unix = meta.get("run_start_unix")
            wall_clock_min = (
                round((t_unix - run_start_unix) / 60.0, 3)
                if (t_unix is not None and run_start_unix) else None
            )

            rows.append({
                "run_tag": run_tag,
                "seed": meta.get("seed", ""),
                "iter": iter_num,
                "iter_name": iter_name,
                "eval": eval_name,
                "rep": rep,
                "t_unix": t_unix,
                "run_start_unix": run_start_unix,
                "wall_clock_min": wall_clock_min,
                "n_samples_ingested": ev.get("n_samples_ingested"),
                "n_updates_done": ev.get("n_updates_done"),
                "accept_count": ev.get("accept_count"),
                "reject_count": ev.get("reject_count"),
                "AL_mean": round(parsed["AL_mean"], 4),
                "AL_std": round(parsed["AL_std"], 4),
                "n_bench_samples": parsed["n_bench_samples"],
                "latency_ms_mean": parsed["latency_ms_mean"],
                "init_draft_path": meta.get("init_draft_path", ""),
                "git_commit_specforge": meta.get("git_commit_specforge", ""),
                "git_commit_aurora": meta.get("git_commit_aurora", ""),
                "source_jsonl": jsonls[-1],
            })

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        print("WARN: no rows aggregated", file=sys.stderr)
        return 1
    with args.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} rows -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
