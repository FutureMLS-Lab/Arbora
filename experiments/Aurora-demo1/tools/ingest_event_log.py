#!/usr/bin/env python3
"""Aggregate Phase 6 frozen-checkpoint bench output into one wide CSV.

For sequential design we have ONE Aurora run per seed. Each cell of the bench
wave wrote to:
    results/<run_tag>/<iter_name>__eval-<domain>__rep<R>/results_*.jsonl

Output schema (one row per (run_tag, iter, eval, rep)):
    run_tag, seed, iter, iter_name, t_unix, eval, rep,
    AL_mean, AL_std, n_bench_samples, latency_ms_mean,
    git_commit_specforge, git_commit_aurora

t_unix derives from:
  - <run_dir>/checkpoints/<iter_name>/ mtime if available
  - else None (analysis falls back to using event_log.jsonl if Aurora emits it)

Excludes *smoke* run dirs from aggregation.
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

ITER_RE = re.compile(r"(\d+)(?!.*\d)")  # last contiguous run of digits


def parse_iter_step(name: str) -> int | None:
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
        "AL_mean": round(mean(als), 4),
        "AL_std": round(stdev(als), 4) if len(als) > 1 else 0.0,
        "n_bench_samples": len(als),
        "latency_ms_mean": round(mean(lats), 3) if lats else None,
    }


def load_run_meta(results_root: Path, run_tag: str) -> dict:
    p = results_root / run_tag / "run_meta.json"
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text())
    except Exception:
        return {}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-root", type=Path, required=True)
    ap.add_argument("--checkpoints-root", type=Path, required=True)
    ap.add_argument(
        "--eval-domains",
        nargs="+",
        required=True,
        help="Eval domains in expected cell name suffix",
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--run-prefix",
        nargs="+",
        default=None,
        help="run dir name prefix(es) to scan; defaults are auto-derived "
        "from --out filename (frozen_eval_trajectory_<X>.csv → <X>_) "
        "and fall back to ['sequential_'] for the legacy sequential bench wave.",
    )
    args = ap.parse_args()

    # Auto-derive run prefix from --out filename if user didn't pass --run-prefix.
    # `frozen_eval_trajectory_phase6_codetwice.csv` → 'phase6_codetwice_'
    # `frozen_eval_trajectory_phase6_4round_codereuse.csv` → 'phase6_4round_codereuse_'
    # `frozen_eval_trajectory.csv` → fall back to 'sequential_' (legacy)
    if args.run_prefix is None:
        out_stem = args.out.stem  # filename without extension
        suffix = ""
        if out_stem.startswith("frozen_eval_trajectory_"):
            suffix = out_stem[len("frozen_eval_trajectory_") :]
        args.run_prefix = [f"{suffix}_"] if suffix else ["sequential_"]
    print(
        f"[ingest] scanning run dirs with prefix in {args.run_prefix}", file=sys.stderr
    )

    rows: list[dict] = []
    run_dirs = sorted(
        d
        for d in args.checkpoints_root.iterdir()
        if d.is_dir()
        and "smoke" not in d.name
        and any(d.name.startswith(p) for p in args.run_prefix)
    )
    if not run_dirs:
        print(
            f"WARN: no run dirs matching prefix(es) {args.run_prefix} "
            f"under {args.checkpoints_root}",
            file=sys.stderr,
        )
        return 1

    for run_dir in run_dirs:
        run_tag = run_dir.name
        meta = load_run_meta(args.results_root, run_tag)
        cell_root = args.results_root / run_tag
        if not cell_root.exists():
            print(f"WARN: no bench cells dir for {run_tag}", file=sys.stderr)
            continue

        for cell in sorted(cell_root.iterdir()):
            if not cell.is_dir():
                continue
            # name format: <iter_name>__eval-<domain>__rep<R>
            m = re.match(r"^(.+?)__eval-([^_]+)__rep(\d+)$", cell.name)
            if not m:
                continue
            iter_name, eval_d, rep_str = m.group(1), m.group(2), m.group(3)
            if eval_d not in args.eval_domains:
                continue
            iter_step = parse_iter_step(iter_name)
            rep = int(rep_str)

            jsonls = sorted(glob.glob(str(cell / "*results_*.jsonl")))
            if not jsonls:
                # Fallback: any jsonl in cell dir (cells only contain bench output)
                jsonls = sorted(glob.glob(str(cell / "*.jsonl")))
            if not jsonls:
                continue
            parsed = parse_bench_jsonl(Path(jsonls[-1]))
            if parsed is None:
                continue

            iter_dir = run_dir / "checkpoints" / iter_name
            t_unix = iter_dir.stat().st_mtime if iter_dir.exists() else None

            rows.append(
                {
                    "run_tag": run_tag,
                    "seed": meta.get("seed", ""),
                    "iter": iter_step,
                    "iter_name": iter_name,
                    "t_unix": round(t_unix, 3) if t_unix else None,
                    "eval": eval_d,
                    "rep": rep,
                    **parsed,
                    "git_commit_specforge": meta.get("git_commit_specforge", ""),
                    "git_commit_aurora": meta.get("git_commit_aurora", ""),
                    "source_jsonl": jsonls[-1],
                }
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        print("WARN: no rows aggregated", file=sys.stderr)
        return 1
    fields = list(rows[0].keys())
    with args.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} rows -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
