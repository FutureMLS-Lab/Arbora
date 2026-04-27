#!/usr/bin/env python3
"""Aggregate Phase 1 static_refs bench output into a single CSV.

Scans results/static_refs/<ckpt>__<eval>/results_*.jsonl, extracts mean accept_length
per (ckpt, eval), writes a wide CSV used as parameter-line source by analysis/.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import sys
from pathlib import Path
from statistics import mean, stdev


def parse_bench_jsonl(path: Path) -> tuple[float, float, int] | None:
    """Read bench_eagle3 output: returns (mean_AL, std_AL, num_samples)."""
    try:
        rec = json.loads(path.read_text())
    except Exception:
        return None
    # bench_eagle3 schema: {"model": ..., "<bench_name>": [{"metrics":[{"accept_length": ...}, ...]}]}
    bench_entries = []
    for k, v in rec.items():
        if isinstance(v, list):
            bench_entries.extend(v)
    if not bench_entries:
        return None
    als: list[float] = []
    for entry in bench_entries:
        for m in entry.get("metrics") or []:
            if "accept_length" in m:
                als.append(float(m["accept_length"]))
    if not als:
        return None
    return mean(als), (stdev(als) if len(als) > 1 else 0.0), len(als)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    rows = []
    cells = sorted(p for p in args.results_dir.iterdir() if p.is_dir() and "__" in p.name)
    for cell in cells:
        try:
            ckpt, eval_name = cell.name.split("__", 1)
        except ValueError:
            continue
        jsonls = sorted(glob.glob(str(cell / "results_*.jsonl")))
        if not jsonls:
            print(f"WARN: {cell} has no results_*.jsonl", file=sys.stderr)
            continue
        # Take the most recent
        parsed = parse_bench_jsonl(Path(jsonls[-1]))
        if parsed is None:
            print(f"WARN: failed to parse {jsonls[-1]}", file=sys.stderr)
            continue
        mean_al, std_al, n = parsed
        rows.append({
            "ckpt": ckpt,
            "eval": eval_name,
            "AL_mean": round(mean_al, 4),
            "AL_std": round(std_al, 4),
            "n_samples": n,
            "source_jsonl": jsonls[-1],
        })

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        if not rows:
            print("WARN: no rows to write", file=sys.stderr)
            return 1
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"Wrote {len(rows)} rows -> {args.out}")
    for r in rows:
        print(f"  {r['ckpt']:8s}  {r['eval']:8s}  AL={r['AL_mean']:.3f}±{r['AL_std']:.3f}  (n={r['n_samples']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
