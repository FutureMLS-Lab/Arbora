#!/usr/bin/env python3
"""Aggregate Phase 1 static_refs bench output (baseline draft × 5 eval domains)
into a single CSV used as reference lines in trajectory plots.

Scans results/static_refs/baseline__<eval>/*_results_*.jsonl, extracts mean
accept_length per (ckpt='baseline', eval_domain), writes a CSV.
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
    try:
        rec = json.loads(path.read_text())
    except Exception:
        return None
    als: list[float] = []
    for v in rec.values():
        if not isinstance(v, list):
            continue
        for entry in v:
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
    cells = sorted(
        p for p in args.results_dir.iterdir() if p.is_dir() and "__" in p.name
    )
    for cell in cells:
        try:
            ckpt, eval_name = cell.name.split("__", 1)
        except ValueError:
            continue
        jsonls = sorted(glob.glob(str(cell / "*_results_*.jsonl")))
        if not jsonls:
            print(f"WARN: {cell} has no *_results_*.jsonl", file=sys.stderr)
            continue
        parsed = parse_bench_jsonl(Path(jsonls[-1]))
        if parsed is None:
            print(f"WARN: failed to parse {jsonls[-1]}", file=sys.stderr)
            continue
        mean_al, std_al, n = parsed
        rows.append(
            {
                "ckpt": ckpt,
                "eval": eval_name,
                "AL_mean": round(mean_al, 4),
                "AL_std": round(std_al, 4),
                "n_samples": n,
                "source_jsonl": jsonls[-1],
            }
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        print("WARN: no rows to write", file=sys.stderr)
        return 1
    with args.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"Wrote {len(rows)} rows -> {args.out}")
    for r in rows:
        print(
            f"  {r['ckpt']:12s}  {r['eval']:12s}  AL={r['AL_mean']:.3f}±{r['AL_std']:.3f}  (n={r['n_samples']})"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
