#!/usr/bin/env python3
"""Side figure: AL vs n_samples_ingested. Strips GPU-scheduling jitter from x-axis,
making Exp-A vs Exp-B comparable at equal training exposure (predicate fairness).

Reads the normalized trajectory CSV emitted by al_trajectory.py.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PRIMARY_EVAL = "math500"
RUN_BASES = {"unseen": "C0", "included": "C1", "oracle": "C2"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, required=True, help="Normalized trajectory CSV from al_trajectory.py")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    rows = list(csv.DictReader(args.csv.open()))
    rows = [r for r in rows if r.get("eval") == PRIMARY_EVAL]
    for r in rows:
        try:
            r["AL_mean"] = float(r["AL_mean"])
            r["n_samples_ingested"] = float(r["n_samples_ingested"])
        except (TypeError, ValueError):
            r["n_samples_ingested"] = None

    fig, ax = plt.subplots(figsize=(10, 6))
    plotted = False
    for run, color in RUN_BASES.items():
        items = [(r["n_samples_ingested"], r["AL_mean"]) for r in rows
                 if r.get("base_run") == run and r["n_samples_ingested"] is not None]
        if not items:
            continue
        # group by samples ingested bucket → mean AL
        buckets: dict[int, list[float]] = defaultdict(list)
        for n, al in items:
            buckets[int(n)].append(al)
        xs = sorted(buckets.keys())
        ys = [mean(buckets[x]) for x in xs]
        ax.plot(xs, ys, "-o", color=color, label=f"Run-{run.title()}", linewidth=2, markersize=5)
        plotted = True

    if not plotted:
        ax.text(0.5, 0.5, "n_samples_ingested not populated\n(event_log.jsonl missing)",
                ha="center", va="center", transform=ax.transAxes, fontsize=14, color="red")

    ax.set_xlabel("n_samples_ingested by trainer")
    ax.set_ylabel(f"Accept length on {PRIMARY_EVAL}")
    ax.set_title("Aurora AL vs effective training exposure (jitter-free x)")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
