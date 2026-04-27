#!/usr/bin/env python3
"""Main figure: AL vs wall-clock for unseen / included / oracle runs.

- 3 lines (one per run_tag base, ignoring _seed* suffix variants → averaged across seeds).
- 95% CI shaded band (across reps + seeds).
- Horizontal reference lines from static_refs.csv (chat / mixed / math @ math500).
- Saves PNG + a flat trajectory CSV.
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
REF_COLORS = {"chat": "#888888", "mixed": "#444444", "math": "#000000"}


def base_tag(run_tag: str) -> str:
    # "unseen_seed42" -> "unseen"; "included_smoke" -> "included"; "oracle_seed1337" -> "oracle"
    for b in RUN_BASES:
        if run_tag.startswith(b):
            return b
    return run_tag


def load_csv(path: Path) -> list[dict]:
    with path.open() as f:
        return list(csv.DictReader(f))


def load_static_refs(path: Path) -> dict[str, float]:
    """Returns {ckpt: AL_mean} for the primary eval."""
    out: dict[str, float] = {}
    if not path.exists():
        return out
    for r in load_csv(path):
        if r.get("eval") == PRIMARY_EVAL:
            try:
                out[r["ckpt"]] = float(r["AL_mean"])
            except (KeyError, ValueError):
                pass
    return out


def bootstrap_ci(values: list[float], n_boot: int = 1000, alpha: float = 0.05) -> tuple[float, float]:
    if len(values) < 2:
        return (float(values[0]) if values else 0.0,) * 2  # type: ignore
    rng = np.random.default_rng(42)
    arr = np.array(values, dtype=float)
    means = rng.choice(arr, size=(n_boot, arr.size), replace=True).mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", type=Path, required=False,
                    help="(unused; reserved). Trajectory CSV path is built from ingest_event_log output.")
    ap.add_argument("--trajectory-csv", type=Path,
                    help="Output of tools/ingest_event_log.py (default: <results-dir>/al_trajectory.csv)")
    ap.add_argument("--static-refs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--csv", type=Path, required=True,
                    help="Re-emit a normalized trajectory CSV (filter to primary eval, add base_run column)")
    ap.add_argument("--ci", type=float, default=0.95)
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()

    if args.trajectory_csv is None and args.results_dir is not None:
        args.trajectory_csv = args.results_dir / "al_trajectory.csv"
    if args.trajectory_csv is None or not args.trajectory_csv.exists():
        raise SystemExit(f"FATAL: trajectory CSV not found at {args.trajectory_csv}")

    rows = load_csv(args.trajectory_csv)
    rows = [r for r in rows if r.get("eval") == PRIMARY_EVAL and r.get("AL_mean") and r.get("wall_clock_min")]
    for r in rows:
        r["base_run"] = base_tag(r["run_tag"])
        r["wall_clock_min"] = float(r["wall_clock_min"])
        r["AL_mean"] = float(r["AL_mean"])

    # group: (base_run, iter) -> list of AL values (across seeds + reps)
    groups: dict[tuple[str, int], list[float]] = defaultdict(list)
    iter_to_t: dict[tuple[str, int], list[float]] = defaultdict(list)
    for r in rows:
        try:
            it = int(r["iter"]) if r["iter"] not in ("", None) else None
        except (TypeError, ValueError):
            it = None
        if it is None:
            continue
        groups[(r["base_run"], it)].append(r["AL_mean"])
        iter_to_t[(r["base_run"], it)].append(r["wall_clock_min"])

    # --- Plot ---
    fig, ax = plt.subplots(figsize=(10, 6))

    for run, color in RUN_BASES.items():
        items = sorted(((it, vals) for (b, it), vals in groups.items() if b == run))
        if not items:
            continue
        xs = [mean(iter_to_t[(run, it)]) for it, _ in items]
        ys = [mean(vals) for _, vals in items]
        los, his = zip(*[bootstrap_ci(vals, n_boot=args.n_boot, alpha=1 - args.ci) for _, vals in items])
        xs_arr = np.array(xs); ys_arr = np.array(ys)
        ax.plot(xs_arr, ys_arr, "-o", color=color, label=f"Run-{run.title()}", linewidth=2, markersize=5)
        ax.fill_between(xs_arr, los, his, color=color, alpha=0.15)

    refs = load_static_refs(args.static_refs)
    for ckpt, al in refs.items():
        c = REF_COLORS.get(ckpt, "#cccccc")
        ax.axhline(al, color=c, linestyle="--", linewidth=1.0,
                   label=f"static_refs[{ckpt}][math]={al:.2f}")

    ax.set_xlabel("Wall-clock (min)")
    ax.set_ylabel(f"Accept length on {PRIMARY_EVAL} (spec config 1,5,1,6)")
    ax.set_title("Aurora online speculator: AL trajectory under math traffic")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"Wrote {args.out}")

    # --- Re-emit normalized CSV ---
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    fields = ["base_run", "run_tag", "seed", "iter", "wall_clock_min", "n_samples_ingested",
              "AL_mean", "AL_std", "rep", "eval"]
    with args.csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"Wrote {args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
