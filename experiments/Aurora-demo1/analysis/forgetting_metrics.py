#!/usr/bin/env python3
"""Quantify catastrophic-forgetting per domain across the 2-round sequential run.

For each domain D and each round R, identify the contiguous segment of req_idx
where traffic was D in round R. Within each segment, compute:

  - peak_R: max AL on D's eval (frozen bench) during this round
  - end_R:  AL on D's eval at the last snapshot inside this segment

Final summary (per domain):
  - forgetting[D]      = peak_round1 - return_round2  (positive = forgetting)
  - recovery[D]        = peak_round2 - return_round2  (positive = re-learned)
  - vs_baseline_round1[D]   = end_round1 - baseline_round1_AL[D]
                              (online round-1 end vs offline-shuffle 120K)
  - vs_baseline_round1_2[D] = peak_round2 - baseline_round1_2_AL[D]
                              (online round-2 peak vs offline-shuffle 240K)

The two `vs_baseline_*` columns are equal-data controls: each compares the
online sequential trajectory at a checkpoint to a static draft trained on
EXACTLY the same samples but offline-shuffled (no temporal/sequential structure).

Bootstrap 95% CI for each metric, aggregated across domains.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np


def load_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open() as f:
        return list(csv.DictReader(f))


def iter_step(name: str) -> int:
    m = re.search(r"(\d+)(?!.*\d)", name)
    return int(m.group(1)) if m else 0


def bootstrap_ci(
    values: list[float], n_boot: int = 1000, alpha: float = 0.05, seed: int = 42
) -> tuple[float, float, float]:
    """Returns (mean, lo, hi)."""
    if len(values) == 0:
        return float("nan"), float("nan"), float("nan")
    if len(values) == 1:
        return values[0], values[0], values[0]
    rng = np.random.default_rng(seed)
    arr = np.array(values, dtype=float)
    means = rng.choice(arr, size=(n_boot, arr.size), replace=True).mean(axis=1)
    return (
        float(arr.mean()),
        float(np.quantile(means, alpha / 2)),
        float(np.quantile(means, 1 - alpha / 2)),
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--frozen-csv",
        type=Path,
        required=True,
        help="Phase 6 ingest output (frozen-checkpoint AL × eval × snapshot)",
    )
    ap.add_argument("--timeline-csv", type=Path, required=True)
    ap.add_argument("--baseline-static-csv", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True, help="Markdown summary path")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument(
        "--subtract-bonus",
        type=float,
        default=0.0,  # was 1.0 — see audit note
        help="Subtract this from raw SGLang AL_mean. Default 0.0 (audit "
        "2026-05-11): empirical cross-check shows raw SGLang accept_length ≈ "
        "trainer simulated_acc_len in this codebase, so no subtraction needed. "
        "Pass 1.0 to restore old (incorrect) behavior.",
    )
    ap.add_argument(
        "--domains",
        nargs="*",
        default=["math", "code", "commonsense", "finance", "chat"],
    )
    args = ap.parse_args()

    timeline = load_csv(args.timeline_csv)
    frozen = load_csv(args.frozen_csv)

    if not timeline or not frozen:
        print("FATAL: empty timeline or frozen-eval csv", file=sys.stderr)
        return 1

    # Map iter_step → t_unix using frozen-csv (each row carries t_unix)
    iter_t_unix: dict[str, float] = {}
    for r in frozen:
        try:
            t = float(r["t_unix"])
        except (TypeError, ValueError, KeyError):
            continue
        iter_t_unix.setdefault(r["iter_name"], t)

    # Map (round, domain) → (start_unix, end_unix) from timeline
    seg_window: dict[tuple[int, str], tuple[float, float]] = {}
    for row in timeline:
        try:
            seg = row["segment"]  # "round1/math"
            t0 = float(row["start_unix"])
            t1 = float(row["end_unix"])
        except (KeyError, ValueError):
            continue
        m = re.match(r"round(\d+)/(.+)", seg)
        if not m:
            continue
        rnd = int(m.group(1))
        dom = m.group(2)
        seg_window[(rnd, dom)] = (t0, t1)

    # Group frozen-eval AL by (iter_name, eval_domain). Subtract --subtract-bonus
    # so the script always operates in trainer-convention floor=0, no matter
    # whether the input CSV is raw SGLang (default) or already-converted.
    frozen_iter_eval: dict[tuple[str, str], list[float]] = defaultdict(list)
    for r in frozen:
        try:
            al = float(r["AL_mean"]) - args.subtract_bonus
        except (TypeError, ValueError):
            continue
        frozen_iter_eval[(r["iter_name"], r["eval"])].append(al)

    # Static baselines (2-tier). Same subtract policy.
    baselines: dict[str, dict[str, float]] = {
        "baseline_round1": {},
        "baseline_round1_2": {},
    }
    if args.baseline_static_csv and args.baseline_static_csv.exists():
        for r in load_csv(args.baseline_static_csv):
            ckpt = r.get("ckpt", "")
            if ckpt in baselines:
                try:
                    baselines[ckpt][r["eval"]] = float(r["AL_mean"]) - args.subtract_bonus
                except (KeyError, ValueError):
                    pass

    # Compute per-domain metrics
    md = [
        "# Forgetting metrics",
        "",
        f"Source frozen csv: `{args.frozen_csv}`",
        f"Timeline: `{args.timeline_csv}`",
        f"Offline shuffle baseline-1 (round1, 120K samples): {dict(baselines['baseline_round1'])}",
        f"Offline shuffle baseline-2 (round1+round2, 240K samples): {dict(baselines['baseline_round1_2'])}",
        "",
        "| domain | peak_R1 | end_R1 | return_R2 | peak_R2 | forgetting | recovery | vs_b1 (R1 end) | vs_b2 (R2 end) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    summary: dict[str, dict[str, float]] = {}
    for d in args.domains:
        win1 = seg_window.get((1, d))
        win2 = seg_window.get((2, d))
        if not (win1 and win2):
            continue

        # Iters whose t_unix lies in each window, AL on D's own eval, mean across reps
        def als_in(window: tuple[float, float]) -> list[tuple[str, float]]:
            t0, t1 = window
            out = []
            for it_name, t in iter_t_unix.items():
                if not (t0 <= t <= t1):
                    continue
                vals = frozen_iter_eval.get((it_name, d), [])
                if vals:
                    out.append((it_name, mean(vals)))
            out.sort(key=lambda x: iter_step(x[0]))
            return out

        r1 = als_in(win1)
        r2 = als_in(win2)
        if not r1 or not r2:
            continue

        peak1 = max(v for _, v in r1)
        end1 = r1[-1][1]
        ret2 = r2[0][1]  # AL at first snapshot of round2 D
        peak2 = max(v for _, v in r2)

        forgetting = peak1 - ret2
        recovery = peak2 - ret2
        b1 = baselines["baseline_round1"].get(
            d, float("nan")
        )  # online R1 end vs offline 120K
        b2 = baselines["baseline_round1_2"].get(
            d, float("nan")
        )  # online R2 peak vs offline 240K
        vs_b1 = end1 - b1
        vs_b2 = peak2 - b2

        md.append(
            f"| {d} | {peak1:.3f} | {end1:.3f} | {ret2:.3f} | {peak2:.3f} | "
            f"{forgetting:+.3f} | {recovery:+.3f} | {vs_b1:+.3f} | {vs_b2:+.3f} |"
        )

        summary[d] = dict(
            peak_round1=peak1,
            end_round1=end1,
            return_round2=ret2,
            peak_round2=peak2,
            forgetting=forgetting,
            recovery=recovery,
            vs_baseline_round1=vs_b1,
            vs_baseline_round1_2=vs_b2,
        )

    md.append("")
    md.append("**Reading the table:**")
    md.append("- `forgetting > 0`: AL on D dropped while trainer was on other domains.")
    md.append("- `recovery > 0`: round2 re-training on D climbed back up from the dip.")
    md.append(
        "- `vs_b1`: online END-OF-ROUND-1 AL on D minus offline-shuffle-120K AL on D."
    )
    md.append(
        "  Positive → online sequential beats offline shuffle on equal data; negative → offline wins."
    )
    md.append(
        "- `vs_b2`: online ROUND-2-PEAK AL on D minus offline-shuffle-240K AL on D."
    )
    md.append("  Same interpretation, but at 2× exposure.")
    md.append("")

    # Aggregate across domains with bootstrap CI
    all_forget = [v["forgetting"] for v in summary.values()]
    all_recover = [v["recovery"] for v in summary.values()]
    all_vs_b1 = [
        v["vs_baseline_round1"]
        for v in summary.values()
        if v["vs_baseline_round1"] == v["vs_baseline_round1"]
    ]
    all_vs_b2 = [
        v["vs_baseline_round1_2"]
        for v in summary.values()
        if v["vs_baseline_round1_2"] == v["vs_baseline_round1_2"]
    ]

    md.append("## Aggregate (across domains)")
    for label, vals in (
        ("forgetting", all_forget),
        ("recovery", all_recover),
        ("vs_baseline_round1 (online_R1_end - offline_120K)", all_vs_b1),
        ("vs_baseline_round1_2 (online_R2_peak - offline_240K)", all_vs_b2),
    ):
        if not vals:
            continue
        m, lo, hi = bootstrap_ci(vals, n_boot=args.bootstrap)
        md.append(f"- **{label}**: mean={m:+.3f}  95% CI=[{lo:+.3f}, {hi:+.3f}]")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(md))
    print(f"Wrote {args.out}")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
