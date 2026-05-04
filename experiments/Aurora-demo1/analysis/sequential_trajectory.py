#!/usr/bin/env python3
"""Main figure: per-request live training AL + frozen eval AL + traffic segment markers.

Inspired by the reference figure (Per-Request Acceptance Length — Training vs Eval Checkpoints).

Inputs:
  --live-csv               output of tools/parse_sglang_log.py for the run's SGLang log.
                           Has columns: req_idx, t_unix, accept_length, ...
  --frozen-csv             output of tools/ingest_event_log.py (Phase 6 bench wave).
                           Has columns: run_tag, iter, eval, AL_mean, AL_std, ...
  --timeline-csv           results/<run>/traffic_timeline.csv emitted by _run_aurora_core.sh
                           (segment boundaries with start_unix / end_unix).
  --baseline-static-csv    optional: results/static_refs/static_refs.csv with the
                           offline-pretrained shuffle baseline AL on each eval domain.
  --eval-domains           which eval-domain frozen traces to plot (default: all 5).
  --select-checkpoints     N or list. If N, sample N evenly-spaced checkpoints to plot
                           as separate lines (like reference figure's step_1500/1750/2250).
                           If list, the explicit checkpoint names. Default: 4 evenly spaced.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DOMAIN_COLORS = {
    "math": "#FFB3BA",
    "code": "#BAFFC9",
    "commonsense": "#BAE1FF",
    "finance": "#FFFFBA",
    "chat": "#E0BBE4",
}
EVAL_LINE_COLORS = {
    "math": "tab:red",
    "code": "tab:green",
    "commonsense": "tab:blue",
    "finance": "tab:olive",
    "chat": "tab:purple",
}


def load_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open() as f:
        return list(csv.DictReader(f))


def smooth(
    xs: np.ndarray, ys: np.ndarray, window: int
) -> tuple[np.ndarray, np.ndarray]:
    """Centered moving average with reflect padding. window=1 → no smoothing."""
    if window <= 1 or len(ys) < window:
        return xs, ys
    pad = window // 2
    padded = np.pad(ys, pad, mode="reflect")
    kernel = np.ones(window) / window
    smoothed = np.convolve(padded, kernel, mode="valid")
    return xs, smoothed[: len(xs)]


def iter_step(name: str) -> int:
    m = re.search(r"(\d+)(?!.*\d)", name)
    return int(m.group(1)) if m else 0


def parse_select_checkpoints(spec: str, all_iters: list[str]) -> list[str]:
    if not spec:
        n = 4
    elif spec.isdigit():
        n = int(spec)
    else:
        wanted = [s.strip() for s in spec.split(",") if s.strip()]
        return [it for it in all_iters if it in wanted]
    if n >= len(all_iters):
        return all_iters
    idxs = np.linspace(0, len(all_iters) - 1, n).round().astype(int)
    return [all_iters[i] for i in idxs]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--live-csv", type=Path, required=True)
    ap.add_argument("--frozen-csv", type=Path, required=True)
    ap.add_argument("--timeline-csv", type=Path, required=True)
    ap.add_argument("--baseline-static-csv", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--eval-domains",
        nargs="*",
        default=["math", "code", "commonsense", "finance", "chat"],
    )
    ap.add_argument(
        "--select-checkpoints",
        default="4",
        help="Number of frozen-eval checkpoints to plot, or comma-list of names",
    )
    ap.add_argument(
        "--smooth-window",
        type=int,
        default=200,
        help="Moving-average window for live trace",
    )
    ap.add_argument(
        "--focus-eval",
        default="math",
        help="Eval domain to use as the primary line layer (others lighter)",
    )
    args = ap.parse_args()

    # --- Live trace ---
    live = load_csv(args.live_csv)
    if not live:
        print(f"FATAL: live trace empty: {args.live_csv}", file=sys.stderr)
        return 1
    req_idx = np.array([int(r["req_idx"]) for r in live])
    al_live = np.array([float(r["accept_length"]) for r in live])
    t_live = np.array(
        [
            float(r["t_unix"]) if r["t_unix"] not in ("", "None") else np.nan
            for r in live
        ]
    )

    # --- Traffic timeline ---
    timeline = load_csv(args.timeline_csv)
    seg_bounds: list[tuple[str, float, float]] = []
    for row in timeline:
        try:
            seg = row["segment"]  # e.g. "round1/math"
            t0 = float(row["start_unix"])
            t1 = float(row["end_unix"])
        except (KeyError, ValueError):
            continue
        seg_bounds.append((seg, t0, t1))

    # Map segments to req_idx ranges using t_live.
    # Each segment contains the requests whose t_unix falls in [t0, t1).
    # If t_live has no parsed unix (NaN), fall back to evenly splitting req_idx.
    seg_x_ranges: list[tuple[str, int, int]] = []
    if not np.any(np.isnan(t_live)) and seg_bounds:
        for seg, t0, t1 in seg_bounds:
            mask = (t_live >= t0) & (t_live < t1)
            if mask.any():
                lo = int(req_idx[mask].min())
                hi = int(req_idx[mask].max())
                seg_x_ranges.append((seg, lo, hi))
    elif seg_bounds:
        per = len(req_idx) // len(seg_bounds)
        for i, (seg, _, _) in enumerate(seg_bounds):
            lo = i * per
            hi = (i + 1) * per - 1 if i < len(seg_bounds) - 1 else len(req_idx) - 1
            seg_x_ranges.append((seg, lo, hi))

    # --- Frozen eval ---
    frozen = load_csv(args.frozen_csv)
    # group: iter_name -> eval_domain -> list of AL values across reps
    frozen_grouped: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for r in frozen:
        if r.get("eval") not in args.eval_domains:
            continue
        try:
            al = float(r["AL_mean"])
        except (TypeError, ValueError):
            continue
        frozen_grouped[r["iter_name"]][r["eval"]].append(al)
    iters_sorted = sorted(frozen_grouped.keys(), key=iter_step)
    chosen = parse_select_checkpoints(args.select_checkpoints, iters_sorted)
    print(
        f"Selected {len(chosen)} frozen checkpoints to plot: {chosen}", file=sys.stderr
    )

    # --- Static baselines (2-tier): baseline_round1 (120K) + baseline_round1_2 (240K) ---
    # Drawn as horizontal reference lines per eval. round1 is dashed, round1_2 is dotted.
    static_baselines: dict[str, dict[str, float]] = {
        "baseline_round1": {},
        "baseline_round1_2": {},
    }
    if args.baseline_static_csv and args.baseline_static_csv.exists():
        for r in load_csv(args.baseline_static_csv):
            ckpt = r.get("ckpt", "")
            if ckpt in static_baselines and r.get("eval") in args.eval_domains:
                try:
                    static_baselines[ckpt][r["eval"]] = float(r["AL_mean"])
                except (KeyError, ValueError):
                    pass

    # --- Plot ---
    fig, ax = plt.subplots(figsize=(14, 7))

    # Domain segment shading
    for seg, lo, hi in seg_x_ranges:
        domain = seg.split("/")[-1]
        c = DOMAIN_COLORS.get(domain, "#dddddd")
        ax.axvspan(lo, hi, alpha=0.25, color=c, zorder=0)
        # Label at midpoint, top
        midx = (lo + hi) / 2
        ax.text(
            midx,
            ax.get_ylim()[1] * 0.97 if ax.get_ylim()[1] > 1 else 3.0,
            domain,
            ha="center",
            va="top",
            fontsize=8,
            color="black",
            alpha=0.7,
            weight="bold",
        )

    # Live training trace (smoothed)
    al_avg = float(np.mean(al_live))
    xs, ys = smooth(req_idx.astype(float), al_live, args.smooth_window)
    ax.plot(
        xs,
        ys,
        color="tab:blue",
        linewidth=1.5,
        alpha=0.9,
        label=f"Training (live, avg={al_avg:.3f})",
        zorder=2,
    )

    # Frozen eval traces: one line per (selected checkpoint, eval domain).
    # In the reference figure each "step_X" is a single line on the focus eval.
    # Here we layer all eval domains for each chosen checkpoint, with focus_eval
    # bolder than the rest.
    for ck in chosen:
        for d in args.eval_domains:
            vals = frozen_grouped.get(ck, {}).get(d, [])
            if not vals:
                continue
            avg = mean(vals)
            color = EVAL_LINE_COLORS.get(d, "gray")
            lw = 2.0 if d == args.focus_eval else 1.0
            alpha = 0.95 if d == args.focus_eval else 0.5
            ax.axhline(
                avg,
                color=color,
                linewidth=lw,
                alpha=alpha,
                linestyle="--",
                label=f"Eval {ck}/{d} (avg={avg:.3f})",
            )

    # Offline shuffle baseline reference lines (2-tier).
    # round1 (120K) — dashed, round1_2 (240K) — dotted.
    for d, al in static_baselines["baseline_round1"].items():
        ax.axhline(
            al,
            color=EVAL_LINE_COLORS.get(d, "black"),
            linestyle="--",
            linewidth=1.5,
            alpha=0.7,
            label=f"offline shuffle 120K (=round1) on {d} = {al:.3f}",
        )
    for d, al in static_baselines["baseline_round1_2"].items():
        ax.axhline(
            al,
            color=EVAL_LINE_COLORS.get(d, "black"),
            linestyle=":",
            linewidth=2.0,
            alpha=0.85,
            label=f"offline shuffle 240K (=round1+round2) on {d} = {al:.3f}",
        )

    ax.set_xlabel("Request Index")
    ax.set_ylabel("Acceptance Length")
    ax.set_title(
        "Aurora online speculator: per-request AL during sequential domain shifts"
    )
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
