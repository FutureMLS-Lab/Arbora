#!/usr/bin/env python3
"""Phase 8 replay-mitigation trajectory plots — full AL curve + 3-way overlay.

Phase 8 has 15-segment runs:
  R1 phase = math + replay_after_math + code + replay_after_code + cs +
             replay_after_cs + fin + replay_after_fin + chat + replay_after_chat
  R2 phase = math + code + cs + fin + chat   (NO replay)

Outputs (per Phase 8 run):
  figures/<run>/01_acc_len_trajectory.png
      Smoothed AL across the entire run with domain shading + replay-slot
      vertical markers. Companion to Phase 7 sequential's 01_acc_len_full_trajectory.png.

  figures/<run>/03_forgetting_R1_vs_R2.png
      Per-domain end_R1 → start_R2 forgetting drop bar (single-run view; the
      3-way comparison lives in compare_replay_3way.py output).

3-way overlay output (across runs):
  figures/comparison_phase8/02_trajectory_3way.png
      Overlays sequential / VariantA / VariantB' AL trajectories on a common
      x-axis (normalized). Domain shading taken from sequential layout.
      THIS is the "trend graph" requested — shows where R1, R2, and recap
      segments fall and how AL evolves through them per variant.

Usage:
  python plot_phase8_replay_trajectory.py \
      --run phase8_replay_seed42 \
      --out-dir experiments/Aurora-demo1/figures/phase8_replay_seed42

  python plot_phase8_replay_trajectory.py --three-way \
      --runs phase7_llama_sequential_seed42 phase8_replay_seed42 phase8_replay_reservoir_seed42 \
      --out experiments/Aurora-demo1/figures/comparison_phase8/02_trajectory_3way.png
"""
from __future__ import annotations

import argparse
import csv
import datetime
import re
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

DOMAINS = ["math", "code", "commonsense", "finance", "chat"]
DOMAIN_COLORS = {
    "math": "#1f77b4",
    "code": "#ff7f0e",
    "commonsense": "#2ca02c",
    "finance": "#d62728",
    "chat": "#9467bd",
}
REPLAY_COLOR = "#888888"

_TS_PATTERNS = [
    re.compile(r"\[?(\d{4}-\d{2}-\d{2})[ T](\d{2}:\d{2}:\d{2})[.,](\d+)\]?"),
    re.compile(r"\[?(\d{4}-\d{2}-\d{2})[ T](\d{2}:\d{2}:\d{2})()\]?"),
]


def _parse_line_ts(line):
    for pat in _TS_PATTERNS:
        m = pat.search(line)
        if not m:
            continue
        date_s, time_s, frac_s = m.group(1), m.group(2), m.group(3)
        try:
            dt = datetime.datetime.strptime(f"{date_s} {time_s}", "%Y-%m-%d %H:%M:%S")
            if frac_s:
                dt = dt + datetime.timedelta(milliseconds=int(frac_s.ljust(3, "0")[:3]))
            return dt.timestamp()
        except ValueError:
            continue
    return None


def parse_acc_len(tsv_path):
    accs, acc_lens, step_ts = [], [], []
    n_with_ts = 0
    with open(tsv_path) as f:
        for line in f:
            m = re.search(r"acc=([\d.]+),\s*acc_len=([\d.]+)", line)
            if m:
                accs.append(float(m.group(1)))
                acc_lens.append(float(m.group(2)))
                ts = _parse_line_ts(line)
                step_ts.append(ts if ts is not None else float("nan"))
                if ts is not None:
                    n_with_ts += 1
    if not acc_lens:
        return np.array([]), np.array([]), None
    accs = np.array(accs)
    acc_lens = np.array(acc_lens)
    if n_with_ts < 0.95 * len(acc_lens):
        return accs, acc_lens, None
    step_ts = np.array(step_ts, dtype=float)
    if np.isnan(step_ts).any():
        last = step_ts[~np.isnan(step_ts)][0]
        for i in range(len(step_ts)):
            if np.isnan(step_ts[i]):
                step_ts[i] = last
            else:
                last = step_ts[i]
    _, uniq = np.unique(step_ts, return_index=True)
    uniq.sort()
    if len(uniq) < len(step_ts):
        step_ts = step_ts[uniq]
        acc_lens = acc_lens[uniq]
        accs = accs[uniq]
    return accs, acc_lens, step_ts


def parse_segments(timeline_csv):
    """Return list of (segment, start_unix, end_unix, exit_code)."""
    rows = list(csv.DictReader(open(timeline_csv)))
    return [
        (r["segment"], int(r["start_unix"]), int(r["end_unix"]), int(r["exit_code"]))
        for r in rows
    ]


def step_ranges(step_ts, segs):
    """Map each segment to a (s0, s1) step index range using timestamps."""
    ranges = []
    for _, t0, t1, _ in segs:
        in_seg = np.where((step_ts >= t0) & (step_ts <= t1))[0]
        if len(in_seg) == 0:
            ranges.append((0, 0))
        else:
            ranges.append((int(in_seg[0]), int(in_seg[-1]) + 1))
    return ranges


def smooth(arr, window):
    if len(arr) < window:
        return arr
    return np.convolve(arr, np.ones(window) / window, mode="valid")


def setup_style():
    mpl.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "font.family": "DejaVu Sans",
        "font.size": 12,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "legend.fontsize": 10,
        "legend.frameon": False,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
    })


def fig_single_run_trajectory(acc_lens, segs, ranges, out_path):
    fig, ax = plt.subplots(figsize=(15, 5.5))
    total_steps = len(acc_lens)
    for i, ((segname, _, _, _), (s0, s1)) in enumerate(zip(segs, ranges)):
        if s1 <= s0:
            continue
        domain = segname.split("/")[-1]
        is_replay = domain.startswith("replay_after_")
        color = REPLAY_COLOR if is_replay else DOMAIN_COLORS.get(domain, "#999")
        alpha = 0.18 if is_replay else 0.10
        if "round2" in segname:
            alpha = 0.28  # darker R2 to show round split visually
        ax.axvspan(s0, s1, alpha=alpha, color=color, zorder=0,
                   hatch="///" if is_replay else None,
                   edgecolor="none")

    # Trajectory
    sm = smooth(acc_lens, 200)
    x = np.arange(len(acc_lens))
    x_sm = x[len(x) - len(sm):]
    ax.plot(x, acc_lens, color="#999", linewidth=0.4, alpha=0.35,
            label="raw (per step)", zorder=2)
    ax.plot(x_sm, sm, color="#c0392b", linewidth=1.6,
            label="smoothed (window=200)", zorder=5)

    # Round 2 begins divider — find first round2 segment
    r2_idx = next(
        (i for i, ((s, _, _, _), _) in enumerate(zip(segs, ranges))
         if s.startswith("round2/")),
        None,
    )
    if r2_idx is not None:
        r2_x = ranges[r2_idx][0]
        ax.axvline(r2_x, color="#1a73e8", linestyle="-", alpha=0.55,
                   linewidth=1.6, zorder=4)
        ax.text(r2_x + 200, 0.05, "  Round 2 begins",
                color="#1a73e8", fontsize=10, fontweight="bold",
                va="bottom", transform=ax.get_xaxis_transform(), zorder=10)

    # Segment domain labels at top
    ymax = max(acc_lens.max() * 1.10, 4.0)
    for (segname, _, _, _), (s0, s1) in zip(segs, ranges):
        if s1 <= s0:
            continue
        x_mid = (s0 + s1) / 2
        domain = segname.split("/")[-1]
        is_replay = domain.startswith("replay_after_")
        label = "▼replay" if is_replay else domain
        is_r2 = "round2" in segname
        color = (REPLAY_COLOR if is_replay
                 else DOMAIN_COLORS.get(domain, "#444"))
        weight = "bold" if is_r2 and not is_replay else "normal"
        ax.text(x_mid, ymax * 0.97, label,
                ha="center", va="top",
                fontsize=8 if is_replay else 9,
                color=color, fontweight=weight,
                rotation=0)

    ax.axhline(y=1.0, color="#888888", linestyle=":",
               alpha=0.7, linewidth=1, label="random init baseline")
    ax.set_ylim(0, ymax)
    ax.set_xlim(0, total_steps)
    ax.set_xlabel("Trainer step")
    ax.set_ylabel("acc_len")
    ax.set_title("Phase 8 replay-mitigation: full live-AL trajectory across 15 segments\n"
                 "(R1 phase: 5 domains + 5 replay slots interleaved;  R2 phase: 5 plain domains;  "
                 "hatched = replay slot)")
    ax.legend(loc="lower right", framealpha=0.95)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  PNG: {out_path}")


def fig_3way_trajectory(run_specs, out_path):
    """Overlay AL trajectories for sequential / A / B' on common normalized x.

    Parameters
    ----------
    run_specs : list of (label, color, run_name) tuples
    out_path : Path
    """
    fig, ax = plt.subplots(figsize=(16, 6.0))

    # Use the first run (sequential) as the reference for domain shading.
    seq_label, seq_color, seq_run = run_specs[0]
    base = Path("experiments/Aurora-demo1/results") / seq_run
    seq_segs = parse_segments(base / "traffic_timeline.csv")
    _, seq_acc, seq_ts = parse_acc_len(base / "acc_len_per_step.tsv")
    if seq_ts is None:
        print(f"WARN: {seq_run} tsv has no timestamps; cannot align seg ranges")
        return
    seq_ranges = step_ranges(seq_ts, seq_segs)
    seq_total = len(seq_acc)
    for (segname, _, _, _), (s0, s1) in zip(seq_segs, seq_ranges):
        if s1 <= s0:
            continue
        domain = segname.split("/")[-1]
        if domain.startswith("replay_after_"):
            continue  # sequential has no replays — skip
        x0 = s0 / seq_total
        x1 = s1 / seq_total
        is_r2 = "round2" in segname
        ax.axvspan(x0, x1,
                   alpha=0.10 if not is_r2 else 0.20,
                   color=DOMAIN_COLORS.get(domain, "#999"),
                   zorder=0)
        x_mid = (x0 + x1) / 2
        weight = "bold" if is_r2 else "normal"
        ax.text(x_mid, 1.005, domain,
                ha="center", va="bottom",
                fontsize=9, color=DOMAIN_COLORS.get(domain, "#444"),
                fontweight=weight, transform=ax.get_xaxis_transform())

    r2_idx = next(
        (i for i, ((s, _, _, _), _) in enumerate(zip(seq_segs, seq_ranges))
         if s.startswith("round2/")),
        None,
    )
    if r2_idx is not None:
        r2_x = seq_ranges[r2_idx][0] / seq_total
        ax.axvline(r2_x, color="#1a73e8", linestyle="-",
                   alpha=0.45, linewidth=1.6, zorder=2)
        ax.text(r2_x + 0.005, 0.04, "  Round 2 begins",
                color="#1a73e8", fontsize=10, fontweight="bold",
                va="bottom", transform=ax.get_xaxis_transform(), zorder=10)

    # Plot each run's smoothed AL on normalized x
    for label, color, run in run_specs:
        base = Path("experiments/Aurora-demo1/results") / run
        if not (base / "acc_len_per_step.tsv").exists():
            print(f"WARN: missing tsv for {run}; skipping")
            continue
        _, acc, ts = parse_acc_len(base / "acc_len_per_step.tsv")
        sm = smooth(acc, 200)
        x = np.arange(len(acc)) / len(acc)
        x_sm = x[len(x) - len(sm):]
        ax.plot(x_sm, sm, color=color, linewidth=2.2,
                alpha=0.92, label=label, zorder=5)

        # Mark replay slot positions for non-sequential runs
        if "replay" in run:
            segs = parse_segments(base / "traffic_timeline.csv")
            ranges = step_ranges(ts, segs) if ts is not None else None
            if ranges:
                total = len(acc)
                for (segname, _, _, _), (s0, s1) in zip(segs, ranges):
                    if "replay_after_" not in segname:
                        continue
                    x0 = s0 / total
                    x1 = s1 / total
                    ax.axvspan(x0, x1, alpha=0.13, color=color,
                               hatch="///", edgecolor="none", zorder=1)

    ax.axhline(y=1.0, color="#888", linestyle=":",
               alpha=0.7, linewidth=1, label="random init baseline (acc_len=1.0)")
    ax.set_xlim(0, 1)
    ymax = 4.2
    ax.set_ylim(0.3, ymax)
    ax.set_xlabel("Normalized trainer-step progress (per run; 0 = run start, 1 = run end)")
    ax.set_ylabel("Smoothed acc_len (window=200)")
    ax.set_title("Phase 8 RQ3 trajectory comparison: sequential vs replay variants\n"
                 "(domain shading = sequential's R1+R2 layout;  hatched bands = replay slots inserted in A and B')")
    ax.legend(loc="lower right", fontsize=10, framealpha=0.95)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  PNG: {out_path}")


def main():
    setup_style()
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("single", help="single-run trajectory figure")
    p1.add_argument("--run", required=True)
    p1.add_argument("--out", required=True, type=Path)

    p2 = sub.add_parser("threeway", help="3-way overlay")
    p2.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    if args.cmd == "single":
        base = Path("experiments/Aurora-demo1/results") / args.run
        segs = parse_segments(base / "traffic_timeline.csv")
        _, acc, ts = parse_acc_len(base / "acc_len_per_step.tsv")
        if ts is None:
            print(f"WARN: tsv lacks timestamps; using approximate per-segment mapping")
            # Fallback: even split
            ranges = []
            n = len(acc)
            for i in range(len(segs)):
                ranges.append((int(i * n / len(segs)), int((i + 1) * n / len(segs))))
        else:
            ranges = step_ranges(ts, segs)
        fig_single_run_trajectory(acc, segs, ranges, args.out)
    else:
        run_specs = [
            ("Sequential baseline (Phase 7 Llama)", "#7f8c8d", "phase7_llama_sequential_seed42"),
            ("Variant A: stratified per-domain", "#1f77b4", "phase8_replay_seed42"),
            ("Variant B': 1% reservoir cumulative", "#2ca02c", "phase8_replay_reservoir_seed42"),
        ]
        fig_3way_trajectory(run_specs, args.out)


if __name__ == "__main__":
    main()
