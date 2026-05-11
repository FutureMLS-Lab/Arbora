#!/usr/bin/env python3
"""4-round per-domain start/end AL progression for phase6_4round_codereuse.

Reads ``al_segment_bins.csv`` (both ``pct_1`` and ``reqs_1000`` binnings) and
plots, for each of the 5 domains:

  - **start** = mean_AL of first bin in the domain's segment (cold-start of
    the segment, after 4 segments of other domains)
  - **end** = mean_AL of last bin in the domain's segment (after a full
    24K-req segment of training on this domain)

across the 4 round occurrences (R1, R2, R3, R4). Diminishing-return /
saturation patterns show up here directly: if start values plateau, model
isn't gaining new capability from the n-th repeat-exposure.

The **code domain is the anchor** — uses the same round1/code.jsonl prompts
all 4 rounds — so its 4 starts/ends form a clean "epoch 4 of same prompts"
trajectory. Non-anchor domains alternate round1/* and round2/* prompts,
so their 4 trajectories include both "epoch effects" and "prompt-shift
effects" mixed together.

Output:
- stdout: code-anchor 4-round start/end table (pct_1 + reqs_1000)
- PNG   : 2-panel figure (pct_1 left / reqs_1000 right), 5 domains × {start, end}

Usage:
    python analysis/live_al_round_progression_4round.py \
        --csv experiments/Aurora-demo1/results/phase6_4round_codereuse_seed42/al_segment_bins.csv \
        --out experiments/Aurora-demo1/figures/phase6_4round_codereuse_seed42/live_al_round_progression.png
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

DOMAIN_ORDER = ["math", "code", "commonsense", "finance", "chat"]
DOMAIN_COLORS = {
    "math": "#3b7dd8",
    "code": "#e87c1f",
    "commonsense": "#5fab4a",
    "finance": "#c2453d",
    "chat": "#8c5fc4",
}
ANCHOR_DOMAIN = "code"


def load_seg_data(csv_path: Path, bin_kind: str) -> dict[int, dict]:
    max_idx: dict[int, int] = {}
    with csv_path.open() as f:
        for row in csv.DictReader(f):
            if row["bin_kind"] != bin_kind:
                continue
            s = int(row["seg_idx"])
            idx = int(row["bin_idx"])
            max_idx[s] = max(max_idx.get(s, -1), idx)

    seg_data: dict[int, dict] = defaultdict(dict)
    with csv_path.open() as f:
        for row in csv.DictReader(f):
            if row["bin_kind"] != bin_kind:
                continue
            s = int(row["seg_idx"])
            idx = int(row["bin_idx"])
            seg_data[s]["segment"] = row["segment"]
            if idx == 0:
                seg_data[s]["first"] = float(row["mean_AL"])
            elif idx == max_idx[s]:
                seg_data[s]["last"] = float(row["mean_AL"])
    return dict(seg_data)


def domain_round_data(seg_data: dict[int, dict]) -> dict[str, dict[str, list[float]]]:
    """domain → {'starts': [4 floats], 'ends': [4 floats]}.

    Missing first/last bin (e.g. seg 0's first bin if trainer hadn't yet emitted
    acc_len during the first 240 reqs of warmup) → NaN, so matplotlib skips it.
    """
    domain_segs: dict[str, list[int]] = defaultdict(list)
    for s in sorted(seg_data.keys()):
        domain_segs[seg_data[s]["segment"].split("/")[-1]].append(s)

    out: dict[str, dict[str, list[float]]] = {}
    nan = float("nan")
    for domain in DOMAIN_ORDER:
        segs = domain_segs.get(domain, [])
        if len(segs) < 4:
            continue
        out[domain] = {
            "starts": [seg_data[s].get("first", nan) for s in segs[:4]],
            "ends": [seg_data[s].get("last", nan) for s in segs[:4]],
        }
    return out


def _fmt(v: float) -> str:
    import math

    return "  N/A " if math.isnan(v) else f"{v:>6.3f}"


def print_anchor_table(csv_path: Path) -> None:
    print(
        f"=== anchor domain '{ANCHOR_DOMAIN}': 4-round start/end (same prompts every round) ==="
    )
    print(
        f"{'bin_kind':<12} | "
        f"{'R1 start':>8} {'R1 end':>7} | "
        f"{'R2 start':>8} {'R2 end':>7} | "
        f"{'R3 start':>8} {'R3 end':>7} | "
        f"{'R4 start':>8} {'R4 end':>7}"
    )
    print("-" * 105)
    for bin_kind in ["pct_1", "reqs_1000"]:
        seg_data = load_seg_data(csv_path, bin_kind)
        d = domain_round_data(seg_data).get(ANCHOR_DOMAIN)
        if d is None:
            continue
        parts = [f"{bin_kind:<12}"]
        for s, e in zip(d["starts"], d["ends"]):
            parts.append(f"{_fmt(s):>8} {_fmt(e):>7}")
        print(" | ".join(parts))


def _draw_trajectory_panel(ax, csv_path: Path, bin_kind: str = "pct_1") -> None:
    """Top panel: full live-AL trajectory across all 20 segments with
    ▼ markers at end-of-segment bins and ▲ markers at start-of-segment
    bins (the data points feeding the round-progression panels below).
    Domain-colored shading + R2/R3/R4 dividers."""
    rows = list(csv.DictReader(open(csv_path)))
    seg_bins: dict[int, dict[int, dict]] = defaultdict(dict)
    seg_name: dict[int, str] = {}
    for r in rows:
        if r["bin_kind"] != bin_kind:
            continue
        s = int(r["seg_idx"])
        seg_bins[s][int(r["bin_idx"])] = r
        seg_name[s] = r["segment"]
    seg_idxs = sorted(seg_bins.keys())
    if not seg_idxs:
        ax.text(0.5, 0.5, "(no bins)", ha="center", va="center",
                transform=ax.transAxes)
        return

    x_vals, y_vals = [], []
    seg_x_starts, seg_x_ends = {}, {}
    cur_x = 0
    for s in seg_idxs:
        bins = seg_bins[s]
        seg_x_starts[s] = cur_x
        for idx in sorted(bins.keys()):
            mean_al = float(bins[idx]["mean_AL"])
            if mean_al > 0:
                x_vals.append(cur_x)
                y_vals.append(mean_al)
            cur_x += 1
        seg_x_ends[s] = cur_x - 1

    import numpy as _np
    x_arr = _np.array(x_vals)
    y_arr = _np.array(y_vals)
    total_x = cur_x

    for s in seg_idxs:
        domain = seg_name[s].split("/")[-1]
        x0, x1 = seg_x_starts[s], seg_x_ends[s]
        round_n = (s // 5) + 1
        alpha = {1: 0.10, 2: 0.18, 3: 0.13, 4: 0.22}.get(round_n, 0.10)
        ax.axvspan(x0, x1, alpha=alpha,
                   color=DOMAIN_COLORS.get(domain, "#999"), zorder=0)
        if s > 0 and s % 5 == 0:
            ax.axvline(x0, color="#1a73e8", linestyle="--",
                       alpha=0.45, linewidth=1.0, zorder=1)
            ax.text(x0 + 1, 1.005, f"R{round_n} starts",
                    color="#1a73e8", fontsize=8.5, fontweight="bold",
                    va="bottom", transform=ax.get_xaxis_transform(),
                    zorder=10)

    ax.plot(x_arr, y_arr, color="#34495e", linewidth=1.0,
            alpha=0.85, zorder=4)

    # Markers at start (▲) and end (▼) of each domain segment
    for s in seg_idxs:
        domain = seg_name[s].split("/")[-1]
        col = DOMAIN_COLORS.get(domain, "#444")
        bins = seg_bins[s]
        sorted_idx = sorted(bins.keys())
        first_v = next((float(bins[i]["mean_AL"]) for i in sorted_idx
                        if float(bins[i]["mean_AL"]) > 0), None)
        last_v = next((float(bins[i]["mean_AL"]) for i in reversed(sorted_idx)
                       if float(bins[i]["mean_AL"]) > 0), None)
        if first_v is not None:
            x_first = seg_x_starts[s] + sorted_idx[0]
            ax.plot(x_first, first_v, marker="^", color=col,
                    markersize=7, markeredgecolor="white",
                    markeredgewidth=0.7, zorder=8)
        if last_v is not None:
            x_last = seg_x_starts[s] + sorted_idx[-1]
            ax.plot(x_last, last_v, marker="v", color=col,
                    markersize=7, markeredgecolor="white",
                    markeredgewidth=0.7, zorder=8)

    domain_handles = [
        plt.Line2D([], [], color=DOMAIN_COLORS[d], marker="s",
                   markersize=10, linestyle="None", label=d)
        for d in DOMAIN_ORDER
    ] + [
        plt.Line2D([], [], color="#444", marker="^", markersize=8,
                   linestyle="None", label="start of seg"),
        plt.Line2D([], [], color="#444", marker="v", markersize=8,
                   linestyle="None", label="end of seg"),
    ]
    ax.legend(handles=domain_handles, loc="lower right",
              fontsize=8, framealpha=0.95, ncol=2)
    ax.set_xlim(0, total_x)
    if y_arr.size:
        ax.set_ylim(0, max(y_arr.max() * 1.10, 4.0))
    ax.set_xlabel(f"bin index across all 20 segments (binning = {bin_kind})")
    ax.set_ylabel("binned mean acc_len")
    ax.set_title("Live-AL trajectory  "
                 "(▼ = end-of-seg data point;  ▲ = start-of-seg data point;  "
                 "rows in right panels are these dots collected per (domain, round))")
    ax.grid(True, linestyle=":", alpha=0.3)


def plot_progression(csv_path: Path, out_path: Path) -> None:
    """User-requested 2026-05-07 layout: top-row trajectory companion +
    bottom-row 1×2 round-progression panels (pct_1 + reqs_1000). Same
    domain colors across all panels — every dot in the top trajectory
    is plotted as a (round, AL) point in one of the bottom panels."""
    fig = plt.figure(figsize=(15, 11))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.1], hspace=0.32)
    ax_traj = fig.add_subplot(gs[0, :])
    _draw_trajectory_panel(ax_traj, csv_path, bin_kind="pct_1")

    rounds = [1, 2, 3, 4]
    bottom_axes = [fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]
    for ax, bin_kind in zip(bottom_axes, ["pct_1", "reqs_1000"]):
        seg_data = load_seg_data(csv_path, bin_kind)
        per_domain = domain_round_data(seg_data)
        for domain in DOMAIN_ORDER:
            d = per_domain.get(domain)
            if d is None:
                continue
            color = DOMAIN_COLORS[domain]
            is_anchor = domain == ANCHOR_DOMAIN
            lw_end = 3.2 if is_anchor else 1.7
            lw_start = 2.6 if is_anchor else 1.2
            mk_end = 9 if is_anchor else 6
            mk_start = 8 if is_anchor else 5
            ax.plot(rounds, d["ends"], "o-", color=color,
                    linewidth=lw_end, markersize=mk_end,
                    label=f"{domain} end" + (" (anchor)" if is_anchor else ""))
            ax.plot(rounds, d["starts"], "s--", color=color,
                    linewidth=lw_start, markersize=mk_start, alpha=0.75,
                    label=f"{domain} start" + (" (anchor)" if is_anchor else ""))
        ax.set_title(f"Round progression  (bin_kind = {bin_kind})", fontsize=10)
        ax.set_xlabel("round occurrence (R1 = 1st time domain seen, R4 = 4th)")
        ax.set_ylabel("mean AL  (start = ▲, end = ▼ from top trajectory)")
        ax.set_xticks(rounds)
        ax.grid(True, linestyle=":", alpha=0.4)
    bottom_axes[1].legend(loc="lower right", fontsize=7, ncol=2)

    run_tag = csv_path.parent.name
    fig.suptitle(
        f"{run_tag}: per-round start/end live-AL progression with trajectory companion\n"
        "Top = full live-AL trajectory with start/end markers per segment;  "
        "Bottom-left = pct_1 round progression;  Bottom-right = reqs_1000 round progression\n"
        "(bold = code anchor; thin = non-anchor domains alternating round1/round2 prompts)",
        fontsize=11, fontweight="bold", y=0.995,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"\n  PNG: {out_path}")


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--csv",
        type=Path,
        required=True,
        help="al_segment_bins.csv from al_segment_bins.py",
    )
    ap.add_argument("--out", type=Path, required=True, help="output PNG path")
    args = ap.parse_args()

    if not args.csv.exists():
        print(f"FATAL: {args.csv} missing", file=sys.stderr)
        return 1

    print_anchor_table(args.csv)
    plot_progression(args.csv, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
