#!/usr/bin/env python3
"""Codetwice vs 4round_codereuse — anchor (code) re-exposure comparison.

The decisive paper figure for "forgetting is gated by time-isolation, not
by data identity":

- Both experiments train on the **same** ``round1/code.jsonl`` prompts
  (md5-verified byte-identical, ``--no-shuffle``, ``--temperature 0``).
- The only difference is **how many non-code segments separate the two code
  occurrences**:
    * codetwice (called "1round" colloquially): code¹ → code² (BACK-TO-BACK,
      0 segments in between)
    * 4round_codereuse: code (R1) → math/cs/fin/chat (4 segments, ~ 4 hours
      of training on other domains) → code (R2)

For each experiment, extract the **first 1%** and **last 1%** ``mean_AL``
of the first two code segments (pct_1 binning, ~240 reqs per bin).

Plot 4 abstract time points per experiment:

    code1_start  code1_end  ──── isolation ────  code2_start  code2_end

The "isolation" gap is what determines forgetting:
- codetwice: gap = 0 segments → expected drop ≈ 0 (no forget evidence)
- 4round:   gap = 4 segments → expected drop ≈ 0.4 (real forgetting)

Output:
- stdout: 4×4 table comparing the two experiments
- PNG: 1-panel comparison plot, two trajectories with isolation drop annotated

Usage:
    python analysis/compare_codetwice_vs_4round_anchor.py \
        --codetwice-csv experiments/Aurora-demo1/results/phase6_codetwice_seed42/al_segment_bins.csv \
        --fourround-csv experiments/Aurora-demo1/results/phase6_4round_codereuse_seed42/al_segment_bins.csv \
        --out experiments/Aurora-demo1/figures/phase6_anchor_isolation_comparison.png
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt


def first_two_code_seg_indices(csv_path: Path) -> list[int]:
    """Return the seg_idx of the first two segments whose domain == 'code'."""
    seen: list[int] = []
    seen_seg_ids: set[int] = set()
    with csv_path.open() as f:
        for row in csv.DictReader(f):
            s = int(row["seg_idx"])
            if s in seen_seg_ids:
                continue
            domain = row["segment"].split("/")[-1]
            if domain == "code":
                seen.append(s)
                seen_seg_ids.add(s)
                if len(seen) == 2:
                    break
            else:
                seen_seg_ids.add(s)
    return seen


def get_pct1_bins(csv_path: Path, seg_idx: int) -> tuple[float, float, int, int]:
    """Return (mean_AL_bin_0, mean_AL_bin_99, n_steps_bin_0, n_steps_bin_99)."""
    bin0_mean = bin99_mean = float("nan")
    bin0_n = bin99_n = 0
    with csv_path.open() as f:
        for row in csv.DictReader(f):
            if int(row["seg_idx"]) != seg_idx:
                continue
            if row["bin_kind"] != "pct_1":
                continue
            idx = int(row["bin_idx"])
            if idx == 0:
                bin0_mean = float(row["mean_AL"])
                bin0_n = int(row["n_steps"])
            elif idx == 99:
                bin99_mean = float(row["mean_AL"])
                bin99_n = int(row["n_steps"])
    return bin0_mean, bin99_mean, bin0_n, bin99_n


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--codetwice-csv", type=Path, required=True)
    ap.add_argument("--fourround-csv", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    runs = {
        "codetwice  (back-to-back, 0 non-code segs in between)":     args.codetwice_csv,
        "4round_codereuse  (4 non-code segs in between)": args.fourround_csv,
    }

    data: dict[str, dict] = {}
    for label, path in runs.items():
        if not path.exists():
            print(f"FATAL: {path} missing", file=sys.stderr)
            return 1
        seg_indices = first_two_code_seg_indices(path)
        if len(seg_indices) < 2:
            print(f"FATAL: {path} has < 2 code segments", file=sys.stderr)
            return 1
        s1, s2 = seg_indices
        b1_0, b1_99, n1_0, n1_99 = get_pct1_bins(path, s1)
        b2_0, b2_99, n2_0, n2_99 = get_pct1_bins(path, s2)
        data[label] = {
            "seg_indices": (s1, s2),
            "code1_start": (b1_0,  n1_0),
            "code1_end":   (b1_99, n1_99),
            "code2_start": (b2_0,  n2_0),
            "code2_end":   (b2_99, n2_99),
            "drop_btw":    b1_99 - b2_0,   # isolation drop = end1 − start2
            "gain_within_seg2": b2_99 - b2_0,
        }

    # --- print table ---
    print(f"=== anchor (code) re-exposure: codetwice vs 4round_codereuse ===")
    print(f"{'experiment':<55} | {'code1 segs':>11} | "
          f"{'code1_start':>11} {'code1_end':>10} | {'code2_start':>11} {'code2_end':>10} | "
          f"{'isolation drop':>15} | {'within-seg2 gain':>17}")
    print("-" * 165)
    for label, d in data.items():
        s1, s2 = d["seg_indices"]
        print(f"{label:<55} | "
              f"{f'{s1}, {s2}':>11} | "
              f"{d['code1_start'][0]:>11.3f} {d['code1_end'][0]:>10.3f} | "
              f"{d['code2_start'][0]:>11.3f} {d['code2_end'][0]:>10.3f} | "
              f"{d['drop_btw']:>+15.3f} | "
              f"{d['gain_within_seg2']:>+17.3f}")

    # --- plot ---
    fig, ax = plt.subplots(figsize=(11, 6))

    x_positions = [1, 2, 3, 4]
    x_labels = ["code¹ start\n(1% bin 0)", "code¹ end\n(1% bin 99)",
                "code² start\n(1% bin 0)", "code² end\n(1% bin 99)"]

    colors = ["#e87c1f", "#3b7dd8"]  # orange = codetwice, blue = 4round
    line_styles = ["-", "--"]
    markers = ["o", "s"]

    for i, (label, d) in enumerate(data.items()):
        ys = [d["code1_start"][0], d["code1_end"][0],
              d["code2_start"][0], d["code2_end"][0]]
        # Plot the in-segment portions (1→2 and 3→4) solid
        ax.plot([x_positions[0], x_positions[1]], [ys[0], ys[1]],
                line_styles[i], color=colors[i], linewidth=2.5, marker=markers[i],
                markersize=10, label=label)
        ax.plot([x_positions[2], x_positions[3]], [ys[2], ys[3]],
                line_styles[i], color=colors[i], linewidth=2.5, marker=markers[i],
                markersize=10)
        # Plot the isolation gap (2→3) as a thin connector + drop annotation
        ax.plot([x_positions[1], x_positions[2]], [ys[1], ys[2]],
                ":", color=colors[i], linewidth=1.4, alpha=0.7)
        # value labels
        for xp, y in zip(x_positions, ys):
            ax.text(xp, y + 0.06, f"{y:.3f}", ha="center", va="bottom",
                    fontsize=9, color=colors[i], alpha=0.9)
        # Annotate the isolation drop
        mid_x = (x_positions[1] + x_positions[2]) / 2
        mid_y = (ys[1] + ys[2]) / 2
        ax.annotate(f"isolation drop\n= {d['drop_btw']:+.3f}",
                    xy=(mid_x, mid_y),
                    xytext=(mid_x, mid_y - 0.45 + i * 0.15),
                    ha="center", fontsize=10, color=colors[i],
                    fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.3",
                              facecolor="white", edgecolor=colors[i], alpha=0.85))

    # Vertical separator between code¹ and code² regions
    ax.axvline(x=2.5, color="gray", linestyle=":", alpha=0.5, linewidth=1)
    ax.text(2.5, ax.get_ylim()[1] * 0.96 if ax.get_ylim()[1] > 0 else 3.0,
            "← code¹ segment    │    code² segment →",
            ha="center", va="top", fontsize=9, color="gray", alpha=0.85)

    ax.set_xticks(x_positions)
    ax.set_xticklabels(x_labels, fontsize=9)
    ax.set_ylabel("mean acc_len  (pct_1 binning, first/last 1% of segment)")
    ax.set_xlabel("relative position within / across the two code segments")
    ax.set_title("Anchor (code) re-exposure: codetwice (back-to-back) vs 4round_codereuse (4-seg gap)\n"
                 "Same round1/code.jsonl prompts (byte-identical) — only difference is the isolation gap",
                 fontsize=11)
    ax.legend(loc="lower right", fontsize=10, framealpha=0.9)
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.set_xlim(0.5, 4.5)

    plt.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.out, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"\n  PNG: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
