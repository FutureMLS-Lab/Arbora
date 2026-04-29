#!/usr/bin/env python3
"""Plot acc_len trajectory with REQUESTS-served on the X-axis (not trainer steps).

Each segment serves exactly 24K requests over a known time window. Trainer
runs in parallel, ~uniform step rate. Convert step → cumulative requests
linearly within each segment so the X-axis is interpretable as
"requests served by SGLang", which is the natural ablation axis for
Aurora-style online training.

Output: experiments/Aurora-demo1/results/sequential_seed42_FINAL_*/figures/
        06_AL_vs_requests.png
"""
import sys
import re
import csv
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np

DOMAINS = ["math", "code", "commonsense", "finance", "chat"]
SEGMENTS = [f"round{r}/{d}" for r in (1, 2) for d in DOMAINS]
PER_SEG_REQUESTS = 24000


def setup_style():
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 300, "savefig.bbox": "tight",
        "font.family": "DejaVu Sans", "font.size": 12,
        "axes.titlesize": 15, "axes.titleweight": "bold", "axes.labelsize": 13,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.25, "grid.linestyle": "--",
        "legend.fontsize": 11, "legend.frameon": False,
        "xtick.labelsize": 11, "ytick.labelsize": 11,
    })


def smooth(arr, window):
    if len(arr) < window:
        return arr
    return np.convolve(arr, np.ones(window) / window, mode="valid")


def main():
    base = Path("experiments/Aurora-demo1/results")
    backups = sorted(base.glob("sequential_seed42_FINAL_*"))
    bdir = backups[-1]
    print(f"Backup: {bdir}")

    acc_lens = []
    with open(bdir / "acc_len_per_step.tsv") as f:
        for line in f:
            m = re.search(r"acc_len=([\d.]+)", line)
            if m:
                acc_lens.append(float(m.group(1)))
    acc_lens = np.array(acc_lens)
    total_steps = len(acc_lens)

    rows = list(csv.DictReader(open(bdir / "traffic_timeline.csv")))
    t0 = int(rows[0]["start_unix"])
    total_s = int(rows[-1]["end_unix"]) - t0

    # Detect actual segment transitions in trainer-step coordinate by finding
    # the 9 sharpest drops in smoothed acc_len. SGLang time-based mapping is
    # offset by mooncake buffer lag (trainer sees new domain ~1-2K steps after
    # sglang switches). Detection-based boundaries align with curve drops.
    sm = smooth(acc_lens, 100)
    grad = np.diff(sm)
    cand = np.argsort(grad)  # most negative first
    boundaries = []
    for c in cand:
        idx = int(c) + 50  # smoothing offset
        if 200 < idx < total_steps - 200:
            if all(abs(idx - b) > 800 for b in boundaries):
                boundaries.append(idx)
                if len(boundaries) >= 9:
                    break
    boundaries.sort()

    seg_step_ranges = []
    prev = 0
    for b in boundaries + [total_steps]:
        seg_step_ranges.append((prev, b))
        prev = b

    # Convert each trainer step to cumulative requests served
    cum_req_per_step = np.zeros(total_steps, dtype=float)
    for i, (s0, s1) in enumerate(seg_step_ranges):
        n = s1 - s0
        if n <= 0:
            continue
        seg_req_start = i * PER_SEG_REQUESTS
        cum_req_per_step[s0:s1] = seg_req_start + (np.arange(n) / n) * PER_SEG_REQUESTS

    # End-of-segment AL points (skip last 5% as transition margin to avoid
    # leaking into next segment, take 15% window before that as steady-state)
    end_AL = []
    end_REQ = []
    for i, (s0, s1) in enumerate(seg_step_ranges):
        n = s1 - s0
        margin = max(int(n * 0.05), 30)
        win = max(int(n * 0.15), 100)
        end = s1 - margin
        start = max(s0, end - win)
        tail = acc_lens[start:end]
        if len(tail) == 0:
            tail = acc_lens[s0:s1]
        end_AL.append(tail.mean())
        # Marker positioned 5% before segment boundary to reflect that the
        # measurement is "just before the next-domain transition"
        end_REQ.append((i + 1) * PER_SEG_REQUESTS - int(PER_SEG_REQUESTS * 0.05))

    setup_style()
    fig, ax = plt.subplots(figsize=(15, 5.8))
    cmap = plt.cm.tab20

    # Background segment shading
    for i, (s0, s1) in enumerate(seg_step_ranges):
        x0 = i * PER_SEG_REQUESTS / 1000          # in thousands
        x1 = (i + 1) * PER_SEG_REQUESTS / 1000
        ax.axvspan(x0, x1, alpha=0.10, color=cmap(i * 2))

    # Raw + smoothed AL
    x = cum_req_per_step / 1000  # in K
    ax.plot(x, acc_lens, color="#9aa0a6", linewidth=0.4, alpha=0.55, label="raw")
    sm = smooth(acc_lens, 200)
    ax.plot(x[len(x) - len(sm):], sm, color="#c0392b", linewidth=2.0, label="smoothed (window=200)")

    # End-of-segment markers
    for i, (er, ea) in enumerate(zip(end_REQ, end_AL)):
        ax.plot(er / 1000, ea, "o", color="black", markersize=8,
                markerfacecolor="white", markeredgewidth=1.6, zorder=10)
        ax.annotate(f"{ea:.2f}", (er / 1000, ea),
                    textcoords="offset points", xytext=(0, 12), ha="center",
                    fontsize=9, fontweight="bold")

    # Segment labels at top
    ymax = max(acc_lens.max() * 1.10, 4.2)
    for i, seg in enumerate(SEGMENTS):
        x_mid = (i + 0.5) * PER_SEG_REQUESTS / 1000
        ax.text(x_mid, ymax * 0.97, seg.split("/")[-1],
                ha="center", va="top", fontsize=9, alpha=0.85,
                fontweight="bold" if i >= 5 else "normal",
                color="#1a73e8" if i >= 5 else "#5f6368")

    # Round 2 divider
    r2_start = 5 * PER_SEG_REQUESTS / 1000
    ax.axvline(r2_start, color="#1a73e8", linestyle="-", alpha=0.45, linewidth=1.8)
    ax.text(r2_start, ymax * 0.06, "  Round 2 begins\n  (revisit each domain)",
            color="#1a73e8", fontsize=11, fontweight="bold", va="bottom")

    # Mark each segment boundary
    for i in range(1, 10):
        ax.axvline(i * PER_SEG_REQUESTS / 1000, color="black", linestyle=":",
                   alpha=0.30, linewidth=0.7)

    ax.axhline(y=1.0, color="#c0392b", linestyle="--", alpha=0.4, linewidth=1,
               label="random init baseline (acc_len=1.0)")

    ax.set_xlabel("Requests served by SGLang (K)")
    ax.set_ylabel("acc_len")
    ax.set_title("Aurora online training: acc_len trajectory across 240K requests\n"
                 "(2 rounds × 5 domains × 24K req per segment)")
    ax.legend(loc="lower right")
    ax.set_xlim(0, 240)
    ax.set_ylim(0, ymax)
    ax.set_xticks(np.arange(0, 241, 24))
    ax.set_xticklabels([str(int(t)) for t in np.arange(0, 241, 24)])

    run_tag = bdir.name.split("_FINAL_")[0]
    fig_dir = Path("experiments/Aurora-demo1/figures") / run_tag
    fig_dir.mkdir(exist_ok=True)
    out = fig_dir / "06_AL_vs_requests.png"
    plt.savefig(out)
    plt.close()
    print(f"  -> {out}")

    # Also write the end_AL table indexed by request count for paper
    print("\nEnd-of-segment AL by cumulative requests:")
    print(f"{'cum_req':>10s}  {'segment':22s}  {'end_AL':>8s}")
    for i, (er, ea) in enumerate(zip(end_REQ, end_AL)):
        print(f"{er:>10d}  {SEGMENTS[i]:22s}  {ea:8.3f}")


if __name__ == "__main__":
    main()
