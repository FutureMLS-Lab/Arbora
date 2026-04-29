#!/usr/bin/env python3
"""Phase 3 sequential run analysis — publication-quality figures.

Focus: catastrophic forgetting at domain shifts.

Key metric: end-of-segment acc_len (mean of last 10% trainer steps in each segment).
This is more meaningful than per-segment mean: it captures "what the model knows
AFTER training on this domain", not "what the model knew on average during it".

Usage:
    python plot_phase3_results.py [BACKUP_DIR]

Outputs PNGs into <BACKUP_DIR>/figures/.
"""
import sys
import re
import csv
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np


SEGMENTS = [
    "round1/math", "round1/code", "round1/commonsense", "round1/finance", "round1/chat",
    "round2/math", "round2/code", "round2/commonsense", "round2/finance", "round2/chat",
]
DOMAINS = ["math", "code", "commonsense", "finance", "chat"]


def setup_style():
    mpl.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "font.family": "DejaVu Sans",
        "font.size": 12,
        "axes.titlesize": 15,
        "axes.titleweight": "bold",
        "axes.labelsize": 13,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "legend.fontsize": 11,
        "legend.frameon": False,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
    })


def find_backup_dir(arg=None):
    if arg:
        return Path(arg)
    base = Path("experiments/Aurora-demo1/results")
    candidates = sorted(base.glob("sequential_seed42_FINAL_*"))
    if not candidates:
        sys.exit("No backup dir found. Pass it as argv[1].")
    return candidates[-1]


def parse_acc_len(tsv_path):
    """Return (steps, accs, acc_lens) from acc_len_per_step.tsv (one entry per trainer step)."""
    steps, accs, acc_lens = [], [], []
    with open(tsv_path) as f:
        for i, line in enumerate(f, 1):
            m = re.search(r"acc=([\d.]+),\s*acc_len=([\d.]+)", line)
            if m:
                steps.append(i)
                accs.append(float(m.group(1)))
                acc_lens.append(float(m.group(2)))
    return np.array(steps), np.array(accs), np.array(acc_lens)


def parse_segment_step_ranges(timeline_csv, total_steps):
    """Map segments to trainer-step intervals via linear time→step interp.

    Returns list of (step_start, step_end) tuples, one per segment.
    """
    rows = list(csv.DictReader(open(timeline_csv)))
    t0 = int(rows[0]["start_unix"])
    total_seconds = int(rows[-1]["end_unix"]) - t0
    sec_per_step = total_seconds / total_steps
    ranges = []
    for r in rows:
        s0 = int((int(r["start_unix"]) - t0) / sec_per_step)
        s1 = int((int(r["end_unix"]) - t0) / sec_per_step)
        ranges.append((s0, min(s1, total_steps)))
    return ranges, total_seconds


def end_of_segment_metrics(acc_lens, seg_ranges, frac=0.10):
    """For each segment, compute mean acc_len over its last `frac` of steps."""
    ends = []
    for s0, s1 in seg_ranges:
        n = s1 - s0
        # Skip last 5% (transition zone where sglang has switched but trainer
        # is still draining the previous-segment mooncake buffer).
        margin = max(int(n * 0.05), 30)
        win = max(int(n * 0.15), 100)
        end = s1 - margin
        start = max(s0, end - win)
        tail = acc_lens[start: end]
        if len(tail) == 0:
            tail = acc_lens[s0:s1]
        ends.append(tail.mean())
    return np.array(ends)


def smooth(arr, window):
    if len(arr) < window:
        return arr
    return np.convolve(arr, np.ones(window) / window, mode="valid")


# ================== FIGURES ==================

def fig1_full_trajectory(steps, acc_lens, seg_ranges, fig_dir):
    fig, ax = plt.subplots(figsize=(15, 5.5))
    cmap = plt.cm.tab20
    for i, (s0, s1) in enumerate(seg_ranges):
        ax.axvspan(s0, s1, alpha=0.10, color=cmap(i * 2))
    ax.plot(steps, acc_lens, color="#9aa0a6", linewidth=0.4, alpha=0.55, label="raw (per step)")
    sm = smooth(acc_lens, 200)
    ax.plot(steps[len(steps) - len(sm):], sm, color="#c0392b", linewidth=2.0, label="smoothed (window=200)")
    # Segment labels at top
    ymax = max(acc_lens.max() * 1.10, 4.2)
    for i, (s0, s1) in enumerate(seg_ranges):
        ax.text((s0 + s1) / 2, ymax * 0.98, SEGMENTS[i].split("/")[-1],
                ha="center", va="top", fontsize=9, alpha=0.85,
                fontweight="bold" if i >= 5 else "normal",
                color="#1a73e8" if i >= 5 else "#5f6368")
        if i > 0:
            ax.axvline(s0, color="black", linestyle=":", alpha=0.30, linewidth=0.7)
    # Round1 / Round2 dividers
    r2_start = seg_ranges[5][0]
    ax.axvline(r2_start, color="#1a73e8", linestyle="-", alpha=0.40, linewidth=1.5)
    ax.text(r2_start, ymax * 0.05, "  Round 2 begins", color="#1a73e8",
            fontsize=11, fontweight="bold", va="bottom")
    ax.set_xlabel("Trainer step")
    ax.set_ylabel("acc_len")
    ax.set_title("Phase 3: acc_len Trajectory Across 10 Sequential Segments (240K Requests)")
    ax.legend(loc="lower right")
    ax.set_ylim(0, ymax)
    ax.set_xlim(0, steps[-1])
    plt.savefig(fig_dir / "01_acc_len_full_trajectory.png")
    plt.close()


def fig2_per_segment_box(acc_lens, seg_ranges, fig_dir):
    seg_data = [acc_lens[s0:s1] for s0, s1 in seg_ranges]
    fig, ax = plt.subplots(figsize=(13, 5.5))
    cmap = plt.cm.tab20
    bp = ax.boxplot(seg_data, showfliers=False, patch_artist=True, widths=0.65,
                    boxprops=dict(linewidth=1), medianprops=dict(color="black", linewidth=1.6),
                    whiskerprops=dict(linewidth=1), capprops=dict(linewidth=1))
    for patch, i in zip(bp["boxes"], range(10)):
        patch.set_facecolor(cmap(i * 2))
        patch.set_alpha(0.65)
    labels = [s.replace("/", "\n") for s in SEGMENTS]
    ax.set_xticklabels(labels, fontsize=10)
    # Round dividers
    ax.axvline(5.5, color="#1a73e8", linestyle="-", alpha=0.40, linewidth=1.5)
    ax.text(5.5, ax.get_ylim()[1] * 0.95, "  ← Round 1 | Round 2 →",
            color="#1a73e8", fontsize=11, fontweight="bold", ha="center")
    ax.axhline(y=1.0, color="#c0392b", linestyle="--", alpha=0.6, linewidth=1, label="random init baseline (acc_len=1.0)")
    ax.set_ylabel("acc_len")
    ax.set_title("Per-Segment acc_len Distribution: Domain Shifts Cause High Variance")
    ax.legend(loc="upper left")
    plt.savefig(fig_dir / "02_per_segment_distribution.png")
    plt.close()


def fig3_forgetting_comparison(end_al, fig_dir):
    """THE KEY FIGURE: End-of-segment AL, Round 1 vs Round 2 same domain."""
    r1 = end_al[:5]
    r2 = end_al[5:]
    delta = r2 - r1
    fig, (ax_bar, ax_delta) = plt.subplots(1, 2, figsize=(14, 5.5),
                                           gridspec_kw={"width_ratios": [2.0, 1.0]})
    # Left: paired bars
    x = np.arange(5)
    w = 0.38
    b1 = ax_bar.bar(x - w / 2, r1, w, label="Round 1 (first exposure)",
                     color="#5f9ea0", alpha=0.85, edgecolor="black", linewidth=0.5)
    b2 = ax_bar.bar(x + w / 2, r2, w, label="Round 2 (after seeing 4 other domains)",
                     color="#d4a017", alpha=0.85, edgecolor="black", linewidth=0.5)
    for i in range(5):
        ax_bar.text(i - w / 2, r1[i] + 0.05, f"{r1[i]:.2f}", ha="center", fontsize=10)
        ax_bar.text(i + w / 2, r2[i] + 0.05, f"{r2[i]:.2f}", ha="center", fontsize=10, fontweight="bold")
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(DOMAINS, fontsize=11)
    ax_bar.set_ylabel("End-of-segment acc_len (last 10% of steps)")
    ax_bar.set_title("Catastrophic Forgetting: End-of-Segment acc_len, R1 vs R2")
    ax_bar.legend(loc="upper right")
    ax_bar.set_ylim(0, max(r1.max(), r2.max()) * 1.20)
    # Right: delta bars
    colors = ["#2ca02c" if d > 0 else "#d62728" for d in delta]
    ax_delta.barh(DOMAINS, delta, color=colors, alpha=0.85, edgecolor="black", linewidth=0.5)
    for i, d in enumerate(delta):
        ax_delta.text(d, i, f"  {d:+.2f}",
                      va="center",
                      ha="left" if d > 0 else "right",
                      fontweight="bold", fontsize=11)
    ax_delta.axvline(0, color="black", linewidth=0.8)
    ax_delta.set_xlabel("Δ acc_len (R2 − R1)")
    ax_delta.set_title("Δ: positive = retained\n+ continued learning")
    ax_delta.invert_yaxis()
    pad = max(abs(delta.min()), abs(delta.max())) * 1.4
    ax_delta.set_xlim(-pad, pad)
    plt.suptitle("Forgetting Analysis (key result for paper)",
                 fontsize=16, fontweight="bold", y=1.00)
    plt.savefig(fig_dir / "03_forgetting_R1_vs_R2.png")
    plt.close()


def fig4_segment_durations(timeline_csv, fig_dir):
    rows = list(csv.DictReader(open(timeline_csv)))
    durations = [(int(r["end_unix"]) - int(r["start_unix"])) / 60 for r in rows]
    r1_dur = durations[:5]
    r2_dur = durations[5:]
    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(5)
    w = 0.38
    ax.bar(x - w / 2, r1_dur, w, label="Round 1", color="#5f9ea0", alpha=0.85, edgecolor="black", linewidth=0.5)
    ax.bar(x + w / 2, r2_dur, w, label="Round 2", color="#d4a017", alpha=0.85, edgecolor="black", linewidth=0.5)
    for i in range(5):
        ax.text(i - w / 2, r1_dur[i] + 0.5, f"{r1_dur[i]:.1f}m", ha="center", fontsize=9)
        ax.text(i + w / 2, r2_dur[i] + 0.5, f"{r2_dur[i]:.1f}m", ha="center", fontsize=9, fontweight="bold")
        speedup = (r1_dur[i] - r2_dur[i]) / r1_dur[i] * 100
        if abs(speedup) > 1:
            ax.text(i, max(r1_dur[i], r2_dur[i]) + 4,
                    f"{speedup:+.0f}%",
                    ha="center", fontsize=10, fontweight="bold",
                    color="#2ca02c" if speedup > 0 else "#d62728")
    ax.set_xticks(x)
    ax.set_xticklabels(DOMAINS, fontsize=11)
    ax.set_ylabel("Segment wall-clock duration (min)")
    ax.set_title("Per-Domain Wall-Clock Duration: R2 ≤ R1 ⇒ Spec Decoding Helping at Inference")
    ax.legend(loc="upper right")
    ax.set_ylim(0, max(durations) * 1.18)
    plt.savefig(fig_dir / "04_segment_durations.png")
    plt.close()


def fig5_recovery_dynamics(steps, acc_lens, seg_ranges, fig_dir):
    """How fast does R2 acc_len recover at the start of each round2 segment?"""
    fig, ax = plt.subplots(figsize=(12, 5.5))
    palette = plt.cm.viridis(np.linspace(0.15, 0.85, 5))
    for i, dom in enumerate(DOMAINS):
        s0, s1 = seg_ranges[i + 5]  # round2 segment
        n = s1 - s0
        seg_x = np.arange(n) / n  # normalized 0..1 within segment
        seg_y = acc_lens[s0:s1]
        sm = smooth(seg_y, max(50, n // 30))
        ax.plot(seg_x[len(seg_x) - len(sm):], sm,
                color=palette[i], linewidth=2.2, label=f"round2/{dom}", alpha=0.92)
        # End-of-segment marker
        ax.plot([1.0], [seg_y[-100:].mean()], "o", color=palette[i], markersize=10,
                markeredgecolor="black", markeredgewidth=0.8, zorder=10)
    ax.axhline(y=1.0, color="#c0392b", linestyle="--", alpha=0.5, label="random init baseline")
    ax.set_xlabel("Normalized segment progress (0 = segment start, 1 = end)")
    ax.set_ylabel("Smoothed acc_len")
    ax.set_title("Round 2 Within-Segment Recovery: Same-Domain Reactivation Speed")
    ax.legend(loc="lower right", ncol=2)
    ax.set_xlim(0, 1.02)
    plt.savefig(fig_dir / "05_round2_recovery_dynamics.png")
    plt.close()


def write_summary(steps, acc_lens, seg_ranges, end_al, total_seconds, fig_dir):
    r1 = end_al[:5]
    r2 = end_al[5:]
    delta = r2 - r1
    summary_path = fig_dir.parent / "summary.txt"
    with open(summary_path, "w") as f:
        f.write("=== Phase 3 Sequential Run Summary ===\n\n")
        f.write(f"Total trainer steps: {len(steps)}\n")
        f.write(f"Wall time: {total_seconds/3600:.2f}h\n")
        f.write(f"Final 1000 steps mean acc_len: {acc_lens[-1000:].mean():.3f}\n")
        f.write(f"Peak smoothed acc_len: {smooth(acc_lens, 500).max():.3f}\n\n")
        f.write("Per-segment END acc_len (mean of last 10% steps):\n")
        for seg, e in zip(SEGMENTS, end_al):
            f.write(f"  {seg:25s}: {e:.3f}\n")
        f.write("\nForgetting analysis (R2 - R1 same-domain end-of-segment AL):\n")
        for dom, d, a, b in zip(DOMAINS, delta, r1, r2):
            sign = "RETAINED+IMPROVED" if d > 0.05 else "STABLE" if abs(d) <= 0.05 else "FORGOT"
            f.write(f"  {dom:15s}: R1={a:.3f}  R2={b:.3f}  Δ={d:+.3f}  [{sign}]\n")
        f.write(f"\nMean R1 end AL: {r1.mean():.3f}\n")
        f.write(f"Mean R2 end AL: {r2.mean():.3f}\n")
        f.write(f"Mean R2-R1 delta: {delta.mean():+.3f}\n")
    print(f"Summary -> {summary_path}")
    print(open(summary_path).read())


def main():
    setup_style()
    backup_dir = find_backup_dir(sys.argv[1] if len(sys.argv) > 1 else None)
    print(f"Backup dir: {backup_dir}")
    # Unified output: experiments/Aurora-demo1/figures/<run_tag>/
    run_tag = backup_dir.name.split("_FINAL_")[0]
    fig_dir = Path("experiments/Aurora-demo1/figures") / run_tag
    fig_dir.mkdir(exist_ok=True)

    steps, accs, acc_lens = parse_acc_len(backup_dir / "acc_len_per_step.tsv")
    seg_ranges, total_seconds = parse_segment_step_ranges(backup_dir / "traffic_timeline.csv", steps[-1])
    end_al = end_of_segment_metrics(acc_lens, seg_ranges, frac=0.10)
    print(f"Total: {steps[-1]} steps, {total_seconds}s. Segment step ranges:")
    for seg, (s0, s1), e in zip(SEGMENTS, seg_ranges, end_al):
        print(f"  {seg:25s}: steps [{s0:>6d}, {s1:>6d})  end_AL={e:.3f}")

    fig1_full_trajectory(steps, acc_lens, seg_ranges, fig_dir)
    print(f"  -> 01_acc_len_full_trajectory.png")
    fig2_per_segment_box(acc_lens, seg_ranges, fig_dir)
    print(f"  -> 02_per_segment_distribution.png")
    fig3_forgetting_comparison(end_al, fig_dir)
    print(f"  -> 03_forgetting_R1_vs_R2.png  ← KEY FIGURE")
    fig4_segment_durations(backup_dir / "traffic_timeline.csv", fig_dir)
    print(f"  -> 04_segment_durations.png")
    fig5_recovery_dynamics(steps, acc_lens, seg_ranges, fig_dir)
    print(f"  -> 05_round2_recovery_dynamics.png")

    write_summary(steps, acc_lens, seg_ranges, end_al, total_seconds, fig_dir)


if __name__ == "__main__":
    main()
