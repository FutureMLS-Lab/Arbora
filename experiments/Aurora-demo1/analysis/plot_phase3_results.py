#!/usr/bin/env python3
"""Plot Phase 3 sequential run results — acc_len trajectory with segment boundaries.

Usage:
    python plot_phase3_results.py [BACKUP_DIR]

Default BACKUP_DIR points to the latest sequential_seed42_FINAL_* under results/.
Outputs PNGs into <BACKUP_DIR>/figures/.
"""
import sys
import re
import csv
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


SEGMENTS = [
    "round1/math", "round1/code", "round1/commonsense", "round1/finance", "round1/chat",
    "round2/math", "round2/code", "round2/commonsense", "round2/finance", "round2/chat",
]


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


def parse_segment_starts_in_steps(timeline_csv, total_steps, total_seconds):
    """Map segment start times to trainer step numbers (linear interp on time)."""
    rows = list(csv.DictReader(open(timeline_csv)))
    t0 = int(rows[0]["start_unix"])
    seg_starts_t = [int(r["start_unix"]) - t0 for r in rows]
    # Linear map: t (sec since traffic begin) → trainer step
    sec_per_step = total_seconds / total_steps
    return [int(t / sec_per_step) for t in seg_starts_t]


def smooth(arr, window=200):
    if len(arr) < window:
        return arr
    return np.convolve(arr, np.ones(window) / window, mode="valid")


def main():
    backup_dir = find_backup_dir(sys.argv[1] if len(sys.argv) > 1 else None)
    print(f"Backup dir: {backup_dir}")
    fig_dir = backup_dir / "figures"
    fig_dir.mkdir(exist_ok=True)

    # --- Parse data
    steps, accs, acc_lens = parse_acc_len(backup_dir / "acc_len_per_step.tsv")
    timeline = list(csv.DictReader(open(backup_dir / "traffic_timeline.csv")))
    total_seconds = int(timeline[-1]["end_unix"]) - int(timeline[0]["start_unix"])
    seg_steps = parse_segment_starts_in_steps(backup_dir / "traffic_timeline.csv", steps[-1], total_seconds)
    seg_steps.append(steps[-1])  # final boundary
    print(f"Total: {steps[-1]} steps, {total_seconds}s, segment boundaries (step): {seg_steps}")

    # --- Figure 1: Main learning curve with segment boundaries
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(steps, acc_lens, color="#bbb", linewidth=0.4, alpha=0.7, label="raw acc_len")
    smoothed = smooth(acc_lens, 200)
    ax.plot(steps[len(steps) - len(smoothed):], smoothed, color="#d62728", linewidth=1.5, label="smoothed (window=200)")
    cmap = plt.cm.tab20
    for i, seg in enumerate(SEGMENTS):
        x0, x1 = seg_steps[i], seg_steps[i + 1]
        ax.axvspan(x0, x1, alpha=0.08, color=cmap(i))
        ax.text((x0 + x1) / 2, ax.get_ylim()[1] * 0.95 if ax.get_ylim()[1] else 4,
                seg.split("/")[-1], ha="center", va="top", fontsize=8, alpha=0.7)
    for x in seg_steps[1:-1]:
        ax.axvline(x, color="black", linestyle=":", alpha=0.3, linewidth=0.5)
    ax.set_xlabel("Trainer step")
    ax.set_ylabel("acc_len")
    ax.set_title("Phase 3 Sequential Online Training: Acceptance Length Over 10 Segments (240K requests)")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    ax.set_ylim(0, max(acc_lens.max() * 1.05, 4))
    plt.tight_layout()
    plt.savefig(fig_dir / "01_acc_len_full_trajectory.png", dpi=150)
    print(f"Saved: {fig_dir / '01_acc_len_full_trajectory.png'}")
    plt.close()

    # --- Figure 2: Per-segment statistics (box plot)
    fig, ax = plt.subplots(figsize=(12, 5))
    seg_data = []
    for i in range(10):
        x0, x1 = seg_steps[i], seg_steps[i + 1]
        seg_acc_lens = acc_lens[(steps >= x0) & (steps < x1)]
        seg_data.append(seg_acc_lens)
    bp = ax.boxplot(seg_data, labels=[s.replace("/", "\n") for s in SEGMENTS], showfliers=False, patch_artist=True)
    for patch, i in zip(bp["boxes"], range(10)):
        patch.set_facecolor(cmap(i))
        patch.set_alpha(0.5)
    ax.set_ylabel("acc_len")
    ax.set_title("Per-Segment acc_len Distribution (Catastrophic Forgetting Visible at Domain Shifts)")
    ax.grid(axis="y", alpha=0.3)
    ax.axhline(y=1.0, color="red", linestyle="--", alpha=0.5, label="random init baseline")
    ax.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "02_per_segment_boxplot.png", dpi=150)
    print(f"Saved: {fig_dir / '02_per_segment_boxplot.png'}")
    plt.close()

    # --- Figure 3: Round1 vs Round2 same-domain comparison
    fig, ax = plt.subplots(figsize=(10, 5))
    domains = ["math", "code", "commonsense", "finance", "chat"]
    r1_means = [seg_data[i].mean() for i in range(5)]
    r2_means = [seg_data[i + 5].mean() for i in range(5)]
    x = np.arange(5)
    w = 0.35
    ax.bar(x - w / 2, r1_means, w, label="Round 1", color="#1f77b4", alpha=0.8)
    ax.bar(x + w / 2, r2_means, w, label="Round 2", color="#ff7f0e", alpha=0.8)
    for i in range(5):
        diff = r2_means[i] - r1_means[i]
        ax.text(i, max(r1_means[i], r2_means[i]) + 0.05, f"+{diff:.2f}" if diff > 0 else f"{diff:.2f}",
                ha="center", fontsize=9, fontweight="bold",
                color="green" if diff > 0 else "red")
    ax.set_xticks(x)
    ax.set_xticklabels(domains)
    ax.set_ylabel("Mean acc_len")
    ax.set_title("Round 1 vs Round 2: Domain Knowledge Retention")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_dir / "03_round1_vs_round2.png", dpi=150)
    print(f"Saved: {fig_dir / '03_round1_vs_round2.png'}")
    plt.close()

    # --- Figure 4: Segment durations
    fig, ax = plt.subplots(figsize=(10, 4))
    durations = [(int(r["end_unix"]) - int(r["start_unix"])) / 60 for r in timeline]
    ax.bar(range(10), durations, color=[cmap(i) for i in range(10)], alpha=0.8)
    for i, d in enumerate(durations):
        ax.text(i, d + 0.5, f"{d:.1f}m", ha="center", fontsize=9)
    ax.set_xticks(range(10))
    ax.set_xticklabels([s.replace("/", "\n") for s in SEGMENTS], fontsize=8)
    ax.set_ylabel("Duration (min)")
    ax.set_title("Per-Segment Wall-Clock Time (Faster = Better Speculation)")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_dir / "04_segment_durations.png", dpi=150)
    print(f"Saved: {fig_dir / '04_segment_durations.png'}")
    plt.close()

    # --- Summary stats
    print("\n=== Summary ===")
    print(f"Total trainer steps: {len(steps)}")
    print(f"Total wall time: {total_seconds/3600:.2f}h")
    print(f"Final acc_len (last 1000 steps): mean={acc_lens[-1000:].mean():.2f}, max={acc_lens[-1000:].max():.2f}")
    print(f"Peak acc_len (in any 500-step window): {smooth(acc_lens, 500).max():.2f}")
    print(f"\nPer-segment mean acc_len:")
    for seg, data in zip(SEGMENTS, seg_data):
        print(f"  {seg:30s}: {data.mean():.2f}  (n={len(data)})")
    print(f"\nRound1 → Round2 same-domain delta:")
    for i, dom in enumerate(domains):
        d = r2_means[i] - r1_means[i]
        sign = "🔥" if d > 0 else "⚠️"
        print(f"  {dom:15s}: {r1_means[i]:.2f} → {r2_means[i]:.2f}  ({d:+.2f}) {sign}")


if __name__ == "__main__":
    main()
