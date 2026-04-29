#!/usr/bin/env python3
"""Compare multiple Phase 3 sequential runs (e.g., sequential vs shuffled vs seed-replication).

Auto-locates each run's data:
  1. If `results/{run_name}_FINAL_*/acc_len_per_step.tsv` exists, use that backup.
  2. Otherwise, read raw acc_len from `logs/aurora_{run_name}_*.log`.
Timeline always comes from `results/{run_name}/traffic_timeline.csv`.

Usage:
    python compare_runs.py
    python compare_runs.py --runs sequential_seed42 shuffled_seed42 sequential_seed43
"""
import argparse
import re
import csv
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np

DOMAINS = ["math", "code", "commonsense", "finance", "chat"]
SEGMENTS = [f"round{r}/{d}" for r in (1, 2) for d in DOMAINS]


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


def find_run_data(run_name, exp_dir=Path("experiments/Aurora-demo1")):
    """Returns (acc_len_source, timeline_csv) or (None, None) if missing."""
    backups = sorted((exp_dir / "results").glob(f"{run_name}_FINAL_*"))
    if backups:
        bdir = backups[-1]
        tsv = bdir / "acc_len_per_step.tsv"
        tl = bdir / "traffic_timeline.csv"
        if tsv.exists() and tl.exists():
            return tsv, tl
    live = exp_dir / "results" / run_name
    tl_live = live / "traffic_timeline.csv"
    if not tl_live.exists():
        return None, None
    seed_part = run_name.split("seed")[-1] if "seed" in run_name else ""
    log_pattern = f"aurora_sequential_seed{seed_part}_*.log"
    logs = sorted((exp_dir / "logs").glob(log_pattern))
    if logs:
        return logs[-1], tl_live
    return None, None


def parse_acc_len(source):
    """Extract (acc, acc_len) from .tsv or aurora trainer .log."""
    accs, acc_lens = [], []
    with open(source) as f:
        for line in f:
            m = re.search(r"acc=([\d.]+),\s*acc_len=([\d.]+)", line)
            if m:
                accs.append(float(m.group(1)))
                acc_lens.append(float(m.group(2)))
    return np.array(accs), np.array(acc_lens)


def parse_seg_ranges(timeline_csv, total_steps):
    rows = list(csv.DictReader(open(timeline_csv)))
    if not rows:
        return [], 0
    t0 = int(rows[0]["start_unix"])
    total_s = int(rows[-1]["end_unix"]) - t0
    if total_s <= 0:
        return [], 0
    sec_per_step = total_s / total_steps
    ranges = []
    for r in rows:
        s0 = int((int(r["start_unix"]) - t0) / sec_per_step)
        s1 = int((int(r["end_unix"]) - t0) / sec_per_step)
        ranges.append((s0, min(s1, total_steps)))
    return ranges, total_s


def end_of_segment(acc_lens, ranges, frac=0.10):
    ends = []
    for s0, s1 in ranges:
        n = s1 - s0
        tail = acc_lens[s1 - max(int(n * frac), 50): s1]
        ends.append(tail.mean() if len(tail) else 0.0)
    return np.array(ends)


def smooth(arr, window):
    if len(arr) < window:
        return arr
    return np.convolve(arr, np.ones(window) / window, mode="valid")


def load_run(run_name):
    src, tl = find_run_data(run_name)
    if src is None:
        print(f"  [SKIP] {run_name}: no data found")
        return None
    print(f"  [LOAD] {run_name}  source={src.name}  timeline={tl.name}")
    accs, acc_lens = parse_acc_len(src)
    if len(acc_lens) == 0:
        print(f"    no acc_len entries in {src}")
        return None
    ranges, total_s = parse_seg_ranges(tl, len(acc_lens))
    if not ranges:
        print(f"    timeline empty or invalid")
        return None
    end_AL = end_of_segment(acc_lens, ranges)
    return {
        "name": run_name,
        "acc_lens": acc_lens,
        "ranges": ranges,
        "end_AL": end_AL,
        "total_steps": len(acc_lens),
        "total_s": total_s,
    }


# ============== FIGURES ==============

def fig_endAL_grouped(runs, out):
    fig, ax = plt.subplots(figsize=(15, 5.5))
    n = len(runs)
    w = 0.8 / n
    palette = ["#5f9ea0", "#d4a017", "#9b59b6", "#e74c3c"][:n]
    x = np.arange(10)
    for i, r in enumerate(runs):
        bars = ax.bar(x + (i - (n - 1) / 2) * w, r["end_AL"], w,
                      label=r["name"], color=palette[i], alpha=0.85,
                      edgecolor="black", linewidth=0.5)
        for j, val in enumerate(r["end_AL"]):
            ax.text(x[j] + (i - (n - 1) / 2) * w, val + 0.03, f"{val:.2f}",
                    ha="center", fontsize=8)
    ax.axvline(4.5, color="#1a73e8", linestyle="-", alpha=0.40, linewidth=1.5)
    ax.text(4.5, ax.get_ylim()[1] * 0.96, "← Round 1 | Round 2 →",
            color="#1a73e8", fontsize=11, fontweight="bold", ha="center")
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace("/", "\n") for s in SEGMENTS], fontsize=9)
    ax.set_ylabel("End-of-segment acc_len (last 10% steps)")
    ax.set_title("End-of-Segment acc_len Across Runs (n=10 segments per run)")
    ax.legend(loc="upper right")
    plt.savefig(out / "01_endAL_per_segment_grouped.png")
    plt.close()


def fig_trajectories_overlay(runs, out):
    fig, ax = plt.subplots(figsize=(15, 5.5))
    palette = ["#5f9ea0", "#d4a017", "#9b59b6", "#e74c3c"][:len(runs)]
    for r, color in zip(runs, palette):
        sm = smooth(r["acc_lens"], 200)
        x = np.arange(len(r["acc_lens"]))
        x_sm = x[len(x) - len(sm):]
        ax.plot(x_sm, sm, color=color, linewidth=2.0, label=r["name"], alpha=0.9)
    ax.set_xlabel("Trainer step")
    ax.set_ylabel("Smoothed acc_len (window=200)")
    ax.set_title("Learning Trajectory Comparison")
    ax.legend(loc="upper left")
    ax.axhline(y=1.0, color="#c0392b", linestyle="--", alpha=0.5)
    plt.savefig(out / "02_trajectories_overlay.png")
    plt.close()


def fig_forgetting_3way(runs, out):
    """R2 - R1 same-domain delta, grouped per run."""
    fig, ax = plt.subplots(figsize=(13, 5.5))
    n = len(runs)
    w = 0.8 / n
    palette = ["#5f9ea0", "#d4a017", "#9b59b6", "#e74c3c"][:n]
    x = np.arange(5)
    for i, r in enumerate(runs):
        delta = r["end_AL"][5:] - r["end_AL"][:5]
        bars = ax.bar(x + (i - (n - 1) / 2) * w, delta, w,
                      label=r["name"], color=palette[i], alpha=0.85,
                      edgecolor="black", linewidth=0.5)
        for j, d in enumerate(delta):
            ax.text(x[j] + (i - (n - 1) / 2) * w,
                    d + (0.05 if d > 0 else -0.10),
                    f"{d:+.2f}",
                    ha="center", fontsize=8, fontweight="bold")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(DOMAINS, fontsize=11)
    ax.set_ylabel("Δ end-of-segment acc_len (R2 − R1)")
    ax.set_title("Catastrophic Forgetting Per Domain Across Runs\n"
                 "(positive = retained+improved, negative = forgot)")
    ax.legend(loc="best")
    plt.savefig(out / "03_forgetting_delta_per_run.png")
    plt.close()


def write_summary(runs, out):
    summary_path = out / "comparison_summary.txt"
    with open(summary_path, "w") as f:
        f.write("=== Multi-Run Comparison Summary ===\n\n")
        for r in runs:
            f.write(f"--- {r['name']} ---\n")
            f.write(f"  trainer steps: {r['total_steps']}\n")
            f.write(f"  wall time: {r['total_s']/3600:.2f}h\n")
            f.write(f"  end-of-segment AL:\n")
            for seg, e in zip(SEGMENTS, r["end_AL"]):
                f.write(f"    {seg:25s}: {e:.3f}\n")
            r1 = r["end_AL"][:5]
            r2 = r["end_AL"][5:]
            d = r2 - r1
            f.write(f"  R1 mean: {r1.mean():.3f},  R2 mean: {r2.mean():.3f},  ΔR2-R1 mean: {d.mean():+.3f}\n\n")
        # Cross-run highlights
        f.write("=== Cross-Run Forgetting Comparison (R2-R1 per domain) ===\n")
        f.write(f"{'domain':15s}")
        for r in runs:
            f.write(f"  {r['name'][:20]:>20s}")
        f.write("\n")
        for j, dom in enumerate(DOMAINS):
            f.write(f"{dom:15s}")
            for r in runs:
                d = r["end_AL"][j + 5] - r["end_AL"][j]
                f.write(f"  {d:+20.3f}")
            f.write("\n")
    print(f"Summary -> {summary_path}")
    print(open(summary_path).read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+",
                    default=["sequential_seed42", "shuffled_seed42", "sequential_seed43"])
    ap.add_argument("--out", type=Path,
                    default=Path("experiments/Aurora-demo1/results/comparison_figures"))
    args = ap.parse_args()

    setup_style()
    print("Loading runs...")
    runs = [r for r in (load_run(name) for name in args.runs) if r is not None]
    if len(runs) < 2:
        print(f"FATAL: need at least 2 runs with data, got {len(runs)}")
        return 1

    args.out.mkdir(exist_ok=True, parents=True)
    fig_endAL_grouped(runs, args.out)
    print(f"  -> 01_endAL_per_segment_grouped.png")
    fig_trajectories_overlay(runs, args.out)
    print(f"  -> 02_trajectories_overlay.png")
    fig_forgetting_3way(runs, args.out)
    print(f"  -> 03_forgetting_delta_per_run.png")
    write_summary(runs, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
