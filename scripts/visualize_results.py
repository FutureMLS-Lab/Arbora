"""Visualize benchmark results across checkpoints for one or more experiments.

Usage:
    python scripts/visualize_results.py experiments/flash-v2/results/
    python scripts/visualize_results.py experiments/flash-v2/results/ experiments/flex-v2/results/
    python scripts/visualize_results.py experiments/flash-v2/results/ -o experiments/flash-v2/figures/
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np


# ── Style ──
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#fafafa",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "legend.fontsize": 10,
    "figure.dpi": 150,
    "savefig.dpi": 150,
    "savefig.pad_inches": 0.15,
})

COLORS = ["#2563eb", "#dc2626", "#16a34a", "#f59e0b", "#8b5cf6", "#ec4899"]
MARKERS = ["o", "s", "^", "D", "v", "P"]
BENCHMARKS = ["mtbench", "gsm8k", "math500"]
BENCH_LABELS = {"mtbench": "MT-Bench", "gsm8k": "GSM8K", "math500": "MATH-500"}

# Vertical offsets for annotations to avoid overlap (per experiment index)
ANNOTATION_OFFSETS = [
    (0, 18),    # experiment 0: above
    (0, -28),   # experiment 1: below
    (40, 18),   # experiment 2: above-right
    (-40, -28), # experiment 3: below-left
    (40, -28),  # experiment 4: below-right
    (-40, 18),  # experiment 5: above-left
]


def parse_checkpoint_name(filename):
    match = re.search(r"epoch_(\d+)_step_(\d+)", filename)
    if match:
        return int(match.group(1)), int(match.group(2))
    return 999, 999


def load_results(results_dir):
    results = []
    for f in sorted(Path(results_dir).glob("*.jsonl")):
        with open(f) as fp:
            data = json.load(fp)
        epoch, step = parse_checkpoint_name(f.name)
        entry = {"epoch": epoch, "step": step}

        for bench in BENCHMARKS:
            if bench in data and len(data[bench]) > 0:
                m = data[bench][0]["metrics"][0]
                entry[f"{bench}_accept_len"] = m.get("accept_length", 0)
                entry[f"{bench}_throughput"] = m.get("output_throughput", 0)
                entry[f"{bench}_accuracy"] = m.get("accuracy")

        results.append(entry)

    results.sort(key=lambda x: x["step"])
    return results


def get_experiment_name(results_dir):
    return Path(results_dir).parent.name


def plot_metric(ax, all_data, metric_key, ylabel, title, show_best=True):
    """Plot a single metric across steps for all experiments."""
    num_exps = len(all_data)

    for idx, (exp_name, results) in enumerate(all_data.items()):
        steps = [r["step"] for r in results if r.get(metric_key) is not None]
        values = [r[metric_key] for r in results if r.get(metric_key) is not None]
        if not steps:
            continue

        color = COLORS[idx % len(COLORS)]
        marker = MARKERS[idx % len(MARKERS)]

        ax.plot(steps, values, color=color, marker=marker, markersize=4,
                linewidth=1.8, label=exp_name, alpha=0.9)

        if show_best and values:
            best_idx = np.argmax(values)
            best_step = steps[best_idx]
            best_val = values[best_idx]

            # Use different offsets per experiment to avoid overlap
            offset = ANNOTATION_OFFSETS[idx % len(ANNOTATION_OFFSETS)]

            ax.annotate(
                f"{exp_name}: {best_val:.3f}\n(step {best_step//1000}k)",
                xy=(best_step, best_val),
                xytext=offset, textcoords="offset points",
                fontsize=7.5, ha="center", color=color, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white",
                          edgecolor=color, alpha=0.85),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.0,
                                connectionstyle="arc3,rad=0.2") if abs(offset[0]) > 0 else None,
            )

    ax.set_xlabel("Training Step")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontweight="bold", pad=12)
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{x/1000:.0f}k"))
    ax.legend(loc="lower right", framealpha=0.9)


def plot_accept_length(fig_dir, all_data):
    """Plot accept length per benchmark."""
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.5))
    fig.suptitle("Accept Length vs Training Step (higher = better)",
                 fontsize=14, fontweight="bold", y=1.02)

    for i, bench in enumerate(BENCHMARKS):
        key = f"{bench}_accept_len"
        plot_metric(axes[i], all_data, key, "Accept Length", BENCH_LABELS[bench])

    plt.tight_layout()
    path = os.path.join(fig_dir, "accept_length.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_throughput(fig_dir, all_data):
    """Plot throughput per benchmark."""
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.5))
    fig.suptitle("Throughput vs Training Step (higher = better)",
                 fontsize=14, fontweight="bold", y=1.02)

    for i, bench in enumerate(BENCHMARKS):
        key = f"{bench}_throughput"
        plot_metric(axes[i], all_data, key, "Throughput (token/s)",
                    BENCH_LABELS[bench], show_best=False)

    plt.tight_layout()
    path = os.path.join(fig_dir, "throughput.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_accuracy(fig_dir, all_data):
    """Plot accuracy for benchmarks that have it."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    fig.suptitle("Accuracy vs Training Step",
                 fontsize=14, fontweight="bold", y=1.02)

    for i, bench in enumerate(["gsm8k", "math500"]):
        key = f"{bench}_accuracy"
        plot_metric(axes[i], all_data, key, "Accuracy", BENCH_LABELS[bench])

    plt.tight_layout()
    path = os.path.join(fig_dir, "accuracy.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_summary(fig_dir, all_data):
    """Combined 2x3 summary figure."""
    fig, axes = plt.subplots(2, 3, figsize=(21, 11))
    fig.suptitle("Benchmark Summary: All Metrics vs Training Step",
                 fontsize=15, fontweight="bold", y=1.01)

    # Row 1: Accept Length
    for i, bench in enumerate(BENCHMARKS):
        plot_metric(axes[0][i], all_data, f"{bench}_accept_len",
                    "Accept Length", f"{BENCH_LABELS[bench]} - Accept Length")

    # Row 2: Throughput (no best annotation), Accuracy for gsm8k/math500
    plot_metric(axes[1][0], all_data, "mtbench_throughput",
                "Throughput (token/s)", "MT-Bench - Throughput", show_best=False)
    plot_metric(axes[1][1], all_data, "gsm8k_accuracy",
                "Accuracy", "GSM8K - Accuracy")
    plot_metric(axes[1][2], all_data, "math500_accuracy",
                "Accuracy", "MATH-500 - Accuracy")

    plt.tight_layout()
    path = os.path.join(fig_dir, "summary.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def save_summary_table(fig_dir, all_data):
    """Save text table for quick reference."""
    lines = []
    for exp_name, results in all_data.items():
        lines.append(f"\n{'='*110}")
        lines.append(f"  {exp_name}")
        lines.append(f"{'='*110}")
        header = (f"  {'Checkpoint':<28} | {'MT-Bench':^10} | {'GSM8K':^18} | {'MATH-500':^18}")
        subhdr = (f"  {'':28} | {'AcceptLen':^10} | {'AcceptLen':^8} {'Acc':^8} | {'AcceptLen':^8} {'Acc':^8}")
        lines.append(header)
        lines.append(subhdr)
        lines.append(f"  {'-'*28}-+-{'-'*10}-+-{'-'*18}-+-{'-'*18}")

        best_avg_al = 0
        best_ckpt = ""

        for r in results:
            ckpt = f"epoch_{r['epoch']}_step_{r['step']}"
            mt = r.get("mtbench_accept_len", 0)
            gs = r.get("gsm8k_accept_len", 0)
            gs_a = r.get("gsm8k_accuracy")
            ma = r.get("math500_accept_len", 0)
            ma_a = r.get("math500_accuracy")

            gs_str = f"{gs_a*100:.1f}%" if gs_a is not None else "N/A"
            ma_str = f"{ma_a*100:.1f}%" if ma_a is not None else "N/A"

            avg_al = np.mean([x for x in [mt, gs, ma] if x > 0]) if any([mt, gs, ma]) else 0
            if avg_al > best_avg_al:
                best_avg_al = avg_al
                best_ckpt = ckpt

            lines.append(
                f"  {ckpt:<28} | {mt:^10.3f} | {gs:^8.3f} {gs_str:^8} | {ma:^8.3f} {ma_str:^8}"
            )

        lines.append(f"  {'-'*28}-+-{'-'*10}-+-{'-'*18}-+-{'-'*18}")
        if best_ckpt:
            lines.append(f"  >>> Best checkpoint: {best_ckpt} (avg accept length = {best_avg_al:.3f})")

    text = "\n".join(lines) + "\n"

    path = os.path.join(fig_dir, "summary_table.txt")
    with open(path, "w") as f:
        f.write(text)
    print(f"  Saved: {path}")
    print(text)


def main():
    parser = argparse.ArgumentParser(description="Visualize benchmark results across checkpoints")
    parser.add_argument("results_dirs", nargs="+", help="One or more results/ directories")
    parser.add_argument("-o", "--output-dir", default=None, help="Output directory for figures")
    args = parser.parse_args()

    # Load data
    all_data = {}
    for d in args.results_dirs:
        if not os.path.isdir(d):
            print(f"Warning: {d} not found, skipping")
            continue
        exp_name = get_experiment_name(d)
        results = load_results(d)
        if results:
            all_data[exp_name] = results
            print(f"Loaded {len(results)} checkpoints from {exp_name}")
        else:
            print(f"No results in {d}")

    if not all_data:
        print("No data to plot.")
        sys.exit(1)

    # Determine output dir
    if args.output_dir:
        fig_dir = args.output_dir
    else:
        first_dir = args.results_dirs[0]
        fig_dir = str(Path(first_dir).parent / "figures")
    os.makedirs(fig_dir, exist_ok=True)

    print(f"\nGenerating figures in: {fig_dir}")
    plot_accept_length(fig_dir, all_data)
    plot_throughput(fig_dir, all_data)
    plot_accuracy(fig_dir, all_data)
    plot_summary(fig_dir, all_data)
    save_summary_table(fig_dir, all_data)
    print("\nDone!")


if __name__ == "__main__":
    main()
