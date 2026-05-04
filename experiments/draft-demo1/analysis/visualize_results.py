"""Visualize benchmark results: accept length, throughput, speedup across configs.

Usage:
    python experiments/draft-demo1/analysis/visualize_results.py experiments/draft-demo1/results/
    python experiments/draft-demo1/analysis/visualize_results.py experiments/draft-demo1/results/ -o experiments/draft-demo1/figures/
"""

import argparse
import json
import os
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "#fafafa",
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
        "font.size": 11,
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "legend.fontsize": 10,
        "figure.dpi": 150,
        "savefig.dpi": 150,
        "savefig.pad_inches": 0.2,
    }
)

COLORS = ["#2563eb", "#dc2626", "#16a34a", "#f59e0b", "#8b5cf6", "#ec4899"]
MARKERS = ["o", "s", "^", "D", "v", "P"]
BENCHMARKS = ["mtbench", "gsm8k", "math500"]
BENCH_LABELS = {"mtbench": "MT-Bench", "gsm8k": "GSM8K", "math500": "MATH-500"}


def parse_checkpoint_name(filename):
    match = re.search(r"epoch_(\d+)_step_(\d+)", filename)
    if match:
        return int(match.group(1)), int(match.group(2))
    return 999, 999


def config_label(cfg):
    steps = cfg.get("steps") or 0
    if steps == 0:
        return "baseline"
    ndt = cfg.get("num_draft_tokens", 0)
    return f"draft={ndt}"


def load_results(results_dir):
    """Load results. Returns (baseline, checkpoints, config_labels)."""
    baseline = {}
    checkpoints = []
    config_labels = set()

    for f in sorted(Path(results_dir).glob("*.jsonl")):
        with open(f) as fp:
            data = json.load(fp)
        epoch, step = parse_checkpoint_name(f.name)
        entry = {"epoch": epoch, "step": step}

        for bench in BENCHMARKS:
            if bench not in data or len(data[bench]) == 0:
                continue
            for cfg in data[bench]:
                steps_val = cfg.get("steps") or 0
                label = config_label(cfg)
                m = cfg["metrics"][0]

                if steps_val == 0:
                    baseline[bench] = {
                        "throughput": m.get("output_throughput", 0),
                        "accept_length": m.get("accept_length", 1.0),
                    }
                else:
                    config_labels.add(label)
                    entry[f"{bench}_{label}_al"] = m.get("accept_length", 0)
                    entry[f"{bench}_{label}_tp"] = m.get("output_throughput", 0)

        if any(k for k in entry if k.endswith("_al")):
            checkpoints.append(entry)

    checkpoints.sort(key=lambda x: x["step"])
    config_labels = sorted(
        config_labels,
        key=lambda x: int(re.search(r"\d+", x).group()) if re.search(r"\d+", x) else 0,
    )
    return baseline, checkpoints, config_labels


def get_experiment_name(results_dir):
    return Path(results_dir).parent.name


def plot_accept_length(fig_dir, baseline, checkpoints, config_labels, exp_name):
    """Accept length per benchmark per config."""
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    fig.suptitle(
        f"{exp_name}: Accept Length vs Training Step",
        fontsize=15,
        fontweight="bold",
        y=1.03,
    )

    for i, bench in enumerate(BENCHMARKS):
        ax = axes[i]
        for j, label in enumerate(config_labels):
            key = f"{bench}_{label}_al"
            steps = [r["step"] for r in checkpoints if r.get(key, 0) > 0]
            vals = [r[key] for r in checkpoints if r.get(key, 0) > 0]
            if steps:
                color = COLORS[j % len(COLORS)]
                marker = MARKERS[j % len(MARKERS)]
                ax.plot(
                    steps,
                    vals,
                    color=color,
                    marker=marker,
                    markersize=4,
                    linewidth=1.8,
                    label=label,
                    alpha=0.9,
                )

        # baseline reference line
        if bench in baseline:
            ax.axhline(
                y=1.0,
                color="gray",
                linestyle="--",
                alpha=0.5,
                label="baseline (no draft)",
            )

        ax.set_xlabel("Training Step")
        ax.set_ylabel("Accept Length")
        ax.set_title(BENCH_LABELS[bench], fontweight="bold")
        ax.xaxis.set_major_formatter(
            ticker.FuncFormatter(lambda x, _: f"{x/1000:.0f}k")
        )
        ax.legend(loc="best", framealpha=0.9)

    plt.tight_layout()
    path = os.path.join(fig_dir, "accept_length.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_speedup(fig_dir, baseline, checkpoints, config_labels, exp_name):
    """Speedup vs baseline per benchmark per config."""
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    fig.suptitle(
        f"{exp_name}: Speedup vs Training Step (throughput / baseline)",
        fontsize=15,
        fontweight="bold",
        y=1.03,
    )

    for i, bench in enumerate(BENCHMARKS):
        ax = axes[i]
        baseline_tp = baseline.get(bench, {}).get("throughput", 0)
        if baseline_tp == 0:
            ax.set_title(f"{BENCH_LABELS[bench]} (no baseline)")
            continue

        for j, label in enumerate(config_labels):
            key = f"{bench}_{label}_tp"
            steps = [r["step"] for r in checkpoints if r.get(key, 0) > 0]
            vals = [r[key] / baseline_tp for r in checkpoints if r.get(key, 0) > 0]
            if steps:
                color = COLORS[j % len(COLORS)]
                marker = MARKERS[j % len(MARKERS)]
                ax.plot(
                    steps,
                    vals,
                    color=color,
                    marker=marker,
                    markersize=4,
                    linewidth=1.8,
                    label=label,
                    alpha=0.9,
                )

        ax.axhline(
            y=1.0, color="gray", linestyle="--", alpha=0.5, label="1.0x (no speedup)"
        )
        ax.set_xlabel("Training Step")
        ax.set_ylabel("Speedup (x)")
        ax.set_title(BENCH_LABELS[bench], fontweight="bold")
        ax.xaxis.set_major_formatter(
            ticker.FuncFormatter(lambda x, _: f"{x/1000:.0f}k")
        )
        ax.legend(loc="best", framealpha=0.9)

    plt.tight_layout()
    path = os.path.join(fig_dir, "speedup.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_throughput(fig_dir, baseline, checkpoints, config_labels, exp_name):
    """Raw throughput (tok/s) per benchmark per config."""
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    fig.suptitle(
        f"{exp_name}: Throughput vs Training Step (tok/s)",
        fontsize=15,
        fontweight="bold",
        y=1.03,
    )

    for i, bench in enumerate(BENCHMARKS):
        ax = axes[i]
        baseline_tp = baseline.get(bench, {}).get("throughput", 0)

        for j, label in enumerate(config_labels):
            key = f"{bench}_{label}_tp"
            steps = [r["step"] for r in checkpoints if r.get(key, 0) > 0]
            vals = [r[key] for r in checkpoints if r.get(key, 0) > 0]
            if steps:
                color = COLORS[j % len(COLORS)]
                marker = MARKERS[j % len(MARKERS)]
                ax.plot(
                    steps,
                    vals,
                    color=color,
                    marker=marker,
                    markersize=4,
                    linewidth=1.8,
                    label=label,
                    alpha=0.9,
                )

        if baseline_tp > 0:
            ax.axhline(
                y=baseline_tp,
                color="gray",
                linestyle="--",
                alpha=0.5,
                label=f"baseline ({baseline_tp:.0f} tok/s)",
            )

        ax.set_xlabel("Training Step")
        ax.set_ylabel("Throughput (tok/s)")
        ax.set_title(BENCH_LABELS[bench], fontweight="bold")
        ax.xaxis.set_major_formatter(
            ticker.FuncFormatter(lambda x, _: f"{x/1000:.0f}k")
        )
        ax.legend(loc="best", framealpha=0.9)

    plt.tight_layout()
    path = os.path.join(fig_dir, "throughput.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_draft_tokens_tradeoff(fig_dir, baseline, checkpoints, config_labels, exp_name):
    """For the best checkpoint, show accept_length and speedup vs draft_tokens."""
    if not config_labels or not checkpoints:
        return

    # Find best checkpoint by average accept length of first config
    first_label = config_labels[0]
    best_idx = 0
    best_avg = 0
    for idx, r in enumerate(checkpoints):
        als = [r.get(f"{b}_{first_label}_al", 0) for b in BENCHMARKS]
        avg = np.mean([a for a in als if a > 0]) if any(als) else 0
        if avg > best_avg:
            best_avg = avg
            best_idx = idx

    best = checkpoints[best_idx]
    best_name = f"epoch_{best['epoch']}_step_{best['step']}"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(
        f"{exp_name}: Draft Tokens Tradeoff (best checkpoint: {best_name})",
        fontsize=14,
        fontweight="bold",
        y=1.03,
    )

    for i, bench in enumerate(BENCHMARKS):
        color = COLORS[i % len(COLORS)]
        marker = MARKERS[i % len(MARKERS)]

        draft_tokens_list = []
        al_list = []
        speedup_list = []
        baseline_tp = baseline.get(bench, {}).get("throughput", 0)

        for label in config_labels:
            ndt = (
                int(re.search(r"\d+", label).group()) if re.search(r"\d+", label) else 0
            )
            al = best.get(f"{bench}_{label}_al", 0)
            tp = best.get(f"{bench}_{label}_tp", 0)
            if al > 0:
                draft_tokens_list.append(ndt)
                al_list.append(al)
                speedup_list.append(tp / baseline_tp if baseline_tp > 0 else 0)

        if draft_tokens_list:
            ax1.plot(
                draft_tokens_list,
                al_list,
                color=color,
                marker=marker,
                markersize=6,
                linewidth=2,
                label=BENCH_LABELS[bench],
            )
            ax2.plot(
                draft_tokens_list,
                speedup_list,
                color=color,
                marker=marker,
                markersize=6,
                linewidth=2,
                label=BENCH_LABELS[bench],
            )

    ax1.set_xlabel("Draft Tokens")
    ax1.set_ylabel("Accept Length")
    ax1.set_title("Accept Length vs Draft Tokens", fontweight="bold")
    ax1.legend(framealpha=0.9)

    ax2.axhline(y=1.0, color="gray", linestyle="--", alpha=0.5)
    ax2.set_xlabel("Draft Tokens")
    ax2.set_ylabel("Speedup (x)")
    ax2.set_title("Speedup vs Draft Tokens", fontweight="bold")
    ax2.legend(framealpha=0.9)

    plt.tight_layout()
    path = os.path.join(fig_dir, "draft_tokens_tradeoff.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def save_summary_table(fig_dir, baseline, checkpoints, config_labels, exp_name):
    """Save text summary."""
    lines = []
    lines.append(f"\n{'='*120}")
    lines.append(f"  {exp_name}")
    lines.append(f"{'='*120}")

    if baseline:
        lines.append(f"\n  Baseline (target-only, no draft):")
        for bench in BENCHMARKS:
            if bench in baseline:
                tp = baseline[bench]["throughput"]
                lines.append(f"    {BENCH_LABELS[bench]}: {tp:.0f} tok/s")

    for bench in BENCHMARKS:
        baseline_tp = baseline.get(bench, {}).get("throughput", 0)
        lines.append(f"\n  {BENCH_LABELS[bench]}:")
        header = f"  {'Checkpoint':<28}"
        for label in config_labels:
            header += f" | {label:^24}"
        lines.append(header)

        sub = f"  {'':28}"
        for _ in config_labels:
            sub += f" | {'AccLen':^8} {'tok/s':^7} {'Speedup':^7}"
        lines.append(sub)
        lines.append(f"  {'-'*28}" + ("-+-" + "-" * 24) * len(config_labels))

        for r in checkpoints:
            ckpt = f"epoch_{r['epoch']}_step_{r['step']}"
            row = f"  {ckpt:<28}"
            for label in config_labels:
                al = r.get(f"{bench}_{label}_al", 0)
                tp = r.get(f"{bench}_{label}_tp", 0)
                sp = tp / baseline_tp if baseline_tp > 0 else 0
                row += f" | {al:^8.3f} {tp:^7.0f} {sp:^7.2f}x"
            lines.append(row)

    text = "\n".join(lines) + "\n"
    path = os.path.join(fig_dir, "summary_table.txt")
    with open(path, "w") as f:
        f.write(text)
    print(f"  Saved: {path}")
    print(text)


def main():
    parser = argparse.ArgumentParser(description="Visualize benchmark results")
    parser.add_argument(
        "results_dirs", nargs="+", help="One or more results/ directories"
    )
    parser.add_argument(
        "-o", "--output-dir", default=None, help="Output directory for figures"
    )
    args = parser.parse_args()

    for d in args.results_dirs:
        if not os.path.isdir(d):
            print(f"Warning: {d} not found, skipping")
            continue

        exp_name = get_experiment_name(d)
        baseline, checkpoints, config_labels = load_results(d)

        if not checkpoints:
            print(f"No results in {d}")
            continue

        print(
            f"Loaded {len(checkpoints)} checkpoints, {len(config_labels)} configs from {exp_name}"
        )

        if args.output_dir:
            fig_dir = args.output_dir
        else:
            fig_dir = str(Path(d).parent / "figures")
        os.makedirs(fig_dir, exist_ok=True)

        print(f"\nGenerating figures in: {fig_dir}")
        plot_accept_length(fig_dir, baseline, checkpoints, config_labels, exp_name)
        plot_throughput(fig_dir, baseline, checkpoints, config_labels, exp_name)
        plot_speedup(fig_dir, baseline, checkpoints, config_labels, exp_name)
        plot_draft_tokens_tradeoff(
            fig_dir, baseline, checkpoints, config_labels, exp_name
        )
        save_summary_table(fig_dir, baseline, checkpoints, config_labels, exp_name)
        print("\nDone!")


if __name__ == "__main__":
    main()
