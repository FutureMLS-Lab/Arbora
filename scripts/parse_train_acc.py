"""Extract per-token acceptance rate (acc_0 ~ acc_6) from training logs.

Usage:
    python scripts/parse_train_acc.py experiments/draft-demo1/logs/train_68314.log
    python scripts/parse_train_acc.py experiments/draft-demo1/logs/train_68314.log -o experiments/draft-demo1/figures/
"""

import argparse
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np


COLORS = ["#2563eb", "#dc2626", "#16a34a", "#f59e0b", "#8b5cf6", "#ec4899", "#0891b2"]


def parse_log(log_path):
    """Parse training log to extract per-position accuracy at each logged step.

    Returns: dict of {position: [(step, acc), ...]}
    """
    # Pattern: "Eval - Step 50 [51/6], position 0,  Acc: 0.85"
    pattern = re.compile(r"Eval - Step (\d+) \[.*?\], position (\d+),\s+Acc: ([\d.]+)")

    data = {}  # {position: [(step, acc), ...]}

    with open(log_path, "r") as f:
        for line in f:
            match = pattern.search(line)
            if match:
                step = int(match.group(1))
                position = int(match.group(2))
                acc = float(match.group(3))
                if position not in data:
                    data[position] = []
                data[position].append((step, acc))

    return data


def print_table(data):
    """Print per-token acceptance rate table."""
    if not data:
        print("No data found.")
        return

    positions = sorted(data.keys())
    steps = sorted(set(s for pos in positions for s, _ in data[pos]))

    # Build step -> {pos: acc} mapping
    step_data = {}
    for pos in positions:
        for step, acc in data[pos]:
            if step not in step_data:
                step_data[step] = {}
            step_data[step][pos] = acc

    # Header
    header = f"  {'Step':>8}"
    for pos in positions:
        header += f" | {'acc_' + str(pos):^8}"
    print(header)
    print(f"  {'-'*8}" + ("-+-" + "-"*8) * len(positions))

    # Rows
    for step in sorted(step_data.keys()):
        row = f"  {step:>8}"
        for pos in positions:
            acc = step_data[step].get(pos)
            if acc is not None:
                row += f" | {acc:^8.4f}"
            else:
                row += f" | {'':^8}"
        print(row)

    # Final row: last step's values as summary
    last_step = max(step_data.keys())
    print(f"\n  Final (step {last_step}):")
    for pos in positions:
        acc = step_data[last_step].get(pos)
        if acc is not None:
            print(f"    acc_{pos} = {acc:.4f}")


def plot_acc_curves(data, fig_dir, log_name):
    """Plot per-token acceptance rate over training steps."""
    if not data:
        return

    fig, ax = plt.subplots(1, 1, figsize=(12, 7))

    positions = sorted(data.keys())
    for pos in positions:
        steps_vals = sorted(data[pos], key=lambda x: x[0])
        steps = [s for s, _ in steps_vals]
        accs = [a for _, a in steps_vals]
        color = COLORS[pos % len(COLORS)]
        ax.plot(steps, accs, color=color, linewidth=1.8, label=f"acc_{pos} (token {pos+1})", alpha=0.9)

    ax.set_xlabel("Training Step", fontsize=13)
    ax.set_ylabel("Acceptance Rate", fontsize=13)
    ax.set_title("Per-Token Acceptance Rate During Training\n(acc_0 = 1st token, acc_6 = 7th token)",
                 fontsize=14, fontweight="bold")
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{x/1000:.0f}k"))
    ax.legend(loc="right", fontsize=10, framealpha=0.9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = str(Path(fig_dir) / "per_token_acceptance_rate.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_acc_decay(data, fig_dir, log_name):
    """Plot acceptance rate decay curve at final step: acc vs token position."""
    if not data:
        return

    positions = sorted(data.keys())
    # Use last logged step
    last_accs = {}
    for pos in positions:
        if data[pos]:
            last_accs[pos] = data[pos][-1][1]  # last (step, acc) -> acc

    fig, ax = plt.subplots(1, 1, figsize=(8, 6))

    x = [p + 1 for p in positions]  # token position 1-7
    y = [last_accs.get(p, 0) for p in positions]

    ax.bar(x, y, color=COLORS[:len(x)], alpha=0.8, edgecolor="black", linewidth=0.5)
    for i, (xi, yi) in enumerate(zip(x, y)):
        ax.text(xi, yi + 0.005, f"{yi:.3f}", ha="center", va="bottom", fontsize=10, fontweight="bold")

    ax.set_xlabel("Token Position", fontsize=13)
    ax.set_ylabel("Acceptance Rate", fontsize=13)
    last_step = max(s for pos in data for s, _ in data[pos])
    ax.set_title(f"Per-Token Acceptance Rate Decay (step {last_step})\n(draft model accuracy drops with prediction distance)",
                 fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([f"token {i}" for i in x])
    ax.set_ylim(0, max(y) * 1.15)
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    path = str(Path(fig_dir) / "acceptance_rate_decay.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def main():
    parser = argparse.ArgumentParser(description="Parse per-token acceptance rate from training log")
    parser.add_argument("log_file", help="Path to training log file")
    parser.add_argument("-o", "--output-dir", default=None, help="Output directory for figures")
    args = parser.parse_args()

    if not Path(args.log_file).exists():
        print(f"Log file not found: {args.log_file}")
        sys.exit(1)

    print(f"Parsing: {args.log_file}")
    data = parse_log(args.log_file)

    if not data:
        print("No per-token accuracy data found in log.")
        sys.exit(1)

    positions = sorted(data.keys())
    total_entries = sum(len(v) for v in data.values())
    print(f"Found {total_entries} entries for positions {positions}")

    print_table(data)

    if args.output_dir:
        fig_dir = args.output_dir
    else:
        fig_dir = str(Path(args.log_file).parent.parent / "figures")

    Path(fig_dir).mkdir(parents=True, exist_ok=True)
    log_name = Path(args.log_file).stem
    plot_acc_curves(data, fig_dir, log_name)
    plot_acc_decay(data, fig_dir, log_name)
    print("\nDone!")


if __name__ == "__main__":
    main()
