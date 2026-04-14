"""Visualize per-token acceptance rate from eval_per_token_acc.py output.

Usage:
    python scripts/plot_per_token_acc.py experiments/draft-demo1/results/per_token_acc.json
    python scripts/plot_per_token_acc.py experiments/draft-demo1/results/per_token_acc.json -o experiments/draft-demo1/figures/
"""

import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


COLORS = ["#2563eb", "#dc2626", "#16a34a", "#f59e0b", "#8b5cf6", "#ec4899", "#0891b2"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("json_file", help="per_token_acc.json from eval_per_token_acc.py")
    parser.add_argument("-o", "--output-dir", default=None)
    args = parser.parse_args()

    with open(args.json_file) as f:
        data = json.load(f)

    ttt_length = data["ttt_length"]
    ckpt = os.path.basename(data["checkpoint"])
    num_samples = data["num_samples"]

    positions = list(range(ttt_length))
    accs = [data[f"acc_{i}"] for i in positions]
    losses = [data[f"ploss_{i}"] for i in positions]

    fig_dir = args.output_dir or str(Path(args.json_file).parent.parent / "figures")
    os.makedirs(fig_dir, exist_ok=True)

    # Plot 1: Acceptance rate decay bar chart
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(f"Draft Model Per-Token Acceptance Rate\nCheckpoint: {ckpt} | {num_samples} samples",
                 fontsize=14, fontweight="bold", y=1.03)

    x = [i + 1 for i in positions]
    bars = ax1.bar(x, accs, color=COLORS[:len(x)], alpha=0.85, edgecolor="black", linewidth=0.5)
    for i, (xi, yi) in enumerate(zip(x, accs)):
        ax1.text(xi, yi + 0.005, f"{yi:.3f}", ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Token Position", fontsize=13)
    ax1.set_ylabel("Acceptance Rate", fontsize=13)
    ax1.set_title("Per-Token Acceptance Rate", fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"token {i}" for i in x])
    ax1.set_ylim(0, max(accs) * 1.15)
    ax1.grid(True, alpha=0.3, axis="y")

    # Plot 2: Loss per position
    bars2 = ax2.bar(x, losses, color=COLORS[:len(x)], alpha=0.85, edgecolor="black", linewidth=0.5)
    for i, (xi, yi) in enumerate(zip(x, losses)):
        ax2.text(xi, yi + max(losses)*0.01, f"{yi:.3f}", ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Token Position", fontsize=13)
    ax2.set_ylabel("Prediction Loss", fontsize=13)
    ax2.set_title("Per-Token Prediction Loss", fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"token {i}" for i in x])
    ax2.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    path = os.path.join(fig_dir, "per_token_acceptance_rate.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")

    # Print summary
    print(f"\nPer-Token Acceptance Rate ({ckpt}):")
    for i in positions:
        bar = "█" * int(accs[i] * 40)
        print(f"  token {i+1}: {accs[i]:.4f}  {bar}")
    print(f"  Average:  {np.mean(accs):.4f}")


if __name__ == "__main__":
    main()
