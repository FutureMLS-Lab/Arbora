"""Visualize per-token acceptance rate from eval_per_token_acc.py output.

Shows acceptance rate decay across token positions and normalized trend.

Usage:
    python scripts/plot_per_token_acc.py experiments/draft-demo1/results/per_token_acc.json
    python scripts/plot_per_token_acc.py experiments/draft-demo1/results/per_token_acc.json -o experiments/draft-demo1/figures/
"""

import argparse
import json
import os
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
    accs_norm = [a / accs[0] for a in accs]  # normalized to acc_0 = 1.0

    fig_dir = args.output_dir or str(Path(args.json_file).parent.parent / "figures")
    os.makedirs(fig_dir, exist_ok=True)

    x = [i + 1 for i in positions]

    # ── Figure: 3 subplots ──
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(21, 7))
    fig.suptitle(f"Draft Model Per-Token Analysis  |  {ckpt}  |  {num_samples:,} samples",
                 fontsize=15, fontweight="bold", y=1.02)

    # Plot 1: Raw acceptance rate
    ax1.bar(x, accs, color=COLORS[:len(x)], alpha=0.85, edgecolor="black", linewidth=0.5)
    for xi, yi in zip(x, accs):
        ax1.text(xi, yi + max(accs) * 0.02, f"{yi:.4f}", ha="center", va="bottom",
                 fontsize=10, fontweight="bold")
    ax1.set_xlabel("Token Position", fontsize=12)
    ax1.set_ylabel("Acceptance Rate", fontsize=12)
    ax1.set_title("Per-Token Acceptance Rate", fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"token {i}" for i in x])
    ax1.set_ylim(0, max(accs) * 1.25)
    ax1.grid(True, alpha=0.3, axis="y")

    # Plot 2: Normalized decay (acc_0 = 100%)
    ax2.plot(x, [n * 100 for n in accs_norm], color="#2563eb", marker="o", markersize=8,
             linewidth=2.5, zorder=3)
    ax2.fill_between(x, [n * 100 for n in accs_norm], alpha=0.15, color="#2563eb")
    for xi, ni in zip(x, accs_norm):
        ax2.text(xi, ni * 100 + 2, f"{ni:.0%}", ha="center", va="bottom",
                 fontsize=10, fontweight="bold")
    ax2.set_xlabel("Token Position", fontsize=12)
    ax2.set_ylabel("Relative Acceptance Rate (%)", fontsize=12)
    ax2.set_title("Acceptance Rate Decay\n(normalized: token 1 = 100%)", fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"token {i}" for i in x])
    ax2.set_ylim(0, 115)
    ax2.grid(True, alpha=0.3)

    # Plot 3: Loss per position
    ax3.bar(x, losses, color=COLORS[:len(x)], alpha=0.85, edgecolor="black", linewidth=0.5)
    for xi, yi in zip(x, losses):
        ax3.text(xi, yi + max(losses) * 0.01, f"{yi:.3f}", ha="center", va="bottom",
                 fontsize=10, fontweight="bold")
    ax3.set_xlabel("Token Position", fontsize=12)
    ax3.set_ylabel("Prediction Loss", fontsize=12)
    ax3.set_title("Per-Token Prediction Loss", fontweight="bold")
    ax3.set_xticks(x)
    ax3.set_xticklabels([f"token {i}" for i in x])
    ax3.grid(True, alpha=0.3, axis="y")

    # ── Explanation text ──
    explanation = (
        f"Notes:\n"
        f"• Acceptance rate = (draft model correct predictions with position_mask=1) / (all assistant tokens with loss_mask=1).\n"
        f"  Draft vocab (32K) covers a subset of target vocab (152K). Tokens outside draft vocab are excluded from the numerator\n"
        f"  but included in the denominator, so absolute values are lower than the true in-vocab accuracy.\n"
        f"• The decay trend is the key insight: token 1 acceptance rate is highest, and drops with each additional\n"
        f"  position — this determines how many draft tokens can be effectively accepted during speculative decoding.\n"
        f"• Token 2 retains {accs_norm[1]:.0%} of token 1's acceptance rate, token 4 retains {accs_norm[3]:.0%}, token 7 retains {accs_norm[6]:.0%}."
    )
    fig.text(0.03, -0.06, explanation, fontsize=9.5, family="monospace",
             verticalalignment="top",
             bbox=dict(boxstyle="round,pad=0.5", facecolor="#f8f9fa", edgecolor="#dee2e6"))

    plt.tight_layout()
    path = os.path.join(fig_dir, "per_token_acceptance_rate.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")

    # ── Console summary ──
    print(f"\nPer-Token Acceptance Rate ({ckpt}):")
    print(f"  {'Position':<10} {'Rate':>10} {'Relative':>10} {'Loss':>10}")
    print(f"  {'-'*10} {'-'*10} {'-'*10} {'-'*10}")
    for i in positions:
        print(f"  token {i+1:<4} {accs[i]:>10.4f} {accs_norm[i]:>10.0%} {losses[i]:>10.3f}")
    print(f"  {'Average':<10} {np.mean(accs):>10.4f} {np.mean(accs_norm):>10.0%} {np.mean(losses):>10.3f}")


if __name__ == "__main__":
    main()
