"""Visualize per-token acceptance rate from eval_per_token_acc.py output.

Shows both raw acceptance rate and vocab-coverage-adjusted accuracy.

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


COLORS_RAW = ["#93c5fd", "#fca5a5", "#86efac", "#fde68a", "#c4b5fd", "#fbcfe8", "#a5f3fc"]
COLORS_ADJ = ["#2563eb", "#dc2626", "#16a34a", "#f59e0b", "#8b5cf6", "#ec4899", "#0891b2"]

# Qwen3-4B EAGLE3 config
TARGET_VOCAB_SIZE = 151936
DRAFT_VOCAB_SIZE = 32000
VOCAB_COVERAGE = DRAFT_VOCAB_SIZE / TARGET_VOCAB_SIZE  # ~0.2106


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("json_file", help="per_token_acc.json from eval_per_token_acc.py")
    parser.add_argument("-o", "--output-dir", default=None)
    parser.add_argument("--target-vocab-size", type=int, default=TARGET_VOCAB_SIZE)
    parser.add_argument("--draft-vocab-size", type=int, default=DRAFT_VOCAB_SIZE)
    args = parser.parse_args()

    with open(args.json_file) as f:
        data = json.load(f)

    ttt_length = data["ttt_length"]
    ckpt = os.path.basename(data["checkpoint"])
    num_samples = data["num_samples"]
    coverage = args.draft_vocab_size / args.target_vocab_size

    positions = list(range(ttt_length))
    accs_raw = [data[f"acc_{i}"] for i in positions]
    accs_adj = [a / coverage for a in accs_raw]  # adjusted for vocab coverage
    losses = [data[f"ploss_{i}"] for i in positions]

    fig_dir = args.output_dir or str(Path(args.json_file).parent.parent / "figures")
    os.makedirs(fig_dir, exist_ok=True)

    # ── Figure: 3 subplots ──
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(21, 7))
    fig.suptitle(f"Draft Model Per-Token Analysis  |  {ckpt}  |  {num_samples:,} samples",
                 fontsize=15, fontweight="bold", y=1.02)

    x = [i + 1 for i in positions]
    bar_width = 0.6

    # Plot 1: Raw acceptance rate
    ax1.bar(x, accs_raw, width=bar_width, color=COLORS_RAW[:len(x)],
            alpha=0.9, edgecolor="black", linewidth=0.5)
    for xi, yi in zip(x, accs_raw):
        ax1.text(xi, yi + max(accs_raw)*0.02, f"{yi:.3f}", ha="center", va="bottom",
                 fontsize=10, fontweight="bold")
    ax1.set_xlabel("Token Position", fontsize=12)
    ax1.set_ylabel("Raw Acceptance Rate", fontsize=12)
    ax1.set_title("Raw Acceptance Rate\n(correct / all_assistant_tokens)", fontweight="bold", fontsize=12)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"token {i}" for i in x])
    ax1.set_ylim(0, max(accs_raw) * 1.25)
    ax1.grid(True, alpha=0.3, axis="y")

    # Plot 2: Adjusted accuracy (within draft vocab coverage)
    ax2.bar(x, accs_adj, width=bar_width, color=COLORS_ADJ[:len(x)],
            alpha=0.9, edgecolor="black", linewidth=0.5)
    for xi, yi in zip(x, accs_adj):
        ax2.text(xi, yi + max(accs_adj)*0.02, f"{yi:.1%}", ha="center", va="bottom",
                 fontsize=10, fontweight="bold")
    ax2.set_xlabel("Token Position", fontsize=12)
    ax2.set_ylabel("Adjusted Accuracy", fontsize=12)
    ax2.set_title(f"Accuracy within Draft Vocab\n(raw / coverage, coverage={coverage:.1%})", fontweight="bold", fontsize=12)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"token {i}" for i in x])
    ax2.set_ylim(0, min(max(accs_adj) * 1.25, 1.05))
    ax2.grid(True, alpha=0.3, axis="y")

    # Plot 3: Loss per position
    ax3.bar(x, losses, width=bar_width, color=COLORS_ADJ[:len(x)],
            alpha=0.85, edgecolor="black", linewidth=0.5)
    for xi, yi in zip(x, losses):
        ax3.text(xi, yi + max(losses)*0.02, f"{yi:.3f}", ha="center", va="bottom",
                 fontsize=10, fontweight="bold")
    ax3.set_xlabel("Token Position", fontsize=12)
    ax3.set_ylabel("Prediction Loss", fontsize=12)
    ax3.set_title("Per-Token Prediction Loss\n(soft cross-entropy)", fontweight="bold", fontsize=12)
    ax3.set_xticks(x)
    ax3.set_xticklabels([f"token {i}" for i in x])
    ax3.grid(True, alpha=0.3, axis="y")

    # ── Explanation text below the plots ──
    explanation = (
        f"Explanation:\n"
        f"• Raw acceptance rate = (correctly predicted tokens with position_mask=1) / (all assistant tokens with loss_mask=1)\n"
        f"• Draft model vocab covers {args.draft_vocab_size:,} / {args.target_vocab_size:,} = {coverage:.1%} of target vocab. "
        f"Tokens outside draft vocab are masked out (position_mask=0) in the numerator but still counted in the denominator,\n"
        f"  which lowers the raw rate. Adjusted accuracy = raw_rate / {coverage:.1%} estimates accuracy within the covered vocab.\n"
        f"• Prediction loss: soft cross-entropy against target model's full probability distribution. Higher = worse prediction."
    )
    fig.text(0.03, -0.08, explanation, fontsize=9.5, family="monospace",
             verticalalignment="top", bbox=dict(boxstyle="round,pad=0.5", facecolor="#f8f9fa", edgecolor="#dee2e6"))

    plt.tight_layout()
    path = os.path.join(fig_dir, "per_token_acceptance_rate.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")

    # ── Console summary ──
    print(f"\nPer-Token Acceptance Rate ({ckpt}):")
    print(f"  Draft vocab coverage: {args.draft_vocab_size:,} / {args.target_vocab_size:,} = {coverage:.1%}")
    print(f"  {'Position':<10} {'Raw Rate':>10} {'Adjusted':>10} {'Loss':>10}")
    print(f"  {'-'*10} {'-'*10} {'-'*10} {'-'*10}")
    for i in positions:
        print(f"  token {i+1:<4} {accs_raw[i]:>10.4f} {accs_adj[i]:>10.1%} {losses[i]:>10.3f}")
    print(f"  {'Average':<10} {np.mean(accs_raw):>10.4f} {np.mean(accs_adj):>10.1%} {np.mean(losses):>10.3f}")


if __name__ == "__main__":
    main()
