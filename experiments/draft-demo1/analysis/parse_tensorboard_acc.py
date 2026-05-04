"""Extract per-token acceptance rate from tensorboard logs and generate table/figure.

Reads tensorboard event files to get train/acc_0 ~ train/acc_6 over training steps.
Generates a paper-style table and per-token acceptance rate decay figure.

Usage:
    python experiments/draft-demo1/analysis/parse_tensorboard_acc.py ./outputs/qwen3-4b-eagle3-draft-demo1-v2/
    python experiments/draft-demo1/analysis/parse_tensorboard_acc.py ./outputs/qwen3-4b-eagle3-draft-demo1-v2/ -o experiments/draft-demo1/figures/
"""

import argparse
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

try:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
except ImportError:
    print("Error: tensorboard not installed. Run: pip install tensorboard")
    sys.exit(1)


COLORS = ["#2563eb", "#dc2626", "#16a34a", "#f59e0b", "#8b5cf6", "#ec4899", "#0891b2"]


def load_tensorboard_data(log_dir):
    """Load per-position acc and loss from tensorboard event files."""
    # Find the tensorboard event file
    event_files = list(Path(log_dir).rglob("events.out.tfevents.*"))
    if not event_files:
        print(f"No tensorboard event files found in {log_dir}")
        return None

    # Use the directory containing the event file
    event_dir = str(event_files[0].parent)
    ea = EventAccumulator(event_dir)
    ea.Reload()

    tags = ea.Tags().get("scalars", [])
    acc_tags = sorted([t for t in tags if t.startswith("train/acc_")])
    loss_tags = sorted([t for t in tags if t.startswith("train/ploss_")])

    if not acc_tags:
        print(f"No train/acc_* tags found. Available tags: {tags}")
        return None

    data = {"acc": {}, "ploss": {}}

    for tag in acc_tags:
        pos = int(tag.split("_")[-1])
        events = ea.Scalars(tag)
        data["acc"][pos] = [(e.step, e.value) for e in events]

    for tag in loss_tags:
        pos = int(tag.split("_")[-1])
        events = ea.Scalars(tag)
        data["ploss"][pos] = [(e.step, e.value) for e in events]

    return data


def print_table(data):
    """Print per-token acceptance rate table (paper style)."""
    positions = sorted(data["acc"].keys())
    if not positions:
        return

    # Get the last logged values
    final_accs = {}
    for pos in positions:
        if data["acc"][pos]:
            final_accs[pos] = data["acc"][pos][-1][1]

    # Compute average acceptance length (tau)
    # tau ≈ 1 + sum(acc_i for i in range(num_draft_tokens))
    # This is approximate: tau = sum over i of P(accept first i tokens)
    tau_4 = 1 + sum(final_accs.get(i, 0) for i in range(4))  # draft=4
    tau_6 = 1 + sum(final_accs.get(i, 0) for i in range(6))  # draft=6

    header = f"  {'':>20}"
    for pos in positions:
        header += f" {f'{pos}-α':>8}"
    print(f"\n  Per-Token Acceptance Rate (final step)")
    print(f"  {'='*80}")
    print(header)

    row = f"  {'Qwen3-4B EAGLE3':>20}"
    for pos in positions:
        row += f" {final_accs.get(pos, 0):>8.4f}"
    print(row)
    print(f"  {'='*80}")

    # Per-epoch summary
    print(f"\n  Per-Epoch Summary:")
    epochs_steps = set()
    for pos in positions:
        for step, _ in data["acc"][pos]:
            epochs_steps.add(step)
    epochs_steps = sorted(epochs_steps)

    # Show every few steps (not all)
    show_steps = epochs_steps[:: max(1, len(epochs_steps) // 10)]
    if epochs_steps[-1] not in show_steps:
        show_steps.append(epochs_steps[-1])

    header2 = f"  {'Step':>8}"
    for pos in positions:
        header2 += f" {f'acc_{pos}':>8}"
    print(header2)
    print(f"  {'-'*8}" + (" " + "-" * 8) * len(positions))

    for step in show_steps:
        row = f"  {step:>8}"
        for pos in positions:
            val = None
            for s, v in data["acc"][pos]:
                if s == step:
                    val = v
                    break
            if val is not None:
                row += f" {val:>8.4f}"
            else:
                row += f" {'':>8}"
        print(row)


def plot_per_position_curves(data, fig_dir):
    """Plot per-position acceptance rate over training steps."""
    positions = sorted(data["acc"].keys())
    if not positions:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle(
        "Draft Model Per-Token Acceptance Rate (from tensorboard)",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )

    # Plot 1: Per-position acc curves over training
    for pos in positions:
        steps = [s for s, _ in data["acc"][pos]]
        vals = [v for _, v in data["acc"][pos]]
        color = COLORS[pos % len(COLORS)]
        ax1.plot(
            steps,
            vals,
            color=color,
            linewidth=1.8,
            label=f"acc_{pos} (token {pos+1})",
            alpha=0.9,
        )

    ax1.set_xlabel("Training Step", fontsize=12)
    ax1.set_ylabel("Acceptance Rate", fontsize=12)
    ax1.set_title("Per-Token Acceptance Rate vs Training Step", fontweight="bold")
    ax1.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{x/1000:.0f}k"))
    ax1.legend(loc="right", fontsize=9, framealpha=0.9)
    ax1.grid(True, alpha=0.3)

    # Plot 2: Final step bar chart (decay curve)
    final_accs = [data["acc"][pos][-1][1] for pos in positions]
    x = [pos + 1 for pos in positions]

    bars = ax2.bar(
        x,
        final_accs,
        color=COLORS[: len(x)],
        alpha=0.85,
        edgecolor="black",
        linewidth=0.5,
    )
    for xi, yi in zip(x, final_accs):
        ax2.text(
            xi,
            yi + max(final_accs) * 0.02,
            f"{yi:.3f}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    ax2.set_xlabel("Token Position", fontsize=12)
    ax2.set_ylabel("Acceptance Rate", fontsize=12)
    last_step = data["acc"][positions[0]][-1][0]
    ax2.set_title(f"Acceptance Rate Decay (step {last_step})", fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"token {i}" for i in x])
    ax2.set_ylim(0, max(final_accs) * 1.2)
    ax2.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    path = os.path.join(fig_dir, "per_token_acceptance_rate.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "log_dir", help="Training output dir containing tensorboard events"
    )
    parser.add_argument("-o", "--output-dir", default=None)
    args = parser.parse_args()

    print(f"Loading tensorboard data from: {args.log_dir}")
    data = load_tensorboard_data(args.log_dir)

    if data is None:
        sys.exit(1)

    positions = sorted(data["acc"].keys())
    total = sum(len(v) for v in data["acc"].values())
    print(f"Found {total} data points for positions {positions}")

    print_table(data)

    fig_dir = args.output_dir or "experiments/draft-demo1/figures"
    os.makedirs(fig_dir, exist_ok=True)
    plot_per_position_curves(data, fig_dir)
    print("\nDone!")


if __name__ == "__main__":
    main()
