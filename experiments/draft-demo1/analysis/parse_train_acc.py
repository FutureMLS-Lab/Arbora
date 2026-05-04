"""Extract training metrics (avg acc, loss) from training log progress bar.

Note: Per-position acc_0~acc_6 is logged by record_metrcs() but gets overwritten
by tqdm progress bar in the SLURM log. To get per-position data, use --report-to
tensorboard/wandb. This script extracts the averaged metrics from tqdm output.

Usage:
    python experiments/draft-demo1/analysis/parse_train_acc.py experiments/draft-demo1/logs/train_68314.log
    python experiments/draft-demo1/analysis/parse_train_acc.py experiments/draft-demo1/logs/train_68314.log -o experiments/draft-demo1/figures/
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
    """Parse tqdm progress bar output from training log.

    Extracts epoch, step_in_epoch, loss, acc from lines like:
    Training Epoch 0:  66%|██████▋   | 4999/7542 [35:46<15:41, 2.70it/s, loss=0.95, acc=0.52, time=0.47s]

    Returns: list of {epoch, step_in_epoch, global_step, loss, acc}
    """
    # Match tqdm progress bar lines
    pattern = re.compile(
        r"Training Epoch (\d+):\s+\d+%\|[^|]*\|\s+(\d+)/(\d+)\s+\[.*?loss=([\d.]+),\s*acc=([\d.]+)"
    )

    data = []
    steps_per_epoch = None

    for line in open(log_path, "r"):
        match = pattern.search(line)
        if match:
            epoch = int(match.group(1))
            step_in_epoch = int(match.group(2))
            total_in_epoch = int(match.group(3))
            loss = float(match.group(4))
            acc = float(match.group(5))

            if steps_per_epoch is None:
                steps_per_epoch = total_in_epoch

            global_step = epoch * (steps_per_epoch or total_in_epoch) + step_in_epoch

            data.append(
                {
                    "epoch": epoch,
                    "step_in_epoch": step_in_epoch,
                    "global_step": global_step,
                    "loss": loss,
                    "acc": acc,
                }
            )

    return data


def print_table(data):
    """Print training metrics table."""
    if not data:
        print("No data found.")
        return

    print(f"\n  {'Epoch':>5} {'Step':>8} {'Global':>8} | {'Loss':>8} {'Acc':>8}")
    print(f"  {'-'*5} {'-'*8} {'-'*8}-+-{'-'*8}-{'-'*8}")

    for d in data:
        print(
            f"  {d['epoch']:>5} {d['step_in_epoch']:>8} {d['global_step']:>8} | {d['loss']:>8.3f} {d['acc']:>8.3f}"
        )

    # Summary per epoch (last valid entry of each epoch, skip acc=0 anomalies)
    print(f"\n  Per-epoch summary:")
    epochs_data = {}
    for d in data:
        ep = d["epoch"]
        if d["acc"] > 0 or ep not in epochs_data:
            epochs_data[ep] = d
    for epoch in sorted(epochs_data.keys()):
        d = epochs_data[epoch]
        print(
            f"    Epoch {epoch}: loss={d['loss']:.3f}, acc={d['acc']:.3f} (step {d['global_step']})"
        )


def plot_training_curves(data, fig_dir):
    """Plot loss and acc over training steps."""
    if not data:
        return

    # Filter out anomalous acc=0 entries (batches with empty loss_mask)
    valid = [d for d in data if d["acc"] > 0]
    if not valid:
        valid = data
    steps = [d["global_step"] for d in valid]
    losses = [d["loss"] for d in valid]
    accs = [d["acc"] for d in valid]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle(
        "Draft Model Training Curves (averaged across 7 TTT positions)",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )

    # Loss curve
    ax1.plot(steps, losses, color=COLORS[0], linewidth=1.2, alpha=0.7)
    # Smoothed
    if len(losses) > 10:
        window = min(20, len(losses) // 5)
        smoothed = np.convolve(losses, np.ones(window) / window, mode="valid")
        ax1.plot(
            steps[window - 1 :],
            smoothed,
            color=COLORS[1],
            linewidth=2.0,
            label=f"smoothed (window={window})",
        )
        ax1.legend()
    ax1.set_xlabel("Global Step")
    ax1.set_ylabel("Loss")
    ax1.set_title("Training Loss", fontweight="bold")
    ax1.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{x/1000:.0f}k"))
    ax1.grid(True, alpha=0.3)

    # Acc curve
    ax2.plot(steps, accs, color=COLORS[2], linewidth=1.2, alpha=0.7)
    if len(accs) > 10:
        window = min(20, len(accs) // 5)
        smoothed = np.convolve(accs, np.ones(window) / window, mode="valid")
        ax2.plot(
            steps[window - 1 :],
            smoothed,
            color=COLORS[3],
            linewidth=2.0,
            label=f"smoothed (window={window})",
        )
        ax2.legend()
    ax2.set_xlabel("Global Step")
    ax2.set_ylabel("Accuracy (avg over 7 positions)")
    ax2.set_title("Training Accuracy (avg acc_0~acc_6)", fontweight="bold")
    ax2.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{x/1000:.0f}k"))
    ax2.grid(True, alpha=0.3)

    # Mark epoch boundaries
    epochs = sorted(set(d["epoch"] for d in data))
    if len(epochs) > 1:
        steps_per_epoch = data[0].get("step_in_epoch", 0)
        for d in data:
            if d["step_in_epoch"] == 0 and d["epoch"] > 0:
                for ax in [ax1, ax2]:
                    ax.axvline(
                        x=d["global_step"], color="gray", linestyle=":", alpha=0.4
                    )

    plt.tight_layout()
    path = str(Path(fig_dir) / "training_curves.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def main():
    parser = argparse.ArgumentParser(description="Parse training metrics from log")
    parser.add_argument("log_file", help="Path to training log file")
    parser.add_argument(
        "-o", "--output-dir", default=None, help="Output directory for figures"
    )
    args = parser.parse_args()

    if not Path(args.log_file).exists():
        print(f"Log file not found: {args.log_file}")
        sys.exit(1)

    print(f"Parsing: {args.log_file}")
    data = parse_log(args.log_file)

    if not data:
        print("No training metrics found in log.")
        sys.exit(1)

    print(
        f"Found {len(data)} data points across {len(set(d['epoch'] for d in data))} epochs"
    )
    print(f"Note: acc is averaged across all 7 TTT positions (acc_0~acc_6).")
    print(f"      For per-position acc, re-run training with --report-to tensorboard.")

    print_table(data)

    if args.output_dir:
        fig_dir = args.output_dir
    else:
        fig_dir = str(Path(args.log_file).parent.parent / "figures")

    Path(fig_dir).mkdir(parents=True, exist_ok=True)
    plot_training_curves(data, fig_dir)
    print("\nDone!")


if __name__ == "__main__":
    main()
