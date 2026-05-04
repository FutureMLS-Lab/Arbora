"""Build 6×5 accept_length matrix from bench_eagle3 JSONL outputs.

Inputs are files like:
  experiments/draft-demo2/results/matrix/train_<row>_results_<ts>.jsonl
  (produced by `bench_eagle3.py --name train_<row> ...`)

Each JSONL file contains a JSON blob:
  {
    "model": "...",
    "onlinesd": [
      {
        "batch_size": 1, "steps": 3, "topk": 1, "num_draft_tokens": 4,
        "metrics": [{"accept_length": ..., "output_throughput": ...}],
        "num_samples": 200,
      },
      ... one entry per eval domain, in the --benchmark-list order
    ]
  }

Produces:
  matrix.csv  — rows=train, cols=eval, values=accept_length
  matrix.png  — heatmap annotated with numbers
"""

import argparse
import csv
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TRAIN_ORDER = [
    "chat",
    "code",
    "commonsense",
    "finance",
    "math",
    "mixed",
    "mix_no_math",  # mix_no_math row appears only if its ckpt was trained
]
# bench_matrix.sh writes benchmark-list in this exact order.
EVAL_ORDER = ["chat", "code", "commonsense", "finance", "math"]


def parse_train_domain_from_filename(name: str):
    # Longest-match so "train_mix_no_math_results_*.jsonl" maps to mix_no_math,
    # not to the prefix "mix" (which isn't a valid domain anyway).
    m = re.search(r"train_([a-z_]+?)_results", name)
    return m.group(1) if m else None


def load_results(results_dir: Path):
    """Return {train_domain: [cfg dict, ...]} where list is aligned with EVAL_ORDER."""
    out = {}
    for p in sorted(results_dir.glob("*.jsonl")):
        train = parse_train_domain_from_filename(p.name)
        if train is None or train not in TRAIN_ORDER:
            continue
        with p.open() as f:
            data = json.load(f)
        cfgs = data.get("onlinesd", [])
        if len(cfgs) != len(EVAL_ORDER):
            print(
                f"[warn] {p.name}: expected {len(EVAL_ORDER)} onlinesd cfgs, "
                f"got {len(cfgs)}; skipping"
            )
            continue
        out[train] = cfgs
    return out


def effective_train_order(results):
    """Drop train domains that have no results file so plots don't show empty
    rows when only the 6-domain matrix has been run but mix_no_math has not."""
    return [t for t in TRAIN_ORDER if t in results]


def build_matrix(results, train_order=None):
    train_order = train_order or effective_train_order(results)
    m = np.full((len(train_order), len(EVAL_ORDER)), np.nan)
    for i, t in enumerate(train_order):
        cfgs = results.get(t)
        if cfgs is None:
            continue
        for j, _e in enumerate(EVAL_ORDER):
            metrics = cfgs[j].get("metrics", [])
            if not metrics:
                continue
            al = metrics[0].get("accept_length")
            if al is not None:
                m[i, j] = al
    return m


def plot_heatmap(m, out_path: Path, train_order):
    fig, ax = plt.subplots(figsize=(8, max(7, 1.1 * len(train_order))))
    im = ax.imshow(m, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(EVAL_ORDER)))
    ax.set_yticks(range(len(train_order)))
    ax.set_xticklabels(EVAL_ORDER, rotation=30, ha="right")
    ax.set_yticklabels(train_order)
    ax.set_xlabel("eval domain")
    ax.set_ylabel("train domain")
    ax.set_title(
        f"draft-demo2 accept_length matrix ({len(train_order)} × {len(EVAL_ORDER)})"
    )
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            v = m[i, j]
            if np.isnan(v):
                label = "—"
            else:
                label = f"{v:.2f}"
            ax.text(
                j,
                i,
                label,
                ha="center",
                va="center",
                color="white" if not np.isnan(v) and v < np.nanmean(m) else "black",
                fontsize=10,
            )
    fig.colorbar(im, ax=ax, label="accept_length")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def dump_csv(m, out_path: Path, train_order):
    with out_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["train\\eval"] + EVAL_ORDER)
        for i, t in enumerate(train_order):
            row = [t] + [
                f"{m[i,j]:.4f}" if not np.isnan(m[i, j]) else ""
                for j in range(len(EVAL_ORDER))
            ]
            w.writerow(row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "results_dir", type=str, help="dir containing train_*_results_*.jsonl"
    )
    ap.add_argument(
        "--out", type=str, default="experiments/draft-demo2/figures/matrix.png"
    )
    ap.add_argument(
        "--csv", type=str, default="experiments/draft-demo2/figures/matrix.csv"
    )
    args = ap.parse_args()

    results_dir = Path(args.results_dir)
    results = load_results(results_dir)
    train_order = effective_train_order(results)
    m = build_matrix(results, train_order)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.csv).parent.mkdir(parents=True, exist_ok=True)

    plot_heatmap(m, Path(args.out), train_order)
    dump_csv(m, Path(args.csv), train_order)
    print(f"rows present: {train_order}")
    print(f"wrote {args.out}")
    print(f"wrote {args.csv}")
    print(m)


if __name__ == "__main__":
    main()
