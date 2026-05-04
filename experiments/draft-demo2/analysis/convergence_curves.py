"""Plot convergence curves from results/matrix-all/.

For each (train_domain, eval_domain) cell, shows accept_length vs training
step, stitched from the 6 ckpts of that train domain. Small multiples:
6 rows (train) × 5 cols (eval).

Input files: results/matrix-all/train_<d>_epoch_<N>_step_<M>_results_<ts>.jsonl
Output:     figures/convergence_curves.png
            figures/convergence_curves.csv  (long format for Excel)

Usage:
  python experiments/draft-demo2/analysis/convergence_curves.py \\
      experiments/draft-demo2/results/matrix-all \\
      --out-dir experiments/draft-demo2/figures
"""

import argparse
import csv
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

TRAIN_ORDER = [
    "chat",
    "code",
    "commonsense",
    "finance",
    "math",
    "mixed",
    "mix_no_math",
]
# bench_all_ckpts.sh BENCH_LIST order:
EVAL_ORDER = ["chat", "code", "commonsense", "finance", "math"]

# Non-greedy train domain capture so `mix_no_math` (underscore) still matches.
FNAME_RE = re.compile(
    r"train_(?P<train>[a-z_]+?)_epoch_(?P<epoch>\d+)_step_(?P<step>\d+)_results_\d+_\d+\.jsonl$"
)


def load_all(results_dir: Path):
    """Return {(train, eval): [(step, accept_length), ...]} sorted by step."""
    data = {}
    for p in sorted(results_dir.glob("train_*_epoch_*_step_*_results_*.jsonl")):
        m = FNAME_RE.search(p.name)
        if not m:
            print(f"[warn] skip unparseable filename: {p.name}")
            continue
        train = m.group("train")
        step = int(m.group("step"))
        with p.open() as f:
            d = json.load(f)
        cfgs = d.get("onlinesd", [])
        if len(cfgs) != len(EVAL_ORDER):
            print(
                f"[warn] {p.name}: expected {len(EVAL_ORDER)} onlinesd cfgs, "
                f"got {len(cfgs)}; skipping"
            )
            continue
        for i, e in enumerate(EVAL_ORDER):
            metrics = cfgs[i].get("metrics", [])
            if not metrics:
                continue
            al = metrics[0].get("accept_length")
            if al is None:
                continue
            data.setdefault((train, e), []).append((step, al))
    for key in data:
        data[key].sort(key=lambda x: x[0])
    return data


def effective_train_order(data):
    present = {t for (t, _e) in data}
    return [t for t in TRAIN_ORDER if t in present]


def plot_curves(data, out_path: Path, train_order=None):
    train_order = train_order or effective_train_order(data)
    nrows, ncols = len(train_order), len(EVAL_ORDER)
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(3 * ncols, 2.2 * nrows),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    # Fixed y-range over all cells for apples-to-apples comparison
    all_als = [al for series in data.values() for _, al in series]
    if all_als:
        y_min = max(0.9, min(all_als) - 0.1)
        y_max = max(all_als) + 0.1
    else:
        y_min, y_max = 1.0, 3.0

    for i, t in enumerate(train_order):
        for j, e in enumerate(EVAL_ORDER):
            ax = axes[i, j]
            series = data.get((t, e), [])
            if series:
                xs = [s for s, _ in series]
                ys = [al for _, al in series]
                # highlight the final point
                color = "#dc2626" if t == e else "#2563eb"
                ax.plot(xs, ys, marker="o", color=color, markersize=4)
                ax.axhline(1.0, color="#999", linestyle=":", linewidth=0.8)  # baseline
                ax.set_ylim(y_min, y_max)
            if i == 0:
                ax.set_title(e, fontsize=10)
            if j == 0:
                ax.set_ylabel(t, rotation=0, ha="right", va="center", fontsize=10)
            ax.grid(True, linestyle="--", alpha=0.4)
            ax.tick_params(axis="both", labelsize=8)
    fig.suptitle(
        "accept_length convergence per (train, eval)\n"
        "red = in-domain (diagonal), blue = cross-domain; dotted = baseline 1.0",
        y=1.0,
        fontsize=11,
    )
    fig.supxlabel("training step")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def dump_csv(data, out_path: Path):
    rows = []
    for (t, e), series in sorted(data.items()):
        for step, al in series:
            rows.append({"train": t, "eval": e, "step": step, "accept_length": al})
    with out_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["train", "eval", "step", "accept_length"])
        w.writeheader()
        for r in rows:
            w.writerow(r)


def dump_summary(data, out_path: Path, train_order=None):
    """Peak accept_length per cell + step at peak (useful for picking best ckpt)."""
    train_order = train_order or effective_train_order(data)
    with out_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "train",
                "eval",
                "n_ckpts",
                "final_AL",
                "peak_AL",
                "peak_step",
                "final_vs_peak_pct",
            ]
        )
        for t in train_order:
            for e in EVAL_ORDER:
                series = data.get((t, e), [])
                if not series:
                    continue
                final_al = series[-1][1]
                peak_step, peak_al = max(series, key=lambda x: x[1])
                drop = 100 * (final_al - peak_al) / peak_al if peak_al else 0.0
                w.writerow(
                    [
                        t,
                        e,
                        len(series),
                        f"{final_al:.4f}",
                        f"{peak_al:.4f}",
                        peak_step,
                        f"{drop:+.2f}",
                    ]
                )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results_dir")
    ap.add_argument("--out-dir", default="experiments/draft-demo2/figures")
    args = ap.parse_args()

    results_dir = Path(args.results_dir)
    data = load_all(results_dir)
    n = sum(len(v) for v in data.values())
    print(
        f"loaded {n} data points across {len(data)} (train,eval) cells from {results_dir}"
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_order = effective_train_order(data)
    print(f"rows present: {train_order}")
    plot_curves(data, out_dir / "convergence_curves.png", train_order)
    dump_csv(data, out_dir / "convergence_curves.csv")
    dump_summary(data, out_dir / "convergence_summary.csv", train_order)
    print(f"wrote {out_dir/'convergence_curves.png'}")
    print(f"wrote {out_dir/'convergence_curves.csv'}")
    print(f"wrote {out_dir/'convergence_summary.csv'}")


if __name__ == "__main__":
    main()
