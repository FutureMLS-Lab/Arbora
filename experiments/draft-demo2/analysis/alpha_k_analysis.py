"""α_k analysis for draft-demo2 (plan §7.3).

Loads ./experiments/draft-demo2/results/alpha_k/<train>__<eval>.json files,
produces:
  alpha_k_uncond.png  — unconditional α_k decay curves per (train, eval)
  alpha_k_cond.png    — conditional α_k decay curves (same layout)
  alpha_k_sanity.csv  — per-cell table comparing theoretical vs bench accept_length
  bootstrap_ci.png    — per-cell 95% CI error bars on conditional α_k

Usage:
  python experiments/draft-demo2/analysis/alpha_k_analysis.py \\
      experiments/draft-demo2/results/alpha_k \\
      --bench-dir experiments/draft-demo2/results/matrix \\
      --out-dir experiments/draft-demo2/figures
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TRAIN_ORDER = [
    "chat", "code", "commonsense", "finance", "math",
    "mixed", "mix_no_math",
]
EVAL_ORDER = ["chat", "code", "commonsense", "finance", "math"]


def effective_train_order(cells):
    present = {t for (t, _e) in cells}
    return [t for t in TRAIN_ORDER if t in present]


def load_alpha_cells(alpha_dir: Path):
    cells = {}  # {(train, eval): dict}
    for p in sorted(alpha_dir.glob("*__*.json")):
        with p.open() as f:
            d = json.load(f)
        cells[(d["train_domain"], d["eval_domain"])] = d
    return cells


def load_bench_accept_lengths(bench_dir: Path):
    """Re-use build_matrix to read sglang-reported accept_length for each cell."""
    from build_matrix import (  # type: ignore
        build_matrix, effective_train_order as bench_order, load_results,
    )

    results = load_results(bench_dir)
    train_order = bench_order(results)
    m = build_matrix(results, train_order)
    out = {}
    for i, t in enumerate(train_order):
        for j, e in enumerate(EVAL_ORDER):
            v = m[i, j]
            if not np.isnan(v):
                out[(t, e)] = v
    return out


def plot_alpha_curves(cells, key: str, out_path: Path, title: str, train_order=None):
    """N rows × 5 cols small-multiples of α_k decay."""
    train_order = train_order or effective_train_order(cells)
    nrows, ncols = len(train_order), len(EVAL_ORDER)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3 * ncols, 2.2 * nrows),
                             sharex=True, sharey=True, squeeze=False)
    for i, t in enumerate(train_order):
        for j, e in enumerate(EVAL_ORDER):
            ax = axes[i, j]
            c = cells.get((t, e))
            if c is not None:
                ys = [v for v in c[key] if v is not None]
                xs = list(range(len(ys)))
                ax.plot(xs, ys, marker="o", color="#2563eb")
                ax.set_ylim(0, 1)
            if i == 0:
                ax.set_title(e)
            if j == 0:
                ax.set_ylabel(t, rotation=0, ha="right", va="center")
            ax.grid(True, linestyle="--", alpha=0.4)
    fig.suptitle(title, y=1.0)
    fig.supxlabel("k (position in draft chain)")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def write_sanity_csv(cells, bench_al, out_path: Path):
    with out_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "train", "eval", "theoretical_AL", "bench_AL",
            "abs_diff", "rel_diff_pct", "n_positions",
        ])
        for (t, e), c in sorted(cells.items()):
            theo = c.get("theoretical_accept_length")
            bench = bench_al.get((t, e))
            if theo is None or bench is None:
                w.writerow([t, e, theo, bench, "", "", c.get("n_positions")])
                continue
            diff = theo - bench
            rel = 100 * diff / bench if bench else 0.0
            w.writerow([t, e, f"{theo:.4f}", f"{bench:.4f}",
                        f"{diff:+.4f}", f"{rel:+.2f}",
                        c.get("n_positions")])


def plot_bootstrap(cells, out_path: Path, K: int = 7, train_order=None):
    """Show cond α_k mean + coarse CI (binomial) per cell as a small-multiples."""
    train_order = train_order or effective_train_order(cells)
    nrows, ncols = len(train_order), len(EVAL_ORDER)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3 * ncols, 2.2 * nrows),
                             sharex=True, sharey=True, squeeze=False)
    for i, t in enumerate(train_order):
        for j, e in enumerate(EVAL_ORDER):
            ax = axes[i, j]
            c = cells.get((t, e))
            if c is None:
                pass
            else:
                # Prefer explicit fr_parallel fields (new schema); fall back
                # to legacy `alpha_k_cond_totals` for backward-compat with
                # pre-P0/P1 json files (they won't be around anymore in the
                # current pipeline, but don't crash if encountered).
                alphas = c.get("alpha_k_cond_fr_parallel") or c.get("alpha_k_cond")
                totals = (
                    c.get("alpha_k_cond_fr_parallel_totals")
                    or c.get("alpha_k_cond_totals")
                )
                if alphas is None or totals is None:
                    alphas, totals = [], []
                xs, ys, lo, hi = [], [], [], []
                for k in range(min(K, len(alphas))):
                    a, n = alphas[k], totals[k]
                    if a is None or n == 0:
                        continue
                    # Wilson-ish 95% CI for binomial proportion
                    se = np.sqrt(max(a * (1 - a), 1e-8) / n)
                    xs.append(k); ys.append(a)
                    lo.append(max(0.0, a - 1.96 * se))
                    hi.append(min(1.0, a + 1.96 * se))
                if xs:
                    ax.errorbar(xs, ys,
                                yerr=[np.array(ys) - np.array(lo),
                                      np.array(hi) - np.array(ys)],
                                fmt="o-", color="#16a34a", capsize=3)
                    ax.set_ylim(0, 1)
            if i == 0:
                ax.set_title(e)
            if j == 0:
                ax.set_ylabel(t, rotation=0, ha="right", va="center")
            ax.grid(True, linestyle="--", alpha=0.4)
    fig.suptitle("cond α_k with 95% CI (per cell)")
    fig.supxlabel("k")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("alpha_dir", help="dir containing <train>__<eval>.json files")
    ap.add_argument("--bench-dir",
                    default="experiments/draft-demo2/results/matrix",
                    help="dir with bench_eagle3 JSONL results for sanity check")
    ap.add_argument("--out-dir", default="experiments/draft-demo2/figures")
    ap.add_argument("--bootstrap-ci", type=float, default=95,
                    help="currently only 95 is used (binomial CI)")
    args = ap.parse_args()

    alpha_dir = Path(args.alpha_dir)
    bench_dir = Path(args.bench_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cells = load_alpha_cells(alpha_dir)
    train_order = effective_train_order(cells)
    print(f"loaded {len(cells)} α_k cells from {alpha_dir}; rows = {train_order}")

    # --- Renamed outputs for readability (the old names are kept as aliases
    # via symlink so anything downstream still works). Intuitive names are
    # what we advertise in README / ADVISOR_REPORT; the old alpha_k_* names
    # stay for back-compat.
    #
    #   per_token_accept_rate.png            — MAIN. per-step top-1 match rate
    #                                          (= demo1 train/acc_k measured
    #                                          correctly on eval split). 6×5
    #                                          grid, each subplot is α_k vs k.
    #   per_token_accept_rate_conditional.png — probability the chain is still
    #                                          right at step k (given all
    #                                          previous steps were right).
    #                                          Used for theoretical AL derivation.
    #   per_token_accept_rate_95CI.png       — same conditional curves with
    #                                          95% binomial CI per cell.
    #   accept_length_theo_vs_bench.csv      — per-cell table comparing
    #                                          theoretical AL (from cond α_k)
    #                                          with sglang bench accept_length.

    plot_alpha_curves(
        cells, "alpha_k_uncond",
        out_dir / "per_token_accept_rate.png",
        "Per-token accept rate α_k (demo1 bug fix)\n"
        "top-1 match between draft.argmax and target.argmax per TTT step, "
        "measured on eval split in .eval() mode",
        train_order=train_order,
    )
    plot_alpha_curves(
        cells, "alpha_k_cond",
        out_dir / "per_token_accept_rate_conditional.png",
        "Conditional α_k (probability chain still correct at step k)",
        train_order=train_order,
    )
    plot_bootstrap(cells, out_dir / "per_token_accept_rate_95CI.png",
                   train_order=train_order)

    bench_al = load_bench_accept_lengths(bench_dir) if bench_dir.exists() else {}
    write_sanity_csv(cells, bench_al, out_dir / "accept_length_theo_vs_bench.csv")

    # Legacy aliases so existing callers (and plan §§) still work.
    import shutil
    for old_name, new_name in [
        ("alpha_k_uncond.png",           "per_token_accept_rate.png"),
        ("alpha_k_cond.png",             "per_token_accept_rate_conditional.png"),
        ("bootstrap_ci.png",             "per_token_accept_rate_95CI.png"),
        ("alpha_k_sanity.csv",           "accept_length_theo_vs_bench.csv"),
    ]:
        new_path = out_dir / new_name
        old_path = out_dir / old_name
        if new_path.exists():
            shutil.copyfile(new_path, old_path)

    for name in [
        "per_token_accept_rate.png",
        "per_token_accept_rate_conditional.png",
        "per_token_accept_rate_95CI.png",
        "accept_length_theo_vs_bench.csv",
    ]:
        print(f"wrote {out_dir / name}")


if __name__ == "__main__":
    main()
