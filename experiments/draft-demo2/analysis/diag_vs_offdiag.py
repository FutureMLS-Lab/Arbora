"""Diagonal vs off-diagonal analysis of the accept_length matrix.

Also draws the asymmetry plot M[train=A, eval=B] - M[train=B, eval=A] and a
stacked bar of diag vs mean(off-diag) per specialist row.

Input:  same results dir as build_matrix.py.
Output:
  figures/diag_vs_offdiag.png
  figures/asymmetry.png
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from build_matrix import (  # type: ignore
    EVAL_ORDER,
    build_matrix,
    effective_train_order,
    load_results,
)

SPECIALISTS = ["chat", "code", "commonsense", "finance", "math"]


def plot_diag_vs_offdiag(m, train_order, out_path: Path):
    specialists = [s for s in SPECIALISTS if s in train_order]
    diag_vals = []
    offdiag_vals = []
    for t in specialists:
        i = train_order.index(t)
        j = EVAL_ORDER.index(t)
        diag = m[i, j]
        row = np.delete(m[i, :], j)
        diag_vals.append(diag)
        offdiag_vals.append(np.nanmean(row))

    x = np.arange(len(specialists))
    w = 0.35
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - w / 2, diag_vals, w, label="diag (in-domain)", color="#2563eb")
    ax.bar(
        x + w / 2,
        offdiag_vals,
        w,
        label="mean off-diag (cross-domain)",
        color="#dc2626",
    )
    for xi, (d, o) in enumerate(zip(diag_vals, offdiag_vals)):
        if not np.isnan(d):
            ax.text(xi - w / 2, d, f"{d:.2f}", ha="center", va="bottom", fontsize=9)
        if not np.isnan(o):
            ax.text(xi + w / 2, o, f"{o:.2f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(specialists)
    ax.set_ylabel("accept_length")
    ax.set_title("Specialist: in-domain vs cross-domain accept_length")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_asymmetry(m, train_order, out_path: Path):
    """Heatmap of M[A→B] - M[B→A] for A,B ∈ specialists (5×5)."""
    specialists = [s for s in SPECIALISTS if s in train_order]
    n = len(specialists)
    a = np.full((n, n), np.nan)
    for i, ta in enumerate(specialists):
        for j, tb in enumerate(specialists):
            if i == j:
                continue
            ia = train_order.index(ta)
            je = EVAL_ORDER.index(tb)
            ib = train_order.index(tb)
            jea = EVAL_ORDER.index(ta)
            ab = m[ia, je]
            ba = m[ib, jea]
            if not (np.isnan(ab) or np.isnan(ba)):
                a[i, j] = ab - ba

    fig, ax = plt.subplots(figsize=(7, 6))
    vmax = np.nanmax(np.abs(a)) if np.any(~np.isnan(a)) else 1.0
    im = ax.imshow(a, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(specialists, rotation=30, ha="right")
    ax.set_yticklabels(specialists)
    ax.set_xlabel("B (eval)")
    ax.set_ylabel("A (train)")
    ax.set_title("Asymmetry: M[A→B] - M[B→A]")
    for i in range(n):
        for j in range(n):
            v = a[i, j]
            if np.isnan(v):
                continue
            ax.text(
                j,
                i,
                f"{v:+.2f}",
                ha="center",
                va="center",
                color="black" if abs(v) < vmax / 2 else "white",
                fontsize=9,
            )
    fig.colorbar(im, ax=ax, label="Δ accept_length")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results_dir")
    ap.add_argument("--out-dir", default="experiments/draft-demo2/figures")
    args = ap.parse_args()

    results = load_results(Path(args.results_dir))
    train_order = effective_train_order(results)
    m = build_matrix(results, train_order)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    plot_diag_vs_offdiag(m, train_order, out_dir / "diag_vs_offdiag.png")
    plot_asymmetry(m, train_order, out_dir / "asymmetry.png")
    print(f"wrote {out_dir / 'diag_vs_offdiag.png'}")
    print(f"wrote {out_dir / 'asymmetry.png'}")


if __name__ == "__main__":
    main()
