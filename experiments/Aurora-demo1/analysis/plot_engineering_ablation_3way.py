"""
Plot §7.3 engineering-artifact ablation 3-way bar chart.

A control (per-step, no wd) vs B (gradient_accumulation=8) vs C (weight_decay=0.01).
codetwice traffic, drop_btw = start_code² − end_code¹ (next - prev, drop < 0 = forgot)
measured on pct_1 binning (last 1% / first 1% per segment).

Output: experiments/Aurora-demo1/figures/engineering_ablation/3way_drop_comparison.png

The point of the plot: visualize that all three |drop| are tiny (< 0.03)
relative to the cross-domain isolation effect (Phase 6 4round_codereuse code
anchor R1→R2 |drop| ≈ 0.39), and that A/B/C cluster within a narrow band ~3×
the cross-seed noise floor (0.0018, from phase6_codetwice_seed42 vs seed43).
"""
from __future__ import annotations
import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

mpl.rcParams["axes.unicode_minus"] = False


def parse_drop(p):
    rows = list(csv.DictReader(open(p)))
    seg_first, seg_last, seg_max = {}, {}, {}
    for r in rows:
        if r["bin_kind"] != "pct_1":
            continue
        s = int(r["seg_idx"])
        idx = int(r["bin_idx"])
        seg_max[s] = max(seg_max.get(s, -1), idx)
    for r in rows:
        if r["bin_kind"] != "pct_1" or float(r["mean_AL"]) <= 0:
            continue
        s = int(r["seg_idx"])
        idx = int(r["bin_idx"])
        ml = float(r["mean_AL"])
        if idx == 0 or s not in seg_first:
            seg_first.setdefault(s, ml)
        if idx == seg_max[s]:
            seg_last[s] = ml
    return seg_first.get(2) - seg_last.get(1)  # next - prev (drop < 0 = forgot)


def main():
    runs = [
        ("A control\n(per-step, no wd)", "results/phase6_codetwice_seed42/al_segment_bins.csv", "#888888"),
        ("B grad-accumulate=8\n(per-batch update)", "results/ablate_accumulate8_codetwice_seed42/al_segment_bins.csv", "#1f77b4"),
        ("C weight_decay=0.01\n(L2 regularization)", "results/ablate_l2reg_codetwice_seed42/al_segment_bins.csv", "#2ca02c"),
    ]
    base = Path("experiments/Aurora-demo1")
    drops = [parse_drop(base / p) for _, p, _ in runs]
    labels = [n for n, _, _ in runs]
    colors = [c for _, _, c in runs]

    cross_seed_noise = 0.0018  # phase6 codetwice seed42 vs seed43
    isolation_drop_qwen = -0.388  # phase6 4round_codereuse code anchor R1→R2 (next - prev, drop < 0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2),
                                    gridspec_kw={"width_ratios": [1.4, 1]})

    # Left panel: bar chart of three drops (all negative — drops are forgetting)
    x = np.arange(len(drops))
    bars = ax1.bar(x, drops, color=colors, edgecolor="black", linewidth=1.0, width=0.6)
    ax1.axhline(cross_seed_noise, color="#aa1111", linestyle="--", linewidth=1.4,
                label=f"cross-seed noise floor = ±{cross_seed_noise:.4f}")
    ax1.axhline(-cross_seed_noise, color="#aa1111", linestyle="--", linewidth=1.4)
    for i, (b, d) in enumerate(zip(bars, drops)):
        delta_a = d - drops[0]
        ax1.text(i, d - 0.0015, f"{d:+.4f}", ha="center", va="top",
                 fontsize=11, fontweight="bold")
        if i > 0:
            ax1.text(i, d + 0.0035, f"|delta vs A| = {abs(delta_a):.4f}\n= {abs(delta_a)/cross_seed_noise:.1f}x noise floor",
                     ha="center", va="bottom", fontsize=9, color="#444")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=11)
    ax1.set_ylabel("codetwice drop_btw\n= start_code2 AL - end_code1 AL\n(drop < 0 = forgot)", fontsize=11)
    ax1.set_title("§7.3: A / B / C engineering-knob ablation\n"
                  "|drop_btw| insensitive to engineering choices (A/B/C all <0.03, within 3x noise)",
                  fontsize=12)
    ax1.set_ylim(-0.040, 0.005)
    ax1.legend(loc="lower left", fontsize=10)
    ax1.grid(axis="y", alpha=0.3)

    # Right panel: cross-domain isolation drop comparison (both negative)
    eng_max_drop = min(drops)  # most negative = max |drop|
    ax2.bar([0, 1], [isolation_drop_qwen, eng_max_drop],
            color=["#d62728", "#888888"], edgecolor="black", linewidth=1.0, width=0.6)
    ax2.text(0, isolation_drop_qwen - 0.005, f"{isolation_drop_qwen:+.3f}",
             ha="center", va="top", fontsize=12, fontweight="bold")
    ax2.text(1, eng_max_drop - 0.005, f"{eng_max_drop:+.4f}",
             ha="center", va="top", fontsize=12, fontweight="bold")
    ax2.text(0.5, isolation_drop_qwen * 0.5,
             f"|Ratio|:\n{abs(isolation_drop_qwen) / abs(eng_max_drop):.0f}x more\nthan engineering",
             ha="center", fontsize=12, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.4", facecolor="#fff5e6", edgecolor="#888"))
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(["cross-domain isolation\n(g=4 non-code segs)",
                         "engineering ablation\nmax|drop| of A/B/C"], fontsize=10)
    ax2.set_ylabel("AL drop  (drop < 0 = forgot)", fontsize=11)
    ax2.set_title("|Cross-domain isolation drop| >> |engineering ablation drop|\n=> rules out 'engineering artifact' reviewer concern",
                  fontsize=12)
    ax2.set_ylim(-0.45, 0.05)
    ax2.axhline(0, color="black", linewidth=0.6)
    ax2.grid(axis="y", alpha=0.3)

    fig.suptitle("§7.3 engineering ablation: A control / B accumulate=8 / C weight_decay=0.01",
                 fontsize=13, fontweight="bold", y=1.0)
    plt.tight_layout()
    out = base / "figures" / "engineering_ablation" / "3way_drop_comparison.png"
    out.parent.mkdir(exist_ok=True)
    plt.savefig(out, dpi=130, bbox_inches="tight")
    print(f"  PNG: {out}")
    print(f"  drops: A={drops[0]:.4f}  B={drops[1]:.4f}  C={drops[2]:.4f}")
    print(f"  noise floor (cross-seed delta): {cross_seed_noise:.4f}")
    print(f"  isolation drop (Phase 6 4round): {isolation_drop_qwen:.3f}")


if __name__ == "__main__":
    main()
