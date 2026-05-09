"""
Plot §5.8.4 engineering-artifact ablation 3-way bar chart.

A control (per-step, no wd) vs B (gradient_accumulation=8) vs C (weight_decay=0.01).
codetwice traffic, drop_btw = end-of-seg-1(code¹) - start-of-seg-2(code²) measured
on pct_1 binning (last 1% / first 1% per segment).

Output: experiments/Aurora-demo1/figures/engineering_ablation/3way_drop_comparison.png

The point of the plot: visualize that all three drops are tiny (< 0.03)
relative to the cross-domain isolation effect (Phase 6 4round_codereuse code
anchor R1→R2 ≈ +0.39), and that A/B/C cluster within a narrow band ~3× the
cross-seed noise floor (0.0018, from phase6_codetwice_seed42 vs seed43).
"""
from __future__ import annotations
import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

# Use a CJK-capable font for Chinese labels.
mpl.rcParams["font.sans-serif"] = ["AR PL UMing CN", "Noto Sans CJK SC", "DejaVu Sans"]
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
    return seg_last.get(1) - seg_first.get(2)  # code¹ end → code² start


def main():
    runs = [
        ("A 控制\n(per-step, no wd)", "results/phase6_codetwice_seed42/al_segment_bins.csv", "#888888"),
        ("B 梯度累计=8\n(accumulate=8)", "results/ablate_accumulate8_codetwice_seed42/al_segment_bins.csv", "#1f77b4"),
        ("C 权重衰减=0.01\n(weight_decay=0.01)", "results/ablate_l2reg_codetwice_seed42/al_segment_bins.csv", "#2ca02c"),
    ]
    base = Path("experiments/Aurora-demo1")
    drops = [parse_drop(base / p) for _, p, _ in runs]
    labels = [n for n, _, _ in runs]
    colors = [c for _, _, c in runs]

    cross_seed_noise = 0.0018  # phase6 codetwice seed42 vs seed43
    isolation_drop_qwen = 0.388  # phase6 4round_codereuse code anchor R1→R2

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2),
                                    gridspec_kw={"width_ratios": [1.4, 1]})

    # Left panel: bar chart of three drops
    x = np.arange(len(drops))
    bars = ax1.bar(x, drops, color=colors, edgecolor="black", linewidth=1.0, width=0.6)
    ax1.axhline(cross_seed_noise, color="#aa1111", linestyle="--", linewidth=1.4,
                label=f"cross-seed 噪声底 = {cross_seed_noise:.4f}")
    ax1.axhline(-cross_seed_noise, color="#aa1111", linestyle="--", linewidth=1.4)
    for i, (b, d) in enumerate(zip(bars, drops)):
        delta_a = d - drops[0]
        ax1.text(i, d + 0.0015, f"+{d:.4f}", ha="center", fontsize=11, fontweight="bold")
        if i > 0:
            ax1.text(i, d - 0.0035, f"Δ vs A: {delta_a:+.4f}\n= {abs(delta_a)/cross_seed_noise:.1f}× 噪声底",
                     ha="center", fontsize=9, color="#444")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=11)
    ax1.set_ylabel("codetwice drop_btw\n= end_code¹ AL − start_code² AL", fontsize=11)
    ax1.set_title("§5.8.4 工程超参 3-way 消融：\n"
                  "drop_btw 对工程选择不敏感（A/B/C 都 < 0.03，3× 噪声底以内）",
                  fontsize=12)
    ax1.set_ylim(-0.005, 0.040)
    ax1.legend(loc="upper left", fontsize=10)
    ax1.grid(axis="y", alpha=0.3)

    # Right panel: 与跨域 isolation drop 对比
    isolation_label = "Phase 6 4round\ncode anchor R1→R2"
    eng_max_drop = max(drops)
    ax2.bar([0, 1], [isolation_drop_qwen, eng_max_drop],
            color=["#d62728", "#888888"], edgecolor="black", linewidth=1.0, width=0.6)
    ax2.text(0, isolation_drop_qwen + 0.005, f"+{isolation_drop_qwen:.3f}",
             ha="center", fontsize=12, fontweight="bold")
    ax2.text(1, eng_max_drop + 0.005, f"+{eng_max_drop:.4f}",
             ha="center", fontsize=12, fontweight="bold")
    ax2.text(0.5, isolation_drop_qwen * 0.5,
             f"Ratio:\n{isolation_drop_qwen / eng_max_drop:.0f}× more\nthan engineering",
             ha="center", fontsize=12, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.4", facecolor="#fff5e6", edgecolor="#888"))
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(["跨域 isolation\n(g=4 non-code segs)",
                         "工程消融\nmax(A/B/C)"], fontsize=10)
    ax2.set_ylabel("AL drop", fontsize=11)
    ax2.set_title("跨域隔离 drop ≫ 工程消融 drop\n→ 排除 \"工程 artifact\" reviewer 攻击",
                  fontsize=12)
    ax2.set_ylim(0, 0.45)
    ax2.grid(axis="y", alpha=0.3)

    fig.suptitle("§5.8.4 工程消融：A 控制 / B 梯度累计=8 / C 权重衰减=0.01",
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
