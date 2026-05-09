"""Visualize throughput cost per (run, domain) as grouped bar chart.

Reads production_cost_per_run_domain.csv (computed by throughput_per_domain.py
with self-seg / cross-seg peak-trough definition) and renders a 2-panel chart:
- left: codetwice (Qwen 4B + Llama 8B) per-domain cost%
- right: 4round (Qwen 4B + Llama 8B) per-domain cost%
"""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

DOMAINS = ["math", "code", "commonsense", "finance", "chat"]
DOMAIN_SHORT = {"commonsense": "cs", "finance": "fin"}


def main():
    csv_path = Path(
        "experiments/Aurora-demo1/figures/throughput_analysis/"
        "production_cost_per_run_domain.csv"
    )
    rows = list(csv.DictReader(open(csv_path)))
    by_run = {}
    for r in rows:
        by_run.setdefault(r["run"], {})[r["domain"]] = float(r["cost_pct"])

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(14, 5.5))
    n_dom = len(DOMAINS)
    bar_w = 0.4

    # Left: codetwice
    cw_qwen = [by_run.get("phase6_codetwice_seed42", {}).get(d, 0) for d in DOMAINS]
    cw_llama = [by_run.get("phase7_llama_codetwice_seed42", {}).get(d, 0) for d in DOMAINS]
    x = np.arange(n_dom)
    ax_l.bar(x - bar_w / 2, cw_qwen, bar_w, color="#1f77b4", label="Qwen 4B", edgecolor="black", linewidth=0.6)
    ax_l.bar(x + bar_w / 2, cw_llama, bar_w, color="#d62728", label="Llama 8B", edgecolor="black", linewidth=0.6)
    for xi, v in zip(x - bar_w / 2, cw_qwen):
        ax_l.text(xi, v + 0.4, f"{v:.1f}%", ha="center", fontsize=9.5, fontweight="bold")
    for xi, v in zip(x + bar_w / 2, cw_llama):
        ax_l.text(xi, v + 0.4, f"{v:.1f}%", ha="center", fontsize=9.5, fontweight="bold")
    ax_l.set_xticks(x)
    ax_l.set_xticklabels([DOMAIN_SHORT.get(d, d) for d in DOMAINS], fontsize=11)
    ax_l.set_ylabel("Throughput cost (%)\n= (peak − trough) / peak × 100", fontsize=11)
    ax_l.set_title("codetwice (g=0 isolation): per-domain throughput cost", fontsize=12)
    ax_l.set_ylim(0, max(max(cw_qwen, default=0), max(cw_llama, default=0)) * 1.25 + 1)
    ax_l.legend(loc="upper right", fontsize=10)
    ax_l.grid(axis="y", alpha=0.3, linestyle=":")

    # Right: 4round
    fr_qwen = [by_run.get("phase6_4round_codereuse_seed42", {}).get(d, 0) for d in DOMAINS]
    fr_llama = [by_run.get("phase7_llama_4round_seed42", {}).get(d, 0) for d in DOMAINS]
    ax_r.bar(x - bar_w / 2, fr_qwen, bar_w, color="#1f77b4", label="Qwen 4B", edgecolor="black", linewidth=0.6)
    ax_r.bar(x + bar_w / 2, fr_llama, bar_w, color="#d62728", label="Llama 8B", edgecolor="black", linewidth=0.6)
    for xi, v in zip(x - bar_w / 2, fr_qwen):
        ax_r.text(xi, v + 0.4, f"{v:.1f}%", ha="center", fontsize=9.5, fontweight="bold")
    for xi, v in zip(x + bar_w / 2, fr_llama):
        ax_r.text(xi, v + 0.4, f"{v:.1f}%", ha="center", fontsize=9.5, fontweight="bold")
    ax_r.set_xticks(x)
    ax_r.set_xticklabels([DOMAIN_SHORT.get(d, d) for d in DOMAINS], fontsize=11)
    ax_r.set_ylabel("Throughput cost (%)", fontsize=11)
    ax_r.set_title("4round (g=4 isolation): per-domain throughput cost", fontsize=12)
    ax_r.set_ylim(0, max(max(fr_qwen, default=0), max(fr_llama, default=0)) * 1.25 + 1)
    ax_r.legend(loc="upper right", fontsize=10)
    ax_r.grid(axis="y", alpha=0.3, linestyle=":")

    fig.suptitle(
        "Forgetting → throughput cost: 4round (g=4) drives 16-35% loss; codetwice (g=0) caps at <17%\n"
        "Llama 8B 比 Qwen 4B 在所有 cell 上 cost 更高（'大模型记得多但忘得也多' 在 throughput 上同向）",
        fontsize=13, y=1.02,
    )
    plt.tight_layout()
    out = Path("experiments/Aurora-demo1/figures/throughput_analysis/cost_bars_4target_2shape.png")
    plt.savefig(out, dpi=130, bbox_inches="tight")
    print(f"  PNG: {out}")


if __name__ == "__main__":
    main()
