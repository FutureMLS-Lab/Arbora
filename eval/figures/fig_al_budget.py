#!/usr/bin/env python3
"""Figure 4 of the paper (Appendix C.4, Tokens Verified per Step): trace-driven AL on Qwen3.8-27B against the number of
tokens verified per step.

Reads the output files of eval/offline: selector_headroom.py on the original path selector's dump (--orig, the DFlash2
chain) and on the trained path scorer's dump (--arbora), and tree_compare.py on the original dump (--ddtree). The commands
are in eval/offline/README.md. Needs matplotlib.

usage: fig_al_budget.py --orig ORIG.json --ddtree COMPARE.json --arbora ARBORA.json --out al_budget.pdf
"""
import argparse
import json

NS = [8, 16, 32, 64]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--orig", required=True, help="selector_headroom.py output on the original path selector's dump")
    ap.add_argument("--ddtree", required=True, help="tree_compare.py output on the original path selector's dump")
    ap.add_argument("--arbora", required=True, help="selector_headroom.py output on the trained path scorer's dump")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from style import COLUMN_WIDTH_IN, METHOD_COLORS, apply_style, clean_spines

    orig, compare, arbora = (json.load(open(p))["al"] for p in (a.orig, a.ddtree, a.arbora))
    # label, y, marker, line style, label centre above the point at the last N (data units)
    series = [
        ("Arbora w/o experts", [arbora[str(n)]["selector"] for n in NS], "o", "-", 0.32),
        ("DFlash2 + DDTree", [compare[f"ddtree{n}"]["pooled"] for n in NS], "s", "--", 0.19),
        ("DFlash2", [orig[str(n)]["dflash2"] for n in NS], "^", "--", 0.30),
    ]
    apply_style()
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH_IN, 1.95), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02)
    for name, y, marker, ls, dy in series:
        color = METHOD_COLORS[name]
        ax.plot(NS, y, color=color, marker=marker, linestyle=ls, linewidth=1.2, markeredgecolor="white",
                markeredgewidth=0.5, markersize=4.5, clip_on=False, zorder=3)
        ax.text(NS[-1] * 0.95, y[-1] + dy, name, ha="right", va="center", color=color, fontsize=8)
    ax.set_xscale("log", base=2)
    ax.set_xticks(NS)
    ax.set_xticklabels([str(n) for n in NS])
    ax.minorticks_off()
    ax.set_xlim(7.2, 70)
    ax.set_xlabel("Tokens verified per step")
    ax.set_ylabel("Acceptance length")
    ax.set_ylim(4.0, 8.0)
    ax.set_yticks([4, 5, 6, 7, 8])
    clean_spines(ax)
    fig.savefig(a.out)


if __name__ == "__main__":
    main()
