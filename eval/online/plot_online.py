#!/usr/bin/env python3
"""Curves of the online runs for inspection: served AL and served tok/s per window of the request stream, one line per
group (online_curves.py --json output; run names may carry a <TAG>- prefix). Solid lines learn online, dashed lines do not.
Figure 6 of the paper (Appendix E.2, Learning a New Domain Online) is eval/figures/fig_online.py.

usage: plot_online.py CURVES.json [...] --out STEM [--al-only] [--groups g1,g2,...]
"""
import argparse
import json

STYLE = [  # group, label, color, dashed, marker
    ("arbora-drafter-online", "Arbora online, drafter trained too (1e-4)", "#009E73", False, None),
    ("arbora-drafter-lr3e-5-online", "Arbora online, drafter trained too (3e-5)", "#009E73", False, "s"),
    ("arbora2-online", "Arbora online, drafter + new expert served", "#AA3377", False, None),
    ("arbora-online", "Arbora online (new expert + path scorer)", "#0072B2", False, None),
    ("arbora-expert-online", "Arbora online, new expert only", "#E69F00", False, "^"),
    ("arbora-scorer-online", "Arbora online, path scorer only", "#D55E00", False, "o"),
    ("arbora-frozen", "Arbora, fixed", "#0072B2", True, None),
    ("dflash2-online", "DFlash2 online (whole drafter + selector, 3e-5)", "#A7ACB1", False, None),
    ("dflash2-lr1e-5-online", "DFlash2 online (1e-5)", "#A7ACB1", False, "v"),
    ("dflash2-lr1e-4-online", "DFlash2 online (1e-4)", "#A7ACB1", False, "D"),
    ("dflash2-frozen", "DFlash2, fixed", "#A7ACB1", True, None),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("curves", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--al-only", action="store_true", help="one panel: AL")
    ap.add_argument("--groups", help="only these groups (comma-separated)")
    a = ap.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    data = {}
    for f in a.curves:
        data.update(json.load(open(f)))
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    keep = set(a.groups.split(",")) if a.groups else None
    panels = [("AL", "acceptance length (served)")]
    if not a.al_only:
        panels.append(("tok_s", "output tokens / s (served)"))
    fig, axes = plt.subplots(1, len(panels), figsize=(7.0, 3.6 if a.al_only else 3.3), constrained_layout=True, squeeze=False)
    axes = axes[0]
    handles = []
    for group, label, color, dashed, marker in STYLE:
        run = next((k for k in data if k == group or k.endswith("-" + group)), None)
        if run is None or (keep is not None and group not in keep):
            continue
        # hollow circles over the triangles: the two lines of the single-part groups nearly coincide
        mkw = (dict(markersize=8, markerfacecolor="none", markeredgecolor=color, markeredgewidth=1.5) if marker == "o"
               else dict(markersize=6, markeredgecolor="white", markeredgewidth=1))
        pts = [c for c in data[run]["curve"] if c["requests"] >= 500]   # drop a short last window
        ls = (0, (4, 2)) if dashed else "-"
        for ax, (key, _) in zip(axes, panels):
            ax.plot([(c["from"] + c["requests"] / 2) / 1000 for c in pts], [c[key] for c in pts], color=color,
                    linewidth=2, linestyle=ls, solid_capstyle="round", marker=marker, **mkw)
        handles.append(Line2D([], [], color=color, linewidth=2, linestyle=ls, marker=marker, label=label, **mkw))
    for ax, (_, ylabel) in zip(axes, panels):
        ax.grid(axis="y", color="#e6e5e0", linewidth=0.6)
        ax.set_xlabel("requests served (thousands)")
        ax.set_ylabel(ylabel)
        ax.set_xlim(0, 20)
        ax.set_xticks([0, 5, 10, 15, 20])
    fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False, fontsize=7)
    fig.savefig(a.out + ".pdf")
    fig.savefig(a.out + ".png", dpi=200)
    print("wrote", a.out + ".pdf", a.out + ".png")


if __name__ == "__main__":
    main()
