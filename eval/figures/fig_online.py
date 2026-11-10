#!/usr/bin/env python3
"""Figure 6 of the paper (Appendix E.2, Learning a New Domain Online): server-side AL on the SWE request stream per 2,000
requests, Qwen3-8B, one request at a time. Arbora online adds a new Arbora expert and trains it and the path scorer;
drafter too: also the drafter, at learning rate 1e-4; DFlash2 online: its whole drafter at its best learning rate, 3e-5.

Reads the JSON of eval/online/online_curves.py --window 2000, whose keys are the run directories' names, <TAG>-<group> with
the groups of eval/online/README.md. AL = the sum over the window's requests of (output tokens - 1), divided by the sum of
their verification steps, measured by the server while it serves the stream. Needs matplotlib.

usage: fig_online.py CURVES.json --out online.pdf
"""
import argparse
import json

GROUPS = [  # group, label, color name, line style, marker
    ("arbora-drafter-online", "Arbora online, drafter too", "PURPLE", "-", "D"),
    ("arbora-online", "Arbora online, new expert + path scorer", "BLUE", "-", "o"),
    ("dflash2-online", "DFlash2 online", "GREY", "-", "s"),
    ("arbora-frozen", "Arbora, fixed", "BLUE", "--", None),
    ("dflash2-frozen", "DFlash2, fixed", "GREY", "--", None),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("curves")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import style
    from style import COLUMN_WIDTH_IN, apply_style, clean_spines

    d = json.load(open(a.curves))
    apply_style()
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH_IN, 2.35), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02)
    for group, label, color, ls, marker in GROUPS:
        pts = d[next(k for k in d if k == group or k.endswith("-" + group))]["curve"]
        x = [(p["from"] + p["requests"]) / 1000 for p in pts]
        y = [p["AL"] for p in pts]
        ax.plot(x, y, color=getattr(style, color), linestyle=ls, marker=marker, markersize=3.2, markeredgecolor="white",
                markeredgewidth=0.4, label=label, clip_on=False, zorder=3)
    ax.set_xlabel("Requests served (thousands)")
    ax.set_ylabel("Acceptance length")
    ax.set_xlim(0, 20.4)
    ax.set_xticks([0, 4, 8, 12, 16, 20])
    clean_spines(ax)
    fig.legend(loc="outside upper center", fontsize=6.3, ncol=2, columnspacing=0.8, handlelength=1.8, frameon=False)
    fig.savefig(a.out)


if __name__ == "__main__":
    main()
