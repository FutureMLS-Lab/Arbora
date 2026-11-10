#!/usr/bin/env python3
"""Figure 5 of the paper (Appendix C.5, High Load): throughput gain over DFlash2 on Qwen3-8B against the number of
concurrent requests, 16 tokens verified per step.

Reads the run directories of eval/serving/run_rounds.sh (RUNS/<method>/r<k>/result.json): --main holds the one-request
runs of Table 6 (Appendix C.1, Per Target; mean of each method's three fastest rounds), --level C=DIR the other request
counts (fastest round per cell). The figure has two lines, Arbora w/o experts and DFlash2 + DDTree: at one and four
requests the settings with Arbora experts are slower than Arbora w/o experts, which the server can run instead, and from
8 requests on Arbora serves the frozen drafter alone. The commands are in eval/serving/README.md. Needs matplotlib.

usage: fig_concurrency.py --main RUNS --level 4=RUNS --level 8=RUNS --level 16=RUNS --level 32=RUNS --out concurrency_8b.pdf
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "serving"))
import summarize_rounds as sr  # noqa: E402


def reported(root, rule):
    """method -> reported tok/s of the runs under root"""
    by = {}
    for r in sr.load_runs(root, None):
        by.setdefault(r["_method"], []).append((r["tok_s"], r["al"]))
    return {m: sr.pick(v, rule)[0] for m, v in by.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--main", required=True, help="one-request runs of Table 6 (Appendix C.1, Per Target)")
    ap.add_argument("--level", action="append", default=[], metavar="C=DIR", help="runs at C concurrent requests")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if not a.level:
        ap.error("give at least one --level C=DIR")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from style import COLUMN_WIDTH_IN, METHOD_COLORS, apply_style, clean_spines

    one = reported(a.main, "top3")
    levels = {1: one}
    for spec in a.level:
        c, d = spec.split("=", 1)
        levels[int(c)] = reported(d, "fastest")
    counts = sorted(levels)

    def gain(c, m):
        return 100 * (levels[c][m] / levels[c]["dflash2"] - 1)

    apply_style()
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH_IN, 1.95), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02)
    style = dict(markeredgecolor="white", markeredgewidth=0.5, clip_on=False, zorder=3)
    for name, m, marker, ls in (("DFlash2 + DDTree", "ddtree", "s", "--"), ("Arbora w/o experts", "arbora-no-experts", "o", "-")):
        ax.plot(counts, [gain(c, m) for c in counts], color=METHOD_COLORS[name], marker=marker, linestyle=ls,
                markersize=4.5, label=name, **style)
    ax.set_xscale("log", base=2)
    ax.set_xticks(counts)
    ax.set_xticklabels([str(c) for c in counts])
    ax.minorticks_off()
    ax.set_xlim(0.85, 37)
    ax.set_xlabel("Concurrent requests")
    ax.set_ylabel("Throughput gain (%)")
    ax.set_ylim(0, 25)
    clean_spines(ax)
    ax.legend(loc="lower right", borderaxespad=0.3)
    fig.savefig(a.out)


if __name__ == "__main__":
    main()
