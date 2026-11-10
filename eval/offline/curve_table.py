#!/usr/bin/env python3
"""Offline AL against training steps (CPU): one table from several bestfirst_tree.py outputs.

Each argument step=<bestfirst_tree.py out.json> gives one checkpoint. For the chosen row (spec name) the table lists
the offline AL at every N, and reports the best step at --n-sel (the checkpoint the paper keeps) and the earliest step
reaching 99.7% of that AL. The stopping rule of the Arbora experts' run stops training when two consecutive checkpoints
each gain less than 0.3% at N = 64; --stop-rule prints where it triggers.
usage: curve_table.py --row exp8 2000=s2000.json 4000=s4000.json ... [--n-sel 64] [--stop-rule]
"""
import argparse
import json


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("points", nargs="+", help="step=<bestfirst_tree.py out.json>")
    ap.add_argument("--row", required=True, help="spec name in the bestfirst_tree.py outputs (e.g. exp8)")
    ap.add_argument("--n-sel", type=int, default=64, help="N used to pick the best step")
    ap.add_argument("--stop-rule", action="store_true",
                    help="report the first step after which two consecutive checkpoints each gained < 0.3%%")
    a = ap.parse_args()
    rows = {}
    for pt in a.points:
        step, path = pt.split("=", 1)
        data = json.load(open(path))["rows"]
        rows[int(step)] = {v["cap"]: v["al"] for k, v in data.items() if k.rsplit("@", 1)[0] == a.row}
    ns = sorted({n for r in rows.values() for n in r})
    print("| step | " + " | ".join(f"N = {n}" for n in ns) + " |")
    print("|---:|" + "---:|" * len(ns))
    for s in sorted(rows):
        print(f"| {s:,} | " + " | ".join(f"{rows[s][n]:.4f}" if n in rows[s] else "-" for n in ns) + " |")
    vals = {s: r[a.n_sel] for s, r in rows.items() if a.n_sel in r}
    if vals:
        b = max(vals, key=vals.get)
        early = min(s for s, v in vals.items() if v >= 0.997 * vals[b])
        print(f"\nbest at N = {a.n_sel}: step {b:,} ({vals[b]:.4f}); earliest within 99.7%: step {early:,} "
              f"({vals[early]:.4f})")
    if a.stop_rule and len(vals) >= 3:
        steps = sorted(vals)
        for i in range(2, len(steps)):
            g1 = vals[steps[i - 1]] / vals[steps[i - 2]] - 1
            g2 = vals[steps[i]] / vals[steps[i - 1]] - 1
            if g1 < 0.003 and g2 < 0.003:
                print(f"stop rule triggers after step {steps[i]:,} (gains {g1:+.2%}, {g2:+.2%})")
                break
        else:
            print("stop rule not triggered")


if __name__ == "__main__":
    main()
