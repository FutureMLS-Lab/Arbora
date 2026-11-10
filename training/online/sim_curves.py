#!/usr/bin/env python3
"""Curves of the simulations (run_sim.sh): per window of --window stream requests, the offline AL of every method scored before
the request's first training use (output tokens / decode steps of the serving chain at 16 verified tokens; prequential.r*.jsonl),
and the held-out evaluations (evals.jsonl).

usage: sim_curves.py <sim dir> [<sim dir> ...] [--window 1000] [--json out.json]
"""
import argparse
import glob
import json
import os

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("dirs", nargs="+")
ap.add_argument("--window", type=int, default=1000)
ap.add_argument("--json")
a = ap.parse_args()
out = {}
for d in a.dirs:
    tag = os.path.basename(d.rstrip("/"))
    recs = []
    for f in glob.glob(os.path.join(d, "prequential.r*.jsonl")):
        recs += [json.loads(line) for line in open(f)]
    win = {}
    for r in recs:
        w = r["i"] // a.window
        t, st = win.setdefault(w, [0, {}, 0])[:2]
        win[w][0] += r["n_out"]
        win[w][2] += 1
        for k, v in r["steps"].items():
            st[k] = st.get(k, 0) + v
    curve = [{"from": w * a.window, "n": n, **{k: round(t / v, 4) for k, v in st.items()}}
             for w, (t, st, n) in sorted(win.items())]
    evals = [json.loads(line) for line in open(os.path.join(d, "evals.jsonl"))] if os.path.exists(
        os.path.join(d, "evals.jsonl")) else []
    out[tag] = {"curve": curve, "evals": evals}
    methods = sorted({k for c in curve for k in c if k not in ("from", "n")})
    print(f"== {tag}: {len(recs)} scored requests")
    print("requests  n    " + "  ".join(f"{m:>12}" for m in methods))
    for c in curve:
        print(f"{c['from']:>8} {c['n']:>4}  " + "  ".join(f"{c.get(m, float('nan')):>12.3f}" for m in methods))
    for e in evals:
        row = [f"{e['tag']:>6} seen {e['seen']:>5}"]
        for s in ("test", "other"):
            if s in e:
                row.append(f"{s}: " + ", ".join(f"{k} {v:.3f}" for k, v in e[s].items() if k != "by_domain"))
        print("  eval " + " | ".join(row))
if a.json:
    json.dump(out, open(a.json, "w"), indent=1)
