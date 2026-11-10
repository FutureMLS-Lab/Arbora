#!/usr/bin/env python3
"""Where the Qwen3-8B best-first tree loses the target's path, and the oracle tree over the same candidates (CPU).

Input: a compare_drafts.py --topk dump (top 8 per position per drafter); same replay as bestfirst_tree.py. Two
families are evaluated: the merged tree of the Arbora experts (SRCS, rule mixl) and the frozen drafter's own tree.
For each N, every step is classified at the first position j the tree misses (x = the target's token there):
  full    whole block (or output end) accepted;
  intree  x is in some drafter's top 8 at position j, but the prefix ending in x is not in the tree;
  nocand  x is in no drafter's top 8 at position j.
upper: the same N, every step places the target's path as deep as the candidates allow (depth <= N - 1), i.e. the
oracle tree. For intree steps, the rank of x among the children of the correct parent under the tree's own score.
usage: tree_headroom_8b.py <phase_a.npz> <meta.json> <out.json> [--srcs q@e0,...,q@e7] [--base frozen] [--caps 64]
       (env CAPS, SRCS, BASE, JOBS also accepted)
"""
import argparse
import json
import math
import multiprocessing
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bestfirst_tree as bt  # noqa: E402

CAPS = tuple(int(x) for x in os.environ.get("CAPS", "16,32,64,80").split(","))
SRCS = os.environ.get("SRCS", ",".join(f"q@e{e}" for e in range(8))).split(",")
BASE = os.environ.get("BASE", "frozen")
TK, TKL, REF, LABELS = {}, {}, None, []


def child_rank(blk, srcs, acc, j, x):
    """rank (1 = best) of x among the children of prefix acc at position j, by the mixed prefix score"""
    sc = defaultdict(list)
    for lab in srcs:
        tk, tkl = blk[lab]
        base = 0.0
        ok = True
        for i, t in enumerate(acc, start=1):
            hit = np.nonzero(tk[i] == t)[0]
            if not hit.size:
                ok = False
                break
            base += float(tkl[i, hit[0]])
        if not ok:
            continue
        for t, v in zip(tk[j], tkl[j]):
            sc[int(t)].append(base + float(v))
    mixed = {t: max(v) + math.log(sum(math.exp(a - max(v)) for a in v)) for t, v in sc.items()}
    if x not in mixed:
        return None
    return 1 + sum(1 for t, v in mixed.items() if v > mixed[x])


def one_prompt(i):
    tk = {lab: TK[lab][i] for lab in LABELS}
    tkl = {lab: TKL[lab][i].astype(np.float32) for lab in LABELS}
    ref_all = REF[i]
    NA = ref_all.shape[0]
    out = {}
    for fam, srcs in (("experts", SRCS), ("frozen", [BASE])):
        for cap in CAPS:
            n = cap - 1
            for mode in ("now", "upper"):
                s = nb = 0
                st = defaultdict(int)
                b = 0
                while b < NA:
                    blk = {lab: (tk[lab][b], tkl[lab][b]) for lab in srcs}
                    ref = ref_all[b]
                    end = min(15, NA - 1 - b)
                    if mode == "now":
                        r = min(bt.accepted(set(bt.ranked(blk, srcs, n)[:n]), ref), end)
                    else:
                        r = 0
                        while r < min(end, n) and ref[r + 1] >= 0 and any(
                                (blk[lab][0][r + 1] == ref[r + 1]).any() for lab in srcs):
                            r += 1
                    if mode == "now":
                        st["rounds"] += 1
                        if r < end and ref[r + 1] >= 0:
                            j, x = r + 1, int(ref[r + 1])
                            if any((blk[lab][0][j] == x).any() for lab in srcs):
                                st["intree"] += 1
                                rk = child_rank(blk, srcs, tuple(int(t) for t in ref[1:j]), j, x)
                                st["rank_" + ("none" if rk is None else "1" if rk == 1 else "2" if rk == 2
                                              else "3" if rk == 3 else "4-8" if rk <= 8 else "9+")] += 1
                            else:
                                st["nocand"] += 1
                        else:
                            st["full"] += 1
                    s += r
                    nb += 1
                    b += r + 1
                out[(fam, mode, cap)] = (s, nb, dict(st))
    return i, out


def main():
    global TK, TKL, REF, LABELS, CAPS, SRCS, BASE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("npz")
    ap.add_argument("meta")
    ap.add_argument("out")
    ap.add_argument("--srcs", default=",".join(SRCS), help="labels of the Arbora experts merged into one tree (mixl)")
    ap.add_argument("--base", default=BASE, help="label of the frozen drafter")
    ap.add_argument("--caps", default=",".join(map(str, CAPS)), help="tokens verified per step (N)")
    ap.add_argument("--jobs", type=int, default=int(os.environ.get("JOBS", os.cpu_count() or 1)))
    a = ap.parse_args()
    SRCS, BASE = a.srcs.split(","), a.base
    CAPS = tuple(int(x) for x in a.caps.split(","))
    Z = np.load(a.npz)
    LABELS = sorted(set(SRCS) | {BASE})
    TK = {lab: Z[f"{lab}_tk"] for lab in LABELS}
    TKL = {lab: Z[f"{lab}_tkl"] for lab in LABELS}
    REF = Z["ref"]
    dom = [p["domain"] for p in json.load(open(a.meta))["prompts"]]
    with multiprocessing.get_context("fork").Pool(a.jobs) as pool:
        res = dict(pool.map(one_prompt, range(len(dom)), chunksize=4))
    table = {}
    for key in sorted(res[0].keys(), key=lambda k: (k[0], k[2], k[1])):
        fam, mode, cap = key
        s, nb, st = defaultdict(int), defaultdict(int), defaultdict(int)
        for i in range(len(dom)):
            x, m, stops = res[i][key]
            s[dom[i]] += x
            nb[dom[i]] += m
            for kk, v in stops.items():
                st[kk] += v
        al, per = bt.domain_mean(s, nb)
        table[f"{fam}/{mode}@{cap}"] = dict(al=al, per_domain=per, stops=dict(st))
        line = f"{fam:>7} N={cap:>3} {mode:>5} AL {al:.4f}"
        if st:
            R, I = st["rounds"], max(1, st["intree"])
            line += (f" | full {st['full'] / R:.1%} intree {st['intree'] / R:.1%} nocand {st['nocand'] / R:.1%}"
                     f" | intree rank 1 {st['rank_1'] / I:.1%} 2 {st['rank_2'] / I:.1%} 3 {st['rank_3'] / I:.1%}"
                     f" 4-8 {st['rank_4-8'] / I:.1%} 9+ {st['rank_9+'] / I:.1%} none {st['rank_none'] / I:.1%}")
        print(line, flush=True)
    json.dump(dict(npz=a.npz, srcs=SRCS, caps=CAPS, rows=table), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
