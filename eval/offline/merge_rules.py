#!/usr/bin/env python3
"""Rules for merging the 8 Arbora experts' paths into one tree (CPU, numpy).

Input: a compare_drafts.py dump of the Arbora experts with every expert's top 64 per position
(--topk <q>@e<k> ... --topk-k 64). Each expert lists its own N - 1 best prefixes from its top 8 per position
(path score = sum of log-probs, best-first, as in serving); then
  sum    (serving) a prefix's score = log of the sum of the probabilities it has in the experts whose list holds it
  max    the largest of those
  union  every prefix in any list, rescored by all 8 experts: log of the sum over the 8 experts of the prefix's
         probability under that expert (its tokens looked up in the expert's top 64; a token outside counts as 0)
and the N - 1 best form the tree (ties: shallower first). AL: serving replay on the recorded outputs, five-domain mean.
For "union" also: the share of union's tree nodes that the sum tree does not hold, and how many experts' lists held
those nodes.
usage: merge_rules.py <phase_a.npz> <meta.json> <out.json> [--experts q] [--caps 16,64]
"""
import argparse
import json
import math
import multiprocessing
import os
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bestfirst_tree import DOMAINS, accepted, source_list  # noqa: E402

EXP = [f"q@e{e}" for e in range(8)]
CAPS = (16, 64)
LIST_K = 8
RULES = ("sum", "max", "union")
TK, TKL, REF = {}, {}, None


def lse(xs):
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))


def trees(tk, tkl, nodes):
    """tk / tkl {lab: [16, 64]} -> {rule: kept set}, and the holder count of each listed prefix"""
    held = defaultdict(list)
    for lab in EXP:
        for sc, p in source_list(tk[lab][:, :LIST_K], tkl[lab][:, :LIST_K], nodes):
            held[p].append(sc)
    out = {}
    for rule, f in (("sum", lse), ("max", max)):
        sc = sorted(((f(v), len(p), p) for p, v in held.items()), key=lambda x: (-x[0], x[1]))
        out[rule] = {p for _, _, p in sc[:nodes]}
    look = [[dict(zip(tk[lab][j].tolist(), tkl[lab][j].tolist())) for j in range(16)] for lab in EXP]
    path = {(): [0.0] * len(EXP)}
    sc = []
    for p in sorted(held, key=len):
        par = path[p[:-1]]
        j = len(p)
        cur = [par[d] + look[d][j].get(p[-1], -math.inf) if par[d] > -math.inf else -math.inf for d in range(len(EXP))]
        path[p] = cur
        fin = [x for x in cur if x > -math.inf]
        sc.append((lse(fin) if fin else -math.inf, j, p))
    sc.sort(key=lambda x: (-x[0], x[1]))
    out["union"] = {p for _, _, p in sc[:nodes]}
    return out, {p: len(v) for p, v in held.items()}


def one_prompt(i):
    tk = {lab: TK[lab][i] for lab in EXP}
    tkl = {lab: TKL[lab][i].astype(np.float32) for lab in EXP}
    ref = REF[i]
    NA = ref.shape[0]
    res = {}
    for cap in CAPS:
        for rule in RULES:
            s = nb = b = 0
            miss = tot = 0
            holders = Counter()
            while b < NA:
                blk_tk = {lab: tk[lab][b] for lab in EXP}
                blk_tkl = {lab: tkl[lab][b] for lab in EXP}
                kept, nh = trees(blk_tk, blk_tkl, cap - 1)
                if rule == "union":
                    extra = kept["union"] - kept["sum"]
                    miss += len(extra)
                    tot += len(kept["union"])
                    holders.update(nh[p] for p in extra)
                r = min(accepted(kept[rule], ref[b]), 15, NA - 1 - b)
                s += r
                nb += 1
                b += r + 1
            res[(cap, rule)] = (s, nb, miss, tot, holders)
    return i, res


def main():
    global TK, TKL, REF, EXP, CAPS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("npz")
    ap.add_argument("meta")
    ap.add_argument("out")
    ap.add_argument("--experts", default="q", help="name of the drafter with Arbora experts in the dump (entries <name>@e0..e7)")
    ap.add_argument("--caps", default=os.environ.get("CAPS", "16,64"), help="tokens verified per step (N)")
    ap.add_argument("--jobs", type=int, default=int(os.environ.get("JOBS", os.cpu_count() or 1)))
    a = ap.parse_args()
    EXP = [f"{a.experts}@e{e}" for e in range(8)]
    CAPS = tuple(int(x) for x in a.caps.split(","))
    Z = np.load(a.npz)
    TK = {lab: Z[f"{lab}_tk"] for lab in EXP}
    TKL = {lab: Z[f"{lab}_tkl"] for lab in EXP}
    REF = Z["ref"]
    dom = [p["domain"] for p in json.load(open(a.meta))["prompts"]]
    with multiprocessing.get_context("fork").Pool(a.jobs) as pool:
        res = dict(pool.map(one_prompt, range(len(dom)), chunksize=4))
    rows = []
    for cap in CAPS:
        for rule in RULES:
            s, nb = defaultdict(int), defaultdict(int)
            miss = tot = 0
            holders = Counter()
            for i, r in res.items():
                x, k, m, t, h = r[(cap, rule)]
                s[dom[i]] += x
                nb[dom[i]] += k
                miss += m
                tot += t
                holders.update(h)
            al = sum(1.0 + s[d] / nb[d] for d in DOMAINS) / len(DOMAINS)
            row = dict(verify=cap, rule=rule, al=al)
            if rule == "union":
                row.update(union_nodes_not_in_sum=miss / tot if tot else 0.0, holders_of_those=dict(sorted(holders.items())))
            rows.append(row)
            print(json.dumps(row), flush=True)
    json.dump(rows, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
