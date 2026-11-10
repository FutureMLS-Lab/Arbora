#!/usr/bin/env python3
"""Offline AL of best-first trees on a compare_drafts.py dump (CPU, numpy).

Input: phase_a.npz written with --topk for every source (top-K token ids <label>_tk and log-softmax values <label>_tkl
at every anchor and block slot). A source is one draft pass: the frozen drafter, another drafter, or the drafter with one Arbora expert
(<name>@e<k>). The drafter writes all 15 positions of a block in parallel, so under one source a prefix y_1..y_k has
the score sum_j log q_j(y_j); a source's best-first list (lazy heap: first child / next sibling) comes out in
decreasing score and is prefix-closed.

Several sources (score rule):
  max   score(y) = max_s [score_s(y) + bias_s]; merge the per-source lists by score and drop repeated prefixes
  mixl  score(y) = logsumexp over the sources whose own top-(N - 1) list holds y (the serving rule for Arbora experts)
  mix   score(y) = logsumexp_s [score_s(y) + bias_s] over the sources whose top-K holds every token of y; candidates
        are the union of the per-source lists (2 (N - 1) per source), then the top N - 1 by score
Scores do not increase along a prefix, so the N - 1 kept nodes are prefix-closed (ties: shallower first).

AL: decoding is replayed as in serving on the recorded outputs (anchor a0 = P, a' = a + r + 1, r = deepest kept node
equal to the target's tokens, capped at 15 and at the output end); AL = 1 + accepted / steps per domain, then the
mean over the five domains. N counts the verified root, so a tree with N tokens per step keeps N - 1 draft nodes.

usage: bestfirst_tree.py <phase_a.npz> <meta.json> <out.json> <spec> [<spec> ...]
       spec = name:rule:src1[+bias],src2[+bias],...   e.g. exp8:mixl:q@e0,q@e1,q@e2,q@e3,q@e4,q@e5,q@e6,q@e7
       env (or options): CAPS (default 16,32,48,64,80), PROMPTS=even|odd|all, JOBS (worker processes)
"""
import argparse
import heapq
import json
import math
import multiprocessing
import os
from collections import defaultdict

import numpy as np

DOMAINS = ("code", "math", "factual_qa", "creative_writing", "general")
CAPS = tuple(int(x) for x in os.environ.get("CAPS", "16,32,48,64,80").split(","))
SPLIT = os.environ.get("PROMPTS", "all")
TK, TKL, REF = {}, {}, None


def parse(spec):
    name, rule, srcs = spec.split(":")
    out = []
    for s in srcs.split(","):
        lab, _, b = s.partition("+")                     # bias as label+<float>, e.g. q@e0+-1
        out.append((lab, float(b) if b else 0.0))
    return name, rule, out


def source_list(tk, tkl, n):
    """top-n prefixes of one source by sum of log-probs; tk/tkl: [16, K] (slot 0 = anchor). [(score, prefix tuple)]"""
    K = tk.shape[1]
    out = []
    heap = [(-float(tkl[1, 0]), 1, (0,))]              # (-score, depth, rank tuple)
    while heap and len(out) < n:
        ns, d, rk = heapq.heappop(heap)
        out.append((-ns, tuple(int(tk[j + 1, r]) for j, r in enumerate(rk))))
        if d < 15:                                       # first child
            heapq.heappush(heap, (ns - float(tkl[d + 1, 0]), d + 1, rk + (0,)))
        r = rk[-1]
        if r + 1 < K:                                    # next sibling
            heapq.heappush(heap, (ns + float(tkl[d, r]) - float(tkl[d, r + 1]), d, rk[:-1] + (r + 1,)))
    return out


def ranked(block, srcs, n):
    """mixl order: prefixes from every source's own top-n list, score = logsumexp over the sources whose list holds the
    prefix; returned in decreasing score (ties: shallower first), which is prefix-closed. block: {label: (tk, tkl)}"""
    acc = {}
    for lab in srcs:
        tk, tkl = block[lab]
        for sc, p in source_list(tk, tkl, n):
            acc.setdefault(p, []).append(sc)
    scored = []
    for p, terms in acc.items():
        m = max(terms)
        scored.append((m + math.log(sum(math.exp(x - m) for x in terms)), len(p), p))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [p for _, _, p in scored]


def build(block, cfg, nodes):
    """kept prefix set for one block. block: {label: (tk, tkl)}"""
    _, rule, srcs = cfg
    if rule == "max":
        lists = []
        for lab, bias in srcs:
            tk, tkl = block[lab]
            lists.extend((s + bias, len(p), p) for s, p in source_list(tk, tkl, nodes))
        lists.sort(key=lambda x: (-x[0], x[1]))
        kept = set()
        for _, _, p in lists:
            if p not in kept:
                kept.add(p)
                if len(kept) == nodes:
                    break
        return kept
    if rule == "mixl":
        acc = {}
        for lab, bias in srcs:
            tk, tkl = block[lab]
            for sc, p in source_list(tk, tkl, nodes):
                acc.setdefault(p, []).append(sc + bias)
        scored = []
        for p, terms in acc.items():
            m = max(terms)
            scored.append((m + math.log(sum(math.exp(x - m) for x in terms)), len(p), p))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return {p for _, _, p in scored[:nodes]}
    assert rule == "mix", rule
    cand = set()
    for lab, _ in srcs:
        tk, tkl = block[lab]
        cand.update(p for _, p in source_list(tk, tkl, 2 * nodes))
    lut = []
    for lab, bias in srcs:
        tk, tkl = block[lab]
        lut.append(([{int(t): float(v) for t, v in zip(tk[j], tkl[j])} for j in range(16)], bias))
    scored = []
    for p in cand:
        terms = []
        for tabs, bias in lut:
            s = bias
            for j, t in enumerate(p):
                v = tabs[j + 1].get(t)
                if v is None:
                    s = None
                    break
                s += v
            if s is not None:
                terms.append(s)
        m = max(terms)
        scored.append((m + math.log(sum(math.exp(x - m) for x in terms)), len(p), p))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return {p for _, _, p in scored[:nodes]}


def accepted(kept, ref):
    """accepted draft tokens: the deepest prefix of ref[1:] that is in the kept set (ref[0] is the anchor)"""
    k = 0
    while k < 15 and ref[k + 1] >= 0 and tuple(int(x) for x in ref[1:k + 2]) in kept:
        k += 1
    return k


def replay(ref_rows, accept_fn):
    """serving replay over one prompt: ref_rows [NA, 16]; accept_fn(b) -> accepted tokens at anchor offset b.
    Returns (sum of accepted tokens, steps)."""
    NA = ref_rows.shape[0]
    s = nb = b = 0
    while b < NA:
        r = min(accept_fn(b), 15, NA - 1 - b)
        s += r
        nb += 1
        b += r + 1
    return s, nb


def one_prompt(args):
    i, labels, cfgs = args
    tk = {lab: TK[lab][i] for lab in labels}
    tkl = {lab: TKL[lab][i].astype(np.float32) for lab in labels}
    ref = REF[i]
    out = {}
    for ci, cfg in enumerate(cfgs):
        for cap in CAPS:
            def acc_at(b, cfg=cfg, cap=cap):
                blk = {lab: (tk[lab][b], tkl[lab][b]) for lab, _ in cfg[2]}
                return accepted(build(blk, cfg, cap - 1), ref[b])
            out[(ci, cap)] = replay(ref, acc_at)
    return i, out


def domain_mean(sums, steps):
    per = {d: 1.0 + sums[d] / steps[d] for d in DOMAINS if steps[d]}
    return sum(per.values()) / len(per), per


def main():
    global TK, TKL, REF, CAPS, SPLIT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("npz")
    ap.add_argument("meta")
    ap.add_argument("out")
    ap.add_argument("specs", nargs="+", help="name:rule:src1[+bias],src2,...")
    ap.add_argument("--caps", default=",".join(map(str, CAPS)), help="tokens verified per step (N), comma-separated")
    ap.add_argument("--prompts", default=SPLIT, choices=("all", "even", "odd"))
    ap.add_argument("--jobs", type=int, default=int(os.environ.get("JOBS", os.cpu_count() or 1)))
    a = ap.parse_args()
    CAPS = tuple(int(x) for x in a.caps.split(","))
    SPLIT = a.prompts
    cfgs = [parse(s) for s in a.specs]
    labels = sorted({lab for c in cfgs for lab, _ in c[2]})
    Z = np.load(a.npz)
    TK = {lab: Z[f"{lab}_tk"] for lab in labels}
    TKL = {lab: Z[f"{lab}_tkl"] for lab in labels}
    REF = Z["ref"]
    dom = [p["domain"] for p in json.load(open(a.meta))["prompts"]]
    idx = [i for i in range(len(dom)) if SPLIT == "all" or (i % 2 == 0) == (SPLIT == "even")]
    with multiprocessing.get_context("fork").Pool(a.jobs) as pool:
        res = dict(pool.map(one_prompt, [(i, labels, cfgs) for i in idx], chunksize=4))
    table = {}
    for ci, cfg in enumerate(cfgs):
        for cap in CAPS:
            s, nb = defaultdict(int), defaultdict(int)
            for i in idx:
                x, n = res[i][(ci, cap)]
                s[dom[i]] += x
                nb[dom[i]] += n
            al, per = domain_mean(s, nb)
            table[f"{cfg[0]}@{cap}"] = dict(cfg=a.specs[ci], cap=cap, al=al, per_domain=per)
            print(f"{cfg[0]:>24} N={cap:>3} AL {al:.4f}", flush=True)
    json.dump(dict(split=SPLIT, prompts=len(idx), caps=CAPS, rows=table), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
