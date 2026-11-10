#!/usr/bin/env python3
"""Where the path-scorer tree loses the target's path, and the oracle tree over the same candidates (CPU, numpy).

Input: a lattice dump (training/path_scorer/dump_lattice.sh: eval_<request id>.npz per request, every output position an
anchor; cand [T, G, K] candidate ids, sc [T, G, K, K] path-scorer scores, output_ids = the target's greedy output).

For each N (N - 1 draft nodes, best-first over the scorer's transition log-probs, as tree_compare.py) the decoding is
replayed as in serving (b += accepted + 1, up to the output end), and every visited step is classified by where the
target's path stops (accepted length L, next target token x = output[b + 1 + L]):
  full      nothing left to accept (L = G, or the output end)
  pruned    x is among the K candidates of position L + 1, but the prefix ending in x is not in the tree
            (the score or the node budget)
  missing   x is not among the K candidates (no scoring can change this)
For "pruned": the rank of x under the scorer's transition scores given the correct parent (the target token before it,
or the anchor), 1 = the scorer's first choice.
AL: pooled output tokens / steps for the scorer tree ("selector"), for the DFlash2 chain (the scorer's greedy walk, cut
to N - 1) and for the oracle tree ("ceiling"): each step accepts the longest target prefix whose tokens are all among
their positions' candidates, at most N - 1.
--fields 32 reads cand32 / sc32 (a dump with 32 candidates per position) instead of cand / sc.
usage: selector_headroom.py <dump dir> <out.json> [--tokenizer tokenizer.json --examples K] [--fields 32]
       env OFFLINE_CAPS (default 8,16,32,64): the values of N
"""
import argparse
import heapq
import json
import os
from collections import Counter, defaultdict

import numpy as np

CAPS = tuple(int(x) for x in os.environ.get("OFFLINE_CAPS", "8,16,32,64").split(","))
RANK_BINS = ((1, 1), (2, 2), (3, 3), (4, 8), (9, 16), (17, 32))


def logsoftmax(x):
    x = x.astype(np.float64)
    m = x.max(-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(-1, keepdims=True))


def best_first(cand, lp0, lpt, limit):
    g, k = cand.shape
    order0 = np.argsort(-lp0, kind="stable")
    ordt = [None] + [np.argsort(-lpt[d], axis=-1, kind="stable") for d in range(1, g)]
    heap, tie, out = [], 0, []
    heapq.heappush(heap, (-lp0[order0[0]], tie, 0, (), 0.0, -1, 0))
    while heap and len(out) < limit:
        neg, _, d, pref, pscore, pidx, rank = heapq.heappop(heap)
        c = int(order0[rank]) if d == 0 else int(ordt[d][pidx, rank])
        node = pref + (int(cand[d, c]),)
        out.append(node)
        if rank + 1 < k:
            c2 = int(order0[rank + 1]) if d == 0 else int(ordt[d][pidx, rank + 1])
            s2 = pscore + (lp0[c2] if d == 0 else lpt[d][pidx, c2])
            tie += 1
            heapq.heappush(heap, (-s2, tie, d, pref, pscore, pidx, rank + 1))
        if d + 1 < g:
            c3 = int(ordt[d + 1][c, 0])
            tie += 1
            heapq.heappush(heap, (-(-neg + lpt[d + 1][c, c3]), tie, d + 1, node, -neg, c, 0))
    return out


def accepted(nodes, ref):
    s = set(nodes)
    r = 0
    while r < len(ref) and tuple(ref[: r + 1]) in s:
        r += 1
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dump")
    ap.add_argument("out")
    ap.add_argument("--tokenizer")
    ap.add_argument("--examples", type=int, default=0)
    ap.add_argument("--fields", default="")
    a = ap.parse_args()
    files = sorted(f for f in os.listdir(a.dump) if f.startswith("eval_") and f.endswith(".npz"))
    cats = {n: Counter() for n in CAPS}
    ranks = {n: Counter() for n in CAPS}
    tok_out, steps = 0, defaultdict(int)
    examples = []
    for f in files:
        z = np.load(os.path.join(a.dump, f))
        out = z["output_ids"].tolist()
        cand_all, sc_all = z["cand" + a.fields], z["sc" + a.fields].astype(np.float32)
        T, G = cand_all.shape[0], cand_all.shape[1]
        Lout = len(out)
        tok_out += Lout
        per = {}            # t -> (selector accepted for each N, candidate-prefix depth, chain lead, lp rows)
        for t in range(T):
            ref = out[t + 1: t + 1 + G]
            cand, sc = cand_all[t], sc_all[t]
            lp0 = logsoftmax(sc[0, 0])
            lpt = [None] + [logsoftmax(sc[i]) for i in range(1, G)]
            order = best_first(cand, lp0, lpt, max(CAPS) - 1)
            acc = {n: accepted(order[: n - 1], ref) for n in CAPS}
            kmax = 0
            while kmax < len(ref) and ref[kmax] in cand[kmax]:
                kmax += 1
            idx = [int(sc[0, 0].argmax())]
            for i in range(1, G):
                idx.append(int(sc[i, idx[-1]].argmax()))
            chain = [int(cand[i, j]) for i, j in enumerate(idx)]
            lead = 0
            while lead < len(ref) and chain[lead] == ref[lead]:
                lead += 1
            per[t] = (acc, kmax, lead, lp0, lpt, cand, ref)
        for n in CAPS:
            for name, fn in (("selector", lambda t: per[t][0][n]), ("ceiling", lambda t: min(per[t][1], n - 1)),
                             ("dflash2", lambda t: min(per[t][2], n - 1))):
                b = 0
                while b < Lout - 1:
                    rem = Lout - 2 - b
                    r = int(min(fn(b), G, rem)) if b < T else 0
                    if name == "selector" and b < T:
                        acc, kmax, lead, lp0, lpt, cand, ref = per[b]
                        L = acc[n]
                        if L >= min(G, rem):
                            cats[n]["full"] += 1
                        elif ref[L] in cand[L]:
                            cats[n]["pruned"] += 1
                            c = int(np.where(cand[L] == ref[L])[0][0])
                            if L == 0:
                                row = lp0
                            else:
                                p = int(np.where(cand[L - 1] == ref[L - 1])[0][0])
                                row = lpt[L][p]
                            rank = 1 + int((row > row[c]).sum())
                            ranks[n][rank] += 1
                            if n == 16 and a.examples and 2 <= rank <= 3 and len(examples) < 40 and L >= 2:
                                top = np.argsort(-row, kind="stable")[:5]
                                examples.append({"file": f, "anchor_pos": b, "L": L, "rank": rank,
                                                 "context": out[max(0, b - 24): b + 1], "accepted": ref[:L],
                                                 "target": ref[L],
                                                 "top": [(int(cand[L, j]), float(np.exp(row[j]))) for j in top],
                                                 "p_target": float(np.exp(row[c]))})
                        else:
                            cats[n]["missing"] += 1
                    b += r + 1
                    steps[(name, n)] += 1
    res = {"n_requests": len(files), "al": {}, "rounds": {}, "pruned_rank": {}}
    for n in CAPS:
        res["al"][n] = {name: tok_out / steps[(name, n)] for name in ("dflash2", "selector", "ceiling")}
        tot = sum(cats[n].values())
        res["rounds"][n] = {k: cats[n][k] / tot for k in ("full", "pruned", "missing")} | {"n": tot}
        pr = sum(ranks[n].values())
        res["pruned_rank"][n] = {f"{lo}-{hi}" if lo != hi else str(lo): sum(ranks[n][r] for r in range(lo, hi + 1)) / pr
                                 for lo, hi in RANK_BINS} | {"n": pr}
    if a.tokenizer and examples:
        from tokenizers import Tokenizer
        tk = Tokenizer.from_file(a.tokenizer)
        dec = lambda ids: tk.decode(list(map(int, ids)), skip_special_tokens=False)  # noqa: E731
        for e in examples:
            e["context_text"] = dec(e["context"])
            e["accepted_text"] = dec(e["accepted"])
            e["target_text"] = dec([e["target"]])
            e["top_text"] = [(dec([t]), round(p, 3)) for t, p in e["top"]]
    res["examples"] = examples
    json.dump(res, open(a.out, "w"), indent=1, ensure_ascii=False)
    print("N   AL: DFlash2  selector tree  ceiling | rounds: full  pruned  missing | pruned rank 1 / 2 / 3 / 4-8 / 9-16")
    for n in CAPS:
        al, rd, rk = res["al"][n], res["rounds"][n], res["pruned_rank"][n]
        print(f"{n:<3d} {al['dflash2']:8.4f} {al['selector']:10.4f} {al['ceiling']:9.4f} | "
              f"{rd['full']:.3f} {rd['pruned']:.3f} {rd['missing']:.3f} (n={rd['n']}) | "
              + " ".join(f"{rk[k]:.3f}" for k in ("1", "2", "3", "4-8", "9-16", "17-32")) + f" (n={rk['n']})")


if __name__ == "__main__":
    main()
