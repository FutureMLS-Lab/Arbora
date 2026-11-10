#!/usr/bin/env python3
"""Path scores compared on one lattice dump: DFlash2 chain, DDTree, renormalized marginal, path scorer (CPU, numpy).

Every tree is built best-first with the same budget N (N - 1 draft nodes; N counts the verified root): the N - 1
highest-scoring candidate prefixes, a prefix's score being the sum of its per-position scores. Scores compared:
  chain       the scorer's greedy walk, cut to N - 1 nodes (the DFlash2 chain)
  ddtree      DDTree: the drafter's marginal log-prob of each candidate, log q_i(c) = logit - logsumexp over the full
              vocabulary; independent of the earlier tokens on the path
  marg16      the same marginal renormalized over the K candidates only (separates the normalization from the
              conditioning on the parent)
  selector    log-softmax over the K successors of the path scorer's transition scores given the previous token
Decoding is replayed as in serving (tree_offline.py): pooled AL = sum(output tokens) / sum(steps).
Needs a dump with the marginal fields (cand_logit [T, G, K] and lse [T, G]). The block size is read from the dump.
usage: tree_compare.py <dump dir> <prompts.jsonl> <out.json>
"""
import argparse
import heapq
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tree_offline  # noqa: E402
from tree_offline import accepted, dump_files, request_id, lead, load_domains, logsoftmax, pooled_al, walk  # noqa: E402

GAMMA = tree_offline.GAMMA   # draft positions per block; set from the dump (15 for block 16, 7 for block 8)
CAPS = (8, 16, 32, 64)


def best_first(cand, lp0, lpt, limit):
    """lp0 [K]: log score of each depth-1 candidate; lpt[d] [K(pred), K(succ)] for d >= 1 (None for d = 0).
    Returns up to `limit` token-prefix tuples, best first."""
    k = cand.shape[1]
    order0 = np.argsort(-lp0, kind="stable")
    ordt = [None] + [np.argsort(-lpt[d], axis=-1, kind="stable") for d in range(1, GAMMA)]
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
        if d + 1 < GAMMA:
            c3 = int(ordt[d + 1][c, 0])
            tie += 1
            heapq.heappush(heap, (-(-neg + lpt[d + 1][c, c3]), tie, d + 1, node, -neg, c, 0))
    return out


def main():
    global GAMMA
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dump")
    ap.add_argument("trace")
    ap.add_argument("out")
    a = ap.parse_args()
    dom = load_domains(a.trace)
    files = dump_files(a.dump)
    GAMMA = tree_offline.GAMMA = int(np.load(os.path.join(a.dump, files[0]))["cand"].shape[1])
    runs = defaultdict(dict)
    out_len, req_dom = {}, {}
    for f in files:
        rid = request_id(f)
        z = np.load(os.path.join(a.dump, f))
        out = z["output_ids"].tolist()
        out_len[rid], req_dom[rid] = len(out), dom[rid]
        per = defaultdict(list)
        for t in range(len(z["anchor"])):
            ref = out[t + 1: t + 1 + GAMMA]
            cand, sc = z["cand"][t], z["sc"][t]
            chain = [int(cand[i, j]) for i, j in enumerate(walk(sc))]
            for n in CAPS:
                per[f"chain{n}"].append(min(lead(chain, ref), n - 1))
            marg = z["cand_logit"][t].astype(np.float64) - z["lse"][t].astype(np.float64)[:, None]   # [G, K]
            m16 = logsoftmax(z["cand_logit"][t])
            sel_t = [None] + [logsoftmax(sc[i]) for i in range(1, GAMMA)]
            K = cand.shape[1]
            scores = {
                "ddtree": (marg[0], [None] + [np.broadcast_to(marg[i], (K, K)) for i in range(1, GAMMA)]),
                "marg16": (m16[0], [None] + [np.broadcast_to(m16[i], (K, K)) for i in range(1, GAMMA)]),
                "selector": (logsoftmax(sc[0, 0]), sel_t),
            }
            for name, (lp0, lpt) in scores.items():
                order = best_first(cand, lp0, lpt, max(CAPS) - 1)
                for n in CAPS:
                    per[f"{name}{n}"].append(accepted(order[: n - 1], ref))
        for k, v in per.items():
            runs[k][rid] = np.asarray(v)

    res = {"n_requests": len(files), "al": {}}
    for k in sorted(runs):
        pooled, per_dom = pooled_al(runs[k], out_len, req_dom, GAMMA)
        res["al"][k] = {"pooled": pooled, "per_domain": per_dom}
    json.dump(res, open(a.out, "w"), indent=1)
    print("N  " + "  ".join(f"{s:>9s}" for s in ("chain", "ddtree", "marg16", "selector")))
    for n in CAPS:
        print(f"{n:<3d}" + "  ".join(f"{res['al'][f'{s}{n}']['pooled']:9.4f}" for s in ("chain", "ddtree", "marg16", "selector")))


if __name__ == "__main__":
    main()
