#!/usr/bin/env python3
"""Path-scorer trees over the draft passes of one checkpoint with Arbora experts (Qwen3.8-27B; CPU, numpy).

Input: one lattice dump (training/path_scorer/dump_lattice.sh; every output position is an anchor) and the prompt
file (domain per prompt). For each step the dump holds the candidates and path-scorer scores of the drafter's normal pass (cand,
sc) and, for a variant such as "single", of one extra pass per Arbora expert (expert e alone in every draft layer:
cand_single<e>, sc_single<e>). For a checkpoint with Arbora experts the normal pass mixes the experts by the checkpoint's
historical router tensors; it is not a configuration of the paper.

Per draft pass, the tree is the best-first tree of tree_offline.py: best-first over the scorer lattice, a prefix's score being the sum
of the log-softmax transition scores along it; the first N - 1 popped prefixes are kept (N counts the verified root).
Several draft passes (rule "mixl", as on Qwen3-8B in bestfirst_tree.py): each pass contributes its own first N - 1
prefixes; a prefix kept by several passes gets the log-sum-exp of their scores; the N - 1 highest are kept
(ties: shallower first). Scores do not increase along a prefix, so the kept set is prefix-closed.

Rows (N = 8 / 16 / 32 / 64):
  chain<N>        the chain of the normal pass (the scorer's greedy walk), cut to N - 1 nodes
  sel<N>          the scorer tree of the normal pass alone
  mixl<N>         the scorer trees of the normal pass and every Arbora expert's pass, merged as above
  mixe<N>         the scorer trees of the Arbora experts' passes only, merged as above (the configuration of Arbora)
  e<k>-sel<N>     the scorer tree of Arbora expert k alone
  best-chain      no node limit: per step the longest accepted run among the greedy walks of all passes
  best-chain-e    the same over the Arbora experts' passes only
Decoding is replayed as in serving (tree_offline.py): pooled AL = sum(output tokens) / sum(steps).
usage: tree_multidraft.py <dump dir> <prompts.jsonl> <out.json> [variant]     env WORKERS (default 32)
"""
import argparse
import heapq
import json
import math
import os
import sys
from collections import defaultdict
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tree_offline import DOMAINS, accepted, dump_files, lead, load_domains, logsoftmax, request_id  # noqa: E402

CAPS = (8, 16, 32, 64)
GAMMA = 15


def walk(sc):
    idx = [int(sc[0, 0].argmax())]
    for i in range(1, GAMMA):
        idx.append(int(sc[i, idx[-1]].argmax()))
    return idx


def scored_best_first(cand, sc, limit):
    """Best-first pop order with scores: [(score, prefix tuple)], at most `limit` prefixes, scores non-increasing."""
    k = cand.shape[1]
    lp0 = logsoftmax(sc[0, 0])
    lpt = [None] + [logsoftmax(sc[i]) for i in range(1, GAMMA)]
    order0 = np.argsort(-lp0, kind="stable")
    ordt = [None] + [np.argsort(-lpt[d], axis=-1, kind="stable") for d in range(1, GAMMA)]
    heap, tie, out = [], 0, []
    heapq.heappush(heap, (-lp0[order0[0]], tie, 0, (), 0.0, -1, 0))
    while heap and len(out) < limit:
        neg, _, d, pref, pscore, pidx, rank = heapq.heappop(heap)
        c = int(order0[rank]) if d == 0 else int(ordt[d][pidx, rank])
        node = pref + (int(cand[d, c]),)
        out.append((-neg, node))
        if rank + 1 < k:                      # next sibling
            c2 = int(order0[rank + 1]) if d == 0 else int(ordt[d][pidx, rank + 1])
            tie += 1
            heapq.heappush(heap, (-(pscore + (lp0[c2] if d == 0 else lpt[d][pidx, c2])), tie, d, pref, pscore, pidx,
                                  rank + 1))
        if d + 1 < GAMMA:                     # best child
            c3 = int(ordt[d + 1][c, 0])
            tie += 1
            heapq.heappush(heap, (-(-neg + lpt[d + 1][c, c3]), tie, d + 1, node, -neg, c, 0))
    return out


def mixl(lists, nodes):
    acc = {}
    for lst in lists:
        for s, p in lst[:nodes]:
            acc.setdefault(p, []).append(s)
    scored = []
    for p, terms in acc.items():
        m = max(terms)
        scored.append((-(m + math.log(sum(math.exp(x - m) for x in terms))), len(p), p))
    scored.sort()
    kept = [p for _, _, p in scored[:nodes]]
    ks = set(kept)
    assert all(p[:-1] in ks or len(p) == 1 for p in kept), "merged tree is not prefix-closed"
    return kept


def one_file(args):
    path, variant = args
    z = np.load(path)
    out = z["output_ids"].tolist()
    T = len(z["anchor"])
    assert z["anchor"].tolist() == out[:T], f"{path}: anchors are not the output tokens"
    experts = sorted(int(k[len(f"cand_{variant}"):]) for k in z.files if variant and k.startswith(f"cand_{variant}"))
    per = defaultdict(list)
    check = [0, 0]
    for t in range(T):
        ref = out[t + 1: t + 1 + GAMMA]
        cand, sc = z["cand"][t], z["sc"][t].astype(np.float32)
        chain = [int(x) for x in z["chain"][t]]
        w = walk(sc)
        check[0] += [int(cand[i, w[i]]) for i in range(GAMMA)] == chain
        check[1] += 1
        lists = [scored_best_first(cand, sc, max(CAPS) - 1)]
        walks = [chain]
        for e in experts:
            ce, se = z[f"cand_{variant}{e}"][t], z[f"sc_{variant}{e}"][t].astype(np.float32)
            lists.append(scored_best_first(ce, se, max(CAPS) - 1))
            we = walk(se)
            walks.append([int(ce[i, we[i]]) for i in range(GAMMA)])
        for n in CAPS:
            per[f"chain{n}"].append(min(lead(chain, ref), n - 1))
            per[f"sel{n}"].append(accepted([p for _, p in lists[0][: n - 1]], ref))
            if experts:
                per[f"mixl{n}"].append(accepted(mixl(lists, n - 1), ref))
                for j, e in enumerate(experts):
                    per[f"e{e}-sel{n}"].append(accepted([p for _, p in lists[1 + j][: n - 1]], ref))
        if experts:
            per["best-chain"].append(max(lead(p, ref) for p in walks))
            per["best-chain-e"].append(max(lead(p, ref) for p in walks[1:]))
            for n in CAPS:
                per[f"mixe{n}"].append(accepted(mixl(lists[1:], n - 1), ref))
    return os.path.basename(path), len(out), {k: np.asarray(v) for k, v in per.items()}, check


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dump")
    ap.add_argument("trace")
    ap.add_argument("out")
    ap.add_argument("variant", nargs="?", default="", help="expert pass prefix in the dump, e.g. single")
    a = ap.parse_args()
    dump_dir, trace, out_path, variant = a.dump, a.trace, a.out, a.variant
    dom = load_domains(trace)
    files = dump_files(dump_dir)
    global GAMMA
    GAMMA = int(np.load(os.path.join(dump_dir, files[0]))["cand"].shape[1])
    runs, out_len, req_dom, check = defaultdict(dict), {}, {}, [0, 0]
    with Pool(min(os.cpu_count() or 1, int(os.environ.get("WORKERS", "32")))) as pool:
        for name, L, per, c in pool.imap_unordered(one_file, [(os.path.join(dump_dir, f), variant) for f in files],
                                                   chunksize=4):
            rid = request_id(name)
            out_len[rid], req_dom[rid] = L, dom[rid]
            check[0] += c[0]
            check[1] += c[1]
            for k, v in per.items():
                runs[k][rid] = v
    res = {"n_requests": len(files), "variant": variant, "chain_walk_matches_served_chain": check, "al": {}}
    for k in sorted(runs):
        tok, steps = defaultdict(int), defaultdict(int)
        for rid, run in runs[k].items():
            L = out_len[rid]
            b = n = 0
            while b < L - 1:
                r = int(min(run[b], GAMMA, L - 2 - b)) if b < len(run) else 0
                b += r + 1
                n += 1
            tok[req_dom[rid]] += L
            steps[req_dom[rid]] += n
        res["al"][k] = {"pooled": sum(tok.values()) / sum(steps.values()),
                        "per_domain": {d: tok[d] / steps[d] for d in DOMAINS if steps[d]}}
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    json.dump(res, open(out_path, "w"), indent=1)
    al = res["al"]
    cols = ["chain", "sel"] + (["mixl"] + sorted({k.split("-")[0] for k in al if k.startswith("e")}) if variant else [])
    print(f"requests {len(files)}, served chain = selector walk on {check[0]}/{check[1]} steps")
    print("N   " + "  ".join(f"{c:>8s}" for c in cols))
    for n in CAPS:
        print(f"{n:<3d} " + "  ".join(f"{al[f'{c}{n}' if c in ('chain', 'sel', 'mixl') else f'{c}-sel{n}']['pooled']:8.4f}"
                                     for c in cols))
    if "best-chain" in al:
        print(f"best chain of all passes (no node limit): {al['best-chain']['pooled']:.4f}")
        print("Arbora experts only (merged, no normal pass):")
        for n in CAPS:
            print(f"{n:<3d} mixe {al[f'mixe{n}']['pooled']:.4f}   mixl (with the normal pass) {al[f'mixl{n}']['pooled']:.4f}")
        print(f"best chain of the Arbora experts (no node limit): {al['best-chain-e']['pooled']:.4f}")


if __name__ == "__main__":
    main()
