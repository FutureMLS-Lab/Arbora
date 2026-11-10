#!/usr/bin/env python3
"""Offline AL of the DFlash2 chain and of the path-scorer tree from a lattice dump (CPU, numpy).

Input: one lattice dump directory (training/path_scorer/dump_lattice.sh: eval_<request id>.npz per request, every output
position an anchor; fields anchor [T], output_ids, cand [T, G, K] candidate ids, sc [T, G, K, K] path-scorer scores,
chain the served chain) and the prompt file of the dump (evaluation prompt file, JSONL with id and domain; a client trace with
prompt_id and domain also works). For step t the anchor is
output[t] and the reference is output[t+1 .. t+G].

Decoding is replayed as in serving: start at b = 0; a step at anchor b accepts r = the longest reference prefix in
the tree (at most G, never past the output end) and commits r + 1 tokens; pooled AL = sum(output tokens) /
sum(steps) (completion tokens / verification steps). A tree with N tokens per step has N - 1 draft nodes (N counts the
verified root; N = 16 holds exactly a 15-token chain).

Trees:
  chain   the scorer's greedy walk (the DFlash2 chain)
  A<N>    best-first over the scorer lattice: a node's score is the sum of the log-softmax transition scores along its
          path; popping a node pushes its next sibling and its best child; the first N - 1 popped nodes form the tree
usage: tree_offline.py <dump dir> <prompts.jsonl> <out.json>
"""
import argparse
import heapq
import json
import os
import re
from collections import defaultdict

import numpy as np

DOMAINS = ("code", "math", "factual_qa", "creative_writing", "general")
CAPS = (16, 32, 48, 64)
GAMMA = 15


def logsoftmax(x):
    x = x.astype(np.float64)
    m = x.max(-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(-1, keepdims=True))


def walk(sc):
    """Greedy walk on one lattice [G, K, K] -> candidate indices [G]."""
    idx = [int(sc[0, 0].argmax())]
    for i in range(1, GAMMA):
        idx.append(int(sc[i, idx[-1]].argmax()))
    return idx


def best_first(cand, sc, limit):
    """Best-first order: list of token-prefix tuples, best first, at most `limit` nodes."""
    lp0 = logsoftmax(sc[0, 0])
    order0 = np.argsort(-lp0, kind="stable")
    lpt = [None] + [logsoftmax(sc[i]) for i in range(1, GAMMA)]
    ordt = [None] + [np.argsort(-lpt[i], axis=-1, kind="stable") for i in range(1, GAMMA)]
    # heap item: (-score, tie, depth, parent_prefix, parent_score, parent_index, rank)
    heap, tie, out = [], 0, []
    c = int(order0[0])
    heapq.heappush(heap, (-lp0[c], tie, 0, (), 0.0, -1, 0))
    while heap and len(out) < limit:
        neg, _, d, pref, pscore, pidx, rank = heapq.heappop(heap)
        c = int(order0[rank]) if d == 0 else int(ordt[d][pidx, rank])
        node = pref + (int(cand[d, c]),)
        out.append(node)
        if rank + 1 < cand.shape[1]:          # next sibling
            c2 = int(order0[rank + 1]) if d == 0 else int(ordt[d][pidx, rank + 1])
            s2 = pscore + (lp0[c2] if d == 0 else lpt[d][pidx, c2])
            tie += 1
            heapq.heappush(heap, (-s2, tie, d, pref, pscore, pidx, rank + 1))
        if d + 1 < GAMMA:                     # best child
            score = -neg
            c3 = int(ordt[d + 1][c, 0])
            tie += 1
            heapq.heappush(heap, (-(score + lpt[d + 1][c, c3]), tie, d + 1, node, score, c, 0))
    return out


def lead(path, ref):
    r = 0
    for a, b in zip(path, ref):
        if a != b:
            break
        r += 1
    return r


def accepted(nodes, ref):
    s = set(nodes)
    r = 0
    while r < len(ref) and tuple(ref[: r + 1]) in s:
        r += 1
    return r


def load_domains(trace):
    dom = {}
    for line in open(trace):
        row = json.loads(line)
        pid = str(row["prompt_id"] if "prompt_id" in row else row["id"])
        dom[re.sub(r"[^A-Za-z0-9_.-]", "_", pid)] = row["domain"]
    return dom


PREFIXES = ("eval_",)     # evaluation dumps; "train_" files are skipped


def dump_files(dump_dir):
    return sorted(f for f in os.listdir(dump_dir) if f.startswith(PREFIXES) and f.endswith(".npz"))


def request_id(fname):
    """request id of a dump file name: eval_<rid>.npz -> rid"""
    return fname[len(next(p for p in PREFIXES if fname.startswith(p))):-4]


def pooled_al(runs, out_len, req_dom, gamma):
    """runs: rid -> accepted run per anchor; replay each request and pool output tokens / steps."""
    tok, steps = defaultdict(int), defaultdict(int)
    for rid, run in runs.items():
        L = out_len[rid]
        b = n = 0
        while b < L - 1:
            r = int(min(run[b], gamma, L - 2 - b)) if b < len(run) else 0
            b += r + 1
            n += 1
        tok[req_dom[rid]] += L
        steps[req_dom[rid]] += n
    return sum(tok.values()) / sum(steps.values()), {d: tok[d] / steps[d] for d in DOMAINS if steps[d]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dump")
    ap.add_argument("trace")
    ap.add_argument("out")
    a = ap.parse_args()
    dom = load_domains(a.trace)
    runs = defaultdict(dict)
    out_len, req_dom = {}, {}
    chain_check = [0, 0]
    for f in dump_files(a.dump):
        rid = request_id(f)
        z = np.load(os.path.join(a.dump, f))
        out = z["output_ids"].tolist()
        T = len(z["anchor"])
        out_len[rid], req_dom[rid] = len(out), dom[rid]
        assert z["anchor"].tolist() == out[:T], f"{rid}: anchors are not the output tokens"
        per_key = defaultdict(list)
        for t in range(T):
            ref = out[t + 1: t + 1 + GAMMA]
            cand, sc = z["cand"][t], z["sc"][t]
            chain = [int(x) for x in z["chain"][t]]
            w = walk(sc)
            chain_check[0] += [int(cand[i, w[i]]) for i in range(GAMMA)] == chain
            chain_check[1] += 1
            per_key["chain"].append(lead(chain, ref))
            order = best_first(cand, sc, max(CAPS) - 1)
            for n in CAPS:
                per_key[f"A{n}"].append(accepted(order[: n - 1], ref))
        for k, vals in per_key.items():
            runs[k][rid] = np.asarray(vals)
    res = {"n_requests": len(out_len), "chain_walk_matches_served_chain": chain_check, "al": {}}
    for k in sorted(runs):
        pooled, per_dom = pooled_al(runs[k], out_len, req_dom, GAMMA)
        res["al"][k] = {"pooled": pooled, "per_domain": per_dom}
    json.dump(res, open(a.out, "w"), indent=1, default=float)
    for k in sorted(res["al"]):
        print(f"{k:24s} {res['al'][k]['pooled']:.4f}")


if __name__ == "__main__":
    main()
