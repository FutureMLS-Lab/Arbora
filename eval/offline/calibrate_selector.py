#!/usr/bin/env python3
"""Recalibrated prefix scores for the path-scorer tree (CPU; numpy and scikit-learn). No training of the scorer.

Input: a lattice dump (training/path_scorer dump with cand / sc / output_ids). Three recalibrations of the edge scores,
the tree still being the N - 1 prefixes with the highest sum of edge log-scores (best-first; scores only fall along a
path, so the prefixes form a tree):
  calibrated            per edge (a parent prefix, one of the K candidates of the next position) a logistic model gives
                        the probability that the candidate is the target's token given that the parent prefix is the
                        target's. Features: the scorer's log-probability of the candidate (log-softmax over the K given
                        the parent's token), its square, its rank among the K (one-hot), the depth (one-hot) and
                        log-probability x depth (one-hot). Training rows: for every anchor, along the target's path
                        while the target's tokens are among the candidates, the K children of the correct parent.
  temperature           per depth d a temperature a_d: P(c) = softmax_c(a_d * scorer log-prob), a_d fitted by maximum
                        likelihood of the target's candidate among the K (rows where it is among them)
  temperature_coverage  the same times rho_d, the share of rows whose target token is among the K candidates
Cross-fitting: requests split in two halves by file order (even / odd); fit on one half, evaluate on the other, then
swap; AL pooled over all requests. Steps are classified as in selector_headroom.py.
usage: calibrate_selector.py <dump dir> <out.json>      env OFFLINE_CAPS (default 8,16,32,64): the values of N
"""
import argparse
import json
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from selector_headroom import CAPS, accepted, best_first, logsoftmax  # noqa: E402

G, K = 15, 16


def feats(lp, depth):
    """lp [..., 16] log-probs over the 16 candidates of one parent, depth 1..15 (scalar) -> [..., 16, F]."""
    rank = np.argsort(np.argsort(-lp, axis=-1, kind="stable"), axis=-1, kind="stable")      # 0 = best
    oh_r = np.eye(K)[rank]                                                                  # [..., 16, 16]
    oh_d = np.zeros(lp.shape + (G,))
    oh_d[..., depth - 1] = 1.0
    x = lp[..., None]
    return np.concatenate([x, x * x, oh_r, oh_d, x * oh_d], axis=-1)


def load(path):
    z = np.load(path)
    out = z["output_ids"].tolist()
    cand, sc = z["cand"].astype(np.int64), z["sc"]
    T = cand.shape[0]
    steps = []
    for t in range(T):
        lp0 = logsoftmax(sc[t, 0, 0])
        lpt = [None] + [logsoftmax(sc[t, i]) for i in range(1, G)]
        steps.append((cand[t], lp0, lpt, out[t + 1: t + 1 + G]))
    return out, steps


def rows(data):
    X, y = [], []
    for out, steps in data:
        for cand, lp0, lpt, ref in steps:
            p = None
            for d in range(len(ref)):
                hit = np.where(cand[d] == ref[d])[0]
                if not len(hit):
                    break
                row = lp0 if d == 0 else lpt[d][p]
                X.append(feats(row, d + 1))
                y.append(cand[d] == ref[d])
                p = int(hit[0])
    return np.concatenate(X), np.concatenate(y).astype(int)


def fit_depthwise(data):
    """Per depth: temperature a_d (grid + refinement on the held-in rows) and coverage rho_d."""
    rows_d = {d: [] for d in range(G)}
    cover = {d: [0, 0] for d in range(G)}
    for out, steps in data:
        for cand, lp0, lpt, ref in steps:
            p = None
            for d in range(len(ref)):
                hit = np.where(cand[d] == ref[d])[0]
                cover[d][1] += 1
                if not len(hit):
                    break
                cover[d][0] += 1
                row = lp0 if d == 0 else lpt[d][p]
                rows_d[d].append((row, int(hit[0])))
                p = int(hit[0])
    temp, rho = np.ones(G), np.ones(G)
    for d in range(G):
        if not rows_d[d]:
            continue
        L = np.stack([r for r, _ in rows_d[d]])
        c = np.array([i for _, i in rows_d[d]])
        nll = lambda a: -(logsoftmax(a * L)[np.arange(len(c)), c]).mean()                 # noqa: E731
        grid = np.linspace(0.2, 3.0, 57)
        a = grid[int(np.argmin([nll(x) for x in grid]))]
        for step in (0.025, 0.00625):
            cand_a = a + step * np.arange(-4, 5)
            a = cand_a[int(np.argmin([nll(x) for x in cand_a]))]
        temp[d], rho[d] = a, cover[d][0] / max(cover[d][1], 1)
    return temp, rho


def depthwise(temp, rho, lp0, lpt, use_rho):
    """Calibrated edge log-probs; lp rows are log-softmax of the selector scores, so a * lp re-normalized equals a
    temperature on the scores."""
    lr = np.log(rho) if use_rho else np.zeros(G)
    c0 = logsoftmax(temp[0] * lp0) + lr[0]
    ct = [None] + [logsoftmax(temp[d] * lpt[d]) + lr[d] for d in range(1, G)]
    return c0, ct


def calibrated(model, lp0, lpt):
    w, b = model.coef_[0], model.intercept_[0]
    ls = lambda z: -np.logaddexp(0.0, -z)                                                   # noqa: E731 log sigmoid
    c0 = ls(feats(lp0, 1) @ w + b)
    ct = [None] + [ls(feats(lpt[d], d + 1) @ w + b) for d in range(1, G)]
    return c0, ct


def replay(out, run):
    L, b, n = len(out), 0, 0
    visited = []
    while b < L - 1:
        rem = L - 2 - b
        r = int(min(run[b], G, rem)) if b < len(run) else 0
        visited.append((b, r, rem))
        b += r + 1
        n += 1
    return n, visited


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dump")
    ap.add_argument("out")
    a = ap.parse_args()
    from sklearn.linear_model import LogisticRegression
    dump, out_path = a.dump, a.out
    files = sorted(f for f in os.listdir(dump) if f.startswith("eval_") and f.endswith(".npz"))
    data = [load(os.path.join(dump, f)) for f in files]
    halves = [data[0::2], data[1::2]]
    tok = sum(len(o) for o, _ in data)
    steps = Counter()
    VARS = ("calibrated", "temperature", "temperature_coverage")
    cats = {v: {n: Counter() for n in CAPS} for v in VARS}
    coefs = []
    for h in (0, 1):
        X, y = rows(halves[1 - h])
        model = LogisticRegression(C=1.0, max_iter=500).fit(X, y)
        temp, rho = fit_depthwise(halves[1 - h])
        coefs.append({"n_rows": int(len(y)), "positive_rate": float(y.mean()), "coef": model.coef_[0].tolist(),
                      "intercept": float(model.intercept_[0]), "temperature": temp.tolist(), "coverage": rho.tolist()})
        for out, st in halves[h]:
            sel = {n: [] for n in CAPS}
            runs = {v: {n: [] for n in CAPS} for v in VARS}
            ceil = {n: [] for n in CAPS}
            cal_meta = []
            for cand, lp0, lpt, ref in st:
                o_sel = best_first(cand, lp0, lpt, max(CAPS) - 1)
                orders = {"calibrated": best_first(cand, *calibrated(model, lp0, lpt), max(CAPS) - 1),
                          "temperature": best_first(cand, *depthwise(temp, rho, lp0, lpt, False), max(CAPS) - 1),
                          "temperature_coverage": best_first(cand, *depthwise(temp, rho, lp0, lpt, True),
                                                             max(CAPS) - 1)}
                kmax = 0
                while kmax < len(ref) and ref[kmax] in cand[kmax]:
                    kmax += 1
                for n in CAPS:
                    sel[n].append(accepted(o_sel[: n - 1], ref))
                    for v in VARS:
                        runs[v][n].append(accepted(orders[v][: n - 1], ref))
                    ceil[n].append(min(kmax, n - 1))
                cal_meta.append((cand, ref))
            for n in CAPS:
                for name, run in [("selector", sel[n]), ("ceiling", ceil[n])] + [(v, runs[v][n]) for v in VARS]:
                    k, visited = replay(out, run)
                    steps[(name, n)] += k
                    if name in VARS:
                        for b, r, rem in visited:
                            if b >= len(cal_meta):
                                continue
                            cand, ref = cal_meta[b]
                            L = run[b]
                            if L >= min(G, rem):
                                cats[name][n]["full"] += 1
                            elif ref[L] in cand[L]:
                                cats[name][n]["pruned"] += 1
                            else:
                                cats[name][n]["missing"] += 1
    res = {"n_requests": len(files), "fits": coefs, "al": {}, "rounds": {}}
    for n in CAPS:
        res["al"][n] = {k: tok / steps[(k, n)] for k in ("selector", "ceiling") + VARS}
        res["rounds"][n] = {}
        for v in VARS:
            t = sum(cats[v][n].values())
            res["rounds"][n][v] = {k: cats[v][n][k] / t for k in ("full", "pruned", "missing")} | {"n": t}
    json.dump(res, open(out_path, "w"), indent=1)
    print("N   selector   ceiling | " + " | ".join(VARS))
    for n in CAPS:
        a = res["al"][n]
        print(f"{n:<3d} {a['selector']:8.4f} {a['ceiling']:8.4f} | " + " | ".join(
            f"{a[v]:.4f} ({a[v] / a['selector'] - 1:+.2%}; rounds {res['rounds'][n][v]['full']:.3f}/"
            f"{res['rounds'][n][v]['pruned']:.3f}/{res['rounds'][n][v]['missing']:.3f})" for v in VARS))
    for h, c in enumerate(coefs):
        print(f"fit on half {1 - h}: temperature " + " ".join(f"{x:.2f}" for x in c["temperature"])
              + " | coverage " + " ".join(f"{x:.2f}" for x in c["coverage"]))


if __name__ == "__main__":
    main()
