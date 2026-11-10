#!/usr/bin/env python3
"""Compare greedy outputs of one or more methods with the target alone (outputs of lossless_client.py).

Per prompt: identical or not; at the first differing output token k (both outputs share the prefix up to k, so the
target's top-2 at k from the target-only run applies), the gap between the target's two best log-probs. Small gaps
are near ties, where verifying many tokens at once and decoding one at a time round differently in bf16. On
GLM-5.3-Flash and MiniMax-M3.1-Flash the gaps are larger on every method, DFlash2 included; compare a method with the
DFlash2 row.

usage: lossless_compare.py DIR [METHOD ...]   (DIR holds target.jsonl and METHOD.jsonl; writes DIR/compare.json)
"""
import argparse
import json
import os

BINS = (0.01, 0.05, 0.1, 0.25, 0.5, 1.0, float("inf"))


def load(path):
    return {(r["set"], r["id"]): r for r in map(json.loads, open(path))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir")
    ap.add_argument("methods", nargs="*", default=["dflash2", "ddtree", "arbora-no-experts"])
    a = ap.parse_args()
    ref = load(os.path.join(a.dir, "target.jsonl"))
    report = {}
    for m in a.methods:
        out = load(os.path.join(a.dir, f"{m}.jsonl"))
        same, gaps, rows = 0, [], []
        for key, r in ref.items():
            x, y = r["output_ids"], out[key]["output_ids"]
            k = next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), None)
            if k is None and len(x) == len(y):
                same += 1
                continue
            if k is None:  # one output is a prefix of the other
                k = min(len(x), len(y))
            top = r["top2"][k] if k < len(r.get("top2", [])) else None
            gap = (top[0][0] - top[1][0]) if top and len(top) > 1 else None
            gaps.append(gap)
            rows.append({"set": key[0], "id": key[1], "pos": k, "target_top2": top,
                         "method_token": y[k] if k < len(y) else None, "gap": gap})
        hist, lo = {}, 0.0
        for hi in BINS:
            hist[f"[{lo},{hi})"] = sum(1 for g in gaps if g is not None and lo <= g < hi)
            lo = hi
        report[m] = {"n": len(ref), "identical": same, "first_divergence_gap_hist": hist,
                     "no_top2": sum(1 for g in gaps if g is None),
                     "divergences": sorted(rows, key=lambda x: -(x["gap"] or 0))}
        print(f"{m}: identical {same}/{len(ref)}; first-divergence gap "
              + ", ".join(f"{k} {v}" for k, v in hist.items())
              + f"; max gap {max([g for g in gaps if g is not None], default=0):.3f}")
    json.dump(report, open(os.path.join(a.dir, "compare.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
