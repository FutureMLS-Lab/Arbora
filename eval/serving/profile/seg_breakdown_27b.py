#!/usr/bin/env python3
"""Per-step time of a Qwen3.8-27B server (DFlash2, tree, Arbora experts) split in the order of one step, from one
TP rank's torch-profiler trace (profile_step.sh). Means over the decode steps, ms per step; the segments add up
to the step (next target graph start - target graph start); steps more than 10% above the median step (a request
boundary inside the step) are left out:
  prepare       kernels outside any graph between the draft graph and the target graph (verify inputs, tree mask)
  draft graph   split along its timeline (a stretch where several kernels run is shared equally among them; stretches
                with no kernel are "gaps inside the draft graph"), each kernel by its place in the step:
    attention     per layer from the input norm to the all-reduce after the output projection
    MLP           from there to the all-reduce after the down projection (the frozen MLP and, with Arbora experts, the expert
                  kernels on the second stream)
    lm_head       after the last layer up to the top-16 (final norm, vocabulary projection)
    top-16        RadixTopK / sort / the fused top-16 kernels and the gathering of the ranks' candidates
    scorer + tree path scorer (selector projections, lattice) and the tree build / merge
  target        the target verify graph span
  post-verify   post-verify graphs and kernels outside any graph between the target graph and the draft graph
                (acceptance, Gated DeltaNet commit, KV move, draft KV from the target hidden states)
  GPU idle      the rest of the step: no kernel running outside the graphs (the GPU waits for the CPU)
usage: seg_breakdown_27b.py <trace.json.gz> [--label L] [--json out.json]"""
import argparse
import collections
import gzip
import json

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("trace")
ap.add_argument("--label", default="")
ap.add_argument("--json")
a = ap.parse_args()
ev = json.load(gzip.open(a.trace))["traceEvents"]
glaunch = {e["args"].get("correlation") for e in ev
           if e.get("ph") == "X" and e.get("cat") == "cuda_runtime" and e["name"] == "cudaGraphLaunch"}
kev = sorted((e for e in ev if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")),
             key=lambda e: e["ts"])
graphs = collections.defaultdict(list)
eager = []
for e in kev:
    c = e["args"].get("correlation")
    (graphs[c] if c in glaunch else eager).append((e["ts"], e["ts"] + e["dur"], e["name"]))
glist = sorted(graphs.values(), key=lambda g: g[0][0])


def n_attn(g):
    return sum("FlashAttnFwdSm90" in k[2] or "_va_combine" in k[2] for k in g)


def kind(g):
    if any("gated_delta" in k[2] or "gdn" in k[2].lower() for k in g):
        return "target"
    if any("FlashAttnFwdSm90" in k[2] for k in g):
        return "draft"
    return "post"


TOPK = ("TopK", "_lmh_kernel", "_thresh_grp", "_cand_kernel", "_merge_kernel", "_grpmax", "topk_lse", "top16")
TREE = ("_lattice", "_tree_sort", "_beam_sort", "_merge_sort", "tree_beam", "tree_build", "_tree_build", "build_tree")


def draft_split(g):
    nl = sum("FlashAttnFwdSm90" in k[2] for k in g)
    cat = []
    phase, layers, seen_attn, after_topk, scorer = "attention", 0, False, False, False
    for s, e, n in g:
        if any(t in n for t in TREE):
            c = "scorer + tree"; scorer = True
        elif any(t in n for t in TOPK):
            c = "top-16"; after_topk = True
        elif after_topk:
            if scorer or "nvjet" in n or "cublas" in n:
                scorer = True; c = "scorer + tree"
            else:
                c = "top-16"
        elif "FlashAttn" in n or "prepare_varlen" in n:
            c = "attention"; seen_attn = True; phase = "attention"
        elif "allreduce" in n:
            c = phase
            if phase == "attention" and seen_attn:
                phase = "MLP"
            elif phase == "MLP":
                layers += 1; seen_attn = False
                phase = "lm_head" if layers >= nl else "attention"
        else:
            c = phase
        cat.append(c)
    # exclusive shares along the timeline
    pts = sorted({x for s, e, _ in g for x in (s, e)})
    share = collections.Counter()
    for t0, t1 in zip(pts, pts[1:]):
        act = [i for i, (s, e, _) in enumerate(g) if s <= t0 and e >= t1]
        if not act:
            share["gaps inside the draft graph"] += t1 - t0
            continue
        for i in act:
            share[cat[i]] += (t1 - t0) / len(act)
    expert = sum(e - s for s, e, n in g if "exd27" in n or "marlin" in n.lower())
    return share, expert


def union(iv):
    tot, end = 0.0, None
    for s, e in sorted(iv):
        if end is None or s > end:
            tot += e - s; end = e
        elif e > end:
            tot += e - end; end = e
    return tot


kinds = [(kind(g), g) for g in glist]
tg = [i for i, (k, _) in enumerate(kinds) if k == "target"]
rows = []
for i0, i1 in zip(tg, tg[1:]):
    t0, t1 = kinds[i0][1][0][0], kinds[i1][1][0][0]
    tgt = kinds[i0][1]
    tend = max(k[1] for k in tgt)
    mids = kinds[i0 + 1: i1]
    drafts = [g for k, g in mids if k == "draft"]
    posts = [g for k, g in mids if k == "post"]
    if len(drafts) != 1:
        continue
    d = drafts[0]
    ds, de = d[0][0], max(k[1] for k in d)
    share, expert = draft_split(d)
    ek = [(s, e) for s, e, _ in eager if t0 <= s < t1 and not (ds <= s < de) and not (t0 <= s < tend)]
    pre = union([(s, min(e, t1)) for s, e in ek if s >= de])
    post_e = union([(s, min(e, ds)) for s, e in ek if s < ds])
    post_g = sum(max(k[1] for k in g) - g[0][0] for g in posts)
    r = {"prepare": pre, "target": tend - t0, "post-verify": post_g + post_e, "draft graph": de - ds,
         "expert kernels (kernel time)": expert, "step": t1 - t0}
    for k, v in share.items():
        r["draft: " + k] = v
    r["GPU idle"] = r["step"] - r["prepare"] - r["target"] - r["post-verify"] - r["draft graph"]
    rows.append(r)
# steps that hold a request boundary (prefill, scheduling) are not decode steps: keep steps within 10% of the median
med = sorted(r["step"] for r in rows)[len(rows) // 2]
rows = [r for r in rows if r["step"] <= 1.1 * med]
keys = sorted({k for r in rows for k in r})
mean = {k: sum(r.get(k, 0.0) for r in rows) / len(rows) / 1000 for k in keys}
order = ["prepare", "draft: attention", "draft: MLP", "draft: lm_head", "draft: top-16", "draft: scorer + tree",
         "draft: gaps inside the draft graph", "draft graph", "target", "post-verify", "GPU idle", "step",
         "expert kernels (kernel time)"]
print(f"{a.label} steps={len(rows)}")
for k in order:
    if k in mean:
        print(f"  {k:36s} {mean[k]:7.3f} ms")
if a.json:
    json.dump({"label": a.label, "steps": len(rows), "ms": mean}, open(a.json, "w"), indent=1)
