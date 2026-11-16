#!/usr/bin/env python3
"""Per-step time of a Qwen3-8B server on the DFlash2 stacks (TP 1) from a torch-profiler trace of profile_step.sh.
Qwen3-8B's target has no Gated DeltaNet kernels and TP 1 has no all-reduce, so seg_breakdown_27b.py finds no steps;
here the target graph is the graph with the most kernels, the draft graph the one with FlashAttention kernels.
Means over the decode steps (steps within 10% of the median), ms per step:
  draft graph   split by position: attention and MLP of the layers (the phase changes at every norm kernel), lm_head
                (from the final norm to the top-16; the fused lm_head + top-16 kernel counts as lm_head), top-16,
                scorer + tree
  target, post-verify (other graphs and kernels outside graphs between target and draft), prepare (kernels outside
  graphs between draft and target), GPU idle (the rest of the step)
usage: seg_breakdown_8b.py <trace.json.gz> [--label L] [--json out.json] [--target-first]"""
import argparse, collections, gzip, json
ap = argparse.ArgumentParser()
ap.add_argument("trace"); ap.add_argument("--label", default=""); ap.add_argument("--json")
ap.add_argument("--target-first", action="store_true", help="the DFlash2 chain row")
a = ap.parse_args()
ev = json.load(gzip.open(a.trace))["traceEvents"]
glaunch = {e["args"].get("correlation") for e in ev if e.get("ph") == "X" and e.get("cat") == "cuda_runtime" and e["name"] == "cudaGraphLaunch"}
kev = sorted((e for e in ev if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")), key=lambda e: e["ts"])
graphs, eager = collections.defaultdict(list), []
for e in kev:
    c = e["args"].get("correlation")
    (graphs[c] if c in glaunch else eager).append((e["ts"], e["ts"] + e["dur"], e["name"]))
glist = sorted(graphs.values(), key=lambda g: g[0][0])
big = max(len(g) for g in glist)
def kind(g):
    # the DFlash2 chain's target graph also runs FlashAttention (the tree rows' target does not), so with
    # --target-first the size decides first
    if a.target_first and len(g) >= 0.8 * big: return "target"
    if any("FlashAttn" in k[2] for k in g): return "draft"
    if len(g) >= 0.8 * big: return "target"
    return "post"
TOPK = ("TopK", "_lmh_kernel", "_thresh_grp", "_cand_kernel", "_merge_kernel", "_grpmax", "topk_lse", "top16")
TREE = ("_lattice", "_tree_sort", "_beam_sort", "_merge_sort", "tree_beam", "tree_build", "_tree_build", "build_tree")
def draft_split(g):
    names = [n for _, _, n in g]
    low = [n.lower() for n in names]
    first_topk = next((i for i, n in enumerate(names) if any(t in n for t in TOPK)), len(g))
    norms = [i for i in range(first_topk) if "rmsnorm" in low[i]]
    end_layers = norms[-1]                      # the final norm; what follows up to the top-16 is the output head
    first_tree = next((i for i, n in enumerate(names) if any(t in n for t in TREE)), len(g))
    sc0 = first_tree                            # the path scorer's own GEMM sits just before the lattice kernel
    for i in range(first_tree - 1, first_topk, -1):
        if "nvjet" in names[i] or "splitKreduce" in names[i]: sc0 = i
        elif sc0 != first_tree: break
    cat, phase = [], "attention"
    for i in range(len(g)):
        if i < end_layers:
            if i in norms and i != norms[0]: phase = "MLP" if phase == "attention" else "attention"
            cat.append(phase)
        elif i < first_topk or "_lmh_kernel" in names[i]: cat.append("lm_head")
        elif i < sc0: cat.append("top-16")
        else: cat.append("scorer + tree")
    pts = sorted({x for s, e, _ in g for x in (s, e)})
    share = collections.Counter()
    for t0, t1 in zip(pts, pts[1:]):
        act = [i for i, (s, e, _) in enumerate(g) if s <= t0 and e >= t1]
        if not act: share["gaps inside the draft graph"] += t1 - t0; continue
        for i in act: share[cat[i]] += (t1 - t0) / len(act)
    extra = {"expert kernels (kernel time)": sum(e - s for s, e, n in g if "exd27" in n or "marlin" in n.lower())}
    return share, extra
def union(iv):
    tot, end = 0.0, None
    for s, e in sorted(iv):
        if end is None or s > end: tot += e - s; end = e
        elif e > end: tot += e - end; end = e
    return tot
kinds = [(kind(g), g) for g in glist]
tg = [i for i, (k, _) in enumerate(kinds) if k == "target"]
rows = []
for i0, i1 in zip(tg, tg[1:]):
    t0, t1 = kinds[i0][1][0][0], kinds[i1][1][0][0]
    tgt = kinds[i0][1]; tend = max(k[1] for k in tgt)
    mids = kinds[i0 + 1: i1]
    drafts = [g for k, g in mids if k == "draft"]; posts = [g for k, g in mids if k == "post"]
    if len(drafts) != 1: continue
    d = drafts[0]; ds, de = d[0][0], max(k[1] for k in d)
    share, extra = draft_split(d)
    ek = [(s, e) for s, e, _ in eager if t0 <= s < t1 and not (ds <= s < de) and not (t0 <= s < tend)]
    pre = union([(s, min(e, t1)) for s, e in ek if s >= de]); post_e = union([(s, min(e, ds)) for s, e in ek if s < ds])
    post_g = sum(max(k[1] for k in g) - g[0][0] for g in posts)
    r = {"prepare": pre, "target": tend - t0, "post-verify": post_g + post_e, "draft graph": de - ds, "step": t1 - t0, **extra}
    for k, v in share.items(): r["draft: " + k] = v
    r["GPU idle"] = r["step"] - r["prepare"] - r["target"] - r["post-verify"] - r["draft graph"]
    rows.append(r)
med = sorted(r["step"] for r in rows)[len(rows) // 2]
rows = [r for r in rows if r["step"] <= 1.1 * med]
keys = sorted({k for r in rows for k in r})
mean = {k: sum(r.get(k, 0.0) for r in rows) / len(rows) / 1000 for k in keys}
order = ["prepare", "draft: attention", "draft: MLP", "draft: lm_head", "draft: top-16",
         "draft: scorer + tree", "draft: gaps inside the draft graph", "draft graph", "target", "post-verify", "GPU idle", "step", "expert kernels (kernel time)"]
print(f"{a.label} steps={len(rows)}")
for k in order:
    if k in mean: print(f"  {k:42s} {mean[k]:7.3f} ms")
if a.json: json.dump({"label": a.label, "steps": len(rows), "ms": mean}, open(a.json, "w"), indent=1)
