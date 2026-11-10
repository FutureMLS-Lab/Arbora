#!/usr/bin/env python3
"""Split one decode step of a Qwen3-8B profile trace (profile_step.sh) into the CUDA graphs and eager kernels it
runs, in order, with medians over steps: for every graph launch its kernel count, GPU span and the GPU idle before it.
A step runs from one target-verify graph to the next. Graphs are told apart by their kernel count (the target verify
graph is the largest). Also sums, inside the builder graph (the graph launched after the draft graph, which holds the
selector scores and the tree build), the kernels by name.
usage: prof_split.py <trace.json.gz> [--top N]"""
import argparse, collections, gzip, json, statistics
ap = argparse.ArgumentParser(description=__doc__); ap.add_argument("trace"); ap.add_argument("--top", type=int, default=15); a = ap.parse_args()
ev = json.load(gzip.open(a.trace))["traceEvents"]
glaunch = {e["args"].get("correlation") for e in ev if e.get("ph") == "X" and e.get("cat") == "cuda_runtime" and e["name"] == "cudaGraphLaunch"}
ks = sorted(((e["ts"], e["ts"] + e["dur"], e["name"], e["args"].get("correlation"))
             for e in ev if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")), key=lambda k: k[0])
units = []                      # (start, end, kind, n, names) in order: one per graph launch, eager kernels singly
by_corr = collections.defaultdict(list)
for k in ks:
    if k[3] in glaunch: by_corr[k[3]].append(k)
seen = set()
for k in ks:
    if k[3] in glaunch:
        if k[3] in seen: continue
        seen.add(k[3]); g = by_corr[k[3]]
        units.append((min(x[0] for x in g), max(x[1] for x in g), "graph", len(g), [(x[2], x[1] - x[0]) for x in g]))
    else:
        units.append((k[0], k[1], "eager", 1, [(k[2], k[1] - k[0])]))
units.sort(key=lambda u: u[0])
big = max(u[3] for u in units if u[2] == "graph")
tgt = [i for i, u in enumerate(units) if u[2] == "graph" and u[3] >= 0.8 * big]
steps = []
for i, j in zip(tgt, tgt[1:]):
    seq = units[i:j]; rows = []; prev_end = seq[0][0]
    for u in seq:
        rows.append((u[2], u[3], u[1] - u[0], max(0.0, u[0] - prev_end), u[4])); prev_end = max(prev_end, u[1])
    steps.append((units[j][0] - units[i][0], rows))
# group by signature: sequence of (kind, n) with eager runs merged
def sig(rows):
    out = []
    for r in rows:
        key = r[0] if r[0] == "eager" else f"graph{r[1]}"
        if out and out[-1][0] == key == "eager": out[-1][1].append(r)
        else: out.append([key, [r]])
    return out
cnt = collections.Counter(tuple(s[0] for s in sig(r)) for _, r in steps)
common = cnt.most_common(1)[0][0]
sel = [sig(r) for _, r in steps if tuple(s[0] for s in sig(r)) == common]
print(f"steps {len(steps)}, with the common sequence {len(sel)}; step span median {statistics.median(s for s, _ in steps) / 1000:.3f} ms")
print(f"{'segment':<14}{'kernels':>8}{'GPU span ms':>13}{'idle before ms':>16}")
for p, (key, _) in enumerate(sel[0]):
    span = statistics.median(sum(r[2] for r in s[p][1]) for s in sel) / 1000
    idle = statistics.median(sum(r[3] for r in s[p][1]) for s in sel) / 1000
    n = statistics.median(sum(r[1] for r in s[p][1]) for s in sel)
    print(f"{key:<14}{n:>8.0f}{span:>13.3f}{idle:>16.3f}")
# builder graph: the graph right after the second-largest graph (draft)
gpos = [p for p, (k, _) in enumerate(sel[0]) if k.startswith("graph")]
if len(gpos) >= 3:
    p = gpos[-1]
    tot = collections.Counter()
    for s in sel:
        for r in s[p][1]:
            for name, d in r[4]: tot[name[:90]] += d
    print(f"\nkernels of {sel[0][p][0]} (us/step, median-free mean over {len(sel)} steps):")
    for name, d in tot.most_common(a.top): print(f"  {d / len(sel):8.1f}  {name}")
