#!/usr/bin/env python3
"""Timeline of the drafter's CUDA graph in a Qwen3-8B profile trace (profile_step.sh): for every kernel of the graph, in launch order, the median start offset from the graph's first kernel, the
median duration and the stream, over all decode steps. The draft graph is the graph launched right after the eager
kernels that follow the target verify graph (the second-largest graph of a step).
usage: prof_draft_tl.py <trace.json.gz> [--graph N (kernel count of the draft graph; default: auto)]"""
import argparse, collections, gzip, json, statistics

ap = argparse.ArgumentParser(description=__doc__); ap.add_argument("trace"); ap.add_argument("--graph", type=int, default=0); a = ap.parse_args()
ev = json.load(gzip.open(a.trace))["traceEvents"]
glaunch = {e["args"].get("correlation") for e in ev if e.get("ph") == "X" and e.get("cat") == "cuda_runtime" and e["name"] == "cudaGraphLaunch"}
by = collections.defaultdict(list)
for e in ev:
    if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset") and e["args"].get("correlation") in glaunch:
        by[e["args"]["correlation"]].append((e["ts"], e["dur"], e["name"], e["args"].get("stream", e.get("tid"))))
sizes = collections.Counter(len(v) for v in by.values())
big = max(sizes)
n = a.graph or max(s for s in sizes if s < 0.8 * big and sizes[s] >= 0.5 * sizes[big])
runs = [sorted(v) for v in by.values() if len(v) == n]
# two graphs with the same kernel count (DFlash2: the draft graph and the chain selector graph): keep the graph with
# the longest median span, told apart by its kernel names
kinds = collections.defaultdict(list)
for r in runs:
    kinds[tuple(k[2] for k in r)].append(r)
runs = max(kinds.values(), key=lambda g: statistics.median([max(k[0] + k[1] for k in r) - r[0][0] for r in g]))
rows = []
for i in range(n):
    st = [r[i][0] - r[0][0] for r in runs]; du = [r[i][1] for r in runs]
    rows.append((statistics.median(st), statistics.median(du), runs[0][i][2], runs[0][i][3]))
span = statistics.median([max(k[0] + k[1] for k in r) - r[0][0] for r in runs])
print(f"draft graph: {n} kernels, {len(runs)} launches, span median {span:.1f} us")
streams = {}
for s, d, nm, sid in rows:
    k = streams.setdefault(sid, len(streams))
    print(f"{s:8.1f} {d:7.1f}  s{k}  {nm[:110]}")
