#!/usr/bin/env python3
"""Per-step time table of a Qwen3-8B profile trace (profile_step.sh), one column per trace, ms (medians over steps).

The step is split as prof_split.py does (target verification graph, the kernels after it outside graphs, the GPU idle
while the CPU works, the gap before the drafter graph, the path-scoring and tree graph, the rest), and the drafter
graph is split along prof_draft_tl.py's timeline into attention (each layer's input norm .. output projection), MLP
(output projection end .. the next layer's input norm), the norm and copy before the output head, the output-head
GEMM, and the top-16 selection (output head end .. graph end).

usage: step_table_8b.py TRACE.json.gz [TRACE.json.gz ...]
"""
import argparse
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def split(tr):
    out = subprocess.run([sys.executable, str(HERE / "prof_split.py"), tr, "--top", "1"], capture_output=True, text=True).stdout
    step = float(re.search(r"step span median ([\d.]+) ms", out).group(1))
    segs = []
    for l in out.splitlines():
        m = re.match(r"(graph\d+|eager)\s+(\d+)\s+([\d.]+)\s+([\d.]+)", l)
        if m:
            segs.append((m.group(1), int(m.group(2)), float(m.group(3)), float(m.group(4))))
    return step, segs


def draft(tr, n):
    out = subprocess.run([sys.executable, str(HERE / "prof_draft_tl.py"), tr, "--graph", str(n)], capture_output=True, text=True).stdout
    rows = []
    for l in out.splitlines()[1:]:
        p = l.split(None, 3)
        rows.append((float(p[0]), float(p[1]), p[3]))
    span = float(re.search(r"span median ([\d.]+) us", out).group(1))
    end = lambda i: rows[i][0] + rows[i][1]
    lm = max(range(len(rows)), key=lambda i: rows[i][1])
    norm = lambda nm: "rmsnorm" in nm.lower() or "RMSNorm" in nm
    starts = []   # each layer's input norm (the norm before a qkv GEMM that is followed by the qk-norm kernel)
    for j in range(1, lm):
        if ("qknorm" in rows[j][2] or "qk_norm" in rows[j][2]) and norm(rows[j - 2][2]):
            starts.append(j - 2)
    fin = max(j for j in range(lm) if norm(rows[j][2]))   # the final norm before the lm_head
    # a kernel launched with PDL (the next norm) may start before the previous one ends: a boundary is the later of the
    # kernel's start and the end of the kernel before it
    t0 = lambda i: max(rows[i][0], end(i - 1)) if i > 0 else rows[i][0]
    att = mlp = 0.0
    for k, s in enumerate(starts):
        fl = next(j for j in range(s, lm) if "flash" in rows[j][2].lower() and "fwd" in rows[j][2].lower())
        o = fl + 1
        e = o + 1 if "splitKreduce" in rows[o + 1][2] else o
        att += end(e) - t0(s)
        nxt = t0(starts[k + 1]) if k + 1 < len(starts) else t0(fin)
        mlp += nxt - end(e)
    return dict(attention=att, MLP=mlp, norm_copy=t0(lm) - t0(fin), lm_head=end(lm) - t0(lm), top16=span - end(lm),
                span=span, layers=len(starts))


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("traces", nargs="+")
cols = []
for tr in ap.parse_args().traces:
    step, segs = split(tr)
    g = [s for s in segs if s[0].startswith("graph")]
    verify, dr, sel = g[0], g[1], g[2]
    i_v, i_d, i_s = segs.index(verify), segs.index(dr), segs.index(sel)
    after = segs[i_v + 1]
    d = draft(tr, dr[1])
    rest = sum(s[2] + s[3] for k, s in enumerate(segs) if k not in (i_v, i_v + 1, i_d, i_s)) + verify[3] + sel[3]
    cols.append({"step": step, "target verification": verify[2], "after verification (outside graphs)": after[2], "GPU waiting for CPU": after[3],
                 "batch preparation": dr[3], "drafter: attention": d["attention"] / 1000, "drafter: MLP": d["MLP"] / 1000,
                 "drafter: final norm and copy": d["norm_copy"] / 1000, "drafter: output head": d["lm_head"] / 1000, "drafter: top-16 candidates": d["top16"] / 1000,
                 "path scoring and tree": sel[2], "other": rest, "(drafter graph total)": dr[2], "(drafter layers)": d["layers"]})
for k in cols[0]:
    print(f"{k}\t" + "\t".join(f"{c[k]:.3f}" if isinstance(c[k], float) else str(c[k]) for c in cols))
