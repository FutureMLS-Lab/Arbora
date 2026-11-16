"""Cells of the tokens-per-step scan from the runs of nscan.sh (<run dir>/N<N>/<method>/r<k>/result.json): per N and
method the round with the highest tok/s (its AL and tok/s), and the (AL, tok/s) of every round.
usage: nscan_read.py <run dir> [...]   prints JSON keyed "N<N>|<method>"   (<run dir> = <OUT>/nscan/<target>[-mr1])"""
import glob, json, os, sys
out = {}
for base in sys.argv[1:]:
    for nd in sorted(glob.glob(base + "/N*")):
        if not os.path.isdir(nd): continue
        for md in sorted(glob.glob(nd + "/*")):
            rs = [json.load(open(f)) for f in sorted(glob.glob(md + "/r*/result.json"))]
            if rs:
                best = max(rs, key=lambda r: r["tok_s"])
                out[f"{os.path.basename(nd)}|{os.path.basename(md)}"] = {"al": best["al"], "tok_s": best["tok_s"], "rounds": [(r["al"], r["tok_s"]) for r in rs]}
print(json.dumps(out))
