"""High-load cells of one target from <run>/<name>/r<k>/c<level>/result.json (load.sh): per method and number of
concurrent requests, tok/s and AL of every round.
usage: collect_load.py <run dir>   -> JSON on stdout   (<run dir> = <OUT>/load/<target>)"""
import glob, json, os, sys
run = sys.argv[1]
out = {}
for f in sorted(glob.glob(os.path.join(run, "*", "r*", "c*", "result.json"))):
    name, r, c = f.split(os.sep)[-4:-1]
    d = json.load(open(f))
    out.setdefault(name, {}).setdefault(c[1:], {})[r] = {"tok_s": d["tok_s"], "al": d["al"], "complete": d["complete"],
                                                           "requests": d["requests"], "latency_p50_s": d["latency_p50_s"],
                                                           "latency_p95_s": d["latency_p95_s"]}
json.dump(out, sys.stdout)
