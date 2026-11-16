"""Per-domain AL and tok/s of fixed-500 rows from the rounds' result.json (per_domain: tokens, latency_s, verify, al;
one result.json pools the passes of its round). Per domain: AL = mean over the rounds, tok/s = tokens / latency_s,
mean over the rounds.   usage: collect_domains.py <run dir> [...]   prints JSON keyed by the run directories' base names"""
import glob, json, os, sys
out = {}
for run in sys.argv[1:]:
    rows = {}
    for m in ("target", "dflash2", "arbora-no-experts", "arbora-no-scorer", "arbora"):
        dom = {}
        for f in sorted(glob.glob(f"{run}/{m}/r*/result.json")):
            for d, v in json.load(open(f)).get("per_domain", {}).items():
                dom.setdefault(d, []).append((v.get("al"), v["tokens"] / v["latency_s"]))
        if dom:
            rows[m] = {d: {"al": (sum(a for a, _ in x) / len(x)) if x[0][0] is not None else None,
                           "tok_s": sum(t for _, t in x) / len(x), "rounds": len(x)} for d, x in dom.items()}
    out[os.path.basename(run)] = rows
print(json.dumps(out))
