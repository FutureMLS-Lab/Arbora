"""fixed-500 rows from the runs of run_rounds.sh (<run dir>/<method>/r<k>/pass<p>/acceptance_summary.json). Per method:
tok/s = mean of its 3 fastest passes (the target alone has 2 passes: their mean), AL = mean over all its passes of
each pass's AL (completion tokens / verify steps); every pass is listed under "passes". With 4 rounds of 1 pass (T=1)
the same rule gives the mean of the 3 fastest rounds and the mean AL of the 4 rounds.
usage: collect_rows.py <run dir> [...]   prints JSON keyed by the run directories' base names"""
import glob, json, os, sys
out = {}
for run in sys.argv[1:]:
    rows = {}
    for m in ("target", "dflash2", "arbora-no-experts", "arbora-no-scorer", "arbora"):
        ps = []
        for f in sorted(glob.glob(f"{run}/{m}/r*/pass*/acceptance_summary.json")):
            j = json.load(open(f))
            al = j.get("pooled_accept_length") if j.get("total_verify_ct") else None
            ps.append({"pass": os.path.relpath(os.path.dirname(f), run), "tok_s": j["output_token_throughput_per_second"],
                       "al": al, "completion_tokens": j["total_completion_tokens"], "verify_ct": j.get("total_verify_ct")})
        if not ps:
            continue
        top = sorted(ps, key=lambda p: -p["tok_s"])[:3]
        als = [p["al"] for p in ps if p["al"] is not None]
        rows[m] = {"tok_s": sum(p["tok_s"] for p in top) / len(top), "al": sum(als) / len(als) if als else None,
                   "passes": ps}
    out[os.path.basename(run)] = rows
print(json.dumps(out))
