#!/usr/bin/env python3
"""Curves of the online runs: per window of --window stream requests of each run's served.jsonl (stream_driver.py's record
of every served request): AL = sum(output tokens - 1) / sum(verify steps), tok/s = output tokens / wall time from the
window's first request start to its last request end (one request at a time, so reload pauses and any slowdown from the
trainer are included), and the share of answers identical to the target's archived answer. Over the whole stream: AL,
tok/s and hours. With the trainer's versions.jsonl: number of reloads and their pauses. A run's key is its directory name.

usage: online_curves.py RUN_DIR [RUN_DIR ...] [--window 1000] [--json OUT.json]
"""
import argparse
import json
import os


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--window", type=int, default=1000)
    ap.add_argument("--json")
    a = ap.parse_args()
    out = {}
    for d in a.dirs:
        run = os.path.basename(d.rstrip("/"))
        rows = [json.loads(line) for line in open(os.path.join(d, "served.jsonl"))]
        if not rows:
            print(f"== {run}: no requests yet")
            continue
        rows.sort(key=lambda r: r["i"])
        wins = {}
        for r in rows:
            wins.setdefault(r["i"] // a.window, []).append(r)
        curve = []
        for w, rs in sorted(wins.items()):
            n = sum(r["completion_tokens"] for r in rs)
            v = sum(r["spec"].get("spec_verify_ct", 0) for r in rs)
            t = max(r["t1"] for r in rs) - min(r["t0"] for r in rs)
            curve.append({"from": w * a.window, "requests": len(rs), "AL": round((n - len(rs)) / max(v, 1), 4),
                          "tok_s": round(n / t, 1), "same_as_target": round(sum(r["same_as_target"] for r in rs) / len(rs), 4),
                          "versions": sorted({str(r.get("weight_version")) for r in rs})[:3]})
        n_all = sum(r["completion_tokens"] for r in rows)
        wall = max(r["t1"] for r in rows) - min(r["t0"] for r in rows)
        overall = {"requests": len(rows),
                   "AL": round((n_all - len(rows)) / max(sum(r["spec"].get("spec_verify_ct", 0) for r in rows), 1), 4),
                   "tok_s": round(n_all / wall, 1), "hours": round(wall / 3600, 3)}
        vpath = os.path.join(d, "versions.jsonl")
        vers = [json.loads(line) for line in open(vpath)] if os.path.exists(vpath) else []
        out[run] = {"curve": curve, "overall": overall, "reloads": len(vers),
                    "reload_sec_mean": round(sum(x.get("reload_sec", 0) for x in vers) / max(len(vers), 1), 3)}
        print(f"== {run}: {len(rows)} requests in {overall['hours']} h (whole stream: AL {overall['AL']}, "
              f"{overall['tok_s']} tok/s), {len(vers)} reloads (mean {out[run]['reload_sec_mean']} s)")
        for c in curve:
            print(f"  {c['from']:>6}  n {c['requests']:>4}  AL {c['AL']:.3f}  tok/s {c['tok_s']:7.1f}  "
                  f"same {c['same_as_target']:.3f}")
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
