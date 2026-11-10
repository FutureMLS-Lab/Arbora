#!/usr/bin/env python3
"""Serving AL and throughput of one weight version on the held-out sets: every prompt of each set one at a time
(temperature 0, prompt ids as built by data/online/), after 10 warm-up requests.

Per set: AL = sum(output tokens - 1) / sum(verify steps), tok/s = output tokens / sum of request times, the AL per domain,
and the weight version the server reported. Writes <out>.json; a set's key is its file name without .jsonl.

usage: eval_serving.py --port P --out FILE_STEM SET.jsonl:MAX_NEW_TOKENS [SET.jsonl:MAX_NEW_TOKENS ...]
"""
import argparse
import json
import time


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("sets", nargs="+")
    a = ap.parse_args()

    import requests

    url = f"http://127.0.0.1:{a.port}/generate"
    s = requests.Session()

    def gen(ids, max_new):
        t0 = time.time()
        j = s.post(url, json={"input_ids": ids, "sampling_params": {"temperature": 0.0, "max_new_tokens": max_new}},
                   timeout=1800).json()
        return j, time.time() - t0

    res = {}
    for spec in a.sets:
        path, max_new = spec.rsplit(":", 1)
        rows = [json.loads(line) for line in open(path)]
        for r in rows[-10:]:
            gen(r["prompt_ids"], int(max_new))
        tok = ver = 0
        sec = 0.0
        dom = {}
        versions = set()
        for r in rows:
            j, dt = gen(r["prompt_ids"], int(max_new))
            m = j["meta_info"]
            n, v = m["completion_tokens"], m.get("spec_verify_ct", 0)
            tok, ver, sec = tok + n, ver + v, sec + dt
            d = dom.setdefault(r.get("domain", "all"), [0, 0, 0])
            d[0], d[1], d[2] = d[0] + n - 1, d[1] + v, d[2] + 1
            versions.add(str(m.get("weight_version")))
        name = path.rsplit("/", 1)[-1].replace(".jsonl", "")
        res[name] = {"requests": len(rows), "AL": (tok - len(rows)) / max(ver, 1), "tok_s": tok / sec,
                     "ms_per_step": 1000 * sec / max(ver, 1),
                     "by_domain": {k: x / max(y, 1) for k, (x, y, _) in dom.items()}, "versions": sorted(versions)}
        print(name, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res[name].items()
                                if k != "by_domain"}), flush=True)
    json.dump(res, open(a.out + ".json", "w"), indent=1)


if __name__ == "__main__":
    main()
