#!/usr/bin/env python3
"""Serving AL and throughput of one weight version on the held-out sets of the online-learning table (DFlash2
stacks): every prompt of each set one at a time (temperature 0; SWE-500 thinking off up to 512 tokens, fixed-500
thinking on up to 128, the prompt ids of arbora/data/online/make_eval_sets.py), after 10 warm-up requests. Per set:
AL = output tokens / verify steps (the definition of every row measured with the generate client; AL_minus_first =
(output tokens - requests) / verify steps is the definition of the qwen3-8b-dflash rows of arbora/serving/methods.sh), tok/s = output tokens / sum of request times, the per-domain AL for fixed-500, the number of outputs equal to the
set's target-alone answer (the set's output_ids, compared over the served length), and the weight version the server reported. Writes <out>.json.
usage: online_eval.py --port P --out <file stem> <set.jsonl>:<max new tokens> ..."""
import argparse
import json
import time

import requests

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, required=True)
ap.add_argument("--out", required=True)
ap.add_argument("sets", nargs="+")
a = ap.parse_args()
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
    same = [0, 0]
    for r in rows:
        j, dt = gen(r["prompt_ids"], int(max_new))
        m = j["meta_info"]
        n, v = m["completion_tokens"], m.get("spec_verify_ct", 0)
        tok, ver, sec = tok + n, ver + v, sec + dt
        d = dom.setdefault(r.get("domain", "all"), [0, 0, 0])
        d[0], d[1], d[2] = d[0] + n, d[1] + v, d[2] + 1
        if "output_ids" in r:                                 # the set's target-alone answer (may be longer)
            o = j.get("output_ids") or []
            same[0] += int(len(o) > 0 and o == r["output_ids"][:len(o)]); same[1] += 1
        versions.add(str(m.get("weight_version")))
    name = path.rsplit("/", 1)[-1].replace(".jsonl", "")
    res[name] = {"requests": len(rows), "AL": tok / max(ver, 1), "AL_minus_first": (tok - len(rows)) / max(ver, 1),
                 "tokens": tok, "verify_steps": ver, "equal_to_target": same[0], "with_reference": same[1], "tok_s": tok / sec,
                 "ms_per_step": 1000 * sec / max(ver, 1),
                 "by_domain": {k: x / max(y, 1) for k, (x, y, _) in dom.items()}, "versions": sorted(versions)}
    print(name, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res[name].items()
                            if k != "by_domain"}), flush=True)
json.dump(res, open(a.out + ".json", "w"), indent=1)
