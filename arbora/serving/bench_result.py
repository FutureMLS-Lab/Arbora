#!/usr/bin/env python3
"""Reduce one measurement (one server, one or more measured client passes) to result.json and outputs.jsonl.

Definitions (the paper's):
  tok/s  completion tokens of the measured passes / their summed wall-clock time
  AL     generate client: sum(completion_tokens) / sum(spec_verify_ct) over the measured requests;
         chat client (Qwen3-8B): (accepted draft tokens + blocks) / blocks over the server's acceptance trace, i.e. all
         passes this server ran (greedy passes draft the same blocks)
  per_domain  completion tokens, summed request latency and AL per eval domain (public sets in one file: the per-set
         throughput is tokens / summed latency at one request)
outputs.jsonl holds the first measured pass's outputs (id, domain, text, output_ids when the client returns them) for
the lossless check.

usage: bench_result.py --kind chat|generate --dir DIR --passes PASS [PASS ...] [--trace acceptance.jsonl] [--eval F]
"""
import argparse
import json
import os
import statistics
from collections import defaultdict


def chat(d, passes, trace, eval_path):
    reqs, tokens, wall, per_pass = [], 0, 0.0, []
    for p in passes:
        s = json.load(open(os.path.join(d, p, "summary.json")))
        tokens += s["completion_token_count"]
        wall += s["measured_wallclock_seconds"]
        per_pass.append(s["output_token_throughput_per_second"])
        reqs.append([json.loads(x) for x in open(os.path.join(d, p, "requests.jsonl"))])
    dom = defaultdict(lambda: {"tokens": 0, "latency_s": 0.0})
    for rs in reqs:
        for r in rs:
            dom[r["domain"]]["tokens"] += r["completion_tokens"]
            dom[r["domain"]]["latency_s"] += r["latency_seconds"]
    al = macro = None
    if trace and os.path.exists(trace) and os.path.getsize(trace):
        domain_of = {}
        if eval_path:
            for line in open(eval_path):
                r = json.loads(line)
                domain_of[r["id"]] = r.get("domain")
        blocks = accepted = 0
        bd = defaultdict(lambda: [0, 0])
        for line in open(trace):
            r = json.loads(line)
            a = int(r["accepted_draft_tokens"])
            blocks += 1
            accepted += a
            x = bd[domain_of.get(r["prompt_id"], "unknown")]
            x[0] += 1
            x[1] += a
        al = (accepted + blocks) / blocks
        per = {k: (v[1] + v[0]) / v[0] for k, v in bd.items() if k != "unknown" and v[0]}
        macro = statistics.mean(per.values()) if per else None
        for k, v in per.items():
            dom[k]["al"] = v
    outputs = [{"id": r["prompt_id"], "domain": r["domain"], "text": r["response"]["choices"][0]["message"]["content"],
                "completion_tokens": r["completion_tokens"], "latency_s": r["latency_seconds"]} for r in reqs[0]]
    flat = [r for rs in reqs for r in rs]
    return dict(tok_s=tokens / wall, al=al, macro_domain_al=macro, completion_tokens=tokens, wall_s=wall,
                requests=len(flat), complete=True, per_pass_tok_s=per_pass, per_domain=dom), flat, outputs


def generate(d, passes):
    rows_all, tokens, wall, per_pass, complete = [], 0, 0.0, [], True
    first = None
    for p in passes:
        s = json.load(open(os.path.join(d, p, "acceptance_summary.json")))
        rows = [json.loads(x) for x in open(os.path.join(d, p, "acceptance_trace.jsonl"))]
        tokens += s["successful_completion_tokens"]
        wall += s["measured_wallclock_seconds"]
        per_pass.append(s["output_token_throughput_per_second"])
        complete &= s["n_successful"] == s["n_prompts"]
        rows_all += rows
        first = first or rows
    ok = [r for r in rows_all if r["error"] is None and r["completion_tokens"] is not None]
    ver = [r for r in ok if r.get("spec_verify_ct")]
    al = sum(r["completion_tokens"] for r in ver) / sum(r["spec_verify_ct"] for r in ver) if ver else None
    dom = defaultdict(lambda: {"tokens": 0, "latency_s": 0.0, "verify": 0})
    for r in ok:
        x = dom[r["domain"]]
        x["tokens"] += r["completion_tokens"]
        x["latency_s"] += r["latency_seconds"]
        x["verify"] += r.get("spec_verify_ct") or 0
    for x in dom.values():
        x["al"] = x["tokens"] / x["verify"] if x["verify"] else None
    flat = [{"latency_seconds": r["latency_seconds"], "completion_tokens": r["completion_tokens"]} for r in ok]
    outputs = [{"id": r["prompt_id"], "domain": r["domain"], "text": r.get("output_text"), "output_ids": r.get("output_ids"),
                "completion_tokens": r["completion_tokens"], "latency_s": r["latency_seconds"]} for r in first]
    return dict(tok_s=tokens / wall, al=al, completion_tokens=tokens, wall_s=wall, requests=len(ok), complete=complete,
                per_pass_tok_s=per_pass, per_domain=dom), flat, outputs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kind", choices=("chat", "generate"), required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--passes", nargs="+", required=True, help="measured pass subdirectories of --dir")
    ap.add_argument("--trace", help="chat: the server's acceptance.jsonl")
    ap.add_argument("--eval", help="chat: eval file, for the per-domain AL")
    ap.add_argument("--meta", default="{}", help="JSON object merged into result.json (model, method, settings)")
    a = ap.parse_args()
    if a.kind == "chat":
        res, flat, outputs = chat(a.dir, a.passes, a.trace, a.eval)
    else:
        res, flat, outputs = generate(a.dir, a.passes)
    lat = sorted(r["latency_seconds"] for r in flat)
    if lat:
        q = lambda p: lat[min(len(lat) - 1, int(p * len(lat)))]
        res.update(latency_mean_s=statistics.mean(lat), latency_p50_s=q(0.50), latency_p95_s=q(0.95),
                   ms_per_token=1000 * statistics.mean(r["latency_seconds"] / r["completion_tokens"]
                                                       for r in flat if r["completion_tokens"]))
    res.update(json.loads(a.meta))
    json.dump(res, open(os.path.join(a.dir, "result.json"), "w"), indent=1)
    with open(os.path.join(a.dir, "outputs.jsonl"), "w") as f:
        for o in outputs:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    al = f"{res['al']:.4f}" if res["al"] else "-"
    print(f"tok/s {res['tok_s']:.1f}  AL {al}  tokens {res['completion_tokens']}  requests {res['requests']}"
          f"  complete {res['complete']}")


if __name__ == "__main__":
    main()
