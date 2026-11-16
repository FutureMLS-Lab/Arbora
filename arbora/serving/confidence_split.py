#!/usr/bin/env python3
"""AL gain over DFlash2 per group of prompts, grouped by the target's confidence (high-entropy tasks: the paper's main results and
its appendix section Domains and Public Benchmarks), or per domain (--by-domain: the table of AL gains per fixed-500 domain).

Confidence of a prompt: the mean probability of the target's most probable token over its output positions, from the
target-alone reference of run_reference.sh (top-2 log-probs per position). The prompts are sorted by it and split into
--groups equal groups, lowest confidence first. Per group, AL = completion tokens / verification steps, pooled over the
group's prompts and over all rounds of a method (RUNS/<method>/r<k>, run_rounds.sh or run_server_rounds.sh). --drop-domain
leaves one domain out before grouping (the most confident prompts are mostly math). --by-domain groups the prompts by
their domain label instead, with the same pooling, and needs no reference.

usage: confidence_split.py RUNS (--reference REF.jsonl | --by-domain) [--methods "dflash2 arbora"] [--groups 5]
                           [--drop-domain math]
"""
import argparse
import glob
import json
import math
import os

DOMAINS = ["code", "math", "factual_qa", "general", "creative_writing"]   # the column order of the paper's per-domain table


def read_round(run):
    """prompt id -> (domain, completion tokens, verification steps) of one round's first measured pass."""
    out = {}
    trace = os.path.join(run, "pass1", "acceptance_trace.jsonl")
    if os.path.exists(trace):
        for line in open(trace):
            r = json.loads(line)
            if r.get("error") is None and r["spec_verify_ct"]:
                out[r["prompt_id"]] = (r["domain"], r["completion_tokens"], r["spec_verify_ct"])
        return out
    steps, tokens = {}, {}   # chat client: the server's trace has one line per verification step
    for line in open(os.path.join(run, "server-trace", "acceptance.jsonl")):
        r = json.loads(line)
        steps[r["prompt_id"]] = steps.get(r["prompt_id"], 0) + 1
        tokens[r["prompt_id"]] = tokens.get(r["prompt_id"], 0) + r["accepted_draft_tokens"] + 1
    for line in open(os.path.join(run, "pass1", "requests.jsonl")):
        r = json.loads(line)
        if steps.get(r["prompt_id"]):
            out[r["prompt_id"]] = (r["domain"], tokens[r["prompt_id"]], steps[r["prompt_id"]])
    return out


def read_method(root, method):
    """prompt id -> (domain, tokens summed over rounds, steps summed over rounds)"""
    agg = {}
    for run in sorted(glob.glob(os.path.join(root, method, "r*"))):
        for pid, (dom, tok, st) in read_round(run).items():
            _, a, b = agg.get(pid, (dom, 0, 0))
            agg[pid] = (dom, a + tok, b + st)
    return agg


def confidence(path):
    """prompt id -> mean probability of the target's most probable token"""
    out = {}
    for line in open(path):
        r = json.loads(line)
        tops = [t for t in r.get("top2") or [] if len(t) >= 2]
        if tops:
            out[r["id"]] = sum(math.exp(t[0][0]) for t in tops) / len(tops)
    return out


def al(agg, ids):
    return sum(agg[i][1] for i in ids) / sum(agg[i][2] for i in ids)


def split(ids, conf, parts):
    ranked = sorted((i for i in ids if i in conf), key=lambda i: conf[i])
    return [ranked[q * len(ranked) // parts:(q + 1) * len(ranked) // parts] for q in range(parts)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs")
    ap.add_argument("--reference", help="target-alone reference of run_reference.sh (confidence groups)")
    ap.add_argument("--methods", default="dflash2 arbora", help="baseline and compared method")
    ap.add_argument("--groups", type=int, default=5)
    ap.add_argument("--drop-domain", help="leave this domain out before grouping")
    ap.add_argument("--by-domain", action="store_true", help="AL gain per domain label instead of confidence groups")
    a = ap.parse_args()
    if not (a.by_domain or a.reference):
        ap.error("give --reference (confidence groups) or --by-domain")
    base_name, row_name = a.methods.split()
    base, row = read_method(a.runs, base_name), read_method(a.runs, row_name)
    ids = [i for i in base if i in row and base[i][0] != a.drop_domain]
    if a.by_domain:
        print(f"| Domain | Prompts | AL gain of {row_name} over {base_name} |")
        print("|---|---:|---:|")
        doms = sorted({base[i][0] for i in ids}, key=lambda d: (DOMAINS.index(d) if d in DOMAINS else len(DOMAINS), d))
        for d in doms:
            part = [i for i in ids if base[i][0] == d]
            print(f"| {d} | {len(part)} | {100 * (al(row, part) / al(base, part) - 1):+.1f}% |")
        return
    conf = confidence(a.reference)
    print(f"| Group (lowest confidence first) | Prompts | Mean top-1 probability | AL gain of {row_name} over {base_name} |")
    print("|---:|---:|---:|---:|")
    gains = []
    for q, part in enumerate(split(ids, conf, a.groups), 1):
        gains.append(100 * (al(row, part) / al(base, part) - 1))
        print(f"| {q} | {len(part)} | {sum(conf[i] for i in part) / len(part):.3f} | {gains[-1]:+.1f}% |")
    print(f"\nlowest group minus highest group: {gains[0] - gains[-1]:.1f} points")


if __name__ == "__main__":
    main()
