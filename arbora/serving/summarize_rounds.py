#!/usr/bin/env python3
"""Tables of repeated measurements (run_rounds.sh / run_server_rounds.sh layout: RUNS/<method>/r<k>/result.json).

Reporting rules (the paper's appendix section Parameter Settings describes which one each table uses):
  --rule top3      every method sorts its own rounds by tok/s and reports the mean of its three fastest rounds, for
                   tok/s and AL alike
  --rule sampling  tok/s is the mean of the method's three fastest rounds, AL the mean of all its rounds (target
                   sampling on the 500 prompts: 4 rounds of 1 pass)
  --rule passes3   the unit is one pass instead of one round (the 500 prompts with greedy decoding: 2 rounds of 2
                   passes): tok/s is the mean of the method's three fastest passes, AL the mean of all its passes
  --rule fastest   every cell reports its fastest round (rounds that alternate between methods: 3, or 5 with
                   concurrent requests)
  --rule fastest-al-mean  tok/s of the fastest round, AL the mean of all rounds (public benchmarks with target
                   sampling: 3 rounds)
Gains are relative to the baseline method's reported value. No round is ever matched to another method's round.

Lossless check (--reference, the target-only output of run_reference.sh): for every run, the number of outputs
identical to the target's and, for the others, the gap between the target's two best log-probs at the first
differing token (both outputs share the prefix up to there, so the target's top-2 there applies). Outputs given as
text only (Qwen3-8B chat client) are aligned by the first differing character, mapped to the target's own token
(--tokenizer); re-tokenizing the whole text could split equal text into different tokens. Also: the fewest outputs of
a run equal to the same method's first round.

With --baseline target the gain column after tok/s shows the speedup over decoding with the target alone.

--by-domain: one table with a row per eval domain and method (public sets in one file): tok/s = the domain's completion
tokens / its summed request latency (one request at a time), AL = its tokens / its verify steps; --rule picks per domain.

usage: summarize_rounds.py RUNS [--rule top3|sampling|passes3|fastest|fastest-al-mean] [--reference REF.jsonl --tokenizer MODEL] [--level C]
                                [--by-domain] [--baseline dflash2] [--methods "m1 m2 ..."]
"""
import argparse
import glob
import json
import os
import re
import statistics

NAMES = {"target": "Target alone", "dflash2": "DFlash2", "ddtree": "DFlash2 + DDTree",
         "arbora-no-experts": "Arbora w/o experts", "arbora-no-scorer": "Arbora w/o path scorer", "arbora": "Arbora",
         "ngram": "N-gram lookup"}
ORDER = ["target", "ngram", "dflash2", "ddtree", "arbora-no-experts", "arbora-no-scorer", "arbora"]
RULES = {"top3": "mean of the 3 fastest rounds", "fastest": "fastest round",
         "sampling": "tok/s mean of the 3 fastest rounds, AL mean of all rounds",
         "passes3": "tok/s mean of the 3 fastest passes, AL mean of all passes",
         "fastest-al-mean": "tok/s of the fastest round, AL mean of all rounds"}


def load_runs(root, level):
    runs = []
    for p in glob.glob(os.path.join(root, "*", "r*", *([f"c{level}"] if level else []), "result.json")):
        parts = os.path.relpath(p, root).split(os.sep)
        res = json.load(open(p))
        if not res.get("complete", True):
            continue
        res["_method"], res["_round"], res["_dir"] = parts[0], int(re.sub(r"\D", "", parts[1])), os.path.dirname(p)
        runs.append(res)
    return runs


def gap_of(top):
    return top[0][0] - top[1][0] if top and len(top) > 1 else None


def check_ids(ref, outs):
    same, gaps = 0, []
    for pid, b in outs.items():
        r = ref[pid]
        a = r["output_ids"]
        k = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
        if k is None and len(a) == len(b):
            same += 1
            continue
        if k is None:
            k = min(len(a), len(b))
        gaps.append(gap_of(r["top2"][k] if k < len(r.get("top2", [])) else None))
    return same, gaps


def check_text(ref, outs, tok):
    """The first differing character c lies in the target's token k_c; the method's diverging token starts at a
    target-token boundary at or before it: the first of k_c-3 .. k_c whose start is followed in the method's text by
    a different first token."""
    same, gaps = 0, []
    for pid, b in outs.items():
        r = ref[pid]
        a = r["text"]
        if a == b:
            same += 1
            continue
        c = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        ids = r["output_ids"]
        starts = [len(tok.decode(ids[:i])) for i in range(len(ids) + 1)]
        kc = next((i for i in range(len(ids)) if starts[i + 1] > c), len(ids))
        k = kc
        for j in range(max(0, kc - 3), kc + 1):
            if j >= len(ids):
                break
            nxt = tok.encode(b[starts[j]:], add_special_tokens=False)
            if not nxt or nxt[0] != ids[j]:
                k = j
                break
        gaps.append(gap_of(r["top2"][k] if k < len(r.get("top2", [])) else None))
    return same, gaps


def pick(values, rule):
    """values: list of (tok/s, AL); returns the reported (tok/s, AL)."""
    v = sorted(values, key=lambda x: -x[0])
    top = v[:1] if rule in ("fastest", "fastest-al-mean") else v[:3]
    als = [x[1] for x in (top if rule in ("top3", "fastest") else v) if x[1] is not None]
    return statistics.mean(x[0] for x in top), (statistics.mean(als) if als else None)


def passes(run):
    """(tok/s, AL) of every pass of one round (pass<k>/acceptance_summary.json next to its result.json)."""
    out = []
    for f in sorted(glob.glob(os.path.join(run["_dir"], "pass*", "acceptance_summary.json"))):
        j = json.load(open(f))
        out.append((j["output_token_throughput_per_second"], j["pooled_accept_length"] if j.get("total_verify_ct") else None))
    return out


def fmt(x, f):
    return format(x, f) if x is not None else "-"


def rel(x, b):
    return f"{(x / b - 1) * 100:+.1f}%" if x is not None and b else "-"


def times(x, b):
    return f"{x / b:.2f}x" if x is not None and b else "-"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs")
    ap.add_argument("--rule", choices=tuple(RULES), default="top3")
    ap.add_argument("--reference")
    ap.add_argument("--tokenizer", help="target model, needed when outputs are text only")
    ap.add_argument("--level", help="concurrency level subdirectory c<LEVEL> of runs served at several levels")
    ap.add_argument("--by-domain", action="store_true")
    ap.add_argument("--baseline", default="dflash2")
    ap.add_argument("--methods", help="methods and their order (default: all found)")
    a = ap.parse_args()

    runs = load_runs(a.runs, a.level)
    found = {r["_method"] for r in runs}
    methods = a.methods.split() if a.methods else [m for m in ORDER if m in found] + sorted(found - set(ORDER))
    by = {m: sorted((r for r in runs if r["_method"] == m), key=lambda r: r["_round"]) for m in methods}
    label = RULES[a.rule]

    if a.by_domain:
        if a.rule == "passes3":
            raise SystemExit("--by-domain reads one value per round; with 2 rounds use --rule top3 (the mean of both rounds)")
        domains = sorted({d for r in runs for d in r["per_domain"]})
        print(f"Per domain, {label}: tok/s = tokens / summed request latency, AL = tokens / verify steps.\n")
        print("| Domain | Method | tok/s | vs " + NAMES.get(a.baseline, a.baseline) + " | AL | rounds |")
        print("|---|---|---:|---:|---:|---:|")
        for d in domains:
            base = None
            for m in methods:
                vals = [(x["tokens"] / x["latency_s"], x.get("al")) for r in by[m] if (x := r["per_domain"].get(d))]
                if not vals:
                    continue
                t, al = pick(vals, a.rule)
                if m == a.baseline:
                    base = t
                print(f"| {d} | {NAMES.get(m, m)} | {t:.1f} | {rel(t, base) if m != a.baseline else '-'} | {fmt(al, '.2f')} | {len(vals)} |")
        return

    if a.rule == "passes3":
        rep = {m: pick([v for r in by[m] for v in passes(r)], a.rule) for m in methods if by[m]}
    else:
        rep = {m: pick([(r["tok_s"], r["al"]) for r in by[m]], a.rule) for m in methods if by[m]}
    bt, ba = rep.get(a.baseline, (None, None))
    gain = times if a.baseline == "target" else rel
    print(f"Reported value per method: {label}.\n")
    print(f"| Method | tok/s | vs {NAMES.get(a.baseline, a.baseline)} | AL | vs {NAMES.get(a.baseline, a.baseline)} "
          "| mean tok/s, all rounds | std | rounds |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for m in methods:
        if m not in rep:
            continue
        t, al = rep[m]
        allt = [r["tok_s"] for r in by[m]]
        sd = statistics.stdev(allt) if len(allt) > 1 else 0.0
        same = m == a.baseline
        print(f"| {NAMES.get(m, m)} | {t:.1f} | {'-' if same else gain(t, bt)} | {fmt(al, '.3f')} | "
              f"{'-' if same else rel(al, ba)} | {statistics.mean(allt):.1f} | {sd:.1f} | {len(allt)} |")

    rounds = sorted({r["_round"] for r in runs})
    print("\nPer round: tok/s (AL)\n")
    print("| Method | " + " | ".join(f"r{k}" for k in rounds) + " |")
    print("|---|" + "---:|" * len(rounds))
    for m in methods:
        cell = {r["_round"]: f"{r['tok_s']:.1f} ({fmt(r['al'], '.3f')})" for r in by[m]}
        print(f"| {NAMES.get(m, m)} | " + " | ".join(cell.get(k, "-") for k in rounds) + " |")

    if not a.reference:
        return
    ref = {r["id"]: r for r in map(json.loads, open(a.reference))}
    tok = None
    print("\nLossless check against the target alone\n")
    print("| Method | identical to the target (per round) | max top-2 log-prob gap at the first difference "
          "| differences with gap > 0.75 | fewest outputs equal to the method's first round |")
    print("|---|---|---:|---:|---:|")
    for m in methods:
        ident, gmax, big, same_first, first = [], 0.0, 0, None, None
        for r in by[m]:
            outs = [json.loads(x) for x in open(os.path.join(r["_dir"], "outputs.jsonl"))]
            if outs and outs[0].get("output_ids") is not None:
                o = {x["id"]: x["output_ids"] for x in outs}
                same, gaps = check_ids(ref, o)
            else:
                if tok is None:
                    from transformers import AutoTokenizer
                    tok = AutoTokenizer.from_pretrained(a.tokenizer or json.load(open(os.path.join(r["_dir"], "result.json"))).get("target"))
                o = {x["id"]: x["text"] for x in outs}
                same, gaps = check_text(ref, o, tok)
            g = [x for x in gaps if x is not None]
            ident.append(same)
            gmax = max([gmax] + g)
            big = max(big, sum(x > 0.75 for x in g))
            first = first or o
            n = sum(first.get(p) == v for p, v in o.items())
            same_first = n if same_first is None else min(same_first, n)
        n_out = len(first) if first else 0
        print(f"| {NAMES.get(m, m)} | {'/'.join(map(str, sorted(set(ident))))} of {n_out} | {gmax:.3f} | {big} | {same_first} |")


if __name__ == "__main__":
    main()
