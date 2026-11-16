#!/usr/bin/env python3
"""The table of the paper's appendix section An Arbora Expert for a New Domain, from the result.json files of run_bench.sh: one row per
drafter.

SWE: AL on SWE-500. code and other: AL of the code domain and the mean AL of the other four domains of the evaluation
prompt file, with the same settings (up to 512 tokens, thinking off). The Arbora expert is switched on only for SWE
requests, so its code and other columns are those of the general drafter.

usage: swe_table.py --general SWE_RUN EVAL_RUN --retrained SWE_RUN EVAL_RUN --expert SWE_RUN
"""
import argparse
import json
import os
import statistics


def load(run):
    return json.load(open(os.path.join(run, "result.json")))


def eval_columns(run):
    per = load(run)["per_domain"]
    other = [d["al"] for name, d in per.items() if name != "code"]
    return per["code"]["al"], statistics.mean(other)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--general", nargs=2, required=True, metavar=("SWE_RUN", "EVAL_RUN"))
    ap.add_argument("--retrained", nargs=2, required=True, metavar=("SWE_RUN", "EVAL_RUN"))
    ap.add_argument("--expert", required=True, metavar="SWE_RUN")
    a = ap.parse_args()
    general = eval_columns(a.general[1])
    rows = [("General drafter", a.general[0], general),
            ("Whole drafter retrained on SWE data", a.retrained[0], eval_columns(a.retrained[1])),
            ("+ one Arbora expert for SWE requests", a.expert, general)]
    print("| Drafter | SWE | code | other |\n|---|---:|---:|---:|")
    for name, swe, (code, other) in rows:
        print(f"| {name} | {load(swe)['al']:.2f} | {code:.2f} | {other:.2f} |")


if __name__ == "__main__":
    main()
