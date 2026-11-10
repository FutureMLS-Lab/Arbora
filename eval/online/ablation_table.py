#!/usr/bin/env python3
"""Table 24 of the paper (Appendix E.2, Learning a New Domain Online): for each row its start and its last version served
on the held-out sets (eval_groups.sh): AL on the new domain and its change against the row's start, AL on the other
domains and its change, each domain's change, and tok/s of the last version on both sets. Changes are computed from the
unrounded AL values. Rows whose files are missing are skipped. The DFlash2 rows train the drafter at the learning rate
shown and the path selector at 1e-4; the Arbora rows with "+ drafter" also train the drafter at that rate.

usage: ablation_table.py --runs ONLINE_DIR --tag TAG [--new-set swe500] [--other-set other] [--json OUT.json]
"""
import argparse
import json
import os

# row, group, group whose start the row is compared with (the DFlash2 rows share one start; the Arbora rows: nine experts
# with the new one untrained, unless the row has its own)
ROWS = [
    ("DFlash2: drafter, 3e-5", "dflash2-online", "dflash2-online"),
    ("  drafter, 1e-5", "dflash2-lr1e-5-online", "dflash2-online"),
    ("  drafter, 1e-4", "dflash2-lr1e-4-online", "dflash2-online"),
    ("Arbora: path scorer", "arbora-scorer-online", "arbora-scorer-online"),
    ("Arbora: new Arbora expert", "arbora-expert-online", "arbora-online"),
    ("Arbora: both", "arbora-online", "arbora-online"),
    ("  drafter + new expert", "arbora2-online", "arbora2-online"),
    ("  + drafter, 3e-5", "arbora-drafter-lr3e-5-online", "arbora-online"),
    ("  + drafter, 1e-4", "arbora-drafter-online", "arbora-online"),
    ("  + drafter, 2e-4", "arbora-drafter-lr2e-4-online", "arbora-online"),
    ("  + drafter, 3e-4", "arbora-drafter-lr3e-4-online", "arbora-online"),
]
DOMAINS = [("code", "code"), ("creative_writing", "writing"), ("factual_qa", "factual"), ("general", "chat"),
           ("math", "math")]


def pct(new, old):
    return 100.0 * (new / old - 1.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True, help="ONLINE_DIR of training/online/run_online.sh")
    ap.add_argument("--tag", required=True, help="TAG of training/online/launch_online.sh")
    ap.add_argument("--new-set", default="swe500", help="key of the new domain's set")
    ap.add_argument("--other-set", default="other", help="key of the other domains' set")
    ap.add_argument("--json")
    a = ap.parse_args()

    def run(group):
        return os.path.join(a.runs, f"{a.tag}-{group}")

    def last(group):
        return "v" + open(os.path.join(run(group), "snap", "LAST")).read().strip()

    out = []
    print("| Trained online | Start new / other | New domain | Other domains | "
          + " | ".join(n for _, n in DOMAINS) + " | tok/s new / other |")
    print("|---|---|---|---|" + "---|" * len(DOMAINS) + "---|")
    for name, group, start in ROWS:
        try:
            s = json.load(open(os.path.join(run(start), "eval", "start.json")))
            v = last(group)
            x = json.load(open(os.path.join(run(group), "eval", v + ".json")))
        except (OSError, ValueError):
            continue
        sn, so, xn, xo = s[a.new_set], s[a.other_set], x[a.new_set], x[a.other_set]
        doms = {k: (so["by_domain"][k], xo["by_domain"][k]) for k, _ in DOMAINS}
        row = {"row": name, "group": group, "version": v, "start_new": sn["AL"], "start_other": so["AL"],
               "new": xn["AL"], "other": xo["AL"], "new_gain_pct": pct(xn["AL"], sn["AL"]),
               "other_change_pct": pct(xo["AL"], so["AL"]),
               "domains": {k: {"start": d[0], "last": d[1], "change_pct": pct(d[1], d[0])} for k, d in doms.items()},
               "tok_s": [xn["tok_s"], xo["tok_s"]]}
        out.append(row)
        print(f"| {name} | {sn['AL']:.2f} / {so['AL']:.2f} | {xn['AL']:.2f} ({row['new_gain_pct']:+.1f}%) | "
              f"{xo['AL']:.2f} ({row['other_change_pct']:+.1f}%) | "
              + " | ".join(f"{pct(doms[k][1], doms[k][0]):+.1f}%" for k, _ in DOMAINS)
              + f" | {row['tok_s'][0]:.0f} / {row['tok_s'][1]:.0f} |")
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
