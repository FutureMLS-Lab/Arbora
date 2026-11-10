#!/usr/bin/env python3
"""Choose a target's path scorer among its train_dump.py runs: the tree-loss run with the highest held-out AL at
N = 16 (each run at its best held-out step). The AL on the evaluation prompts is shown, not used for the choice.

Prints one line per run (learning rate, best step, held-out AL and evaluation AL, each also relative to the released
path selector) and the released selector's line: their evaluation ALs are the target's row of Table 10 (Appendix C.2),
the released selector's in its Released column. Then the held-out curves, and last the chosen run:
"chosen <name>.safetensors lr <lr> step <step> held-out <AL> evaluation <AL>".

usage: select_lr.py <train_dump.py --out dir>
"""
import argparse


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", help="directory with the <name>.json and <name>.safetensors of train_dump.py runs")
    a = ap.parse_args()
    import glob
    import json
    import os

    runs = []
    for p in sorted(glob.glob(os.path.join(a.out, "*.json"))):
        j = json.load(open(p))
        weights = p[:-5] + ".safetensors"
        if j.get("run", {}).get("loss") != "tree" or "best_step" not in j or not os.path.exists(weights):
            continue
        runs.append({"lr": j["args"]["lr"], "step": j["best_step"], "held": j["held_al16"],
                     "eval": j["eval"]["selector"]["16"], "weights": weights,
                     "released_held": j["original"]["held"]["selector"]["16"],
                     "released_eval": j["original"]["eval"]["selector"]["16"],
                     "curve": [(c["step"], round(c["held_al16"], 3)) for c in j["curve"]]})
    if not runs:
        raise SystemExit(f"no finished tree-loss run with a saved scorer in {a.out}")
    runs.sort(key=lambda r: r["lr"])
    best = max(runs, key=lambda r: r["held"])
    print("| learning rate | best step | held-out AL, N = 16 | vs released | evaluation AL, N = 16 | vs released | chosen |")
    print("|---:|---:|---:|---:|---:|---:|---|")
    for r in runs:
        print(f"| {r['lr']:g} | {r['step']} | {r['held']:.4f} | {r['held'] / r['released_held'] - 1:+.2%} | "
              f"{r['eval']:.4f} | {r['eval'] / r['released_eval'] - 1:+.2%} | {'yes' if r is best else ''} |")
    print(f"| released | | {runs[0]['released_held']:.4f} | | {runs[0]['released_eval']:.4f} | | |")
    print("\nheld-out AL every --eval-every steps:")
    for r in runs:
        print(f"  lr {r['lr']:g}: {r['curve']}")
    print(f"\nchosen {best['weights']} lr {best['lr']:g} step {best['step']} held-out {best['held']:.4f} "
          f"evaluation {best['eval']:.4f}")


if __name__ == "__main__":
    main()
