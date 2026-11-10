#!/usr/bin/env python3
"""Share of training blocks each Arbora expert wins (Table 4 of the paper, Appendix A.3, Training Details), from the training logs, over the whole run up to
the checkpoint used. "wta" in the log keys and in the objective name is a historical name of the multiple-choice loss.

8b           logs/train.log of train_8b_aurora.sh runs: rank-0 "WTA calls=N blocks=B ... win_e0=... win_e7=..." lines, one per
             500 forward calls, weighted by blocks. Give the constant-LR log with --max-calls-first, then the decay log with
             --decay-calls. 10 forward calls per step, counted from the start of the trainer process: the paper's count
             covers the constant-LR run up to step 10,000 (call 100,000; lines of a run that went on are dropped) and the
             decay run up to step 11,000 (decay call 10,000).
speculators  train.log of train_speculators.sh runs: train/wta_win_<k> of every logged record (every 10 steps), plain mean
             (k = 0 is an unused slot, k = 1..8 the Arbora experts). Give the constant-LR log and the decay log with --max-step-first
             4000 and --max-step 1000 (the decay run's global_step restarts at 0; its step 1,000 is overall step 5,000).

usage: expert_wins.py 8b <constant-LR train.log> <decay train.log> --max-calls-first 100000 --decay-calls 10000
       expert_wins.py speculators <constant-LR train.log> <decay train.log> --max-step-first 4000 --max-step 1000
"""
import argparse
import re

NUM = r"([\d.]+)"


def wins_8b(paths, max_calls_first, decay_calls):
    blocks, wins = 0, {}
    for k, path in enumerate(paths):
        last = k == len(paths) - 1
        for line in open(path, errors="replace"):
            if "WTA calls=" not in line:
                continue
            calls = int(re.search(r"calls=(\d+)", line).group(1))
            if last and decay_calls and calls > decay_calls:
                continue
            if not last and max_calls_first and calls > max_calls_first:
                continue
            b = int(re.search(r"blocks=(\d+)", line).group(1))
            blocks += b
            for name, v in re.findall(rf"win_(e\d+)={NUM}", line):
                wins[name] = wins.get(name, 0.0) + b * float(v)
    print(f"blocks counted {blocks}")
    return {name: v / blocks for name, v in sorted(wins.items(), key=lambda kv: int(kv[0][1:]))}


def wins_speculators(paths, limits):
    total, n = {}, 0
    for path, limit in zip(paths, limits):
        raw = open(path, errors="replace").read()
        # the progress output wraps records over lines; rank-prefixed lines are not records
        text = re.sub(r"\[rank\d+\]:[^\n]*\n", "", raw)
        text = re.sub(r"trainer\.py:\d+|\[\d\d:\d\d:\d\d\]", "", text)
        text = "".join(line.strip() for line in text.splitlines())
        for rec, step in re.findall(r"(.*?)global_step=(\d+)", text):
            if limit and int(step) > limit:
                continue
            vals = re.findall(rf"train/wta_win_(\d+)={NUM}", rec)
            if not vals:
                continue
            n += 1
            for k, v in vals:
                total[int(k)] = total.get(int(k), 0.0) + float(v)
    print(f"records {n}")
    return {f"e{k - 1}": v / n for k, v in sorted(total.items()) if k > 0}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("format", choices=("8b", "speculators"))
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--max-calls-first", type=int, default=0,
                    help="8b: count all but the last log up to this forward call (0: to its end)")
    ap.add_argument("--decay-calls", type=int, default=0, help="8b: count the last log up to this forward call")
    ap.add_argument("--max-step-first", type=int, default=0, help="speculators: count all but the last log up to this step")
    ap.add_argument("--max-step", type=int, default=0, help="speculators: count the last log up to this step")
    a = ap.parse_args()
    if a.format == "8b":
        shares = wins_8b(a.logs, a.max_calls_first, a.decay_calls)
    else:
        limits = [a.max_step_first] * (len(a.logs) - 1) + [a.max_step]
        shares = wins_speculators(a.logs, limits)
    print(" ".join(f"{k} {100 * v:.1f}%" for k, v in shares.items()))


if __name__ == "__main__":
    main()
