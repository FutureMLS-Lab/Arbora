"""Compare benchmark results across checkpoints.

Usage:
    python scripts/compare_results.py experiments/flash-v2/results/
    python scripts/compare_results.py experiments/flex-v1/results/ experiments/flash-v2/results/
"""

import json
import os
import re
import sys
from pathlib import Path


def parse_checkpoint_name(filename):
    """Extract epoch and step from filename like 'epoch_9_step_150000_results_xxx.jsonl'."""
    match = re.match(r"epoch_(\d+)_step_(\d+)", filename)
    if match:
        return int(match.group(1)), int(match.group(2))
    return 999, 999


def _find_speculative_config(configs):
    """Find the speculative decoding config entry (steps > 0) from a list of configs.
    Falls back to the first entry if none found."""
    for cfg in configs:
        steps = cfg.get("steps", 0)
        if steps is not None and steps > 0:
            return cfg
    return configs[0]


def load_results(results_dir):
    """Load all jsonl results from a directory."""
    results = []
    for f in sorted(Path(results_dir).glob("*.jsonl")):
        with open(f) as fp:
            data = json.load(fp)
        epoch, step = parse_checkpoint_name(f.name)
        entry = {"file": f.name, "epoch": epoch, "step": step}

        for bench_name in ["mtbench", "gsm8k", "math500"]:
            if bench_name in data and len(data[bench_name]) > 0:
                cfg = _find_speculative_config(data[bench_name])
                metrics = cfg["metrics"][0]
                entry[f"{bench_name}_accept_len"] = metrics.get("accept_length", 0)
                entry[f"{bench_name}_throughput"] = metrics.get("output_throughput", 0)
                entry[f"{bench_name}_accuracy"] = metrics.get("accuracy")

        results.append(entry)

    results.sort(key=lambda x: (x["epoch"], x["step"]))
    return results


def print_table(results, experiment_name):
    """Print a formatted comparison table."""
    print(f"\n{'='*100}")
    print(f"  {experiment_name}")
    print(f"{'='*100}")
    print(
        f"  {'Checkpoint':<28} | {'MT-Bench':^20} | {'GSM8K':^26} | {'MATH-500':^26}"
    )
    print(
        f"  {'':28} | {'Accept Len':^10} {'tok/s':^9} | {'Accept Len':^10} {'Acc':^7} {'tok/s':^7} | {'Accept Len':^10} {'Acc':^7} {'tok/s':^7}"
    )
    print(f"  {'-'*28}-+-{'-'*20}-+-{'-'*26}-+-{'-'*26}")

    best_accept = 0
    best_ckpt = ""

    for r in results:
        mt_al = r.get("mtbench_accept_len", 0)
        mt_tp = r.get("mtbench_throughput", 0)
        gs_al = r.get("gsm8k_accept_len", 0)
        gs_acc = r.get("gsm8k_accuracy")
        gs_tp = r.get("gsm8k_throughput", 0)
        ma_al = r.get("math500_accept_len", 0)
        ma_acc = r.get("math500_accuracy")
        ma_tp = r.get("math500_throughput", 0)

        gs_acc_str = f"{gs_acc*100:.1f}%" if gs_acc is not None else "N/A"
        ma_acc_str = f"{ma_acc*100:.1f}%" if ma_acc is not None else "N/A"

        ckpt = f"epoch_{r['epoch']}_step_{r['step']}"

        avg_al = (mt_al + gs_al + ma_al) / 3 if (mt_al and gs_al and ma_al) else 0
        if avg_al > best_accept:
            best_accept = avg_al
            best_ckpt = ckpt

        print(
            f"  {ckpt:<28} | {mt_al:^10.3f} {mt_tp:^9.0f} | {gs_al:^10.3f} {gs_acc_str:^7} {gs_tp:^7.0f} | {ma_al:^10.3f} {ma_acc_str:^7} {ma_tp:^7.0f}"
        )

    print(f"  {'-'*28}-+-{'-'*20}-+-{'-'*26}-+-{'-'*26}")
    if best_ckpt:
        print(f"  Best checkpoint (avg accept length): {best_ckpt} ({best_accept:.3f})")
    print()


def main():
    if len(sys.argv) < 2:
        print("Usage: python scripts/compare_results.py <results_dir> [<results_dir2> ...]")
        sys.exit(1)

    for results_dir in sys.argv[1:]:
        if not os.path.isdir(results_dir):
            print(f"Directory not found: {results_dir}")
            continue
        experiment_name = Path(results_dir).parent.name
        results = load_results(results_dir)
        if results:
            print_table(results, experiment_name)
        else:
            print(f"No results found in {results_dir}")


if __name__ == "__main__":
    main()
