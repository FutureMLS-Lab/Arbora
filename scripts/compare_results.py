"""Compare benchmark results across checkpoints with multi-config support.

Shows per-config accept length, throughput, speedup vs baseline.

Usage:
    python scripts/compare_results.py experiments/draft-demo1/results/
    python scripts/compare_results.py experiments/flash-v2/results/ experiments/draft-demo1/results/
"""

import json
import os
import re
import sys
from pathlib import Path

BENCHMARKS = ["mtbench", "gsm8k", "math500"]
BENCH_LABELS = {"mtbench": "MT-Bench", "gsm8k": "GSM8K", "math500": "MATH-500"}


def parse_checkpoint_name(filename):
    """Extract epoch and step from filename like 'epoch_9_step_150000_results_xxx.jsonl'."""
    match = re.search(r"epoch_(\d+)_step_(\d+)", filename)
    if match:
        return int(match.group(1)), int(match.group(2))
    return 999, 999


def config_label(cfg):
    """Create a short label for a config entry."""
    steps = cfg.get("steps") or 0
    if steps == 0:
        return "baseline"
    topk = cfg.get("topk", 1)
    ndt = cfg.get("num_draft_tokens", 0)
    return f"draft={ndt}"


def load_results(results_dir):
    """Load all jsonl results from a directory.
    Returns (baseline_data, checkpoint_results, config_labels_seen).
    """
    baseline = {}  # {bench: {throughput, accept_length}}
    checkpoints = []  # list of {epoch, step, bench_config_metrics}
    config_labels = set()

    for f in sorted(Path(results_dir).glob("*.jsonl")):
        with open(f) as fp:
            data = json.load(fp)
        epoch, step = parse_checkpoint_name(f.name)

        entry = {"epoch": epoch, "step": step}

        for bench in BENCHMARKS:
            if bench not in data or len(data[bench]) == 0:
                continue
            for cfg in data[bench]:
                steps = cfg.get("steps") or 0
                label = config_label(cfg)
                m = cfg["metrics"][0]

                if steps == 0:
                    # baseline
                    baseline[bench] = {
                        "throughput": m.get("output_throughput", 0),
                        "accept_length": m.get("accept_length", 1.0),
                    }
                else:
                    config_labels.add(label)
                    entry[f"{bench}_{label}_al"] = m.get("accept_length", 0)
                    entry[f"{bench}_{label}_tp"] = m.get("output_throughput", 0)

        # Only add if it has speculative results (skip baseline-only files)
        if any(k for k in entry if k.endswith("_al")):
            checkpoints.append(entry)

    checkpoints.sort(key=lambda x: (x["epoch"], x["step"]))
    config_labels = sorted(
        config_labels,
        key=lambda x: int(re.search(r"\d+", x).group()) if re.search(r"\d+", x) else 0,
    )
    return baseline, checkpoints, config_labels


def print_table(baseline, checkpoints, config_labels, experiment_name):
    """Print a formatted comparison table."""
    print(f"\n{'='*120}")
    print(f"  {experiment_name}")
    print(f"{'='*120}")

    if not config_labels:
        print("  No speculative decoding results found.")
        return

    # Print baseline
    if baseline:
        print(f"\n  Target-only Baseline (no draft model):")
        for bench in BENCHMARKS:
            if bench in baseline:
                tp = baseline[bench]["throughput"]
                print(f"    {BENCH_LABELS[bench]}: {tp:.0f} tok/s")
        print()

    # Print per-config tables
    for bench in BENCHMARKS:
        baseline_tp = baseline.get(bench, {}).get("throughput", 0)

        header_parts = [f"{'Checkpoint':<28}"]
        for label in config_labels:
            header_parts.append(f"{'Accept Len':^10} {'tok/s':^7} {'Speedup':^7}")
        print(f"  {BENCH_LABELS[bench]}:")
        print(f"  {' | '.join(header_parts)}")

        sub_parts = [f"{'':28}"]
        for label in config_labels:
            sub_parts.append(f"{'(' + label + ')':^26}")
        print(f"  {' | '.join(sub_parts)}")
        print(f"  {'-'*28}-+-{('-'*26 + '-+-') * len(config_labels)}")

        best_al = 0
        best_ckpt = ""

        for r in checkpoints:
            ckpt = f"epoch_{r['epoch']}_step_{r['step']}"
            parts = [f"{ckpt:<28}"]
            first_al = 0
            for label in config_labels:
                al = r.get(f"{bench}_{label}_al", 0)
                tp = r.get(f"{bench}_{label}_tp", 0)
                speedup = tp / baseline_tp if baseline_tp > 0 else 0
                parts.append(f"{al:^10.3f} {tp:^7.0f} {speedup:^7.2f}x")
                if first_al == 0:
                    first_al = al
            print(f"  {' | '.join(parts)}")

            if first_al > best_al:
                best_al = first_al
                best_ckpt = ckpt

        print(f"  {'-'*28}-+-{('-'*26 + '-+-') * len(config_labels)}")
        if best_ckpt:
            print(f"  Best: {best_ckpt} (accept_length={best_al:.3f})")
        print()


def main():
    if len(sys.argv) < 2:
        print(
            "Usage: python scripts/compare_results.py <results_dir> [<results_dir2> ...]"
        )
        sys.exit(1)

    for results_dir in sys.argv[1:]:
        if not os.path.isdir(results_dir):
            print(f"Directory not found: {results_dir}")
            continue
        experiment_name = Path(results_dir).parent.name
        baseline, checkpoints, config_labels = load_results(results_dir)
        if checkpoints:
            print_table(baseline, checkpoints, config_labels, experiment_name)
        else:
            print(f"No results found in {results_dir}")


if __name__ == "__main__":
    main()
