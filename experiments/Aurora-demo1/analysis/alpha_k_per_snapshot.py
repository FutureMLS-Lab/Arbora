#!/usr/bin/env python3
"""For each final snapshot of (unseen / included / oracle), compute the per-token
alpha_k decomposition (alpha_0..alpha_{K-1}) using SpecForge's eval_per_token_accept.py.

This wrapper:
  - Discovers final iter dirs via globbing.
  - Invokes torchrun-launched eval_per_token_accept.py per snapshot.
  - Reads the resulting JSON, plots a grouped bar chart of alpha_k values.

Note: must be run from a node with 1 GPU available; not 8-way wave (single-GPU
job per snapshot is fine since we only do 3 snapshots).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def find_final_iter(run_dir: Path) -> Path | None:
    """Aurora writes checkpoints under run_dir/checkpoints/<subdir>/. We don't assume
    the subdir naming pattern (could be iter_N, step_N, ckpt_N, ...) — sort by the
    last contiguous run of digits in the name; fall back to mtime."""
    import re

    ckpts_root = run_dir / "checkpoints"
    if not ckpts_root.exists():
        return None
    candidates = [
        p for p in ckpts_root.iterdir() if p.is_dir() and (p / "config.json").exists()
    ]
    if not candidates:
        return None

    def _step(p: Path) -> tuple[int, float]:
        m = re.search(r"(\d+)(?!.*\d)", p.name)
        step = int(m.group(1)) if m else 0
        return step, p.stat().st_mtime

    return sorted(candidates, key=_step)[-1]


def run_eval(
    repo_root: Path,
    target: str,
    draft: Path,
    eval_jsonl: Path,
    out_json: Path,
    ttt: int,
    gpu: int,
    port_offset: int,
) -> bool:
    """Returns True on success."""
    out_json.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "torchrun",
        "--standalone",
        "--nproc_per_node",
        "1",
        f"--master_port={29500 + port_offset}",
        str(
            repo_root
            / "experiments"
            / "draft-demo2"
            / "analysis"
            / "eval_per_token_accept.py"
        ),
        "--target",
        target,
        "--draft",
        str(draft),
        "--eval-jsonl",
        str(eval_jsonl),
        "--train-domain",
        "math",
        "--eval-domain",
        "math",
        "--num-prompts",
        "200",
        "--max-new-tokens",
        "256",
        "--ttt-length",
        str(ttt),
        "--seed",
        "42",
        "--out",
        str(out_json),
    ]
    env = {**__import__("os").environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
    print("Running:", " ".join(cmd))
    try:
        subprocess.run(cmd, env=env, check=True)
        return True
    except subprocess.CalledProcessError as e:
        print(f"FAIL: alpha_k for {draft}: {e}", file=sys.stderr)
        return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--checkpoints-root",
        type=Path,
        required=True,
        help="experiments/Aurora-demo1/checkpoints",
    )
    ap.add_argument("--out", type=Path, required=True, help="output PNG")
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="dir for per-snapshot JSON dumps (default: checkpoints_root/../results/alpha_k)",
    )
    ap.add_argument("--target", default="Qwen/Qwen3-4B")
    ap.add_argument("--eval-jsonl", type=Path, required=True)
    ap.add_argument("--ttt-length", type=int, default=5)
    args = ap.parse_args()

    repo_root = args.checkpoints_root.resolve().parents[2]
    out_dir = args.out_dir or (args.checkpoints_root.parent / "results" / "alpha_k")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Discover final snapshots: pick the seed=42 sequential run, exclude smoke.
    candidates = [
        c
        for c in args.checkpoints_root.glob("sequential_seed*")
        if "smoke" not in c.name
    ]
    targets = {}
    if not candidates:
        print("WARN: no sequential_seed* runs found", file=sys.stderr)
        return 1
    chosen = next((c for c in candidates if c.name.endswith("_seed42")), candidates[0])
    final = find_final_iter(chosen)
    if final is None:
        print(
            f"WARN: no checkpoint subdir under {chosen}/checkpoints/", file=sys.stderr
        )
        return 1
    targets["sequential"] = (chosen, final)

    if not targets:
        print("FATAL: no final snapshots discovered", file=sys.stderr)
        return 1

    # Run eval_per_token_accept for each
    alpha_data = {}
    for i, (base, (run_dir, final_iter)) in enumerate(targets.items()):
        out_json = out_dir / f"{run_dir.name}__final.json"
        ok = run_eval(
            repo_root,
            args.target,
            final_iter,
            args.eval_jsonl,
            out_json,
            args.ttt_length,
            gpu=i % 8,
            port_offset=i,
        )
        if not ok or not out_json.exists():
            continue
        try:
            data = json.loads(out_json.read_text())
        except Exception:
            print(f"WARN: failed to parse {out_json}", file=sys.stderr)
            continue
        alpha_data[base] = data

    # Plot bars: alpha_k_cond_tf for the sequential final snapshot
    fig, ax = plt.subplots(figsize=(10, 5))
    K = args.ttt_length
    xs = np.arange(K + 1)
    for base, data in alpha_data.items():
        ys = data.get("alpha_k_cond_tf") or data.get("alpha_k_uncond") or []
        ys = ys[: K + 1] + [0.0] * max(0, K + 1 - len(ys))
        ax.bar(xs, ys, color="C0", label=f"Sequential final ({base})")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"α_{k}" for k in range(K + 1)])
    ax.set_ylabel("Per-step accept rate (teacher-forced, conditional)")
    ax.set_title("α_k decomposition at end-of-run snapshot")
    ax.set_ylim(0.0, 1.0)
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
