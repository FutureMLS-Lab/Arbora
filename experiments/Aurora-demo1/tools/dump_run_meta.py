#!/usr/bin/env python3
"""Dump run_meta.json with all reproducibility-relevant fields.

Captured at sbatch start time; everything that could drift between runs.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path


def cmd(args: list[str], cwd: Path | None = None) -> str:
    try:
        return subprocess.check_output(
            args, cwd=cwd, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return ""


def pip_version(pkg: str) -> str:
    out = cmd(["pip", "show", pkg])
    for line in out.splitlines():
        if line.startswith("Version:"):
            return line.split(":", 1)[1].strip()
    return ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--init-draft", type=Path, required=True)
    ap.add_argument("--traffic-jsonl", type=Path, required=True)
    ap.add_argument("--eval-jsonl", type=Path, required=True)
    ap.add_argument("--aurora-vendor", type=Path, required=True)
    ap.add_argument("--specforge-root", type=Path, required=True)
    ap.add_argument(
        "--spec-config",
        type=int,
        nargs=4,
        required=True,
        help="(BS, num_steps, topk, num_draft_tokens)",
    )
    ap.add_argument(
        "--sglang-log",
        type=Path,
        default=None,
        help="Path to SGLang per-request log (level=2). parse_sglang_log "
        "reads this for the live AL trace.",
    )
    ap.add_argument(
        "--extra",
        action="append",
        default=[],
        help="Free-form 'key=value' entries appended to meta JSON. May repeat.",
    )
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)

    meta = {
        "run_name": args.run_name,
        "seed": args.seed,
        "spec_config": args.spec_config,
        "run_start_unix": int(time.time()),
        "hostname": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
        "slurm_nodelist": os.environ.get("SLURM_JOB_NODELIST", ""),
        "init_draft_path": str(args.init_draft),
        "init_draft_resolved": (
            str(args.init_draft.resolve()) if args.init_draft.exists() else ""
        ),
        "traffic_jsonl": str(args.traffic_jsonl),
        "eval_jsonl": str(args.eval_jsonl),
        "git_commit_specforge": cmd(
            ["git", "rev-parse", "HEAD"], cwd=args.specforge_root
        ),
        "git_branch_specforge": cmd(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=args.specforge_root
        ),
        "git_commit_aurora": cmd(["git", "rev-parse", "HEAD"], cwd=args.aurora_vendor),
        "git_branch_aurora": cmd(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=args.aurora_vendor
        ),
        "python_version": sys.version,
        "torch_version": pip_version("torch"),
        "sglang_version": pip_version("sglang"),
        "transformers_version": pip_version("transformers"),
        "flash_attn_version": pip_version("flash-attn"),
        "ray_version": pip_version("ray"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "sglang_port": os.environ.get("SGLANG_PORT", ""),
        "callback_port": os.environ.get("CALLBACK_PORT", ""),
        "mooncake_grpc_port": os.environ.get("MOONCAKE_GRPC_PORT", ""),
        "ray_port": os.environ.get("RAY_PORT", ""),
        "train_gpus": os.environ.get("TRAIN_GPUS", ""),
        "sglang_gpus": os.environ.get("SGLANG_GPUS", ""),
        "sglang_tp_size": os.environ.get("SGLANG_TP_SIZE", ""),
    }

    # Dump merged Aurora YAML if we can find the example dir
    yaml_path = (
        args.aurora_vendor / "examples" / "qwen3-4b-external-with-draft" / "config.yaml"
    )
    if yaml_path.exists():
        meta["aurora_config_yaml"] = yaml_path.read_text()

    # SGLang per-request log path (read by parse_sglang_log.py downstream)
    if args.sglang_log:
        meta["sglang_log_path"] = str(args.sglang_log)

    # Free-form extras (e.g., traffic_sequence=...)
    for pair in args.extra:
        if "=" not in pair:
            continue
        k, v = pair.split("=", 1)
        meta[k.strip()] = v.strip()

    args.out.write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"Wrote {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
