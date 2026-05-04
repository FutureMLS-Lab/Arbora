#!/usr/bin/env python3
"""Read-only tracker for Aurora sequential SLURM jobs.

Prints current state and an explicit NEXT STEP block so experiment推进 is clear.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path


def run(cmd: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=cwd, text=True, capture_output=True, check=False)


def repo_root_from_git() -> Path:
    out = subprocess.check_output(
        ["git", "rev-parse", "--show-toplevel"], text=True
    ).strip()
    return Path(out)


def read_squeue_state(job_id: str) -> tuple[str | None, str]:
    if shutil.which("squeue") is None:
        return None, "squeue not found in PATH"
    cp = run(
        [
            "squeue",
            "-j",
            job_id,
            "-h",
            "-o",
            "%T|%M|%R",
        ],
        cwd=Path.cwd(),
    )
    if cp.returncode != 0:
        return None, cp.stderr.strip()
    line = cp.stdout.strip()
    if not line:
        return None, ""
    state = line.split("|", 1)[0].strip()
    return state, line


def read_sacct_state(job_id: str) -> str:
    if shutil.which("sacct") is None:
        return "sacct not found in PATH"
    cp = run(
        [
            "sacct",
            "-j",
            job_id,
            "--format=JobID,State,Elapsed,ExitCode",
            "-n",
            "-P",
        ],
        cwd=Path.cwd(),
    )
    if cp.returncode != 0:
        return ""
    return cp.stdout.strip()


def load_run_meta(repo_root: Path, job_id: str) -> dict:
    pattern = (
        repo_root
        / "experiments"
        / "Aurora-demo1"
        / "results"
        / f"sequential_smoke_seed42_{job_id}"
        / "run_meta.json"
    )
    if pattern.exists():
        try:
            return json.loads(pattern.read_text())
        except Exception:
            return {}
    return {}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("job_id", help="SLURM job id, e.g. 81450")
    ap.add_argument("--repo-root", default=None)
    args = ap.parse_args()

    repo_root = (
        Path(args.repo_root).resolve() if args.repo_root else repo_root_from_git()
    )
    state, squeue_line = read_squeue_state(args.job_id)

    print(f"job_id: {args.job_id}")
    if squeue_line:
        print(f"squeue: {squeue_line}")
    sacct_line = read_sacct_state(args.job_id)
    if sacct_line:
        print("sacct:")
        print(sacct_line)

    meta = load_run_meta(repo_root, args.job_id)
    if meta:
        print(
            f"run_meta: {repo_root}/experiments/Aurora-demo1/results/sequential_smoke_seed42_{args.job_id}/run_meta.json"
        )

    log_path = (
        repo_root
        / "experiments"
        / "Aurora-demo1"
        / "logs"
        / f"aurora_sequential_{args.job_id}.log"
    )

    print("\nNEXT_STEP:")
    if state == "RUNNING":
        print(f"1) 持续监控主日志: tail -f {log_path}")
        print("2) 每 5-10 分钟确认没有 callback/sglang timeout")
        print("3) 等作业结束后，立即执行下面的完成判据命令")
        print(
            "4) 完成判据: RUN_DIR=$(ls -td experiments/Aurora-demo1/results/sequential_smoke_seed42_* | head -1); "
            "CKPT_ROOT=$(echo \"$RUN_DIR\" | sed 's|/results/|/checkpoints/|'); "
            'find "$CKPT_ROOT/checkpoints" -mindepth 1 -maxdepth 2 -name config.json | wc -l; '
            'wc -l "$RUN_DIR/traffic_timeline.csv"'
        )
    elif state is None:
        print("1) squeue 已无该 job，先看 sacct 最终状态（COMPLETED/FAILED/TIMEOUT）")
        print(f"2) 查看日志末尾: tail -n 120 {log_path}")
        print("3) 若 FAILED 且含 callback timeout，重提 smoke：")
        print(
            "   sbatch --export=ALL,AURORA_CALLBACK_MAX_WAIT=2400,AURORA_SGLANG_MAX_WAIT=1200 "
            "--cpus-per-task=72 --mem=1200G experiments/Aurora-demo1/run_aurora_sequential.sh smoke 42"
        )
    else:
        print("1) 当前非 RUNNING，请先用 sacct 判定最终状态")
        print(f"2) 查看日志: tail -n 120 {log_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
