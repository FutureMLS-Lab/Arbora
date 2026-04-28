#!/usr/bin/env python3
"""Portable verifier for Aurora run.sh patch logic.

This avoids hardcoded paths like /workspace/SpecForge-1 and can run directly
from a login node checkout (e.g. /data/home/.../SpecForge).
"""

from __future__ import annotations

import argparse
import subprocess
import tempfile
import urllib.request
from pathlib import Path


UPSTREAM_RUNSH = (
    "https://raw.githubusercontent.com/togethercomputer/aurora/main/"
    "examples/qwen3-4b-external-with-draft/run.sh"
)


def detect_repo_root() -> Path:
    out = subprocess.check_output(
        ["git", "rev-parse", "--show-toplevel"], text=True
    ).strip()
    return Path(out)


def load_runsh_text(runsh_path: str | None) -> str:
    if runsh_path:
        return Path(runsh_path).read_text()
    return urllib.request.urlopen(UPSTREAM_RUNSH, timeout=20).read().decode()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--repo-root",
        default=None,
        help="SpecForge repo root (default: git rev-parse --show-toplevel)",
    )
    ap.add_argument(
        "--runsh-path",
        default=None,
        help="Local vendor run.sh to test (default: fetch upstream from GitHub)",
    )
    args = ap.parse_args()

    repo_root = Path(args.repo_root) if args.repo_root else detect_repo_root()
    core = repo_root / "experiments/Aurora-demo1/_run_aurora_core.sh"
    if not core.exists():
        raise SystemExit(f"missing core script: {core}")

    runsh = load_runsh_text(args.runsh_path)
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "run.sh"
        dst = Path(td) / "run_patched.sh"
        src.write_text(runsh)
        cmd = f"source '{core}'; _patch_aurora_runsh '{src}' '{dst}'"
        proc = subprocess.run(
            ["bash", "-lc", cmd],
            cwd=repo_root,
            text=True,
            capture_output=True,
        )
        if proc.returncode != 0:
            print(proc.stdout)
            print(proc.stderr)
            raise SystemExit(proc.returncode)

        patched = dst.read_text()
        checks = {
            'MAX_WAIT="${AURORA_CALLBACK_MAX_WAIT:-1800}"': 1,
            'MAX_WAIT="${AURORA_SGLANG_MAX_WAIT:-900}"': 1,
            'LOCAL_IP="${LOCAL_IP:-$(hostname -I)}"': 1,
            "--log-requests-level 2": 1,
        }
        for marker, min_count in checks.items():
            count = patched.count(marker)
            if count < min_count:
                raise SystemExit(f"missing marker: {marker} (count={count})")

        print("verify_runsh_patch: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
