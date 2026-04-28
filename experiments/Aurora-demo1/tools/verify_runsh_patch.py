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


def load_runsh_text(repo_root: Path, runsh_path: str | None) -> tuple[str, str]:
    if runsh_path:
        path = Path(runsh_path)
        return path.read_text(), str(path)

    local_vendor = (
        repo_root
        / "experiments/Aurora-demo1/vendor/aurora/examples/qwen3-4b-external-with-draft/run.sh"
    )
    if local_vendor.exists():
        return local_vendor.read_text(), str(local_vendor)

    raise FileNotFoundError(
        "local vendor run.sh not found. Provide --runsh-path explicitly or pass "
        "--allow-network to fetch upstream."
    )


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
        help=(
            "run.sh path to test (default: use local vendor run.sh when present, "
            "otherwise require --allow-network to fetch upstream from GitHub)"
        ),
    )
    ap.add_argument(
        "--allow-network",
        action="store_true",
        help="Allow fallback fetch from upstream GitHub when local vendor run.sh is absent",
    )
    args = ap.parse_args()

    repo_root = Path(args.repo_root) if args.repo_root else detect_repo_root()
    core = repo_root / "experiments/Aurora-demo1/_run_aurora_core.sh"
    if not core.exists():
        raise SystemExit(f"missing core script: {core}")

    try:
        runsh, runsh_src = load_runsh_text(repo_root, args.runsh_path)
    except FileNotFoundError as exc:
        if not args.allow_network:
            raise SystemExit(f"verify_runsh_patch: {exc}")
        runsh = urllib.request.urlopen(UPSTREAM_RUNSH, timeout=20).read().decode()
        runsh_src = UPSTREAM_RUNSH
    print(f"verify_runsh_patch: using run.sh source -> {runsh_src}")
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
