#!/usr/bin/env python3
"""One-command sanity checker + cleanup suggester for Aurora-demo1.

Default behavior is read-only (no deletion).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Iterable


def run(
    cmd: list[str], cwd: Path, *, check: bool = True
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=cwd, text=True, capture_output=True, check=check)


def banner(title: str) -> None:
    print(f"\n=== {title} ===")


def find_candidates(exp_dir: Path) -> list[Path]:
    patterns = [
        "**/*.bak.*",
        "vendor/aurora/examples/qwen3-4b-external-with-draft/run_patched_*.sh",
        "logs/send_requests_*",
        "**/__pycache__",
        "**/*.tmp",
    ]
    found: list[Path] = []
    for p in patterns:
        found.extend(exp_dir.glob(p))
    # de-dup while preserving stable order
    uniq = sorted(set(found))
    # Exclude __pycache__ inside vendor/ — that tree is many thousands of dirs
    # under sglang/aurora and listing every one of them buries the actually
    # actionable cleanup hints (run_patched_*.sh, send_requests_* logs).
    # vendor pycache is regenerated on import anyway.
    vendor_dir = exp_dir / "vendor"

    def _keep(p: Path) -> bool:
        if not p.exists():
            return False
        if p.name == "__pycache__":
            try:
                p.relative_to(vendor_dir)
                return False
            except ValueError:
                pass
        return True

    return [p for p in uniq if _keep(p)]


def format_rm(paths: Iterable[Path], repo_root: Path) -> list[str]:
    cmds = []
    for p in paths:
        rel = p.relative_to(repo_root)
        flag = "-rf" if p.is_dir() else "-f"
        cmds.append(f"rm {flag} '{rel}'")
    return cmds


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--repo-root",
        default=None,
        help="SpecForge repo root (default: git rev-parse --show-toplevel)",
    )
    ap.add_argument(
        "--skip-runsh-verify",
        action="store_true",
        help="Skip verify_runsh_patch.py check",
    )
    ap.add_argument(
        "--allow-network",
        action="store_true",
        help="Allow verify_runsh_patch.py to fetch upstream run.sh when local vendor copy is absent",
    )
    args = ap.parse_args()

    if args.repo_root:
        repo_root = Path(args.repo_root).resolve()
    else:
        repo_root = Path(
            run(["git", "rev-parse", "--show-toplevel"], cwd=Path.cwd()).stdout.strip()
        )
    exp_dir = repo_root / "experiments" / "Aurora-demo1"
    if not exp_dir.exists():
        print(f"FATAL: missing {exp_dir}", file=sys.stderr)
        return 2

    ok = True

    banner("1) Bash syntax check (*.sh)")
    for sh in sorted(exp_dir.glob("*.sh")):
        cp = run(["bash", "-n", str(sh)], cwd=repo_root, check=False)
        if cp.returncode == 0:
            print(f"[PASS] {sh.relative_to(repo_root)}")
        else:
            ok = False
            print(f"[FAIL] {sh.relative_to(repo_root)}")
            print(cp.stderr.strip())

    banner("2) Python compile check (tools + analysis)")
    py_files = sorted((exp_dir / "tools").glob("*.py")) + sorted(
        (exp_dir / "analysis").glob("*.py")
    )
    for py in py_files:
        cp = run(["python", "-m", "py_compile", str(py)], cwd=repo_root, check=False)
        if cp.returncode == 0:
            print(f"[PASS] {py.relative_to(repo_root)}")
        else:
            ok = False
            print(f"[FAIL] {py.relative_to(repo_root)}")
            print(cp.stderr.strip())

    if not args.skip_runsh_verify:
        banner("3) run.sh patch verifier")
        verifier = exp_dir / "tools" / "verify_runsh_patch.py"
        verify_cmd = ["python", str(verifier), "--repo-root", str(repo_root)]
        if args.allow_network:
            verify_cmd.append("--allow-network")
        cp = run(
            verify_cmd,
            cwd=repo_root,
            check=False,
        )
        if cp.returncode == 0:
            print("[PASS] verify_runsh_patch.py")
            print(cp.stdout.strip())
        else:
            ok = False
            print("[FAIL] verify_runsh_patch.py")
            print(cp.stdout.strip())
            print(cp.stderr.strip())

    banner("4) Cleanup candidates (read-only suggestion)")
    cands = find_candidates(exp_dir)
    if not cands:
        print("No obvious redundant transient files found.")
    else:
        for cmd in format_rm(cands, repo_root):
            print(cmd)

    banner("Result")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
