#!/usr/bin/env python3
"""Build the patched SGLang packages used for serving.

Each stack is a pinned upstream SGLang source plus an ordered list of patches from serving/patches/. The result is
<build>/serving/<stack>/sglang, which the launch scripts put first on PYTHONPATH (the installed SGLang in the
environment provides the dependencies and compiled kernels).

  python serving/build_serving.py --list
  python serving/build_serving.py train-target d2-chain d2-tree d2-arbora-experts minimax
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PATCHES = HERE / "patches"
SGLANG_GIT = "https://github.com/sgl-project/sglang.git"
SGLANG_WHEEL = "0.5.12.post1"

WHEEL = ("wheel", SGLANG_WHEEL)

MAIN_F58 = "f5866545186f27a8a01c1a083e8c32809b5506f3"
MAIN_03A = "03aba9e6479788470750b884333f20cc270e06f6"
F58 = ("git", MAIN_F58)
A03 = ("git", MAIN_03A)

# stack -> (upstream, patches in order, what it serves)
STACKS = {
    "train-target": (WHEEL, ["sglang-0.5.12.post1-train-target"],
                     "target server that feeds hidden states to the Qwen3-8B trainer (also a plain target server)"),
    "qwen3-8b": (WHEEL, ["sglang-0.5.12.post1-qwen3-8b"],
                 "Qwen3-8B with the DFlash drafter (model qwen3-8b-dflash of methods.sh) and the target-only server of the data scripts"),
    "d2-chain": (F58, ["f5866545-base"], "target alone and DFlash2 (drafter + its path selector, one chain)"),
    "d2-tree": (F58, ["f5866545-base", "f5866545-tree"],
                "DFlash2 + DDTree, and a DFlash2 drafter whose selector is the path scorer (tree verification)"),
    "d2-arbora-experts": (F58, ["f5866545-base", "f5866545-experts"],
                          "Arbora: DFlash2 drafter with Arbora experts and the path scorer (tree verification)"),
    "d2-chain-samp": (F58, ["f5866545-base", "f5866545-chain-sampling"], "d2-chain with target sampling (T=1)"),
    "d2-tree-samp": (F58, ["f5866545-base", "f5866545-tree", "f5866545-tree-sampling"], "d2-tree with target sampling"),
    "d2-arbora-experts-samp": (F58, ["f5866545-base", "f5866545-experts", "f5866545-experts-sampling"],
                               "d2-arbora-experts with target sampling"),
    "d2-arbora-experts-nsweep": (F58, ["f5866545-base", "f5866545-experts", "f5866545-experts-nsweep"],
                                 "d2-arbora-experts with more than 16 tokens verified per step"),
    "d2-chain-online": (F58, ["f5866545-base", "f5866545-online"],
                        "d2-chain plus the in-place reload of online learning (load_format arbora_online)"),
    "d2-arbora-experts-online": (F58, ["f5866545-base", "f5866545-experts", "f5866545-online"],
                                 "d2-arbora-experts plus the in-place reload of online learning"),
    "d2-tree-swa": (F58, ["f5866545-base", "f5866545-tree-swa"],
                    "d2-tree for targets with sliding-window layers (Muse-Glimmer-30B)"),
    "d2-gemma": (F58, ["f5866545-base", "f5866545-gemma"], "Gemma-4-31B-it: target alone and DFlash2"),
    "d2-gemma-tree": (F58, ["f5866545-base", "f5866545-gemma", "f5866545-gemma-tree"],
                      "Gemma-4-31B-it: DFlash2 + DDTree, and its drafter with the path scorer (tree verification)"),
    "d2-gemma-experts": (F58, ["f5866545-base", "f5866545-experts", "f5866545-gemma-experts"],
                         "Gemma-4-31B-it: Arbora (Arbora experts and the path scorer, tree verification)"),
    "minimax": (A03, ["03aba9e-glm", "03aba9e-minimax"],
                "MiniMax-M3.1-Flash: target alone, DFlash2, Arbora w/o experts, Arbora"),
    "minimax-samp": (A03, ["03aba9e-glm", "03aba9e-minimax", "03aba9e-minimax-sampling"],
                     "minimax with target sampling (T=1)"),
    "glm": (A03, ["03aba9e-glm", "03aba9e-glm-experts"],
            "GLM-5.3-Flash: target alone, DFlash2, Arbora w/o experts, Arbora"),
    "glm-samp": (A03, ["03aba9e-glm", "03aba9e-glm-experts", "03aba9e-glm-experts-sampling"],
                 "glm with target sampling (T=1)"),
    "ngram": (A03, [], "n-gram reference, with the target alone and DFlash2 (released drafter) in the same runtime: "
                       "upstream SGLang without patches"),
}


# pip must not apply a site-wide constraint file (e.g. PIP_CONSTRAINT in NVIDIA containers pins torch, which breaks the
# isolated build of the sglang sources); only the sglang/ package files are taken from these installs
PIP_ENV = dict(os.environ, PIP_CONSTRAINT="", PIP_BUILD_CONSTRAINT="", SGLANG_BUILD_RUST_EXTS="none")


def fetch_upstream(kind: str, ref: str, cache: Path) -> Path:
    """Return a directory holding the pristine upstream sglang/ package (cached)."""
    dest = cache / f"sglang-{ref[:12]}"
    if (dest / "sglang").is_dir():
        return dest
    with tempfile.TemporaryDirectory(prefix="sglang-src-") as tmp:
        tmp = Path(tmp)
        if kind == "wheel":
            subprocess.run(
                [sys.executable, "-m", "pip", "download", f"sglang=={ref}", "--no-deps", "--only-binary=:all:",
                 "--python-version", "3.12", "--implementation", "cp", "--abi", "cp312",
                 "--platform", "manylinux_2_34_x86_64", "-d", str(tmp)],
                check=True, env=PIP_ENV)
            wheel = next(tmp.glob("sglang-*.whl"))
            with zipfile.ZipFile(wheel) as zf:
                members = [m for m in zf.namelist() if m.startswith("sglang/")]
                zf.extractall(tmp / "x", members)
            src = tmp / "x" / "sglang"
        else:
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--target", str(tmp / "x"),
                 f"sglang @ git+{SGLANG_GIT}@{ref}#subdirectory=python"],
                check=True, env=PIP_ENV)
            src = tmp / "x" / "sglang"
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, dest / "sglang", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    return dest


def build(stack: str, out: Path, cache: Path) -> Path:
    (kind, ref), patches, _ = STACKS[stack]
    target = out / stack
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    shutil.copytree(fetch_upstream(kind, ref, cache) / "sglang", target / "sglang")
    for name in patches:
        with open(PATCHES / f"{name}.patch") as f:
            subprocess.run(["patch", "-s", "-p1", "--no-backup-if-mismatch", "-d", str(target)], stdin=f, check=True)
    print(f"built {target} ({' + '.join(patches) or 'upstream'})")
    return target


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stacks", nargs="*", help="stack names (see --list)")
    ap.add_argument("--all", action="store_true", help="build every stack")
    ap.add_argument("--list", action="store_true", help="list the stacks")
    ap.add_argument("--build-dir", default=os.environ.get("ARBORA_BUILD", str(HERE.parent.parent / "build")),
                    help="output root; stacks go to <build-dir>/serving/<stack> (default: $ARBORA_BUILD or ./build)")
    args = ap.parse_args()
    if args.list or not (args.stacks or args.all):
        for name, ((kind, ref), patches, desc) in STACKS.items():
            print(f"{name:25s} sglang {ref[:12]:12s} + {', '.join(patches) or '(no patches)'}\n{'':25s} {desc}")
        return
    root = Path(args.build_dir).resolve()
    names = list(STACKS) if args.all else args.stacks
    for n in names:
        if n not in STACKS:
            sys.exit(f"unknown stack {n!r}; see --list")
    for n in names:
        build(n, root / "serving", root / "upstream")


if __name__ == "__main__":
    main()
