#!/usr/bin/env python3
"""Make a copy of the Aurora/TorchSpec training tree with the multi-turn template qwen3-8b-target-trajectory-mt-v1
used by the SWE configs: copies training/aurora to --out, adds target_trajectory_8b_mt.py and extends the preprocess
dispatch in torchspec/data/dataset.py and the template registry. Rows with [user, assistant] are handled exactly as
qwen3-8b-target-trajectory-v1. Pass --out as AURORA_SRC to train_8b_aurora.sh.

usage: add_multiturn_template.py --out <new tree dir> [--src training/aurora]
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MODULE = "torchspec/data/target_trajectory_8b_mt.py"

V1_DISPATCH = (
    '    if chat_template_name == "qwen3-8b-target-trajectory-v1":\n'
    "        from torchspec.data.target_trajectory_8b import preprocess_target_trajectory\n"
    '        _worker_state["preprocess"] = preprocess_target_trajectory\n'
)
MT_DISPATCH = (
    '    elif chat_template_name == "qwen3-8b-target-trajectory-mt-v1":\n'
    "        from torchspec.data.target_trajectory_8b_mt import preprocess_target_trajectory_mt\n"
    '        _worker_state["preprocess"] = preprocess_target_trajectory_mt\n'
)
V1_TEMPLATE = """TEMPLATE_REGISTRY.register(
    name="qwen3-8b-target-trajectory-v1",
    template=ChatTemplate(
        assistant_header="<|im_start|>assistant\\n",
        user_header="<|im_start|>user\\n",
        system_prompt=None,
        end_of_turn_token="<|im_end|>\\n",
    ),
)
"""
MT_TEMPLATE = V1_TEMPLATE.replace("qwen3-8b-target-trajectory-v1", "qwen3-8b-target-trajectory-mt-v1")


def patch(text: str, anchor: str, addition: str, what: str) -> str:
    if addition in text:
        return text
    if text.count(anchor) != 1:
        sys.exit(f"[fail] {what}: anchor missing or not unique")
    return text.replace(anchor, anchor + addition, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--src", type=Path, default=ROOT / "training/aurora")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        sys.exit(f"{a.out} exists")
    shutil.copytree(a.src, a.out, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    tree = a.out
    dataset, template = tree / "torchspec/data/dataset.py", tree / "torchspec/data/template.py"
    dataset.write_text(patch(dataset.read_text(), V1_DISPATCH, MT_DISPATCH, "dataset.py"))
    template.write_text(patch(template.read_text(), V1_TEMPLATE, "\n" + MT_TEMPLATE, "template.py"))
    (tree / MODULE).write_text((HERE / "target_trajectory_8b_mt.py").read_text())
    print(f"[ok] {tree}: qwen3-8b-target-trajectory-mt-v1")


if __name__ == "__main__":
    main()
