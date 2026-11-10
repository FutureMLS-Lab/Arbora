#!/usr/bin/env python3
"""Widen the random experts of a Qwen3-8B expert init to --width hidden units. Every other tensor of --src is kept
unchanged, and each expert keeps its first hidden units; the new units are drawn from the same distribution (gate/up
N(0, 0.02), down N(0, 1e-3)), in sorted tensor-name order from one torch.Generator seeded with --seed.

usage: widen_8b_experts.py --src <init dir> --dst <new dir> --width 3072 [--seed 3]
"""
import argparse
import json
import shutil
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--width", type=int, required=True, help="expert hidden units after widening (3,072 = 1/4)")
    ap.add_argument("--seed", type=int, default=3)
    a = ap.parse_args()

    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    if a.dst.exists():
        raise SystemExit(f"{a.dst} exists")
    g = torch.Generator().manual_seed(a.seed)
    state = {}
    with safe_open(str(a.src / "model.safetensors"), "pt") as f:
        for n in sorted(f.keys()):
            t = f.get_tensor(n)
            if ".specialists." in n:
                if n.endswith("down_proj.weight"):
                    w = t.shape[1]
                    extra = (torch.randn(t.shape[0], a.width - w, generator=g) * 1e-3).to(t.dtype)
                    t = torch.cat([t, extra], 1)
                else:
                    w = t.shape[0]
                    extra = (torch.randn(a.width - w, t.shape[1], generator=g) * 0.02).to(t.dtype)
                    t = torch.cat([t, extra], 0)
                assert a.width > w, (n, w)
            state[n] = t.contiguous()
    a.dst.mkdir(parents=True)
    for x in a.src.iterdir():
        if x.name not in ("model.safetensors", "config.json") and x.is_file():
            shutil.copy2(x, a.dst / x.name)
    cfg = json.loads((a.src / "config.json").read_text())
    if "specialist_intermediate_size" in cfg:
        cfg["specialist_intermediate_size"] = a.width
    (a.dst / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    save_file(state, str(a.dst / "model.safetensors"), metadata={"format": "pt"})
    print(f"{a.dst}: {len(state)} tensors, experts widened to {a.width}")


if __name__ == "__main__":
    main()
