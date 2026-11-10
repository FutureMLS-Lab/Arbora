#!/usr/bin/env python3
"""Random start of the from-scratch Qwen3-8B drafter: the tensor names, shapes and dtypes of the z-lab Qwen3-8B DFlash
block-16 drafter, every Linear weight N(0, 0.02) (float32 draws, in sorted tensor-name order from one torch.Generator
seeded with --seed, cast to the drafter's dtype) and every RMSNorm weight 1. config.json is copied. Embeddings and the
output head are not stored: the trainer loads and freezes them from the target.

usage: build_8b_scratch_init.py --ref <z-lab Qwen3-8B-DFlash-b16 dir> --out <new dir> [--seed 5]
"""
import argparse
import shutil
from pathlib import Path

INIT_STD = 0.02


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ref", type=Path, required=True, help="the released drafter dir (model.safetensors, config.json)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=5)
    a = ap.parse_args()

    import torch
    from safetensors.torch import load_file, save_file

    if a.out.exists():
        raise SystemExit(f"{a.out} exists")
    ref = load_file(str(a.ref / "model.safetensors"))
    gen = torch.Generator(device="cpu")
    gen.manual_seed(a.seed)
    out = {}
    for k in sorted(ref):
        v = ref[k]
        if k.endswith("norm.weight"):
            out[k] = torch.ones(v.shape, dtype=v.dtype)
        else:
            assert k.endswith(".weight") and v.dim() == 2, k
            out[k] = (torch.randn(v.shape, generator=gen, dtype=torch.float32) * INIT_STD).to(v.dtype)
    a.out.mkdir(parents=True)
    save_file(out, str(a.out / "model.safetensors"), metadata={"format": "pt"})
    shutil.copy(a.ref / "config.json", a.out / "config.json")
    print(f"{a.out}: {len(out)} tensors")


if __name__ == "__main__":
    main()
