#!/usr/bin/env python3
"""Add K random full-width expert MLPs and a token router to every layer of a trained Qwen3-8B DFlash drafter.

Output tensors:
  every drafter tensor unchanged; layers.L.mlp.*  ->  layers.L.shared_expert.*
  layers.L.specialists.k.{gate,up}_proj.weight  ~ N(0, 0.02)       drafter dtype, shape of the drafter MLP
  layers.L.specialists.k.down_proj.weight       ~ N(0, 1e-3)       drafter dtype
  layers.L.token_router.weight (K, hidden)      ~ N(0, 0.0015625)  float32;  layers.L.token_router.bias = 0
Random tensors are drawn from one torch.Generator seeded with --seed, in sorted tensor-name order.
This is the first step of build_8b_expert_init.sh; slice_8b_experts.py and add_8b_experts.py follow.

usage: build_8b_random_expert_init.py --drafter <drafter hf dir> --out <new dir> [--experts 4] [--seed 1]
"""
import argparse
import json
from pathlib import Path

INIT_STD, DOWN_STD, ROUTER_STD = 0.02, 1e-3, 0.0015625


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--drafter", type=Path, required=True, help="drafter export dir (model.safetensors, config.json)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--experts", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()

    import torch
    from safetensors.torch import load_file, save_file

    if a.out.exists():
        raise SystemExit(f"{a.out} exists")
    dense = load_file(str(a.drafter / "model.safetensors"))
    shared = {k.replace(".mlp.", ".shared_expert."): v for k, v in dense.items()}
    layers = sorted({int(k.split(".")[1]) for k in dense if k.startswith("layers.")})
    mlp = {(L, p): dense[f"layers.{L}.mlp.{p}.weight"] for L in layers for p in ("gate_proj", "up_proj", "down_proj")}
    hidden = mlp[(layers[0], "down_proj")].shape[0]

    names = set(shared)
    for L in layers:
        for k in range(a.experts):
            names |= {f"layers.{L}.specialists.{k}.{p}.weight" for p in ("gate_proj", "up_proj", "down_proj")}
        names |= {f"layers.{L}.token_router.weight", f"layers.{L}.token_router.bias"}

    gen = torch.Generator(device="cpu")
    gen.manual_seed(a.seed)
    out = {}
    for n in sorted(names):
        if n in shared:
            out[n] = shared[n]
        elif ".specialists." in n:
            L, proj = int(n.split(".")[1]), n.split(".")[4]
            ref = mlp[(L, proj)]
            std = DOWN_STD if proj == "down_proj" else INIT_STD
            out[n] = (torch.randn(ref.shape, generator=gen, dtype=torch.float32) * std).to(ref.dtype)
        elif n.endswith("token_router.weight"):
            out[n] = torch.randn(a.experts, hidden, generator=gen, dtype=torch.float32) * ROUTER_STD
        else:
            out[n] = torch.zeros(a.experts, dtype=torch.float32)

    a.out.mkdir(parents=True)
    save_file({k: v.contiguous() for k, v in out.items()}, str(a.out / "model.safetensors"), metadata={"format": "pt"})
    cfg = json.loads((a.drafter / "config.json").read_text())
    cfg.update(num_experts=a.experts, num_specialists=a.experts,
               specialist_intermediate_size=int(mlp[(layers[0], "gate_proj")].shape[0]))
    (a.out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    print(f"{a.out}: {len(out)} tensors, {len(layers)} layers, {a.experts} random experts per layer (seed {a.seed})")


if __name__ == "__main__":
    main()
