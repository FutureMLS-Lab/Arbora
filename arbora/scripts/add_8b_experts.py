#!/usr/bin/env python3
"""Add random experts to a Qwen3-8B expert init so that every layer has --experts experts. Every tensor of --src is
kept unchanged. New experts: gate/up N(0, 0.02), down N(0, 1e-3), in the dtype and shape of expert 0; new router rows
N(0, std of the existing rows), bias 0. Draw order: layers in sorted order, then gate, up, down, then experts.

usage: add_8b_experts.py --src <init dir> --dst <new dir> [--experts 8] [--seed 2]
"""
import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--experts", type=int, default=8)
    ap.add_argument("--seed", type=int, default=2)
    a = ap.parse_args()

    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    if a.dst.exists():
        raise SystemExit(f"{a.dst} exists")
    state = {}
    with safe_open(str(a.src / "model.safetensors"), "pt") as f:
        for n in f.keys():
            state[n] = f.get_tensor(n)
    K = len({int(n.split(".specialists.")[1].split(".")[0]) for n in state if ".specialists." in n})
    assert a.experts > K, (a.experts, K)
    g = torch.Generator().manual_seed(a.seed)
    out = dict(state)
    layers = sorted({n.split(".specialists.")[0] for n in state if ".specialists." in n})
    for pre in layers:
        for proj in ("gate_proj", "up_proj", "down_proj"):
            ref = state[f"{pre}.specialists.0.{proj}.weight"]
            std = 0.02 if proj != "down_proj" else 1e-3
            assert abs(ref.float().std().item() - std) / std < 0.05, (pre, proj, ref.float().std().item())
            for e in range(K, a.experts):
                out[f"{pre}.specialists.{e}.{proj}.weight"] = (torch.randn(ref.shape, generator=g) * std).to(ref.dtype)
        for n in [n for n in state if n.startswith(pre + ".") and ".token_router." in n]:
            t = state[n]
            assert t.shape[0] == K, (n, t.shape)
            if t.ndim == 2:
                new = torch.randn((a.experts - K, t.shape[1]), generator=g) * t.float().std().item()
            else:
                new = torch.zeros(a.experts - K)
            out[n] = torch.cat([t, new.to(t.dtype)])
    a.dst.mkdir(parents=True)
    save_file({k: v.contiguous() for k, v in out.items()}, str(a.dst / "model.safetensors"), metadata={"format": "pt"})
    cfg = json.loads((a.src / "config.json").read_text())
    for key in ("num_experts", "num_specialists"):
        if key in cfg:
            cfg[key] = a.experts
    (a.dst / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    print(f"{a.dst}: {len(out)} tensors; {len(layers)} layers; {K} -> {a.experts} experts")


if __name__ == "__main__":
    main()
