#!/usr/bin/env python3
"""Initial weights of the wide-MLP control: the trained Qwen3-8B drafter unchanged + per layer one extra MLP of width
--width (config key extra_mlp_intermediate_size), drawn like the Arbora experts: gate/up N(0, 0.02), down N(0, 1e-3), from
one torch.Generator seeded with --seed, layers in sorted order. Width 12,288 has as many parameters as 8 experts of width
1,536.

usage: build_8b_wide_mlp_init.py --src <drafter hf dir> --dst <new dir> [--width 12288] [--seed 4]
"""
import argparse
import json
import shutil
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--src", type=Path, required=True, help="drafter export dir (model.safetensors, config.json)")
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--width", type=int, default=12288)
    ap.add_argument("--seed", type=int, default=4)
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
    cfg = json.loads((a.src / "config.json").read_text())
    hidden = int(cfg["hidden_size"])
    layers = sorted({int(n.split(".")[1]) for n in state if n.startswith("layers.") and ".mlp." in n})
    dtype = state[f"layers.{layers[0]}.mlp.gate_proj.weight"].dtype
    g = torch.Generator().manual_seed(a.seed)
    for i in layers:
        p = f"layers.{i}.extra_mlp."
        state[p + "gate_proj.weight"] = (torch.randn(a.width, hidden, generator=g) * 0.02).to(dtype)
        state[p + "up_proj.weight"] = (torch.randn(a.width, hidden, generator=g) * 0.02).to(dtype)
        state[p + "down_proj.weight"] = (torch.randn(hidden, a.width, generator=g) * 0.001).to(dtype)
    cfg["extra_mlp_intermediate_size"] = a.width
    a.dst.mkdir(parents=True)
    for x in a.src.iterdir():
        if x.name not in ("model.safetensors", "config.json") and x.is_file():
            shutil.copy2(x, a.dst / x.name)
    save_file(state, str(a.dst / "model.safetensors"), metadata={"format": "pt"})
    (a.dst / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    print(f"{a.dst}: layers {layers}, extra width {a.width}, {len(state)} tensors")


if __name__ == "__main__":
    main()
