#!/usr/bin/env python3
"""Initial weights of Arbora experts on a DFlash2 drafter, in the layout this framework trains from.

The drafter is a DFlash2 checkpoint in the SGLang layout (a released one such as z-lab/Qwen3.8-27B-DFlash2,
incoai/GLM-5.3-Flash-DFlash2, incoai/MiniMax-M3.1-Flash-DFlash2, or the hf/ export of a DFlash2 run here). Every drafter
tensor is copied unchanged, layers.N.mlp.* renamed to layers.N.shared_expert.* (the frozen MLP; historical key name).
Experts: gate/up N(0, 0.02) (generator seed 1), down N(0, 1e-3) (seed 3); token_router weight N(0, 0.0015625) (seed 4),
bias 0 (frozen; it never chooses an expert). The same initialization as the paper's Qwen3.8-27B, GLM-5.3-Flash and
MiniMax-M3.1-Flash experts.

config.json is the drafter's config with the expert keys added and the block size set (--block-size; the released
drafters are block 8, the paper serves 16). Use the output directory as both model.draft_model_config
(<out>/config.json) and model.initial_draft_model_path (<out>) of arbora/configs/qwen3-8b-dflash2-arbora-experts.yaml.

usage: build_dflash2_expert_init.py --src <drafter dir> --dst <new dir> --width <expert width> [--experts 8] [--block-size 16]
  Qwen3.8-27B: --width 2176   GLM-5.3-Flash, MiniMax-M3.1-Flash: --width 1536   (one eighth of the drafter MLP)
"""
import argparse
import json
import re
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True, help="DFlash2 drafter dir with *.safetensors and config.json")
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--width", type=int, required=True, help="expert hidden units")
    ap.add_argument("--experts", type=int, default=8)
    ap.add_argument("--block-size", type=int, default=16)
    a = ap.parse_args()
    if a.dst.exists():
        raise SystemExit(f"{a.dst} exists")

    mlp_re = re.compile(r"^(?:model\.)?layers\.(\d+)\.mlp\.(gate_proj|up_proj|down_proj)\.weight$")
    state = {}
    for f in sorted(a.src.glob("*.safetensors")):
        with safe_open(str(f), "pt") as h:
            for k in h.keys():
                state[k] = h.get_tensor(k)
    if not state and (a.src / "pytorch_model.bin").exists():   # hf/ export of a DFlash2 run here
        state = torch.load(a.src / "pytorch_model.bin", map_location="cpu", weights_only=True)
    layers = sorted({int(m.group(1)) for k in state if (m := mlp_re.match(k))})
    if not layers:
        raise SystemExit(f"no layers.N.mlp.* tensors in {a.src}")
    prefix = "model." if any(k.startswith("model.layers.") for k in state) else ""
    dtype = state[f"{prefix}layers.{layers[0]}.mlp.gate_proj.weight"].dtype
    rand = torch.Generator().manual_seed(1)
    down = torch.Generator().manual_seed(3)
    router = torch.Generator().manual_seed(4)
    out = {}
    for k, t in state.items():
        out[k.replace(".mlp.", ".shared_expert.") if mlp_re.match(k) else k] = t
    for layer in layers:
        hidden, full = state[f"{prefix}layers.{layer}.mlp.down_proj.weight"].shape
        if a.width > full:
            raise SystemExit(f"--width {a.width} exceeds the drafter MLP width {full}")
        for e in range(a.experts):
            for proj in ("gate_proj", "up_proj"):
                out[f"{prefix}layers.{layer}.specialists.{e}.{proj}.weight"] = (
                    torch.randn(a.width, hidden, generator=rand) * 0.02).to(dtype)
            out[f"{prefix}layers.{layer}.specialists.{e}.down_proj.weight"] = (
                torch.randn(hidden, a.width, generator=down) * 1e-3).to(dtype)
        out[f"{prefix}layers.{layer}.token_router.weight"] = torch.randn(a.experts, hidden, generator=router) * 0.0015625
        out[f"{prefix}layers.{layer}.token_router.bias"] = torch.zeros(a.experts)
    a.dst.mkdir(parents=True)
    save_file(out, str(a.dst / "model.safetensors"), metadata={"format": "pt"})

    cfg = json.loads((a.src / "config.json").read_text())
    cfg["architectures"] = ["DFlash2DraftModel"]
    nested = dict(cfg.get("dflash_config") or {})
    nested["block_size"] = a.block_size
    cfg["dflash_config"] = nested
    cfg.update(
        num_domains=1, token_moe=True, token_moe_shared=True, num_experts=a.experts, num_specialists=a.experts,
        specialist_full_width=True, specialist_intermediate_size=a.width, router_top_k=1, router_init_std=0.0015625,
        router_reads_shared=False, specialist_gate_mode="confidence", specialist_top_k=2, specialist_top_k_tau=0.9,
        specialist_dispatch="grouped",
    )
    (a.dst / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    print(f"{a.dst}: {len(out)} tensors; {len(layers)} layers; {a.experts} experts of width {a.width}; "
          f"block size {a.block_size}")


if __name__ == "__main__":
    main()
