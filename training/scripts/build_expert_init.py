#!/usr/bin/env python3
"""Initial weights of the Arbora experts: a DFlash2 drafter (speculators layout) with K random expert MLPs per layer, one
eighth of the drafter's MLP width in the paper. Every drafter tensor is copied unchanged (layers.N.mlp.* renamed to
layers.N.shared_expert.*, a historical key name). Experts: gate/up N(0, 0.02) (generator seed 1), down N(0, 1e-3)
(seed 3), in the drafter dtype; the token_router weight N(0, 0.0015625) (seed 4), bias 0 (frozen in training; it never
chooses an expert, training/README.md). config.json is the drafter config with the historical type name (dflash2_exd)
and keys.

usage: build_expert_init.py --src <drafter checkpoint dir> --dst <new dir> --width <expert width> --experts 8
  Qwen3.8-27B: --width 2176   GLM-5.3-Flash, MiniMax-M3.1-Flash: --width 1536
"""
import argparse
import json
import re
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True, help="drafter dir with *.safetensors and config.json")
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--width", type=int, required=True, help="expert hidden units (1/8 of the drafter MLP in the paper)")
    ap.add_argument("--experts", type=int, default=8)
    a = ap.parse_args()

    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    if a.dst.exists():
        raise SystemExit(f"{a.dst} exists")
    mlp_re = re.compile(r"^layers\.(\d+)\.mlp\.(gate_proj|up_proj|down_proj)\.weight$")
    state = {}
    for f in sorted(a.src.glob("*.safetensors")):
        with safe_open(str(f), "pt") as h:
            for k in h.keys():
                state[k] = h.get_tensor(k)
    layers = sorted({int(m.group(1)) for k in state if (m := mlp_re.match(k))})
    assert layers, "no layers.N.mlp.* tensors in the source"
    dtype = state[f"layers.{layers[0]}.mlp.gate_proj.weight"].dtype
    rand = torch.Generator().manual_seed(1)
    down = torch.Generator().manual_seed(3)
    router = torch.Generator().manual_seed(4)
    out = {}
    for k, t in state.items():
        out[k.replace(".mlp.", ".shared_expert.") if mlp_re.match(k) else k] = t
    for layer in layers:
        hidden, full = state[f"layers.{layer}.mlp.down_proj.weight"].shape
        assert a.width <= full, (a.width, full)
        for e in range(a.experts):
            for proj in ("gate_proj", "up_proj"):
                out[f"layers.{layer}.specialists.{e}.{proj}.weight"] = (
                    torch.randn(a.width, hidden, generator=rand) * 0.02).to(dtype)
            out[f"layers.{layer}.specialists.{e}.down_proj.weight"] = (
                torch.randn(hidden, a.width, generator=down) * 1e-3).to(dtype)
        out[f"layers.{layer}.token_router.weight"] = torch.randn(a.experts, hidden, generator=router) * 0.0015625
        out[f"layers.{layer}.token_router.bias"] = torch.zeros(a.experts)
    a.dst.mkdir(parents=True)
    save_file(out, str(a.dst / "model.safetensors"), metadata={"format": "pt"})
    cfg = json.loads((a.src / "config.json").read_text())
    cfg.update(speculators_model_type="dflash2_exd", architectures=["DFlash2ExDDraftModel"], num_specialists=a.experts,
               specialist_top_k=2, specialist_top_k_tau=0.9, specialist_gate_mode="confidence", router_reads_shared=False,
               router_init_std=0.0015625, specialist_intermediate_size=a.width,
               specialist_init={"mode": "random", "gate_up_std": 0.02, "down_std": 1e-3, "seed": 1})
    (a.dst / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    print(f"{a.dst}: {len(out)} tensors; {len(layers)} layers; {a.experts} experts of width {a.width}")


if __name__ == "__main__":
    main()
