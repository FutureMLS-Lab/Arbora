#!/usr/bin/env python3
"""Merge the trained SWE expert (qwen3-8b-swe-expert.yaml) into a plain drafter for serving.
Every layer's MLP becomes [shared MLP | specialist 0], intermediate_size 12,288 + 3,072 = 15,360:
  mlp.gate_proj = cat(shared_expert.gate_proj, specialists.0.gate_proj)   rows
  mlp.up_proj   = cat(shared_expert.up_proj,   specialists.0.up_proj)     rows
  mlp.down_proj = cat(shared_expert.down_proj, specialists.0.down_proj)   columns
so mlp(x) = shared(x) + specialist_0(x), which is the trained model's output (depth routing sends every token to
specialist 0 at weight 1). specialists.1 (never selected) and the router are dropped. The tensor names must equal those
of the drafter export given as config source; config.json is that export's config with intermediate_size 15,360.
The merged drafter serves SWE requests; other requests use the unchanged drafter.

usage: merge_swe_expert.py <expert run hf dir> <drafter hf dir (config and tensor names)> <out hf dir>
"""
import argparse
import json
import struct
from pathlib import Path


def merge(sd):
    import torch

    out = {k: v for k, v in sd.items() if not any(s in k for s in (".specialists.", ".token_router.", ".shared_expert."))}
    for i in sorted({int(k.split(".")[1]) for k in sd if k.startswith("layers.")}):
        p = f"layers.{i}."
        for n, dim in (("gate_proj", 0), ("up_proj", 0), ("down_proj", 1)):
            out[f"{p}mlp.{n}.weight"] = torch.cat([sd[f"{p}shared_expert.{n}.weight"], sd[f"{p}specialists.0.{n}.weight"]], dim).contiguous()
    return out


def names(hf):
    with open(hf / "model.safetensors", "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return {k for k in json.loads(f.read(n)) if k != "__metadata__"}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("src", type=Path, help="hf export of the qwen3-8b-swe-expert run")
    ap.add_argument("dense", type=Path, help="hf export of the drafter the expert was trained on")
    ap.add_argument("dst", type=Path)
    a = ap.parse_args()
    from safetensors.torch import load_file, save_file

    src, dense, dst = a.src, a.dense, a.dst
    if dst.exists():
        raise SystemExit(f"{dst} exists")
    out = merge(load_file(str(src / "model.safetensors")))
    want = names(dense)
    if set(out) != want:
        raise SystemExit(f"tensor names differ from {dense}: extra {sorted(set(out) - want)[:4]}, missing {sorted(want - set(out))[:4]}")
    width = out["layers.0.mlp.gate_proj.weight"].shape[0]
    cfg = json.load(open(dense / "config.json"))
    cfg["intermediate_size"] = width
    tmp = dst.with_name(dst.name + ".partial")
    tmp.mkdir(parents=True)
    save_file(out, str(tmp / "model.safetensors"), metadata={"format": "pt"})
    json.dump(cfg, open(tmp / "config.json", "w"), indent=2)
    tmp.rename(dst)
    print(f"{dst}: {len(out)} tensors, intermediate_size {width}, "
          f"layers.0.mlp.down_proj {tuple(out['layers.0.mlp.down_proj.weight'].shape)}")


if __name__ == "__main__":
    main()
