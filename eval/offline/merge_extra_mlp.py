#!/usr/bin/env python3
"""Merge the extra MLP of a wide-MLP drafter export into the drafter's MLP (CPU).

mlp(x) + extra_mlp(x) = down([g; g'] x ...) with the gate/up rows stacked and the down columns side by side, so the
result is a plain DFlash drafter checkpoint with intermediate_size = I + W that compare_drafts.py loads as is. Used for
the "one MLP of width 12,288" row of Table 11 (Appendix C.3, Arbora Experts).
usage: merge_extra_mlp.py <hf dir> <out dir>
"""
import argparse
import json
import shutil
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", help="exported drafter dir with extra_mlp_intermediate_size in config.json")
    ap.add_argument("dst", help="output dir (must not exist)")
    a = ap.parse_args()
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    src, dst = Path(a.src), Path(a.dst)
    assert not dst.exists(), dst
    cfg = json.loads((src / "config.json").read_text())
    W = int(cfg.pop("extra_mlp_intermediate_size"))
    state = {}
    with safe_open(str(src / "model.safetensors"), "pt") as f:
        for n in f.keys():
            state[n] = f.get_tensor(n)
    layers = sorted({int(n.split(".")[1]) for n in state if ".extra_mlp." in n})
    for i in layers:
        m, e = f"layers.{i}.mlp.", f"layers.{i}.extra_mlp."
        for k in ("gate_proj", "up_proj"):
            state[m + k + ".weight"] = torch.cat([state[m + k + ".weight"], state.pop(e + k + ".weight")], 0)
        state[m + "down_proj.weight"] = torch.cat([state[m + "down_proj.weight"], state.pop(e + "down_proj.weight")], 1)
    assert not any(".extra_mlp." in n for n in state)
    cfg["intermediate_size"] = int(cfg["intermediate_size"]) + W
    dst.mkdir(parents=True)
    for x in src.iterdir():
        if x.name not in ("model.safetensors", "config.json") and x.is_file():
            shutil.copy2(x, dst / x.name)
    save_file(state, str(dst / "model.safetensors"), metadata={"format": "pt"})
    (dst / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    print(f"merged {len(layers)} layers: intermediate_size {cfg['intermediate_size']} -> {dst}")


if __name__ == "__main__":
    main()
