#!/usr/bin/env python3
"""Narrow the random experts of a Qwen3-8B expert init: keep the first --width hidden units of every expert
(gate/up rows, down columns) and, with --experts N, only experts 0..N-1 and router rows 0..N-1. Every kept value is
copied unchanged, so a narrow expert is a random init of the same distribution.

usage: slice_8b_experts.py --src <init dir> --dst <new dir> --width 1536 [--experts N]
"""
import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--width", type=int, required=True, help="expert hidden units kept (1,536 = 1/8, 3,072 = 1/4)")
    ap.add_argument("--experts", type=int, default=None, help="keep only experts 0..N-1 and router rows 0..N-1")
    a = ap.parse_args()

    from safetensors import safe_open
    from safetensors.torch import save_file

    if a.dst.exists():
        raise SystemExit(f"{a.dst} exists")
    out = {}
    with safe_open(str(a.src / "model.safetensors"), "pt") as f:
        for n in f.keys():
            t = f.get_tensor(n)
            if a.experts is not None and ".specialists." in n and int(n.split(".specialists.")[1].split(".")[0]) >= a.experts:
                continue
            if a.experts is not None and ".token_router." in n:
                t = t[: a.experts]
            if ".specialists." in n:
                if n.endswith(("gate_proj.weight", "up_proj.weight")):
                    assert a.width <= t.shape[0], (n, t.shape)
                    t = t[: a.width]
                else:
                    assert n.endswith("down_proj.weight") and a.width <= t.shape[1], (n, t.shape)
                    t = t[:, : a.width]
            out[n] = t.contiguous()
    a.dst.mkdir(parents=True)
    save_file(out, str(a.dst / "model.safetensors"), metadata={"format": "pt"})
    cfg = json.loads((a.src / "config.json").read_text())
    cfg["specialist_intermediate_size"] = a.width
    if a.experts is not None:
        cfg.update(num_experts=a.experts, num_specialists=a.experts)
    (a.dst / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    print(f"{a.dst}: {len(out)} tensors, experts of width {a.width}, experts kept: {a.experts or 'all'}")


if __name__ == "__main__":
    main()
