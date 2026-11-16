#!/usr/bin/env python3
"""Write the three candidate_selector tensors of a DFlash2 hf/ export (Aurora path-scorer or DFlash2 run) to one
safetensors file, the path-scorer / selector file the serving code loads next to the drafter.

usage: extract_selector.py <run>/checkpoints/iter_NNNNNNN/hf <out.safetensors>
"""
import sys

from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

if len(sys.argv) != 3:
    sys.exit(__doc__)
path = Path(sys.argv[1])
if (path / "model.safetensors").exists():
    tensors = load_file(str(path / "model.safetensors"))
else:   # an hf/ export of a DFlash2 run here (upstream TorchSpec writes pytorch_model.bin)
    tensors = torch.load(path / "pytorch_model.bin", map_location="cpu", weights_only=True)
selector = {k: v.contiguous() for k, v in tensors.items() if k.startswith("candidate_selector.")}
expected = {"candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook",
            "candidate_selector.hidden_projection.weight"}
if set(selector) != expected:
    sys.exit(f"expected {sorted(expected)}, found {sorted(selector)}")
save_file(selector, sys.argv[2])
print(f"{sys.argv[2]}: " + ", ".join(f"{k} {tuple(v.shape)} {v.dtype}" for k, v in sorted(selector.items())))
