"""Assemble a serving file from a released serving file and newly trained tensors: <out>/config.json is the released
serving file's config, <out>/model.safetensors its tensors with every tensor the new run trained or exported put in
(cast to the released file's dtype) and the candidate_selector tensors taken from the new path scorer.
usage: assemble_serving.py <released serving dir> <new hf dir or ''> <new path-scorer hf dir> <out dir>
  Arbora w/o experts: released dir = a drafter-with-path-scorer serving file, new hf dir = ''   (frozen released drafter)
  Arbora:             released dir = an experts-with-path-scorer serving file, new hf dir = the new experts export"""
import shutil, sys
from pathlib import Path
import torch
from safetensors.torch import load_file, save_file

def load(d):
    d = Path(d)
    if (d / "model.safetensors").exists():
        return load_file(str(d / "model.safetensors"))
    return torch.load(d / "pytorch_model.bin", map_location="cpu", weights_only=True)

paper, new, scorer, out = sys.argv[1:5]
base = load(paper)
replaced = 0
if new:
    for k, v in load(new).items():
        if k not in base:
            sys.exit(f"{k} of the new export is not in {paper}")
        if v.shape != base[k].shape:
            sys.exit(f"{k}: shape {tuple(v.shape)} vs {tuple(base[k].shape)}")
        base[k] = v.to(base[k].dtype); replaced += 1
sel = {k: v for k, v in load(scorer).items() if k.startswith("candidate_selector.")}
if len(sel) != 3:
    sys.exit(f"expected 3 candidate_selector tensors in {scorer}, found {sorted(sel)}")
for k, v in sel.items():
    base[k] = v.to(base[k].dtype)
Path(out).mkdir(parents=True)
save_file({k: v.contiguous() for k, v in base.items()}, str(Path(out) / "model.safetensors"), metadata={"format": "pt"})
shutil.copy(Path(paper) / "config.json", Path(out) / "config.json")
print(out, len(base), "tensors;", replaced, "from the new export; selector from", scorer)
