"""Copy a DFlash2 hf/ export (pytorch_model.bin + config.json) to a directory with model.safetensors, the layout the
training launcher and build_dflash2_expert_init.py read: bin_to_safetensors.py <hf dir> <new dir>."""
import shutil, sys
from pathlib import Path
import torch
from safetensors.torch import save_file
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
dst.mkdir(parents=True)
state = torch.load(src / "pytorch_model.bin", map_location="cpu", weights_only=True)
save_file({k: v.contiguous() for k, v in state.items()}, str(dst / "model.safetensors"), metadata={"format": "pt"})
shutil.copy(src / "config.json", dst / "config.json")
print(dst, len(state), "tensors")
