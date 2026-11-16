"""Full serving directory = the start checkpoint v0 of an online run with a later snapshot's tensors put in (experts /
model / shared / selector .safetensors of online_trainer.save_snapshot). For the check that a server which loaded the snapshot
in place decodes like a server started from these weights.   usage: merge_snapshot.py <v0 dir> <snapshot dir> <out dir>"""
import os, shutil, sys
from safetensors.torch import load_file, save_file
v0, snap, out = sys.argv[1:4]
base = load_file(os.path.join(v0, "model.safetensors"))
n = 0
for f in ("model", "shared", "experts", "selector"):
    p = os.path.join(snap, f + ".safetensors")
    if not os.path.exists(p):
        continue
    for k, v in load_file(p).items():
        assert k in base and base[k].shape == v.shape, (f, k)
        base[k] = v.to(base[k].dtype); n += 1
os.makedirs(out)
save_file({k: v.contiguous() for k, v in base.items()}, os.path.join(out, "model.safetensors"), metadata={"format": "pt"})
for f in ("config.json", "export_manifest.json"):
    if os.path.exists(os.path.join(v0, f)):
        shutil.copy(os.path.join(v0, f), os.path.join(out, f))
print("merged", n, "tensors into", out)
