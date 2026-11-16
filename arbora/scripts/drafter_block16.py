"""A copy of a DFlash2 drafter directory whose config says block size 16: model.safetensors is linked, config.json is
rewritten. Released drafters were trained with 8 positions per block; Arbora drafts 16 positions with the same weights,
and the trainer requires training.dflash_block_size to equal the drafter config's block size.
usage: drafter_block16.py <drafter dir> <out dir>"""
import json
import os
import sys

src, dst = os.path.realpath(sys.argv[1]), sys.argv[2]
os.makedirs(dst, exist_ok=True)
cfg = json.load(open(os.path.join(src, "config.json")))
old = cfg["dflash_config"]["block_size"]
cfg["dflash_config"]["block_size"] = 16
json.dump(cfg, open(os.path.join(dst, "config.json"), "w"), indent=2)
link = os.path.join(dst, "model.safetensors")
if not os.path.lexists(link):
    os.symlink(os.path.join(src, "model.safetensors"), link)
print(f"block size {old} -> 16: {dst}")
