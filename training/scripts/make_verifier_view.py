#!/usr/bin/env python3
"""The trainer's view of a target its transformers version does not know (GLM-5.3-Flash, model type glm5_next): a directory
with the target's safetensors index, links to its shards and a config.json holding only the text fields, with model type
llama. The speculators trainer reads embed_tokens, lm_head and the final norm through this view.

usage: make_verifier_view.py <target dir> <new view dir>
"""
import argparse
import json
import os
import shutil
from pathlib import Path

KEEP = ("vocab_size", "hidden_size", "num_hidden_layers", "rms_norm_eps", "max_position_embeddings", "eos_token_id",
        "bos_token_id", "pad_token_id")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("target", type=Path)
    ap.add_argument("view", type=Path)
    a = ap.parse_args()
    if a.view.exists():
        raise SystemExit(f"{a.view} exists")
    a.view.mkdir(parents=True)
    shutil.copy(a.target / "model.safetensors.index.json", a.view / "model.safetensors.index.json")
    for f in sorted(a.target.glob("*.safetensors")):
        os.symlink(f.resolve(), a.view / f.name)
    c = json.loads((a.target / "config.json").read_text())
    t = c.get("text_config", c)
    keep = {k: t[k] for k in KEEP if k in t}
    keep.update(model_type="llama", architectures=c.get("architectures"))
    (a.view / "config.json").write_text(json.dumps(keep, indent=1) + "\n")
    print(f"view of {a.target} in {a.view}")


if __name__ == "__main__":
    main()
