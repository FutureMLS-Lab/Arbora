#!/usr/bin/env python3
"""Export a speculators DFlash2 (or dflash2_exd Arbora experts) checkpoint into the config layout SGLang's DFlash
draft loader reads (the z-lab layout). Used for our Qwen3.8-27B checkpoints and for released drafters in the
speculators format (RedHatAI/Qwen3-8B-speculator.dflash2, RedHatAI/gemma-4-31B-it-speculator.dflash2).

usage: export_d2_for_sglang.py <speculators drafter dir> <out dir> --target <local target model dir>

speculators writes transformer_layer_config (nested Qwen3 fields) and flat aux_hidden_state_layer_ids, block_size,
conv_* and selector_*. SGLang's parse_dflash_draft_config reads the model fields at the top level and the DFlash fields
from a nested dflash_config; fed the speculators file as is it would build a draft without the convolution, without
the selector and with default target layers. Tensor names are the same in both layouts, so model.safetensors is
symlinked. Expert keys (num_specialists, specialist_*, router_*; historical names) are copied to the top level, where the
serving model reads them.

speculators aux ids are HF hidden_states indices (index 0 = the embedding, k = the input of layer k), while SGLang's
target_layer_ids k captures the output of layer k = hidden_states[k + 1], so 1 is subtracted from every id (a config
key "_aux_layer_offset" overrides the offset).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

DFLASH_KEYS = ("block_size", "conv_group_size", "conv_kernel_size", "mask_token_id",
               "selector_rank", "selector_top_k")
EXPERT_KEYS = ("num_specialists", "specialist_top_k", "specialist_top_k_tau",
               "specialist_gate_mode", "router_reads_shared", "router_init_std",
               "specialist_conditioning", "specialist_intermediate_size")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt", help="speculators checkpoint dir (config.json + model.safetensors)")
    ap.add_argument("out", help="output dir")
    ap.add_argument("--target", required=True, help="local target model dir (num_hidden_layers, vocab)")
    a = ap.parse_args()
    src, out = Path(a.ckpt), Path(a.out)
    spec = json.loads((src / "config.json").read_text())
    tlc = spec.get("transformer_layer_config")
    if not isinstance(tlc, dict):
        print(f"[fail] {src}/config.json has no transformer_layer_config; not a speculators checkpoint")
        return 2
    target = json.loads((Path(a.target) / "config.json").read_text())
    layer_ids = spec.get("aux_hidden_state_layer_ids")
    if not layer_ids:
        print("[fail] aux_hidden_state_layer_ids missing")
        return 2
    missing = [k for k in DFLASH_KEYS if k not in spec]
    if missing:
        print(f"[fail] speculators config lacks {missing}")
        return 2

    cfg = dict(tlc)  # model fields at top level (hidden_size, num_hidden_layers, ...)
    cfg["architectures"] = spec["architectures"]
    cfg["dtype"] = spec.get("dtype", "bfloat16")
    cfg["is_causal"] = False
    cfg["tie_word_embeddings"] = False
    ttxt = target.get("text_config") or target          # multimodal targets wrap the text config
    cfg["num_target_layers"] = int(ttxt["num_hidden_layers"])
    cfg["vocab_size"] = int(tlc.get("vocab_size") or ttxt["vocab_size"])
    cfg["dflash_config"] = {k: spec[k] for k in DFLASH_KEYS}
    if spec.get("selector_state", "none") != "none":
        cfg["dflash_config"]["selector_state"] = spec["selector_state"]
    offset = spec.get("_aux_layer_offset")
    if offset is None:
        offset = 1
    cfg["dflash_config"]["target_layer_ids"] = [int(x) - int(offset) for x in layer_ids]
    cfg["_aux_layer_offset"] = int(offset)
    for k in EXPERT_KEYS:
        if k in spec:
            cfg[k] = spec[k]
    cfg["speculators_model_type"] = spec.get("speculators_model_type")

    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=1) + "\n")
    link = out / "model.safetensors"
    real = (src / "model.safetensors").resolve()
    if not real.is_file():
        print(f"[fail] {real} missing")
        return 2
    if link.is_symlink() or link.exists():
        link.unlink()
    os.symlink(real, link)
    print(f"[ok] exported {src.name} -> {out}: arch={cfg['architectures']} "
          f"target_layer_ids={layer_ids} block={spec['block_size']} conv={spec['conv_kernel_size']}x{spec['conv_group_size']} "
          f"selector={spec['selector_rank']}/{spec['selector_top_k']} num_target_layers={cfg['num_target_layers']} "
          f"experts={[k for k in EXPERT_KEYS if k in cfg]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
