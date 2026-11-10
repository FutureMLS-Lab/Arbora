#!/usr/bin/env python3
"""Import a z-lab DFlash2 drafter (top-level Qwen3 fields + nested dflash_config) into the speculators checkpoint
layout the trainer warm-starts from. Tensor names are the same in both layouts; config.json is rewritten with the
given block size (16 here; no tensor depends on it), and the target's embed_tokens and lm_head are written into the
drafter file (the z-lab file has neither; the trainer would otherwise start from zero embeddings).

usage: import_zlab_dflash2.py <z-lab drafter dir> <out dir> --target <target model dir> [--block-size 16] [--layer-offset N]
  e.g. z-lab/Qwen3.8-27B-DFlash2 with target Qwen/Qwen3.8-27B; the incoai drafters of GLM-5.3-Flash and MiniMax-M3.1-Flash
  have the same layout (--layer-offset 1)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TLC_KEYS = ("attention_bias", "attention_dropout", "bos_token_id", "eos_token_id", "head_dim",
            "hidden_act", "hidden_size", "initializer_range", "intermediate_size", "layer_types",
            "max_position_embeddings", "max_window_layers", "model_type", "num_attention_heads",
            "num_hidden_layers", "num_key_value_heads", "pad_token_id", "rms_norm_eps",
            "rope_parameters", "rope_theta", "sliding_window", "tie_word_embeddings", "use_cache",
            "use_sliding_window", "vocab_size")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("zlab")
    ap.add_argument("out")
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--target", required=True, help="target model dir: written into speculators_config.verifier.name_or_path")
    ap.add_argument("--layer-offset", type=int, default=None,
                    help="aux id = z-lab target_layer_id + offset. Default: +1 for hybrid targets (qwen3_5 / qwen3_next: "
                         "SGLang captures the input of the marked layer, i.e. HF hidden_states[id+1]; speculators slot k = "
                         "HF hidden_states[k]), 0 for plain Qwen3.")
    a = ap.parse_args()
    target_cfg = json.loads((Path(a.target) / "config.json").read_text())
    tmt = str((target_cfg.get("text_config") or target_cfg).get("model_type", ""))
    offset = a.layer_offset if a.layer_offset is not None else (1 if tmt in {"qwen3_5_text", "qwen3_5", "qwen3_next", "qwen3_5_moe_text"} else 0)
    src, out = Path(a.zlab), Path(a.out)
    z = json.loads((src / "config.json").read_text())
    d = z.get("dflash_config")
    if not isinstance(d, dict):
        print(f"[fail] {src}/config.json has no dflash_config; not a z-lab DFlash2 drafter")
        return 2
    tlc = {k: z[k] for k in TLC_KEYS if k in z}
    tlc.setdefault("model_type", "qwen3")
    tlc["tie_word_embeddings"] = False
    cfg = {
        "architectures": z.get("architectures", ["DFlash2DraftModel"]),
        "speculators_model_type": "dflash2",
        "speculators_version": "import-zlab",
        "transformer_layer_config": tlc,
        "aux_hidden_state_layer_ids": [int(x) + offset for x in d["target_layer_ids"]],
        "_zlab_target_layer_ids": list(d["target_layer_ids"]),
        "_aux_layer_offset": offset,
        "block_size": int(a.block_size),
        "conv_group_size": int(d["conv_group_size"]),
        "conv_kernel_size": int(d["conv_kernel_size"]),
        "selector_rank": int(d["selector_rank"]),
        "selector_top_k": int(d["selector_top_k"]),
        "mask_token_id": int(d["mask_token_id"]),
        "draft_vocab_size": int(tlc["vocab_size"]),
        "target_hidden_size": None,
        "sample_from_anchor": False,
        "sliding_window_non_causal": bool(z.get("use_sliding_window", True)) and not bool(z.get("is_causal", False)),
        "tie_word_embeddings": False,
        "dtype": z.get("dtype", "bfloat16"),
        # Required: speculators fills embed_tokens / lm_head / verifier_lm_head / verifier_norm from
        # speculators_config.verifier.name_or_path; without it every training target is uniform.
        "speculators_config": {
            "algorithm": "dflash2",
            "default_proposal_method": "greedy",
            "proposal_methods": [{"accept_tolerance": 0.0, "proposal_type": "greedy",
                                  "speculative_tokens": int(a.block_size) - 1, "verifier_accept_k": 1}],
            "verifier": {"architectures": target_cfg.get("architectures", []),
                         "name_or_path": str(a.target)},
        },
        "_imported_from": str(src),
        "_zlab_block_size": int(d["block_size"]),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    # Write the target's embed_tokens / lm_head into the drafter file: under from_pretrained a missing
    # embed_tokens would load as zeros.
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    idx = json.loads((Path(a.target) / "model.safetensors.index.json").read_text())["weight_map"]
    def take(suffix):
        key = next(k for k in idx if k == suffix or k.endswith(suffix))
        with safe_open(str(Path(a.target) / idx[key]), "pt") as f:
            return f.get_tensor(key).to(torch.bfloat16).contiguous()
    tensors = {}
    with safe_open(str(src / "model.safetensors"), "pt") as f:
        for k in f.keys():
            tensors[k] = f.get_tensor(k).contiguous()
    tensors["embed_tokens.weight"] = take("embed_tokens.weight")
    tensors["lm_head.weight"] = take("lm_head.weight")
    save_file(tensors, str(out / "model.safetensors"), metadata={"format": "pt"})
    n = len(tensors)
    print(f"[ok] {src.name} -> {out}: layers={tlc['num_hidden_layers']} hidden={tlc['hidden_size']} "
          f"vocab={tlc['vocab_size']} aux_layers={cfg['aux_hidden_state_layer_ids']} (z-lab {cfg['_zlab_target_layer_ids']} offset {offset}) "
          f"block {cfg['_zlab_block_size']} -> {cfg['block_size']} conv={cfg['conv_kernel_size']}x{cfg['conv_group_size']} "
          f"selector={cfg['selector_rank']}/{cfg['selector_top_k']} mask={cfg['mask_token_id']} tensors written={n} (incl. verifier embed_tokens + lm_head)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
