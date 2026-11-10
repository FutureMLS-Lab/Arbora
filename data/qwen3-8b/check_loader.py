#!/usr/bin/env python3
"""Sample check of the Qwen3-8B training-sequence construction with the actual tokenizer.

    check_loader.py --train train.jsonl --eval eval.jsonl --target Qwen/Qwen3-8B --output loader-check.json

For --n rows taken every --stride rows, the training loader (template qwen3-8b-target-trajectory-v1 of
training/aurora/torchspec) must give: prefix = the serving prefix
apply_chat_template([user], add_generation_prompt=True, enable_thinking=True), with no system turn and no <think>;
loss mask starting right after the prefix; the supervised span decoding back to the stored answer (up to the
3072-token cap). Also records how the generic 'qwen' template would have rendered the same rows, and checks that
every evaluation-file row is [user, assistant]. Exit 3 if a check fails.
"""
import argparse
import json
import sys
from pathlib import Path

MAX_LEN = 3072


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True)
    ap.add_argument("--eval", required=True, help="evaluation prompt file (JSONL)")
    ap.add_argument("--training-root", default=str(Path(__file__).resolve().parents[2] / "training" / "aurora"),
                    help="directory holding the torchspec package (default: training/aurora)")
    ap.add_argument("--target", default="Qwen/Qwen3-8B", help="tokenizer (HF id or local directory)")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--stride", type=int, default=0, help="take every --stride-th row (default: spread --n rows over the file)")
    ap.add_argument("--output", required=True)
    a = ap.parse_args()

    sys.path.insert(0, a.training_root)
    from transformers import AutoTokenizer
    from torchspec.data.target_trajectory_8b import TEMPLATE_KEY, preprocess_target_trajectory
    from torchspec.data.template import TEMPLATE_REGISTRY

    tok = AutoTokenizer.from_pretrained(a.target)
    old_tpl = TEMPLATE_REGISTRY.get("qwen")
    new_tpl = TEMPLATE_REGISTRY.get(TEMPLATE_KEY)
    if a.stride <= 0:
        with open(a.train, encoding="utf-8") as fh:
            a.stride = max(1, sum(1 for _ in fh) // a.n)
    rows = []
    with open(a.train, encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if i % a.stride == 0 and len(rows) < a.n:
                rows.append(json.loads(line))
    checks = []
    for r in rows:
        user, asst = r["conversations"]
        out = preprocess_target_trajectory(tok, [r["conversations"]], new_tpl, max_length=MAX_LEN,
                                           use_packed_loss_mask=False, include_attention_mask=False)
        ids = out["input_ids"][0][0].tolist()
        mask = out["loss_mask"][0][0].tolist()
        n_prefix = mask.index(1) if 1 in mask else len(mask)
        serving_prefix = tok.apply_chat_template([user], tokenize=False, add_generation_prompt=True,
                                                 enable_thinking=True)
        serving_ids = tok.encode(serving_prefix, add_special_tokens=False)
        body_ids = tok.encode(asst["content"], add_special_tokens=False)
        truncated = len(serving_ids) + len(body_ids) > MAX_LEN
        old_render = tok.apply_chat_template([{"role": "system", "content": old_tpl.system_prompt}, user, asst],
                                             tokenize=False, add_generation_prompt=False)
        checks.append({
            "id": r["id"],
            "prefix_equals_serving_prefix": ids[:n_prefix] == serving_ids,
            "prefix_ends_with_assistant_header": serving_prefix.endswith("<|im_start|>assistant\n"),
            "prefix_has_system": "<|im_start|>system" in serving_prefix,
            "prefix_has_think_open": "<think>" in serving_prefix,
            "mask_starts_after_prefix": n_prefix == len(serving_ids),
            "mask_all_ones_after_prefix": all(m == 1 for m in mask[n_prefix:]) and all(m == 0 for m in mask[:n_prefix]),
            "body_round_trip_equal": (tok.decode(ids[n_prefix:]) == asst["content"]) if not truncated
            else (tok.decode(ids[n_prefix:]) == tok.decode(body_ids[: MAX_LEN - len(serving_ids)])),
            "truncated_at_3072": truncated,
            "stored_starts_with_think": asst["content"].startswith("<think>"),
            "stored_think_unclosed": asst["content"].startswith("<think>") and "</think>" not in asst["content"],
            "stored_ends_with_im_end": asst["content"].endswith("<|im_end|>"),
            "old_template_inserted_empty_think_block": "<think>\n\n</think>" in old_render
            and asst["content"].count("<think>") == 1 and old_render.count("<think>") == 2,
            "old_template_added_default_system": old_render.startswith("<|im_start|>system"),
            "n_prefix": n_prefix, "n_total": len(ids),
        })
    eval_struct = {"rows": 0, "two_turn_user_assistant": 0, "other": []}
    with open(a.eval, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            eval_struct["rows"] += 1
            roles = [t.get("role") for t in r["conversations"]]
            if roles == ["user", "assistant"]:
                eval_struct["two_turn_user_assistant"] += 1
            else:
                eval_struct["other"].append({"id": r.get("id"), "roles": roles})
    flags = [k for k in checks[0] if isinstance(checks[0][k], bool)]
    summary = {k: sum(1 for c in checks if c[k]) for k in flags}
    result = {
        "tokenizer": a.target, "template_key": TEMPLATE_KEY, "train": a.train, "eval": a.eval,
        "samples": len(checks), "stride": a.stride, "summary_true_counts": summary,
        "all_prefix_equal_serving": all(c["prefix_equals_serving_prefix"] for c in checks),
        "all_mask_boundaries_correct": all(c["mask_starts_after_prefix"] and c["mask_all_ones_after_prefix"]
                                           for c in checks),
        "all_body_round_trip_equal": all(c["body_round_trip_equal"] for c in checks),
        "no_prefix_system_or_think": not any(c["prefix_has_system"] or c["prefix_has_think_open"] for c in checks),
        "eval_file_structure": eval_struct,
        "rows_detail": checks,
    }
    Path(a.output).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "rows_detail"}, ensure_ascii=False))
    ok = (result["all_prefix_equal_serving"] and result["all_mask_boundaries_correct"]
          and result["all_body_round_trip_equal"] and result["no_prefix_system_or_think"] and not eval_struct["other"])
    sys.exit(0 if ok else 3)


if __name__ == "__main__":
    main()
