"""
Frozen 5×5 cross-domain eval for `RoutedLlamaForCausalLMEagle3`.

Loads a Stage-3 checkpoint, runs the draft model on each of the 5 eval
domains, computes mean accept-length (AL) per (eval-domain) cell, writes a
CSV and a single-line `summary.txt`.

Note: this is a thin AL proxy — for each input we draft a sequence and count
contiguous next-token-argmax matches against the target's greedy next tokens.
That is sufficient to (a) prove the routed pipeline runs end-to-end, and
(b) surface a per-domain signal the user can compare to a B1 baseline. It is
not the SGLang-served accept-length used in Aurora — those numbers come from
a serving stack we don't spin up here.
"""

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


DOMAIN_NAMES = ["math", "code", "commonsense", "finance", "chat"]


def _import_specforge():
    import sys

    repo_root = Path(__file__).resolve().parent.parent
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from specforge.modeling.draft.llama3_eagle import RoutedLlamaForCausalLMEagle3
    return RoutedLlamaForCausalLMEagle3


def _read_jsonl(p: Path) -> List[dict]:
    rows = []
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _format_conv(tokenizer, convs: List[dict]) -> str:
    return tokenizer.apply_chat_template(
        convs, tokenize=False, add_generation_prompt=False
    )


def _aux_layers(num_layers: int):
    return 1, num_layers // 2, num_layers - 4


@torch.no_grad()
def _draft_logits(target, draft, input_ids, attn_mask, device, dtype):
    out = target(
        input_ids=input_ids,
        attention_mask=attn_mask,
        output_hidden_states=True,
        use_cache=False,
    )
    L = target.config.num_hidden_layers
    lo, mi, hi = _aux_layers(L)
    hs_3H = torch.cat(
        (out.hidden_states[lo], out.hidden_states[mi], out.hidden_states[hi]), dim=-1
    ).to(dtype)
    draft_out = draft(
        input_ids=input_ids,
        hidden_states=hs_3H,
        attention_mask=attn_mask,
    )
    return draft_out["logits"], out.logits, draft_out["router_logits"]


def _accept_length_cell(target, draft, rows, tokenizer, device, dtype, max_len, max_samples):
    """For each sample, compute the longest prefix run of matching argmax
    between draft.logits and target.logits over the non-pad positions.
    Returns mean AL across samples in this cell.
    """
    if max_samples is not None:
        rows = rows[:max_samples]
    als = []
    router_hits = []
    for row in rows:
        text = _format_conv(tokenizer, row["conversations"])
        enc = tokenizer(
            text, max_length=max_len, padding="max_length", truncation=True,
            return_tensors="pt",
        )
        ids = enc["input_ids"].to(device)
        mask = enc["attention_mask"].to(device)
        draft_logits, target_logits, router_logits = _draft_logits(
            target, draft, ids, mask, device, dtype
        )
        d_pred = draft_logits.argmax(-1)[0]
        t_pred = target_logits.argmax(-1)[0]
        # clamp the target's full-vocab argmax into the draft's vocab range
        t_pred_clamped = t_pred.clamp_max(draft.draft_vocab_size - 1)
        # AL = longest prefix-from-position-0 with matching tokens, restricted to
        # the non-pad region. Bounded by S so a perfect tiny seq gives the seq len.
        active = mask[0].bool()
        last = int(active.sum().item())
        run = 0
        for i in range(last):
            if int(d_pred[i].item()) == int(t_pred_clamped[i].item()):
                run += 1
            else:
                break
        als.append(run)
        # Router top-1 accuracy if the sample carries domain_id
        if isinstance(row.get("domain_id"), int):
            router_hits.append(
                1.0 if int(router_logits.argmax(-1)[0].item()) == int(row["domain_id"]) else 0.0
            )
    mean_al = sum(als) / max(1, len(als))
    mean_router_acc = (sum(router_hits) / len(router_hits)) if router_hits else None
    return mean_al, mean_router_acc, len(als)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-model-path", required=True)
    ap.add_argument("--draft-model-config", required=True)
    ap.add_argument("--draft-ckpt", required=True)
    ap.add_argument("--eval-dir", required=True,
                    help="Dir with per-domain jsonls: math.jsonl code.jsonl … chat.jsonl")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--max-samples-per-domain", type=int, default=32)
    ap.add_argument("--num-domains", type=int, default=5)
    ap.add_argument("--attention-backend", default="sdpa")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(args.target_model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    target = AutoModelForCausalLM.from_pretrained(
        args.target_model_path, torch_dtype=dtype
    ).to(device).eval()
    for p in target.parameters():
        p.requires_grad = False

    RoutedLlamaForCausalLMEagle3 = _import_specforge()
    config = AutoConfig.from_pretrained(args.draft_model_config)
    config.num_domains = args.num_domains
    draft = RoutedLlamaForCausalLMEagle3(config, attention_backend=args.attention_backend)
    state = torch.load(args.draft_ckpt, map_location=device, weights_only=False)
    draft.load_state_dict(state["model"], strict=False)
    draft = draft.to(dtype=dtype, device=device).eval()
    for p in draft.parameters():
        p.requires_grad = False
    draft.set_training_stage(3)  # routed forward path for inference

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows_per_domain: Dict[str, List[dict]] = {}
    for d in DOMAIN_NAMES:
        p = Path(args.eval_dir) / f"{d}.jsonl"
        rows_per_domain[d] = _read_jsonl(p) if p.exists() else []

    per_domain_al: Dict[str, float] = {}
    per_domain_router_acc: Dict[str, float] = {}
    per_domain_n: Dict[str, int] = {}

    csv_path = out_dir / "results.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["eval_domain", "n_samples", "mean_AL", "router_top1_acc"])
        for d in DOMAIN_NAMES:
            rows = rows_per_domain[d]
            if not rows:
                writer.writerow([d, 0, "", ""])
                per_domain_al[d] = float("nan")
                per_domain_router_acc[d] = float("nan")
                per_domain_n[d] = 0
                continue
            mean_al, router_acc, n = _accept_length_cell(
                target, draft, rows, tokenizer, device, dtype,
                args.max_length, args.max_samples_per_domain,
            )
            per_domain_al[d] = mean_al
            per_domain_router_acc[d] = router_acc if router_acc is not None else float("nan")
            per_domain_n[d] = n
            writer.writerow(
                [d, n, f"{mean_al:.4f}", "" if router_acc is None else f"{router_acc:.4f}"]
            )

    overall = [v for v in per_domain_al.values() if not (isinstance(v, float) and v != v)]
    overall_al = sum(overall) / max(1, len(overall))

    summary_lines = [
        "Routed-EAGLE3 Stage-3 frozen-eval summary",
        f"checkpoint: {args.draft_ckpt}",
        f"eval_dir:   {args.eval_dir}",
        "",
        "Per-domain mean accept length (AL):",
    ]
    for d in DOMAIN_NAMES:
        n = per_domain_n[d]
        al = per_domain_al[d]
        racc = per_domain_router_acc[d]
        al_s = f"{al:.4f}" if al == al else "n/a"
        racc_s = f"{racc:.4f}" if racc == racc else "n/a"
        summary_lines.append(f"  {d:<11s}  n={n:>4d}  AL={al_s}  router_top1={racc_s}")
    summary_lines.append("")
    summary_lines.append(f"Overall mean AL across domains: {overall_al:.4f}")
    summary_path = out_dir / "summary.txt"
    summary_path.write_text("\n".join(summary_lines) + "\n")
    print("\n".join(summary_lines))
    print(f"\n[wrote] {csv_path}")
    print(f"[wrote] {summary_path}")


if __name__ == "__main__":
    main()
