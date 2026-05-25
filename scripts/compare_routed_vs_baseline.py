"""
Side-by-side eval comparing the routed-MLP EAGLE3 draft to the standard
LlamaForCausalLMEagle3 baseline. Loads both checkpoints, runs each on the
same 5 per-domain eval jsonls, and writes a single comparison summary.

Per-cell metric = mean accept-length: longest contiguous prefix run where
draft.argmax(-1)[i] == target.argmax(-1)[i] (clamped to draft vocab), over
the non-pad positions of each sequence. This is the same metric used by
bench_routed.py.

Output:
  <output-dir>/comparison.csv    — rows: eval_domain; cols: routed_AL, baseline_AL, delta
  <output-dir>/summary.txt       — human-readable per-domain + overall delta
"""

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

DOMAINS = ["math", "code", "commonsense", "finance", "chat"]


def _import_specforge():
    import sys
    repo_root = Path(__file__).resolve().parent.parent
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from specforge.modeling.draft.llama3_eagle import (
        LlamaForCausalLMEagle3, RoutedLlamaForCausalLMEagle3,
    )
    return LlamaForCausalLMEagle3, RoutedLlamaForCausalLMEagle3


def _read_jsonl(p: Path) -> List[dict]:
    out = []
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(json.loads(line))
    return out


def _format_conv(tokenizer, convs):
    return tokenizer.apply_chat_template(convs, tokenize=False, add_generation_prompt=False)


def _aux_layers(num_layers: int):
    return 1, num_layers // 2, num_layers - 4


@torch.no_grad()
def _target_aux_and_logits(target, input_ids, attn_mask, dtype):
    out = target(input_ids=input_ids, attention_mask=attn_mask,
                 output_hidden_states=True, use_cache=False)
    L = target.config.num_hidden_layers
    lo, mi, hi = _aux_layers(L)
    hs = torch.cat((out.hidden_states[lo], out.hidden_states[mi], out.hidden_states[hi]),
                   dim=-1).to(dtype)
    return hs, out.logits


@torch.no_grad()
def _routed_draft_logits(routed, input_ids, hs_3H, attn_mask):
    out = routed(input_ids=input_ids, hidden_states=hs_3H, attention_mask=attn_mask)
    return out["logits"], out.get("router_logits")


@torch.no_grad()
def _baseline_draft_logits(baseline, input_ids, hs_3H, attn_mask):
    # Mirror baseline trainer's forward (it doesn't have a high-level forward
    # that returns logits — call midlayer + compute_logits explicitly).
    from specforge.modeling.draft.llama3_eagle import prepare_decoder_attention_mask
    inputs_embeds = baseline.embed_input_ids(input_ids)
    hidden_proj = baseline.project_hidden_states(hs_3H)
    B, S = input_ids.shape
    position_ids = torch.arange(0, S, dtype=torch.long, device=input_ids.device).view(1, S)
    am = attn_mask if attn_mask is not None else torch.ones((B, S), dtype=torch.bool, device=input_ids.device)
    am = prepare_decoder_attention_mask(am, (B, S), hidden_proj, 0)
    mid_out = baseline.midlayer(
        input_emb=inputs_embeds, hidden_states=hidden_proj,
        cache_hidden=None, attention_mask=am, position_ids=position_ids,
        past_key_values=None, output_attentions=False, use_cache=False,
    )
    return baseline.compute_logits(mid_out), None


def _accept_length(d_pred, t_pred, mask) -> int:
    last = int(mask.sum().item())
    run = 0
    for i in range(last):
        if int(d_pred[i].item()) == int(t_pred[i].item()):
            run += 1
        else:
            break
    return run


def _cell(model_call, target, tokenizer, rows, max_len, max_samples, device, dtype, draft_vocab):
    if max_samples is not None:
        rows = rows[:max_samples]
    als = []
    router_hits = []
    for row in rows:
        text = _format_conv(tokenizer, row["conversations"])
        enc = tokenizer(text, max_length=max_len, padding="max_length",
                        truncation=True, return_tensors="pt")
        ids = enc["input_ids"].to(device)
        mask = enc["attention_mask"].to(device)
        hs_3H, target_logits = _target_aux_and_logits(target, ids, mask, dtype)
        d_logits, r_logits = model_call(ids, hs_3H, mask)
        d_pred = d_logits.argmax(-1)[0]
        t_pred = target_logits.argmax(-1)[0].clamp_max(draft_vocab - 1)
        als.append(_accept_length(d_pred, t_pred, mask[0]))
        if r_logits is not None and isinstance(row.get("domain_id"), int):
            router_hits.append(1.0 if int(r_logits.argmax(-1)[0].item()) == int(row["domain_id"]) else 0.0)
    mean_al = sum(als) / max(1, len(als))
    mean_router_acc = (sum(router_hits) / len(router_hits)) if router_hits else None
    return mean_al, mean_router_acc, len(als)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-model-path", required=True)
    ap.add_argument("--routed-config", required=True,
                    help="Draft config json for the routed variant (must have num_domains)")
    ap.add_argument("--baseline-config", required=True,
                    help="Draft config json for the baseline LlamaForCausalLMEagle3")
    ap.add_argument("--routed-ckpt", required=True, help="path to training_state.pt")
    ap.add_argument("--baseline-ckpt", required=True, help="path to training_state.pt")
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--max-samples-per-domain", type=int, default=64)
    ap.add_argument("--attention-backend", default="sdpa")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(args.target_model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    target = AutoModelForCausalLM.from_pretrained(
        args.target_model_path, torch_dtype=dtype,
    ).to(device).eval()
    for p in target.parameters():
        p.requires_grad = False

    LlamaForCausalLMEagle3, RoutedLlamaForCausalLMEagle3 = _import_specforge()

    routed_cfg = AutoConfig.from_pretrained(args.routed_config)
    routed = RoutedLlamaForCausalLMEagle3(routed_cfg, attention_backend=args.attention_backend)
    rs = torch.load(args.routed_ckpt, map_location=device, weights_only=False)
    routed.load_state_dict(rs["model"], strict=False)
    routed = routed.to(dtype=dtype, device=device).eval()
    for p in routed.parameters():
        p.requires_grad = False
    routed.set_training_stage(3)

    baseline_cfg = AutoConfig.from_pretrained(args.baseline_config)
    baseline = LlamaForCausalLMEagle3(baseline_cfg, attention_backend=args.attention_backend)
    bs = torch.load(args.baseline_ckpt, map_location=device, weights_only=False)
    baseline.load_state_dict(bs["model"], strict=False)
    baseline = baseline.to(dtype=dtype, device=device).eval()
    for p in baseline.parameters():
        p.requires_grad = False

    out_dir = Path(args.output_dir); out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / "comparison.csv"
    summary_lines = [
        "Routed vs Baseline EAGLE3 — frozen 5×5 cross-domain eval",
        f"target:        {args.target_model_path}",
        f"routed_ckpt:   {args.routed_ckpt}",
        f"baseline_ckpt: {args.baseline_ckpt}",
        f"eval_dir:      {args.eval_dir}",
        f"max_len:       {args.max_length}    samples/domain: {args.max_samples_per_domain}",
        "",
        f"{'domain':<11s}  {'n':>4s}  {'routed_AL':>10s}  {'baseline_AL':>11s}  {'delta':>8s}  {'router_top1':>11s}",
    ]
    per_d_routed: Dict[str, float] = {}
    per_d_baseline: Dict[str, float] = {}
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["eval_domain", "n_samples", "routed_AL", "baseline_AL", "delta", "router_top1"])
        for d in DOMAINS:
            p = Path(args.eval_dir) / f"{d}.jsonl"
            rows = _read_jsonl(p) if p.exists() else []
            if not rows:
                w.writerow([d, 0, "", "", "", ""])
                summary_lines.append(f"  {d:<11s}  {0:>4d}  {'n/a':>10s}  {'n/a':>11s}  {'n/a':>8s}  {'n/a':>11s}")
                continue
            r_al, r_router, n = _cell(
                lambda ids, hs, mask: _routed_draft_logits(routed, ids, hs, mask),
                target, tokenizer, rows, args.max_length, args.max_samples_per_domain,
                device, dtype, routed.draft_vocab_size,
            )
            b_al, _, _ = _cell(
                lambda ids, hs, mask: _baseline_draft_logits(baseline, ids, hs, mask),
                target, tokenizer, rows, args.max_length, args.max_samples_per_domain,
                device, dtype, baseline.draft_vocab_size,
            )
            delta = r_al - b_al
            per_d_routed[d] = r_al
            per_d_baseline[d] = b_al
            w.writerow([d, n, f"{r_al:.4f}", f"{b_al:.4f}", f"{delta:+.4f}",
                        "" if r_router is None else f"{r_router:.4f}"])
            r_router_s = "n/a" if r_router is None else f"{r_router:.4f}"
            summary_lines.append(
                f"  {d:<11s}  {n:>4d}  {r_al:>10.4f}  {b_al:>11.4f}  {delta:>+8.4f}  {r_router_s:>11s}"
            )

    if per_d_routed and per_d_baseline:
        mr = sum(per_d_routed.values()) / len(per_d_routed)
        mb = sum(per_d_baseline.values()) / len(per_d_baseline)
        summary_lines.append("")
        summary_lines.append(f"  {'OVERALL':<11s}        {mr:>10.4f}  {mb:>11.4f}  {mr-mb:>+8.4f}")
        summary_lines.append("")
        if mr > mb:
            summary_lines.append(
                f"=> Routed AL averages {mr:.3f} vs baseline {mb:.3f} (+{mr-mb:.3f}); routed wins."
            )
        else:
            summary_lines.append(
                f"=> Routed AL averages {mr:.3f} vs baseline {mb:.3f} ({mr-mb:+.3f}); baseline wins or tied."
            )

    out_text = "\n".join(summary_lines) + "\n"
    (out_dir / "summary.txt").write_text(out_text)
    print(out_text)
    print(f"[wrote] {csv_path}")
    print(f"[wrote] {out_dir / 'summary.txt'}")


if __name__ == "__main__":
    main()
