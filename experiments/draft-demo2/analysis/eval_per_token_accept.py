"""Offline α_k measurement for draft-demo2 (FAITHFUL VERSION).

This rewrite replaces the previous single-token chain implementation
(`_run_chain`) with a sequence-parallel TTT loop that exactly mirrors
SpecForge's training forward (specforge/core/eagle3.py:132-272). The
previous version mis-modelled SpecForge's cache_hidden / sdpa attention
algorithm, which is designed for parallel TTT over the full sequence —
not single-token chain inference — so a per-step manual chain produced
near-noise α values regardless of the off-by-one direction.

What this script computes
-------------------------
* uncond α_k: teacher-forced per-position top-1 match between draft.argmax
  and target.argmax at TTT step k. EXACTLY the same metric as the training
  loop's `train/acc_k`, but evaluated on the held-out eval split with the
  draft in .eval() mode. Directly fixes demo1's three-way misalignment
  (train data / mid-training / teacher-forced).

* cond α_k: probability that the draft is right at step k *given* it was
  right at every previous step in the same chain. Computed with the same
  forward pass — at each step k, only positions where steps 0..k-1 all
  matched contribute to the denominator.

* theoretical_accept_length: 1 + Σ_{k=0..K-1} Π_{j<=k} cond α_j. Sanity-
  check against sglang bench accept_length.

LAUNCH (must be torchrun for SpecForge's tp_group):

    torchrun --standalone --nproc_per_node 1 --master_port 29500 \\
        experiments/draft-demo2/analysis/eval_per_token_accept.py \\
        --target Qwen/Qwen3-4B \\
        --draft experiments/draft-demo2/checkpoints/chat/epoch_5_step_18744 \\
        --eval-jsonl cache/dataset/onlinesd_eval_chat.jsonl \\
        --train-domain chat --eval-domain chat \\
        --num-prompts 200 --max-new-tokens 256 --ttt-length 7 \\
        --out experiments/draft-demo2/results/alpha_k/chat__chat.json
"""

import argparse
import json
import os
import random
import time
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from specforge import AutoDraftModelConfig, AutoEagle3DraftModel
from specforge.distributed import destroy_distributed, init_distributed
from specforge.modeling.draft.llama3_eagle import prepare_decoder_attention_mask
from specforge.modeling.target import get_eagle3_target_model
from specforge.modeling.utils import padding


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def load_prompts(path: str, num_prompts: int):
    """Match benchmarks/benchmarker/onlinesd.py — first user, fall back to
    first non-system."""
    prompts = []
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            convs = row.get("conversations", [])
            picked = None
            for turn in convs:
                if turn.get("role") == "user":
                    picked = turn.get("content", "")
                    break
            if picked is None:
                for turn in convs:
                    if turn.get("role") != "system":
                        picked = turn.get("content", "")
                        break
            if picked:
                prompts.append(picked)
            if len(prompts) >= num_prompts:
                break
    return prompts


def apply_qwen_template(tokenizer, user_msg: str):
    msgs = [{"role": "user", "content": user_msg}]
    return tokenizer.apply_chat_template(
        msgs, tokenize=True, add_generation_prompt=True, return_tensors="pt"
    )


# ---------------------------------------------------------------------------
# Target: greedy decode + aux capture
# ---------------------------------------------------------------------------


@torch.no_grad()
def target_greedy(target, input_ids, max_new_tokens, eos_token_id):
    device = next(target.model.parameters()).device
    return target.model.generate(
        input_ids=input_ids.to(device),
        max_new_tokens=max_new_tokens,
        do_sample=False,
        num_beams=1,
        use_cache=True,
        pad_token_id=eos_token_id,
    )


@torch.no_grad()
def target_eagle3_data(target, full_ids, prompt_len):
    """Build the inputs the trainer sees for one eval example.

    Returns (input_ids_shifted, target_shifted, loss_mask, hidden_states_3h),
    each on the target model's device. Only positions inside the generated
    span (>= prompt_len-1, before final padded position) get loss_mask=1.
    """
    device = next(target.model.parameters()).device
    full_ids = full_ids.to(device)
    L = full_ids.shape[1]
    attn_mask = torch.ones_like(full_ids)
    # Mark only generated tokens (positions in [prompt_len-1, L-2]) as
    # contributing to α_k. We exclude the very last position because
    # padding(target, left=False) zeros it out.
    loss_mask = torch.zeros_like(full_ids, dtype=torch.long)
    if L > prompt_len:
        loss_mask[:, prompt_len - 1 : L - 1] = 1
    out = target.generate_eagle3_data(full_ids, attn_mask, loss_mask)
    # HF backend returns: hidden_states (NOT padded, (1, L, 3H)),
    #                    target/input_ids (padded left=False, shifted by 1)
    return out.input_ids, out.target, out.loss_mask, out.hidden_states


# ---------------------------------------------------------------------------
# TTT forward over sequence — mirrors specforge/core/eagle3.py:132-272
# ---------------------------------------------------------------------------


@torch.no_grad()
def ttt_forward_uncond(draft, input_ids, target, loss_mask, hidden_states, K):
    """Teacher-forced TTT over the whole sequence. Returns per-step
    (correct, total) tallies for uncond α_k.

    Mirrors Eagle3Model.forward exactly:
      project_hidden_states once → cache_hidden=[[],[]] →
      K steps of:
        emb = embed(input_ids) → backbone(emb, hidden, cache_hidden, mask, pos) →
        logits = compute_logits → record acc → shift input_ids/loss_mask left
    """
    device = hidden_states.device
    bsz, seq_length, _ = hidden_states.shape

    # Trainer step 2: project once
    hidden = draft.project_hidden_states(hidden_states.to(next(draft.parameters()).dtype))

    # draft.t2d is a bool buffer of shape (target_vocab_size,) marking which
    # target tokens are in the draft's top-k vocab subset. We use it each
    # TTT step (1) to reduce target logits to draft-vocab space before
    # taking argmax, (2) to mask out positions whose gold token isn't in
    # the draft vocab (the draft can never match those).
    # This mirrors _compute_target_p in specforge/core/eagle3.py:589-599.

    # Build attention mask (sdpa convention — same as trainer for sdpa backend)
    attn_mask_4d = draft.prepare_decoder_attention_mask(
        attention_mask=torch.ones((bsz, seq_length), dtype=torch.bool, device=device),
        hidden_states=hidden,
        batch_size=bsz,
        seq_length=seq_length,
        past_key_values_length=0,
    )
    position_ids = torch.arange(0, seq_length, dtype=torch.long, device=device)\
        .unsqueeze(0).view(-1, seq_length)

    cache_hidden = [[], []]
    correct = [0] * K
    total = [0] * K
    cond_correct = [0] * K
    cond_total = [0] * K
    # cumulative mask: positions still right at every previous step
    still_correct = loss_mask.clone().bool()  # (bsz, seq_length)

    # We'll keep input_ids and loss_mask shifting left each TTT step
    cur_input_ids = input_ids.clone()
    cur_loss_mask = loss_mask.clone()

    for k in range(K):
        emb = draft.embed_input_ids(cur_input_ids).to(hidden.dtype)
        hidden = draft.backbone(
            input_embeds=emb,
            hidden_states=hidden,
            cache_hidden=cache_hidden,
            attention_mask=attn_mask_4d,
            position_ids=position_ids,
            past_key_values=None,
            use_cache=True,
        )
        logits = draft.compute_logits(hidden)            # (1, L, draft_vocab)
        pred = logits.argmax(dim=-1)                     # (1, L) draft-vocab idx
        # Reduce target logits to draft vocab, then argmax — same space as pred
        gold = target[..., draft.t2d].argmax(dim=-1)     # (1, L) draft-vocab idx
        # Positions where gold's actual top token in target vocab is NOT in
        # draft vocab: draft cannot match. Exclude from denominator to avoid
        # artificially penalising cells where target outputs rare tokens.
        target_top = target.argmax(dim=-1)               # (1, L) target-vocab idx
        in_draft = draft.t2d[target_top]                 # (1, L) bool
        step_mask = cur_loss_mask.bool() & in_draft      # (1, L) bool
        match = (pred == gold) & step_mask               # (1, L)

        n_match = int(match.sum().item())
        n_total = int(step_mask.sum().item())
        correct[k] = n_match
        total[k]   = n_total

        # cond α_k: positions still right at every step <= k AND in current eval mask
        still_correct = still_correct & step_mask
        n_cond_total = int(still_correct.sum().item())
        cond_total[k] = n_cond_total
        n_cond_match = int((match & still_correct).sum().item())
        cond_correct[k] = n_cond_match
        still_correct = still_correct & match

        # Shift target / cur_input_ids / cur_loss_mask left by 1 for next TTT step
        if k < K - 1:
            target = padding(target, left=False)
            cur_input_ids = padding(cur_input_ids, left=False)
            cur_loss_mask = padding(cur_loss_mask, left=False)

    return correct, total, cond_correct, cond_total


# ---------------------------------------------------------------------------
# α_k loop
# ---------------------------------------------------------------------------


@torch.no_grad()
def measure_alpha_k(target, draft, tokenizer, prompts, max_new_tokens, K, eos_token_id):
    uncond_match = [0] * K
    uncond_total = [0] * K
    cond_match = [0] * K
    cond_total = [0] * K

    total_prompts = 0
    t0 = time.time()

    for pi, prompt in enumerate(prompts):
        input_ids = apply_qwen_template(tokenizer, prompt)
        prompt_len = input_ids.shape[1]
        try:
            full_ids = target_greedy(target, input_ids, max_new_tokens, eos_token_id)
            shift_ids, shift_target, shift_loss_mask, hidden_states = target_eagle3_data(
                target, full_ids, prompt_len
            )
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            print(f"[OOM] skip prompt {pi} (len={prompt_len})")
            continue

        if int(shift_loss_mask.sum().item()) == 0:
            continue

        c, t, cc, ct = ttt_forward_uncond(
            draft, shift_ids, shift_target, shift_loss_mask.squeeze(-1).long(),
            hidden_states, K,
        )
        for k in range(K):
            uncond_match[k] += c[k]
            uncond_total[k] += t[k]
            cond_match[k] += cc[k]
            cond_total[k] += ct[k]

        total_prompts += 1
        if (pi + 1) % 5 == 0:
            dt = time.time() - t0
            u0 = uncond_match[0] / max(uncond_total[0], 1)
            c0 = cond_match[0] / max(cond_total[0], 1)
            print(
                f"  [{pi+1}/{len(prompts)}] prompts | "
                f"positions(step0)={uncond_total[0]} | "
                f"uncond α_0={u0:.3f} cond α_0={c0:.3f} | elapsed={dt:.1f}s",
                flush=True,
            )

    alpha_uncond = [
        (uncond_match[k] / uncond_total[k]) if uncond_total[k] else None for k in range(K)
    ]
    alpha_cond = [
        (cond_match[k] / cond_total[k]) if cond_total[k] else None for k in range(K)
    ]
    al = 1.0
    running = 1.0
    for k in range(K):
        if alpha_cond[k] is None:
            break
        running *= alpha_cond[k]
        al += running

    return {
        "alpha_k_uncond": alpha_uncond,
        "alpha_k_cond": alpha_cond,
        "alpha_k_uncond_totals": uncond_total,
        "alpha_k_cond_totals": cond_total,
        "theoretical_accept_length": al,
        "n_prompts_used": total_prompts,
    }


# ---------------------------------------------------------------------------
# Entry
# ---------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--draft", required=True)
    ap.add_argument("--eval-jsonl", required=True)
    ap.add_argument("--train-domain", required=True)
    ap.add_argument("--eval-domain", required=True)
    ap.add_argument("--num-prompts", type=int, default=200)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--ttt-length", type=int, default=7)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    init_distributed(timeout=10, tp_size=1)
    try:
        print(f"[load] target {args.target}")
        target = get_eagle3_target_model(
            pretrained_model_name_or_path=args.target,
            backend="hf",
            torch_dtype=torch.bfloat16,
            device="cuda",
        )
        target.set_aux_hidden_states_layers()
        target.model.eval()

        print(f"[load] draft  {args.draft}")
        _ = AutoDraftModelConfig.from_file(os.path.join(args.draft, "config.json"))
        draft = (
            AutoEagle3DraftModel.from_pretrained(
                args.draft, torch_dtype=torch.bfloat16
            )
            .cuda()
            .eval()
        )
        draft.load_embedding(args.target, embedding_key="model.embed_tokens.weight")

        tokenizer = AutoTokenizer.from_pretrained(args.target)
        eos_id = tokenizer.eos_token_id

        prompts = load_prompts(args.eval_jsonl, args.num_prompts)
        print(f"[data] loaded {len(prompts)} prompts from {args.eval_jsonl}")

        result = measure_alpha_k(
            target, draft, tokenizer, prompts,
            max_new_tokens=args.max_new_tokens,
            K=args.ttt_length,
            eos_token_id=eos_id,
        )
        result["train_domain"] = args.train_domain
        result["eval_domain"] = args.eval_domain
        result["draft_ckpt"] = str(args.draft)
        result["K"] = args.ttt_length
        result["notes"] = (
            "Sequence-parallel teacher-forced TTT loop, mirrors trainer "
            "Eagle3Model.forward exactly. cond α_k computed in same pass "
            "via cumulative mask of still-correct positions. sdpa backend; "
            "trainer used flex_attention but weights are backend-agnostic."
        )

        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(result, f, indent=2)
        print(f"[out] wrote {args.out}")
        print(json.dumps({k: result[k] for k in (
            "alpha_k_uncond", "alpha_k_cond",
            "theoretical_accept_length", "n_prompts_used",
        )}, indent=2))
    finally:
        destroy_distributed()


if __name__ == "__main__":
    main()
