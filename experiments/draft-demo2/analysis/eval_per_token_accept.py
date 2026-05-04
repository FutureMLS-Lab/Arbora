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
from transformers import AutoTokenizer

from specforge import AutoDraftModelConfig, AutoEagle3DraftModel
from specforge.distributed import destroy_distributed, init_distributed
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
def ttt_forward(
    draft,
    input_ids,
    target,
    loss_mask,
    hidden_states,
    K,
    free_run: bool = False,
):
    """One full TTT forward over a sequence. Two modes:

    * free_run=False  (teacher-forced, trainer-equivalent):
        input_ids[p] at step k = gold token t_{p+1+k} (via left-shift each step).
        Returns uncond α_k + conditional α_k conditioned on the teacher-forced
        chain still matching at every previous step.

    * free_run=True   (sequence-parallel free-run surrogate):
        input_ids[p] at step k>=1 = draft's own argmax at (step k-1, position p),
        mapped back to target-vocab via d2t. Error propagates through hidden
        states AND through self-attention across sequence positions. This is
        NOT strictly equivalent to sglang's single-anchor chain inference —
        it's a sequence-parallel approximation that overshares attention
        between positions. Faithful cond_fr would require batch-parallel
        single-anchor rollouts (one chain per batch element, q_len=1, own
        cache_hidden); we defer that as a follow-up. Current output is
        labelled cond_fr_parallel to acknowledge this.

    Denominator convention matches trainer's _compute_metric_acc
    (specforge/core/eagle3.py:603-606): total = loss_mask.sum(), NOT
    (loss_mask & in_draft).sum(). Positions whose gold is out-of-draft-vocab
    contribute 0 to the numerator via position_mask = t2d[target.argmax] & loss_mask.
    """
    device = hidden_states.device
    bsz, seq_length, _ = hidden_states.shape
    dtype = next(draft.parameters()).dtype

    # Trainer step 2: project 3H -> H once
    hidden = draft.project_hidden_states(hidden_states.to(dtype))

    attn_mask_4d = draft.prepare_decoder_attention_mask(
        attention_mask=torch.ones((bsz, seq_length), dtype=torch.bool, device=device),
        hidden_states=hidden,
        batch_size=bsz,
        seq_length=seq_length,
        past_key_values_length=0,
    )
    position_ids = (
        torch.arange(0, seq_length, dtype=torch.long, device=device)
        .unsqueeze(0)
        .view(-1, seq_length)
    )

    cache_hidden = [[], []]
    correct = [0] * K
    total = [0] * K
    cond_correct = [0] * K
    cond_total = [0] * K
    # Positions whose chain is still alive at step 0 = all loss_mask positions
    still_alive = loss_mask.clone().bool()

    cur_input_ids = input_ids.clone()
    cur_loss_mask = loss_mask.clone()
    cur_target = target

    for k in range(K):
        emb = draft.embed_input_ids(cur_input_ids).to(dtype)
        hidden = draft.backbone(
            input_embeds=emb,
            hidden_states=hidden,
            cache_hidden=cache_hidden,
            attention_mask=attn_mask_4d,
            position_ids=position_ids,
            past_key_values=None,
            use_cache=True,
        )
        logits = draft.compute_logits(hidden)  # (1, L, draft_vocab)
        pred = logits.argmax(dim=-1)  # (1, L) draft-vocab idx

        # Gold in DRAFT vocab (matches _compute_target_p line 595-597)
        gold = cur_target[..., draft.t2d].argmax(dim=-1)  # (1, L) draft-vocab idx
        # position_mask = t2d[target.argmax] & loss_mask (trainer convention)
        target_top = cur_target.argmax(dim=-1)  # (1, L) target-vocab idx
        in_draft = draft.t2d[target_top]  # (1, L) bool
        position_mask = cur_loss_mask.bool() & in_draft  # (1, L) bool

        match = (pred == gold) & position_mask  # numerator gate

        # --- Trainer denominator: loss_mask.sum() (NOT & in_draft) ---
        correct[k] = int(match.sum().item())
        total[k] = int(cur_loss_mask.sum().item())

        # cond α_k: denominator is positions still alive (matched every
        # previous step) AND in current loss_mask (trainer-style, no in_draft
        # shrinking). Numerator uses the same `match` gate.
        alive = still_alive & cur_loss_mask.bool()
        cond_total[k] = int(alive.sum().item())
        cond_correct[k] = int((match & alive).sum().item())
        still_alive = alive & match

        # Prepare next step
        if k < K - 1:
            cur_target = padding(cur_target, left=False)
            cur_loss_mask = padding(cur_loss_mask, left=False)
            if free_run:
                # Feed draft's own prediction (converted to target vocab)
                # as the next step's input. For positions outside the
                # loss_mask (prompt / trailing pad) we keep the shifted gold
                # so embed lookups don't produce junk.
                pred_target = pred + draft.d2t[pred]  # (1, L) target-vocab idx
                shifted_gold = padding(cur_input_ids, left=False)
                cur_input_ids = torch.where(
                    cur_loss_mask.bool(), pred_target, shifted_gold
                )
            else:
                cur_input_ids = padding(cur_input_ids, left=False)

    return correct, total, cond_correct, cond_total


# ---------------------------------------------------------------------------
# α_k loop
# ---------------------------------------------------------------------------


@torch.no_grad()
def measure_alpha_k(target, draft, tokenizer, prompts, max_new_tokens, K, eos_token_id):
    # uncond α_k (teacher-forced top-1 match per step — same def as trainer acc_k)
    uncond_match = [0] * K
    uncond_total = [0] * K
    # cond α_k in TWO modes (we run two separate TTT forwards per prompt):
    #   tf: teacher-forced chain (inputs are shifted gold) — upper bound
    #   fr_parallel: sequence-parallel free-run surrogate. NOT a strict
    #     per-anchor chain — positions share attention so errors cross-
    #     contaminate. Labelled explicitly to avoid over-promising bench
    #     alignment. See ttt_forward docstring for details.
    cond_tf_match = [0] * K
    cond_tf_total = [0] * K
    cond_fr_match = [0] * K
    cond_fr_total = [0] * K

    total_prompts = 0
    t0 = time.time()

    for pi, prompt in enumerate(prompts):
        input_ids = apply_qwen_template(tokenizer, prompt)
        prompt_len = input_ids.shape[1]
        try:
            full_ids = target_greedy(target, input_ids, max_new_tokens, eos_token_id)
            shift_ids, shift_target, shift_loss_mask, hidden_states = (
                target_eagle3_data(target, full_ids, prompt_len)
            )
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            print(f"[OOM] skip prompt {pi} (len={prompt_len})")
            continue

        if int(shift_loss_mask.sum().item()) == 0:
            continue

        lm = shift_loss_mask.squeeze(-1).long()

        # Teacher-forced: gives uncond α_k + cond_tf α_k
        c, t, cc_tf, ct_tf = ttt_forward(
            draft,
            shift_ids,
            shift_target,
            lm,
            hidden_states,
            K,
            free_run=False,
        )
        # Free-run: cond_fr α_k (uncond at step 0 is identical because
        # cur_input_ids hasn't diverged yet; we still reuse c/t from TF above).
        _, _, cc_fr, ct_fr = ttt_forward(
            draft,
            shift_ids,
            shift_target,
            lm,
            hidden_states,
            K,
            free_run=True,
        )
        for k in range(K):
            uncond_match[k] += c[k]
            uncond_total[k] += t[k]
            cond_tf_match[k] += cc_tf[k]
            cond_tf_total[k] += ct_tf[k]
            cond_fr_match[k] += cc_fr[k]
            cond_fr_total[k] += ct_fr[k]

        total_prompts += 1
        if (pi + 1) % 5 == 0:
            dt = time.time() - t0
            u0 = uncond_match[0] / max(uncond_total[0], 1)
            c0_tf = cond_tf_match[0] / max(cond_tf_total[0], 1)
            c0_fr = cond_fr_match[0] / max(cond_fr_total[0], 1)
            print(
                f"  [{pi+1}/{len(prompts)}] prompts | "
                f"positions={uncond_total[0]} | "
                f"α_0 uncond={u0:.3f} cond_tf={c0_tf:.3f} cond_fr={c0_fr:.3f} | "
                f"elapsed={dt:.1f}s",
                flush=True,
            )

    def _ratio(match, total):
        return [(match[k] / total[k]) if total[k] else None for k in range(K)]

    alpha_uncond = _ratio(uncond_match, uncond_total)
    alpha_cond_tf = _ratio(cond_tf_match, cond_tf_total)
    alpha_cond_fr = _ratio(cond_fr_match, cond_fr_total)

    def _theoretical_al(alpha_cond):
        al = 1.0
        running = 1.0
        for k in range(K):
            if alpha_cond[k] is None:
                break
            running *= alpha_cond[k]
            al += running
        return al

    return {
        "alpha_k_uncond": alpha_uncond,
        "alpha_k_cond_tf": alpha_cond_tf,
        "alpha_k_cond_fr_parallel": alpha_cond_fr,
        # Back-compat: existing analysis scripts read `alpha_k_cond` as the
        # primary cond metric. Keep pointing at the fr_parallel surrogate
        # for continuity, but it is NOT a strict inference-chain cond.
        "alpha_k_cond": alpha_cond_fr,
        "alpha_k_uncond_totals": uncond_total,
        "alpha_k_cond_tf_totals": cond_tf_total,
        "alpha_k_cond_fr_parallel_totals": cond_fr_total,
        "theoretical_accept_length_tf": _theoretical_al(alpha_cond_tf),
        "theoretical_accept_length_fr_parallel": _theoretical_al(alpha_cond_fr),
        # Back-compat alias (fr_parallel is the closer surrogate; note the
        # codex caveat that true chain inference may differ due to seq-dim
        # attention pollution; bench AL remains ground truth).
        "theoretical_accept_length": _theoretical_al(alpha_cond_fr),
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
            AutoEagle3DraftModel.from_pretrained(args.draft, torch_dtype=torch.bfloat16)
            .cuda()
            .eval()
        )
        draft.load_embedding(args.target, embedding_key="model.embed_tokens.weight")

        tokenizer = AutoTokenizer.from_pretrained(args.target)
        eos_id = tokenizer.eos_token_id

        prompts = load_prompts(args.eval_jsonl, args.num_prompts)
        print(f"[data] loaded {len(prompts)} prompts from {args.eval_jsonl}")

        result = measure_alpha_k(
            target,
            draft,
            tokenizer,
            prompts,
            max_new_tokens=args.max_new_tokens,
            K=args.ttt_length,
            eos_token_id=eos_id,
        )
        result["train_domain"] = args.train_domain
        result["eval_domain"] = args.eval_domain
        result["draft_ckpt"] = str(args.draft)
        result["K"] = args.ttt_length
        result["notes"] = (
            "Two sequence-parallel TTT forwards per prompt. "
            "alpha_k_uncond: teacher-forced top-1 match per step, "
            "denominator = loss_mask.sum() (trainer's acc_k convention, "
            "directly comparable to demo1's train/acc_k). "
            "alpha_k_cond_tf: cond α_k on the teacher-forced chain — upper "
            "bound, no error propagation. "
            "alpha_k_cond_fr_parallel: seq-parallel free-run surrogate. "
            "draft's argmax fed back via d2t, errors propagate via hidden "
            "states AND via cross-position self-attention (NOT strictly "
            "single-anchor inference — see codex P1 in plan §15). Faithful "
            "cond_fr_chain requires batch-parallel anchor rollouts and is "
            "deferred. bench AL remains the ground truth for real AL."
        )

        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(result, f, indent=2)
        print(f"[out] wrote {args.out}")
        print(
            json.dumps(
                {
                    k: result[k]
                    for k in (
                        "alpha_k_uncond",
                        "alpha_k_cond",
                        "theoretical_accept_length",
                        "n_prompts_used",
                    )
                },
                indent=2,
            )
        )
    finally:
        destroy_distributed()


if __name__ == "__main__":
    main()
