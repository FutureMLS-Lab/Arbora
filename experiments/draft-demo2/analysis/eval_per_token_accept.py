"""Offline α_k measurement for draft-demo2 — TTT-faithful version.

Fixes demo1's three-way misalignment for per-token accept rate:
  data  : eval split (not train)
  timing: post-training, .eval() (not mid-training)
  gen   : free-run chain (not teacher-forced)

Produces per (train_domain, eval_domain) cell:
  ① α_k^{uncond}(k=0..K-1) — teacher-forced per-position top-1 match
                              → directly comparable to demo1's `train/acc_k`
  ② α_k^{cond}  (k=0..K-1) — free-run chain, all-previous-correct condition
                              → basis of theoretical accept_length

Implementation faithful to SpecForge's trainer (specforge/core/eagle3.py):
  * `project_hidden_states(3H→H)` is called ONCE on the initial target aux.
  * Each TTT step calls `draft.backbone(...)` (midlayer only — NOT forward).
  * `cache_hidden = [[], []]` accumulates per step so attention sees history.
  * `position_ids` ARE held fixed per TTT step in the trainer — position offset
    is handled inside LlamaAttention via `position_ids + len(cache_hidden[0])`.
  * attention_mask is a single-position sdpa mask (None/causal works for q_len=1).

Caveat (will be verified via sanity vs bench): SpecForge training uses
`flex_attention` by default and the ckpt is backend-agnostic at the weight
level — here we force `sdpa` for simpler single-token steps. If theoretical AL
(derived from cond α_k) diverges from bench accept_length by >10%, the
divergence is attributable to sdpa-vs-flex attention mask differences, not to
the α_k script.

LAUNCH: must be via torchrun (HFEagle3TargetModel.from_pretrained needs the
tp process group):

    torchrun --standalone --nproc_per_node 1 --master_port 29500 \\
        experiments/draft-demo2/analysis/eval_per_token_accept.py \\
        --target Qwen/Qwen3-4B \\
        --draft experiments/draft-demo2/checkpoints/chat/epoch_5_step_18750 \\
        --eval-jsonl cache/dataset/onlinesd_eval_chat.jsonl \\
        --train-domain chat --eval-domain chat \\
        --num-prompts 50 --max-new-tokens 128 --ttt-length 7 \\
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
from specforge.modeling.draft.llama3_eagle import prepare_decoder_attention_mask
from specforge.modeling.target import get_eagle3_target_model


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def load_prompts(path: str, num_prompts: int):
    """Extract first user turn per sample — matches benchmarks/benchmarker/
    onlinesd.py semantics: prefer role='user', fall back to first non-system
    turn if none. Keeps α_k prompts one-to-one with the bench prompt set."""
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
# Target forward (single greedy generate + single aux-capturing forward)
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
def target_aux_hidden_states(target, full_ids):
    device = next(target.model.parameters()).device
    full_ids = full_ids.to(device)
    attn_mask = torch.ones_like(full_ids)
    loss_mask = torch.zeros_like(full_ids, dtype=torch.bool)
    out = target.generate_eagle3_data(full_ids, attn_mask, loss_mask)
    # HF backend already concatenates the 3 aux layers into a single tensor
    # and stores it on Eagle3TargetOutput.hidden_states (shape (1, L, 3H)).
    # See specforge/modeling/target/eagle3_target_model.py
    # HFEagle3TargetModel.generate_eagle3_data line 238-240 (torch.cat
    # across last dim) and dataclass Eagle3TargetOutput at line 43-49.
    aux_hs = out.hidden_states  # (1, L, 3H)
    return aux_hs


# ---------------------------------------------------------------------------
# Draft chain  — faithful to SpecForge TTT semantics
# ---------------------------------------------------------------------------


@torch.no_grad()
def _run_chain(draft, aux_at_p_3h, first_prev_tok, K, teacher_tokens=None):
    """Run a K-step draft chain from aux hidden @ position p and prev token.

    If `teacher_tokens` is None → free-run (draft's own argmax feeds next step).
    Else `teacher_tokens` is list[int] length K giving the gold token at each
    step (teacher-forced — matches demo1's `train/acc_k`).

    Returns: list[int] of K predicted target-vocab tokens.
    """
    device = next(draft.parameters()).device
    dtype = next(draft.parameters()).dtype

    aux_3h = aux_at_p_3h.reshape(1, 1, -1).to(device=device, dtype=dtype)
    # Step 0 setup: project 3H → H ONCE (matches Eagle3Model.forward step 2).
    hidden = draft.project_hidden_states(aux_3h)  # (1, 1, H)
    cache_hidden = [[], []]

    prev_ids = torch.tensor([[first_prev_tok]], device=device, dtype=torch.long)
    predicted = []

    for k in range(K):
        emb = draft.embed_input_ids(prev_ids).to(dtype)  # (1, 1, H)

        # Attention: 4D causal mask over q_len=1 is safe — the cache_hidden
        # branch in LlamaAttention.forward builds its own in-step mask using
        # `attention_mask + attn_weights`. We pass the 4D causal mask that
        # `prepare_decoder_attention_mask` produces for the current q_len.
        attn_mask_4d = prepare_decoder_attention_mask(
            torch.ones((1, 1), dtype=torch.bool, device=device),
            (1, 1),
            emb,
            past_key_values_length=0,
        )
        position_ids = torch.tensor([[0]], device=device, dtype=torch.long)

        hidden = draft.backbone(
            input_embeds=emb,
            hidden_states=hidden,
            cache_hidden=cache_hidden,
            attention_mask=attn_mask_4d,
            position_ids=position_ids,
            past_key_values=None,
            use_cache=False,
        )
        logits = draft.compute_logits(hidden)                 # (1, 1, draft_vocab)
        d_tok = logits[:, -1, :].argmax(dim=-1)               # (1,)
        t_tok = int((d_tok + draft.d2t[d_tok]).item())
        predicted.append(t_tok)

        # Prepare next-step input token
        if teacher_tokens is not None:
            next_prev = teacher_tokens[k]
        else:
            next_prev = t_tok
        prev_ids = torch.tensor([[next_prev]], device=device, dtype=torch.long)

    return predicted


# ---------------------------------------------------------------------------
# α_k measurement
# ---------------------------------------------------------------------------


@torch.no_grad()
def measure_alpha_k(
    target,
    draft,
    tokenizer,
    prompts,
    max_new_tokens,
    K,
    max_positions,
    eos_token_id,
):
    uncond_match = [0] * K  # teacher-forced per-step match
    uncond_total = [0] * K
    cond_match = [0] * K    # free-run chain, all-previous-correct
    cond_total = [0] * K

    total_prompts = 0
    total_positions = 0
    t0 = time.time()

    for pi, prompt in enumerate(prompts):
        input_ids = apply_qwen_template(tokenizer, prompt)
        prompt_len = input_ids.shape[1]

        try:
            full_ids = target_greedy(target, input_ids, max_new_tokens, eos_token_id)
            aux_hs = target_aux_hidden_states(target, full_ids)  # (1, L+T, 3H)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            print(f"[OOM] skip prompt {pi} (len={prompt_len})")
            continue

        total_len = full_ids.shape[1]
        T_gen = total_len - prompt_len
        # Valid positions for running a K-step chain.
        # Convention (matches training's padding(left=False) + sglang inference):
        #   at sequence position p, draft sees:
        #     input_emb = embed(t_{p+1})   (the "newly produced" token)
        #     hidden    = hidden_at_p      (target's contextualized rep of 0..p)
        #   and predicts t_{p+2}. Step k predicts t_{p+2+k}.
        # So we need tokens p+1 (prev_tok) through p+1+K (last of ref) to exist.
        #   p+1+K <= total_len - 1  →  p <= total_len - 2 - K
        # And p should be >= prompt_len-1 (start from last prompt token, i.e.
        #   first place we have a real draft call in the generation span).
        lo = prompt_len - 1
        hi = total_len - 2 - K
        if hi < lo:
            continue

        positions = list(range(lo, hi + 1))
        if max_positions and len(positions) > max_positions:
            random.shuffle(positions)
            positions = sorted(positions[:max_positions])

        target_seq = full_ids[0].tolist()

        for p in positions:
            # Off-by-one alignment matches training (HF backend padding left=False
            # shifts input_ids/target by 1 before the trainer sees them) and
            # matches sglang inference (draft is called on target's last hidden
            # + the newly produced target token).
            prev_tok = target_seq[p + 1]                   # t_{p+1}
            aux = aux_hs[0, p, :]                          # hidden_at_p
            ref = target_seq[p + 2 : p + 2 + K]            # t_{p+2}..t_{p+1+K}

            # ── uncond α_k (teacher-forced) ──
            pred_tf = _run_chain(
                draft, aux, prev_tok, K, teacher_tokens=ref
            )
            for k in range(K):
                uncond_total[k] += 1
                if pred_tf[k] == ref[k]:
                    uncond_match[k] += 1

            # ── cond α_k (free-run) ──
            pred_fr = _run_chain(draft, aux, prev_tok, K, teacher_tokens=None)
            all_prev_ok = True
            for k in range(K):
                if all_prev_ok:
                    cond_total[k] += 1
                    if pred_fr[k] == ref[k]:
                        cond_match[k] += 1
                    else:
                        all_prev_ok = False
                else:
                    break

        total_prompts += 1
        total_positions += len(positions)
        if (pi + 1) % 5 == 0:
            dt = time.time() - t0
            print(
                f"  [{pi+1}/{len(prompts)}] prompts | positions={total_positions} "
                f"| uncond α_0={uncond_match[0]/max(uncond_total[0],1):.3f} "
                f"| cond α_0={cond_match[0]/max(cond_total[0],1):.3f} "
                f"| elapsed={dt:.1f}s",
                flush=True,
            )

    alpha_uncond = [
        (uncond_match[k] / uncond_total[k]) if uncond_total[k] else None for k in range(K)
    ]
    alpha_cond = [
        (cond_match[k] / cond_total[k]) if cond_total[k] else None for k in range(K)
    ]
    # Theoretical accept length: 1 + Σ Π_{j<=k} cond α_j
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
        "n_positions": total_positions,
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
    ap.add_argument("--max-positions-per-prompt", type=int, default=32)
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
            target,
            draft,
            tokenizer,
            prompts,
            max_new_tokens=args.max_new_tokens,
            K=args.ttt_length,
            max_positions=args.max_positions_per_prompt,
            eos_token_id=eos_id,
        )
        result["train_domain"] = args.train_domain
        result["eval_domain"] = args.eval_domain
        result["draft_ckpt"] = str(args.draft)
        result["K"] = args.ttt_length
        result["notes"] = (
            "uncond = teacher-forced per-step; cond = free-run chain with "
            "cache_hidden and project_hidden_states, sdpa attention backend. "
            "theoretical_accept_length should be compared to sglang bench "
            "accept_length for sanity; divergence >10% likely means "
            "flex_attention-vs-sdpa discrepancy and should be investigated."
        )

        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(result, f, indent=2)
        print(f"[out] wrote {args.out}")
        print(json.dumps({k: result[k] for k in (
            "alpha_k_uncond", "alpha_k_cond",
            "theoretical_accept_length", "n_prompts_used", "n_positions",
        )}, indent=2))
    finally:
        destroy_distributed()


if __name__ == "__main__":
    main()
