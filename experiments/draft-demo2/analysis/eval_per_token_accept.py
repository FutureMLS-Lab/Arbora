"""Offline α_k measurement for draft-demo2 (fixes demo1's per-token accept-rate bug).

Computes, on the onlinesd eval split, two per-step metrics:
  ① α_k^{uncond} = P(draft[k] == target[k])
  ② α_k^{cond}   = P(draft[k] == target[k] | draft[0..k-1] all correct)

and a sanity number:
  ③ theoretical accept_length = 1 + Σ_{k=0..K-1} Π_{j<=k} α_j^{cond}
  which should match the sglang bench accept_length within 5%.

Key differences from demo1's `train/acc_i` (all three are bugs we fix):
  * eval data (not train data)
  * free-run chain (draft feeds its own hidden back), not teacher-forced
  * model in .eval() with final ckpt (not mid-training)

LAUNCH: must be started via `torchrun --nproc_per_node 1` because
SpecForge's HF target-model wrapper calls `get_tp_group()` unconditionally.

    torchrun --standalone --nproc_per_node 1 \\
        experiments/draft-demo2/analysis/eval_per_token_accept.py \\
        --target Qwen/Qwen3-4B \\
        --draft experiments/draft-demo2/checkpoints/chat/epoch_5_step_18750 \\
        --eval-jsonl cache/dataset/onlinesd_eval_chat.jsonl \\
        --train-domain chat --eval-domain chat \\
        --num-prompts 200 --max-new-tokens 256 --ttt-length 7 \\
        --out experiments/draft-demo2/results/alpha_k/chat__chat.json

Called by eval_alpha.sh in a 6×5 loop.
"""

import argparse
import json
import os
import random
import time
from pathlib import Path

# HF mirror (China network) — inherited from the launching shell script if set.
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import torch
from transformers import AutoTokenizer

from specforge import AutoDraftModelConfig, AutoEagle3DraftModel
from specforge.distributed import destroy_distributed, init_distributed
from specforge.modeling.target import get_eagle3_target_model


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------


def load_prompts(path: str, num_prompts: int):
    prompts = []
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            for turn in row.get("conversations", []):
                if turn.get("role") == "user":
                    prompts.append(turn.get("content", ""))
                    break
            if len(prompts) >= num_prompts:
                break
    return prompts


def apply_qwen_template(tokenizer, user_msg: str):
    msgs = [{"role": "user", "content": user_msg}]
    return tokenizer.apply_chat_template(
        msgs, tokenize=True, add_generation_prompt=True, return_tensors="pt"
    )


# ---------------------------------------------------------------------------
# Target: single greedy decode + single aux-capture forward
# ---------------------------------------------------------------------------


@torch.no_grad()
def target_greedy(target, input_ids, max_new_tokens, eos_token_id):
    """Greedy-decode using HF `model.generate()` (KV-cache, O(T) — no re-entry)."""
    device = next(target.model.parameters()).device
    out = target.model.generate(
        input_ids=input_ids.to(device),
        max_new_tokens=max_new_tokens,
        do_sample=False,
        temperature=1.0,
        top_p=1.0,
        num_beams=1,
        use_cache=True,
        pad_token_id=eos_token_id,
    )
    return out  # (1, L + T_gen)


@torch.no_grad()
def target_aux_hidden_states(target, full_ids):
    """Single forward pass over prompt+generation to grab aux hidden states at
    every position. Uses the SpecForge wrapper which registers layer hooks for
    the 3 aux layers (layer 1 / mid-1 / last-4 for a 36-layer Qwen3-4B)."""
    device = next(target.model.parameters()).device
    full_ids = full_ids.to(device)
    attn_mask = torch.ones_like(full_ids)
    loss_mask = torch.zeros_like(full_ids, dtype=torch.bool)
    out = target.generate_eagle3_data(full_ids, attn_mask, loss_mask)
    aux_list = out.aux_hidden_states  # list of 3 × (1, L+T, H)
    aux_hs = torch.cat(aux_list, dim=-1)  # (1, L+T, 3H)
    return aux_hs


# ---------------------------------------------------------------------------
# Free-run draft chain (matches sglang EAGLE3 verify-time behavior)
# ---------------------------------------------------------------------------


@torch.no_grad()
def draft_free_run_chain(draft, prev_token_id: int, aux_at_p: torch.Tensor, K: int):
    """Run draft for K steps starting from the target's aux hidden state at
    position p and the token at position p. The draft predicts target tokens
    at positions p+1..p+K.
    """
    device = next(draft.parameters()).device
    dtype = next(draft.parameters()).dtype
    aux = aux_at_p.reshape(1, 1, -1).to(device=device, dtype=dtype)
    prev_ids = torch.tensor([[prev_token_id]], device=device, dtype=torch.long)
    predicted = []

    for _ in range(K):
        emb = draft.embed_input_ids(prev_ids)          # (1, 1, H)
        hidden = draft.forward(aux, emb)               # (1, 1, H)
        draft_logits = draft.compute_logits(hidden)    # (1, 1, draft_vocab)
        d_tok = draft_logits[:, -1, :].argmax(dim=-1)  # (1,)
        # Map draft vocab → target vocab via d2t (usually identity but buffer exists).
        t_tok = d_tok + draft.d2t[d_tok]
        predicted.append(int(t_tok.item()))

        # Next step: draft's own hidden is repeated to 3H for the fc(3H→H) input.
        aux = hidden.repeat(1, 1, 3)
        prev_ids = t_tok.view(1, 1)

    return predicted


# ---------------------------------------------------------------------------
# α_k loop
# ---------------------------------------------------------------------------


@torch.no_grad()
def measure_alpha_k(
    target, draft, tokenizer, prompts, max_new_tokens, K, max_positions, eos_token_id
):
    uncond_match = [0] * K
    uncond_total = [0] * K
    cond_match = [0] * K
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
        # positions p where we can evaluate a K-step chain:
        #   p ∈ [prompt_len-1, prompt_len + T_gen - 1 - K]
        lo = prompt_len - 1
        hi = prompt_len + T_gen - 1 - K
        if hi < lo:
            continue

        positions = list(range(lo, hi + 1))
        if max_positions and len(positions) > max_positions:
            random.shuffle(positions)
            positions = sorted(positions[:max_positions])

        target_seq = full_ids[0].tolist()

        for p in positions:
            prev_tok = target_seq[p]
            aux_at_p = aux_hs[0, p, :]
            ref = target_seq[p + 1 : p + 1 + K]
            pred = draft_free_run_chain(draft, prev_tok, aux_at_p, K)

            all_prev_ok = True
            for k in range(K):
                uncond_total[k] += 1
                if pred[k] == ref[k]:
                    uncond_match[k] += 1
                if all_prev_ok:
                    cond_total[k] += 1
                    if pred[k] == ref[k]:
                        cond_match[k] += 1
                    else:
                        all_prev_ok = False

        total_prompts += 1
        total_positions += len(positions)
        if (pi + 1) % 10 == 0:
            dt = time.time() - t0
            print(
                f"  [{pi+1}/{len(prompts)}] prompts done | "
                f"positions accumulated={total_positions} | elapsed={dt:.1f}s"
            )

    alpha_uncond = [
        (uncond_match[k] / uncond_total[k]) if uncond_total[k] else None
        for k in range(K)
    ]
    alpha_cond = [
        (cond_match[k] / cond_total[k]) if cond_total[k] else None
        for k in range(K)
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
    ap.add_argument("--ttt-length", type=int, default=7, help="K")
    ap.add_argument("--max-positions-per-prompt", type=int, default=32)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    # HFEagle3TargetModel calls get_tp_group() unconditionally on load, so we
    # need the process groups set up even for tp_size=1.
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
        # AutoDraftModelConfig.from_file gives us the draft config; we load
        # weights via AutoEagle3DraftModel.from_pretrained (SpecForge's save
        # format drops embed/lm_head — we restore embed from the target below).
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
            max_positions=args.max_positions_per_prompt,
            eos_token_id=eos_id,
        )
        result["train_domain"] = args.train_domain
        result["eval_domain"] = args.eval_domain
        result["draft_ckpt"] = str(args.draft)
        result["K"] = args.ttt_length

        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(result, f, indent=2)
        print(f"[out] wrote {args.out}")
        summary = {
            k: result[k]
            for k in (
                "alpha_k_uncond",
                "alpha_k_cond",
                "theoretical_accept_length",
                "n_prompts_used",
                "n_positions",
            )
        }
        print(json.dumps(summary, indent=2))
    finally:
        destroy_distributed()


if __name__ == "__main__":
    main()
