"""
Baseline EAGLE3 training driver for the standard `LlamaForCausalLMEagle3`
(one attention block + one shared MLP, no routing). Used as the fair-comparison
baseline against the routed-MLP variant.

Mirrors `train_routed.py` so the only differences are:
  - draft model class (LlamaForCausalLMEagle3 instead of RoutedLlamaForCausalLMEagle3)
  - no training-stage gating (single-stage training)
  - no router_logits / domain_id (just standard EAGLE3 draft loss)

For a fair comparison the caller must train for the same number of total
steps as the 3-stage routed pipeline.
"""

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

try:
    import wandb
except Exception:
    wandb = None


def _import_specforge():
    import sys
    repo_root = Path(__file__).resolve().parent.parent
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from specforge.modeling.draft.llama3_eagle import LlamaForCausalLMEagle3
    return LlamaForCausalLMEagle3


# ---- Data (reuse the routed driver's loader so both see identical samples) ----

def _read_jsonl(path: Path) -> List[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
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


class _Dataset(Dataset):
    def __init__(self, rows: List[dict], tokenizer, max_length: int):
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx):
        text = _format_conv(self.tokenizer, self.rows[idx]["conversations"])
        enc = self.tokenizer(
            text, max_length=self.max_length, padding="max_length",
            truncation=True, return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"][0],
            "attention_mask": enc["attention_mask"][0],
        }


# ---- Hidden-states extraction (same convention as train_routed.py) ----

def _aux_layers(num_layers: int):
    return 1, num_layers // 2, num_layers - 4


@torch.no_grad()
def _extract_aux(target, input_ids, attn_mask):
    out = target(
        input_ids=input_ids, attention_mask=attn_mask,
        output_hidden_states=True, use_cache=False,
    )
    L = target.config.num_hidden_layers
    lo, mi, hi = _aux_layers(L)
    hs = torch.cat(
        (out.hidden_states[lo], out.hidden_states[mi], out.hidden_states[hi]), dim=-1
    )
    return hs, out.logits


# ---- Build baseline draft ----

def _build_baseline(config_path: str, attention_backend: str, device, dtype,
                    target_embed: Optional[torch.Tensor]):
    LlamaForCausalLMEagle3 = _import_specforge()
    config = AutoConfig.from_pretrained(config_path)
    model = LlamaForCausalLMEagle3(config, attention_backend=attention_backend)
    model = model.to(dtype=dtype, device=device)
    if target_embed is not None:
        with torch.no_grad():
            model.embed_tokens.weight.copy_(target_embed.to(model.embed_tokens.weight))
    return model, config


# ---- Train loop ----

def train(args, draft, target, loader, device, dtype, ckpt_dir):
    # Standard EAGLE3 draft is the same draft loss as Stage 1/3 of the routed
    # driver: argmax distillation on the same-position target logits.
    optim = torch.optim.AdamW(draft.parameters(), lr=args.learning_rate,
                              weight_decay=args.weight_decay)
    total_steps = 0
    last_loss = float("nan"); last_acc = float("nan")
    for epoch in range(args.num_epochs):
        for batch in loader:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attn_mask = batch["attention_mask"].to(device, non_blocking=True)
            hs_3H, target_logits = _extract_aux(target, input_ids, attn_mask)
            hs_3H = hs_3H.to(dtype=dtype)

            # The LlamaForCausalLMEagle3 top-level forward does fc+midlayer+norm,
            # returning hidden states (NOT logits). compute_logits() applies the
            # lm_head separately. Replicate routed driver's "logits then CE".
            inputs_embeds = draft.embed_input_ids(input_ids)
            hidden_proj = draft.project_hidden_states(hs_3H)

            batch_size, seq_length = input_ids.shape
            device_in = input_ids.device
            position_ids = torch.arange(0, seq_length, dtype=torch.long, device=device_in)
            position_ids = position_ids.unsqueeze(0).view(-1, seq_length)
            am = torch.ones((batch_size, seq_length), dtype=torch.bool, device=device_in) \
                if attn_mask is None else attn_mask
            am = draft.prepare_decoder_attention_mask(
                attention_mask=am, hidden_states=hidden_proj,
                batch_size=batch_size, seq_length=seq_length, past_key_values_length=0,
            )

            mid_out = draft.midlayer(
                input_emb=inputs_embeds, hidden_states=hidden_proj,
                cache_hidden=None, attention_mask=am, position_ids=position_ids,
                past_key_values=None, output_attentions=False, use_cache=False,
            )
            logits = draft.compute_logits(mid_out)

            target_ids = target_logits.argmax(-1).clamp_max(draft.draft_vocab_size - 1)
            B, S, V = logits.shape
            mask = attn_mask.to(logits.dtype)
            ce = F.cross_entropy(logits.view(B*S, V), target_ids.view(B*S),
                                 reduction="none").view(B, S)
            loss = (ce * mask).sum() / mask.sum().clamp_min(1.0)

            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(draft.parameters(), args.max_grad_norm)
            optim.step()

            with torch.no_grad():
                hits = ((logits.argmax(-1) == target_ids).float() * mask).sum()
                last_acc = float((hits / mask.sum().clamp_min(1.0)).item())
            total_steps += 1
            last_loss = float(loss.item())
            if total_steps % args.log_interval == 0:
                print(f"[baseline epoch={epoch} step={total_steps}] "
                      f"loss={last_loss:.4f} top1_acc={last_acc:.3f}")
                if wandb is not None and getattr(args, "_wandb_run", None) is not None:
                    wandb.log({
                        "baseline/loss": last_loss,
                        "baseline/top1_acc": last_acc,
                        "baseline/step": total_steps,
                    }, step=total_steps)
            if args.max_num_steps is not None and total_steps >= args.max_num_steps:
                break
        if args.max_num_steps is not None and total_steps >= args.max_num_steps:
            break

    epoch_dir = Path(ckpt_dir) / f"epoch_0_step_{total_steps}"
    epoch_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"model": {k: v.detach().cpu() for k, v in draft.state_dict().items()},
                "meta": {"step": total_steps, "loss": last_loss, "top1_acc": last_acc}},
               epoch_dir / "training_state.pt")
    with open(epoch_dir / "meta.json", "w") as f:
        json.dump({"step": total_steps, "loss": last_loss, "top1_acc": last_acc}, f)
    print(f"[ckpt] saved baseline step={total_steps} → {epoch_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-model-path", required=True)
    ap.add_argument("--draft-model-config", required=True)
    ap.add_argument("--train-data-path", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--num-epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--learning-rate", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--max-num-steps", type=int, default=None)
    ap.add_argument("--log-interval", type=int, default=10)
    ap.add_argument("--attention-backend", default="sdpa",
                    choices=("sdpa", "fa", "flex_attention"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--wandb-project", default=None)
    ap.add_argument("--wandb-run-name", default=None)
    args = ap.parse_args()
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    args._wandb_run = None
    if args.wandb_project and wandb is not None:
        try:
            args._wandb_run = wandb.init(
                project=args.wandb_project, name=args.wandb_run_name,
                config=vars(args), reinit=True,
            )
        except Exception as e:
            print(f"[wandb] init failed: {e}")

    tokenizer = AutoTokenizer.from_pretrained(args.target_model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    rows = _read_jsonl(Path(args.train_data_path))
    print(f"[data] loaded {len(rows)} rows")
    dataset = _Dataset(rows, tokenizer, args.max_length)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)

    target = AutoModelForCausalLM.from_pretrained(
        args.target_model_path, torch_dtype=dtype,
    ).to(device).eval()
    for p in target.parameters():
        p.requires_grad = False

    target_embed = None
    try:
        target_embed = target.get_input_embeddings().weight.detach()
    except Exception:
        pass
    draft, _ = _build_baseline(
        args.draft_model_config, args.attention_backend, device, dtype, target_embed,
    )
    print(f"[draft] params total={sum(p.numel() for p in draft.parameters()):,}")

    out_dir = Path(args.output_dir); out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    train(args, draft, target, loader, device, dtype, out_dir)
    print(f"[done] baseline wall={time.time()-t0:.1f}s")

    if args._wandb_run is not None:
        args._wandb_run.finish()


if __name__ == "__main__":
    main()
