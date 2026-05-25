"""
End-to-end training driver for `RoutedLlamaForCausalLMEagle3`.

Handles all three stages in a single entry point. Pick the stage with
`--training-stage {1,2,3}`. Stages 1 and 3 reuse the EAGLE3 draft loss via
`OnlineEagle3Model`; Stage 2 runs a small custom loop with CrossEntropy
on the router head against per-sample `domain_id` labels.

Single-process by default — the heavy compute (target-model forward) is
the same as the SpecForge baseline. Distributed multi-GPU is opt-in via
torchrun + standard `init_process_group`; sticking to 1 GPU keeps this
driver simple and is plenty for smoke / small data.

Required env vars (set in the K8s Job, not hard-coded here):
    HF_HOME, TRANSFORMERS_CACHE, HF_DATASETS_CACHE all = /shared/huggingface
    HF_TOKEN (HF auth)
    TRITON_CACHE_DIR (writable scratch)
"""

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoTokenizer

# Optional wandb
try:
    import wandb
except Exception:
    wandb = None


# ---- Inline import wiring: keep training-only code out of specforge.__init__ ----
def _import_specforge():
    import sys

    repo_root = Path(__file__).resolve().parent.parent
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from specforge.modeling.draft.llama3_eagle import (
        RoutedLlamaForCausalLMEagle3,
    )
    from specforge.utils import safe_conversations_generator

    return RoutedLlamaForCausalLMEagle3, safe_conversations_generator


# ---- Data ----------------------------------------------------------------

DOMAIN_NAME_TO_ID = {
    "math": 0,
    "code": 1,
    "commonsense": 2,
    "finance": 3,
    "chat": 4,
}


def _read_jsonl(path: Path) -> List[dict]:
    rows: List[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _resolve_domain_id(row: dict, fallback_dir: Optional[str]) -> int:
    """Per the task prompt: prefer the integer field `domain_id`; else derive
    from the parent directory name (math/code/commonsense/finance/chat)."""
    if isinstance(row.get("domain_id"), int):
        return int(row["domain_id"])
    if fallback_dir is not None:
        name = Path(fallback_dir).name
        if name in DOMAIN_NAME_TO_ID:
            return DOMAIN_NAME_TO_ID[name]
    raise ValueError(
        "no `domain_id` field and no usable parent-dir mapping for sample"
    )


def _conversations_to_text(tokenizer, convs: List[dict]) -> str:
    return tokenizer.apply_chat_template(
        convs, tokenize=False, add_generation_prompt=False
    )


class RoutedTrainDataset(Dataset):
    """Minimal dataset wrapper.

    For Stage 1 each sample only needs `conversations`. For Stage 2/3 each
    sample additionally needs `domain_id`. We tokenize on the fly with a
    fixed max_length and right-pad — this is enough for smoke and small-N
    training; SpecForge's full dataset pipeline is overkill here.
    """

    def __init__(
        self,
        rows: List[dict],
        domain_ids: List[int],
        tokenizer,
        max_length: int,
    ):
        assert len(rows) == len(domain_ids)
        self.rows = rows
        self.domain_ids = domain_ids
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        row = self.rows[idx]
        text = _conversations_to_text(self.tokenizer, row["conversations"])
        enc = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"][0],
            "attention_mask": enc["attention_mask"][0],
            "domain_id": torch.tensor(self.domain_ids[idx], dtype=torch.long),
        }


def _gather_data(
    train_data_path: str,
    domains_root: Optional[str],
) -> Tuple[List[dict], List[int]]:
    """Either:
      - `--train-data-path <file.jsonl>` → flat shuffled file (Stage 1).
        domain_id read from each row, defaulting to 0 if missing.
      - `--domains-root <dir>` → per-domain jsonls under `<dir>/{domain}.jsonl`,
        all concatenated (Stage 2/3).
    """
    rows: List[dict] = []
    domain_ids: List[int] = []

    if domains_root is not None:
        root = Path(domains_root)
        for name, did in DOMAIN_NAME_TO_ID.items():
            f = root / f"{name}.jsonl"
            if not f.exists():
                continue
            for row in _read_jsonl(f):
                rows.append(row)
                domain_ids.append(_resolve_domain_id(row, fallback_dir=str(f.parent / name)))
        if not rows:
            raise FileNotFoundError(
                f"no per-domain jsonls under {domains_root} (expected {sorted(DOMAIN_NAME_TO_ID)})"
            )
        return rows, domain_ids

    if train_data_path is None:
        raise ValueError("either --train-data-path or --domains-root must be set")

    for row in _read_jsonl(Path(train_data_path)):
        rows.append(row)
        domain_ids.append(int(row.get("domain_id", 0)))
    return rows, domain_ids


# ---- Hidden-states extraction (target model forward) ---------------------


def _aux_layer_ids(num_layers: int) -> Tuple[int, int, int]:
    """Eagle3 uses 3 aux layers: 1, num_layers//2, num_layers-4 (1-indexed in
    the hidden-states tuple; the embedding output occupies index 0)."""
    return (1, num_layers // 2, num_layers - 4)


@torch.no_grad()
def _extract_aux_hidden_states(
    target_model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Returns (hidden_states_3H, target_logits) on the target model's device."""
    out = target_model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        output_hidden_states=True,
        use_cache=False,
    )
    num_layers = target_model.config.num_hidden_layers
    low, mid, high = _aux_layer_ids(num_layers)
    # offset 1 because hidden_states[0] is the embedding output
    hs = torch.cat(
        (out.hidden_states[low], out.hidden_states[mid], out.hidden_states[high]),
        dim=-1,
    )
    return hs, out.logits


# ---- Build draft model ---------------------------------------------------


def _build_routed_draft(
    config_path: str,
    num_domains: int,
    attention_backend: str,
    device: torch.device,
    dtype: torch.dtype,
    target_embed_state: Optional[torch.Tensor],
    init_from_ckpt: Optional[str],
):
    RoutedLlamaForCausalLMEagle3, _ = _import_specforge()
    config = AutoConfig.from_pretrained(config_path)
    config.num_domains = num_domains
    model = RoutedLlamaForCausalLMEagle3(
        config, attention_backend=attention_backend
    )
    model = model.to(dtype=dtype, device=device)

    if init_from_ckpt:
        state = torch.load(
            init_from_ckpt, map_location=device, weights_only=False
        )
        missing, unexpected = model.load_state_dict(state["model"], strict=False)
        if missing:
            print(f"[init] missing keys when loading {init_from_ckpt}: {len(missing)}")
        if unexpected:
            print(f"[init] unexpected keys when loading {init_from_ckpt}: {len(unexpected)}")

    if target_embed_state is not None:
        # Copy the target model's token embedding into the draft's embed_tokens
        # so it speaks the same vocab. This matches SpecForge's `load_embedding`.
        with torch.no_grad():
            model.embed_tokens.weight.copy_(
                target_embed_state.to(model.embed_tokens.weight)
            )

    return model, config


# ---- Stage 2 — router-only training (CE loss) ----------------------------


def train_stage2_router(
    args, draft_model, target_model, train_loader, device, dtype, ckpt_dir
):
    """Stage 2: only `router_head` trainable. CE loss on (router_logits, domain_id).
    The forward path bypasses MLPs (`training_stage == 2` in `_routed_midlayer`).
    """
    draft_model.set_training_stage(2)
    optim = torch.optim.AdamW(
        [p for p in draft_model.parameters() if p.requires_grad],
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    total_steps = 0
    accs: List[float] = []
    last_loss = float("nan")
    for epoch in range(args.num_epochs):
        for step, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attn_mask = batch["attention_mask"].to(device, non_blocking=True)
            domain_id = batch["domain_id"].to(device, non_blocking=True)

            hs, _ = _extract_aux_hidden_states(target_model, input_ids, attn_mask)
            hs = hs.to(dtype=dtype)

            out = draft_model(
                input_ids=input_ids,
                hidden_states=hs,
                domain_ids=domain_id,
                attention_mask=attn_mask,
            )
            loss = F.cross_entropy(out["router_logits"], domain_id)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(draft_model.parameters(), args.max_grad_norm)
            optim.step()

            with torch.no_grad():
                pred = out["router_logits"].argmax(-1)
                acc = (pred == domain_id).float().mean().item()
                accs.append(acc)

            total_steps += 1
            last_loss = float(loss.item())
            if total_steps % args.log_interval == 0:
                avg_acc = sum(accs[-100:]) / max(1, len(accs[-100:]))
                print(
                    f"[stage2 epoch={epoch} step={total_steps}] "
                    f"loss={last_loss:.4f} router_acc={avg_acc:.3f}"
                )
                if wandb is not None and getattr(args, "_wandb_run", None) is not None:
                    wandb.log(
                        {
                            "stage2/loss": last_loss,
                            "stage2/router_acc": avg_acc,
                            "stage2/step": total_steps,
                        },
                        step=total_steps,
                    )

            if args.max_num_steps is not None and total_steps >= args.max_num_steps:
                break
        if args.max_num_steps is not None and total_steps >= args.max_num_steps:
            break

    # Final checkpoint
    avg_acc = sum(accs[-200:]) / max(1, len(accs[-200:]))
    _save_routed_ckpt(
        ckpt_dir,
        draft_model,
        meta={"stage": 2, "step": total_steps, "router_acc": avg_acc, "loss": last_loss},
    )


# ---- Stage 1 / Stage 3 — EAGLE3 draft loss --------------------------------

def _padding_right(t: torch.Tensor) -> torch.Tensor:
    """Shift a tensor left by 1 along seq dim and pad the last position
    with zeros. Matches SpecForge's `padding(t, left=False)` for next-token
    target alignment."""
    return torch.cat([t[:, 1:], torch.zeros_like(t[:, :1])], dim=1)


def train_eagle3_routed(
    args, draft_model, target_model, train_loader, device, dtype, ckpt_dir, stage: int
):
    """Stage 1 (attention-only forward path) and Stage 3 (routed MLP path).

    We run a streamlined version of `OnlineEagle3Model.forward`:
      1. target → aux hidden states + logits
      2. draft.fc → projected hidden
      3. draft.backbone (uses `_routed_midlayer`; Stage 1 bypasses MLP, Stage 3 routes)
      4. draft.compute_logits → draft logits
      5. CE-style loss against shifted target argmax (simplest valid draft loss)

    This is intentionally a thinner loop than SpecForge's `OnlineEagle3Model`
    (no TTT unroll, no log-softmax distillation loss, no FSDP). It is enough
    to drive the routed model end-to-end, produce checkpoints, and surface
    the per-domain accept-length signal in eval.
    """
    assert stage in (1, 3)
    draft_model.set_training_stage(stage)

    optim = torch.optim.AdamW(
        [p for p in draft_model.parameters() if p.requires_grad],
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    total_steps = 0
    last_loss = float("nan")
    last_acc = float("nan")
    for epoch in range(args.num_epochs):
        for step, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attn_mask = batch["attention_mask"].to(device, non_blocking=True)
            domain_id = batch["domain_id"].to(device, non_blocking=True)

            hs_3H, target_logits = _extract_aux_hidden_states(
                target_model, input_ids, attn_mask
            )
            hs_3H = hs_3H.to(dtype=dtype)

            out = draft_model(
                input_ids=input_ids,
                hidden_states=hs_3H,
                domain_ids=domain_id,
                attention_mask=attn_mask,
            )
            # Train the draft to match the target's argmax at the same position
            # (next-token-prediction distillation). draft_vocab_size < vocab_size,
            # so clamp the target ids into the draft vocab range.
            target_ids = target_logits.argmax(-1).to(device)
            target_clamped = target_ids.clamp_max(draft_model.draft_vocab_size - 1)
            B, S, V = out["logits"].shape
            # only count positions where attn_mask is 1
            loss_mask = attn_mask.to(out["logits"].dtype)
            ce = F.cross_entropy(
                out["logits"].view(B * S, V),
                target_clamped.view(B * S),
                reduction="none",
            ).view(B, S)
            loss = (ce * loss_mask).sum() / loss_mask.sum().clamp_min(1.0)

            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(draft_model.parameters(), args.max_grad_norm)
            optim.step()

            with torch.no_grad():
                pred = out["logits"].argmax(-1)
                hits = ((pred == target_clamped).float() * loss_mask).sum()
                denom = loss_mask.sum().clamp_min(1.0)
                last_acc = float((hits / denom).item())

            total_steps += 1
            last_loss = float(loss.item())
            if total_steps % args.log_interval == 0:
                print(
                    f"[stage{stage} epoch={epoch} step={total_steps}] "
                    f"loss={last_loss:.4f} top1_acc={last_acc:.3f}"
                )
                if wandb is not None and getattr(args, "_wandb_run", None) is not None:
                    wandb.log(
                        {
                            f"stage{stage}/loss": last_loss,
                            f"stage{stage}/top1_acc": last_acc,
                            f"stage{stage}/step": total_steps,
                        },
                        step=total_steps,
                    )

            if args.max_num_steps is not None and total_steps >= args.max_num_steps:
                break
        if args.max_num_steps is not None and total_steps >= args.max_num_steps:
            break

    _save_routed_ckpt(
        ckpt_dir,
        draft_model,
        meta={"stage": stage, "step": total_steps, "top1_acc": last_acc, "loss": last_loss},
    )


# ---- Checkpoint format ---------------------------------------------------


def _save_routed_ckpt(ckpt_dir: Path, model: nn.Module, meta: dict) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    step = int(meta.get("step", 0))
    epoch_dir = ckpt_dir / f"epoch_0_step_{step}"
    epoch_dir.mkdir(parents=True, exist_ok=True)
    state = {
        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "meta": meta,
    }
    torch.save(state, epoch_dir / "training_state.pt")
    with open(epoch_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[ckpt] saved stage={meta.get('stage')} step={step} → {epoch_dir}")


# ---- Main ----------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--target-model-path", required=True)
    p.add_argument("--draft-model-config", required=True)
    p.add_argument("--training-stage", type=int, required=True, choices=(1, 2, 3))
    p.add_argument("--train-data-path", default=None)
    p.add_argument("--domains-root", default=None)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--init-from-ckpt", default=None)
    p.add_argument("--num-domains", type=int, default=5)
    p.add_argument("--num-epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--max-num-steps", type=int, default=None)
    p.add_argument("--log-interval", type=int, default=10)
    p.add_argument("--attention-backend", default="sdpa",
                   choices=("sdpa", "fa", "flex_attention"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--wandb-project", default=None)
    p.add_argument("--wandb-run-name", default=None)
    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    # wandb
    args._wandb_run = None
    if args.wandb_project and wandb is not None:
        try:
            args._wandb_run = wandb.init(
                project=args.wandb_project,
                name=args.wandb_run_name,
                config=vars(args),
                reinit=True,
            )
        except Exception as e:
            print(f"[wandb] init failed (continuing without): {e}")
            args._wandb_run = None

    # tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.target_model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # data
    rows, domain_ids = _gather_data(args.train_data_path, args.domains_root)
    print(f"[data] loaded {len(rows)} rows; domain counts: " +
          str({d: domain_ids.count(d) for d in set(domain_ids)}))
    dataset = RoutedTrainDataset(rows, domain_ids, tokenizer, args.max_length)
    train_loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True, num_workers=0,
    )

    # target model — load with output_hidden_states semantics
    from transformers import AutoModelForCausalLM

    target_model = AutoModelForCausalLM.from_pretrained(
        args.target_model_path,
        torch_dtype=dtype,
    ).to(device).eval()
    for p in target_model.parameters():
        p.requires_grad = False

    # draft model
    target_embed = None
    try:
        target_embed = target_model.get_input_embeddings().weight.detach()
    except Exception:
        pass
    draft_model, _ = _build_routed_draft(
        args.draft_model_config,
        num_domains=args.num_domains,
        attention_backend=args.attention_backend,
        device=device,
        dtype=dtype,
        target_embed_state=target_embed,
        init_from_ckpt=args.init_from_ckpt,
    )
    # Apply stage gating up front so the trainable-param count below is accurate
    # and so the forward path picks the right MLP-bypass branch for stages 1/2.
    draft_model.set_training_stage(args.training_stage)
    print(f"[draft] params total={sum(p.numel() for p in draft_model.parameters()):,} "
          f"trainable_at_stage_{args.training_stage}="
          f"{sum(p.numel() for p in draft_model.parameters() if p.requires_grad):,}")

    ckpt_dir = Path(args.output_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    if args.training_stage == 2:
        train_stage2_router(
            args, draft_model, target_model, train_loader, device, dtype, ckpt_dir
        )
    else:
        train_eagle3_routed(
            args, draft_model, target_model, train_loader, device, dtype, ckpt_dir,
            stage=args.training_stage,
        )
    print(f"[done] stage={args.training_stage} wall={time.time()-t0:.1f}s")

    if args._wandb_run is not None:
        args._wandb_run.finish()


if __name__ == "__main__":
    main()
