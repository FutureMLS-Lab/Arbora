# C3 Variant C: KL regularization — implementation design

**Status**: design only, not implemented yet. Needs trainer-side change
in `vendor/aurora/aurora/training/eagle3_trainer.py`. Defer until Variant
B (gradient accumulation) results are in and we know whether Variant C
is needed for the §5.8.4 engineering ablation paper claim.

## Hypothesis

If forgetting magnitude survives a KL anchor to the random-init draft
(λ=0.01), then the speculator's drift is genuinely needed to fit the
non-stationary distribution — not a bug in Aurora's update rule.
Conversely, if KL anchoring substantially reduces drop, we have a
cheap algorithmic mitigation for §5.7 (in addition to replay).

## Implementation outline (~80 LOC change in eagle3_trainer.py)

### 1. Argument

In `aurora/config/train_config.py`, add:
```python
kl_lambda: float = 0.0  # 0.0 = no KL anchor; 0.01 = mild anchor
kl_anchor_path: Optional[str] = None  # path to frozen base draft; if
                                       # None and kl_lambda>0, snapshot
                                       # current draft at init.
```

### 2. Init: snapshot frozen reference

In `Eagle3Trainer.init_model()`, after `self.model = eagle3_model` (post FSDP):

```python
self.kl_lambda = float(getattr(self.args, "kl_lambda", 0.0))
self.frozen_draft = None
if self.kl_lambda > 0:
    # Snapshot current draft state (= random-init weights) to a frozen
    # reference NOT wrapped with FSDP — kept on a single GPU per rank
    # for cheap forward inference.
    import copy
    with torch.no_grad():
        # CRITICAL: gather full state from FSDP first
        full_state = {k: v.full_tensor().detach().clone()
                      for k, v in self.draft_model.state_dict().items()}
    # Build a separate, non-FSDP, non-trainable copy
    frozen_init = AutoEagle3DraftModel.from_config(
        draft_model_config,
        attention_backend=self.args.attention_backend,
        torch_dtype=torch.bfloat16,
    )
    frozen_init.load_state_dict(full_state, strict=False)
    frozen_init.eval()
    frozen_init.requires_grad_(False)
    frozen_init.cuda()
    self.frozen_draft = frozen_init
    logger.info(f"[Rank {self.dp_rank}] frozen reference draft snapshot "
                f"taken at random init for KL anchor (λ={self.kl_lambda})")
```

### 3. Forward: compute KL term

In `Eagle3Trainer._forward()`, after `plosses, _, acces = self.model(...)`:

```python
kl_loss = torch.tensor(0.0, device=plosses[0].device)
if self.frozen_draft is not None and self.kl_lambda > 0:
    # Run frozen reference forward on same inputs to get reference logits.
    with torch.no_grad():
        ref_plosses, _, _ = self.frozen_draft.eagle3_forward_inference(
            input_ids=input_ids,
            attention_mask=batch["attention_mask"].cuda(),
            target=target,
            loss_mask=loss_mask,
            hidden_states=batch["hidden_states"].cuda(),
        )
    # KL between current draft predictions and frozen-init predictions
    # at each speculative step. Sum over steps with same 0.8^i weighting
    # used for ploss.
    cur_logits = self.draft_model.last_logits  # add this attribute in forward
    ref_logits = self.frozen_draft.last_logits
    kl_per_step = torch.nn.functional.kl_div(
        torch.nn.functional.log_softmax(cur_logits, dim=-1),
        torch.nn.functional.softmax(ref_logits, dim=-1),
        reduction="batchmean",
    )
    kl_loss = self.kl_lambda * kl_per_step
return plosses, kl_loss, acces  # add kl_loss as new return
```

### 4. Backward: add KL to total

In `Eagle3Trainer._backward()`:

```python
def _backward(self, plosses, kl_loss=None, accumulation_steps=1):
    ploss_weight = [0.8**i for i in range(len(plosses))]
    ploss = sum(ploss_weight[i] * plosses[i] for i in range(len(plosses)))
    if kl_loss is not None and self.kl_lambda > 0:
        ploss = ploss + kl_loss
    ploss = ploss / accumulation_steps
    ploss.backward()
    return ploss
```

### 5. Update training loop call sites

`train_entry.py` lines 158/345 (where `_forward` and `_backward` are called):
add the new `kl_loss` return value, pass through to `_backward`.

## SBATCH wrapper for Variant C

When implementation lands, wrapper script becomes:

```bash
# run_aurora_ablate_kl.sh
export AURORA_EXTRA_OVERRIDES="training.kl_lambda=0.01"
# Same TRAFFIC_SEQ as Phase 6 codetwice
TRAFFIC_SEQ="round1/math round1/code round1/code round1/commonsense round1/finance round1/chat"
# ... rest same as ablate_accumulate.sh
```

## Cost analysis

- Trainer-side impl: ~1 day to write + smoke test on a 1K-req run
- Memory cost: 2× draft size (frozen reference is non-FSDP, fp16, ~2GB on
  one GPU per rank). Acceptable on 80GB H200.
- Compute cost: 2× forward passes per step (current + frozen). May slow
  training ~30-50%. Acceptable since codetwice is only ~6h baseline →
  ~9-10h with KL.

## Decision points (defer to user when Variant B results in)

1. If Variant B (accumulate=8) shows isolation drop within ±50% of
   control, the "engineering artifact" attack is mostly defended.
   Variant C becomes "additional bonus" rather than "required defense".
2. If Variant B shows substantial change (e.g., ±100%), the mechanism
   is sensitive to engineering choices — Variant C becomes important
   to disambiguate (does KL anchor protect against the same effect?)
3. If Variant C +KL substantially reduces drop, paper §5.7 gets a
   second mitigation result alongside replay (production-friendly:
   no held-out data needed, just λ × KL added to existing loss).
