# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""DFlash training model: wraps the DFlash draft model with training-specific logic.

Handles anchor sampling, block-causal mask generation, noise input construction,
and cross-entropy loss with exponential decay weighting.

Matches SpecForge's OnlineDFlashModel (specforge/core/dflash.py).
"""

from typing import List, NamedTuple, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from torchspec.models.draft.token_level_moe import RouterMode, dispatch_mask_from_block_keep
import torchspec.models.draft.token_level_moe as _tlm

_REF_PREFIX_STATS = {"calls": 0, "blocks": 0.0, "ref": 0.0, "cur": 0.0, "longer": 0.0, "shorter": 0.0}


_WTA = {"calls": 0, "blocks": 0.0, "best": 0.0, "runs": None, "wins": None}


_TARGET_KL_CHECKS = [0]
_FALLBACK_LOG = [0]


def _wta_log(runs: torch.Tensor, winner: torch.Tensor, blocks: torch.Tensor) -> None:
    s = _WTA
    s["calls"] += 1
    b = blocks.float()
    n_paths = runs.shape[-1]
    if s["runs"] is None:
        s["runs"], s["wins"] = [0.0] * n_paths, [0.0] * n_paths
    s["blocks"] += float(b.sum())
    s["best"] += float((runs.max(-1).values.float() * b).sum())
    for p in range(n_paths):
        s["runs"][p] += float((runs[..., p].float() * b).sum())
        s["wins"][p] += float(((winner == p - 1).float() * b).sum())
    if s["calls"] % 500 == 0:
        rank0 = not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0
        n = max(s["blocks"], 1.0)
        if rank0:
            names = ["router"] + [f"e{p}" for p in range(n_paths - 1)]
            print(f"WTA calls={s['calls']} blocks={int(s['blocks'])} best_run={s['best'] / n:.4f} "
                  + " ".join(f"run_{m}={r / n:.4f}" for m, r in zip(names, s["runs"])) + " "
                  + " ".join(f"win_{m}={w / n:.4f}" for m, w in zip(names, s["wins"])), flush=True)
        s["blocks"], s["best"] = 0.0, 0.0
        s["runs"], s["wins"] = [0.0] * n_paths, [0.0] * n_paths


def _ref_prefix_log(ref_run: torch.Tensor, cur_run: torch.Tensor, blocks: torch.Tensor) -> None:
    s = _REF_PREFIX_STATS
    s["calls"] += 1
    b = blocks.float()
    s["blocks"] += float(b.sum())
    s["ref"] += float((ref_run.float() * b).sum())
    s["cur"] += float((cur_run.float() * b).sum())
    s["longer"] += float(((cur_run > ref_run).float() * b).sum())
    s["shorter"] += float(((cur_run < ref_run).float() * b).sum())
    if s["calls"] % 500 == 0:
        rank0 = not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0
        n = max(s["blocks"], 1.0)
        if rank0:
            print(f"REF_PREFIX calls={s['calls']} blocks={int(s['blocks'])} ref_run={s['ref'] / n:.4f} "
                  f"cur_run={s['cur'] / n:.4f} longer={s['longer'] / n:.4f} shorter={s['shorter'] / n:.4f}",
                  flush=True)
        for k in ("blocks", "ref", "cur", "longer", "shorter"):
            s[k] = 0.0
from torchspec.models.ops.flex_attention import compile_friendly_create_block_mask
from torchspec.models.ops.masked_flash_attention import DFlashAttentionMask
from torchspec.utils.logging import logger

_VALID_DFLASH_LOSS_OBJECTIVES = {"decay", "dpace", "ref_prefix", "wta", "wta_experts", "wta_experts_random"}


class DFlashForwardOutput(NamedTuple):

    loss: torch.Tensor
    accuracy: torch.Tensor
    loss_per_position: torch.Tensor
    acc_per_position: torch.Tensor
    count_per_position: torch.Tensor
    accept_length: torch.Tensor
    router_logits: Optional[torch.Tensor]
    per_sample_loss: torch.Tensor
    router_stats: Optional["DFlashRouterStats"]
    # Extra objective terms of subclasses (DFlash2 selector), as (numerator, denominator) pairs,
    # and the objective's own (numerator, denominator) for trainers that pool them.
    loss_components: dict = {}
    loss_terms: Optional[tuple] = None


class DFlashRouterStats(NamedTuple):
    valid_counts: torch.Tensor
    hard_counts: torch.Tensor
    probability_sums: torch.Tensor
    z_loss_sums: torch.Tensor
    selected_probability_sums: torch.Tensor
    logit_squared_sums: torch.Tensor
    semantic_kl: torch.Tensor
    semantic_request_count: torch.Tensor
    override_count: torch.Tensor
    request_hard_counts: torch.Tensor


def _dpace_position_weights(confidences: torch.Tensor, alpha: float) -> torch.Tensor:
    """Compute detached D-PACE weights from per-position draft confidences."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"dflash_dpace_alpha must be in [0, 1], got {alpha}")

    with torch.no_grad():
        smoothed = (1.0 - alpha) * confidences.float() + alpha
        prefix_products = torch.cumprod(smoothed, dim=-1)
        weights = torch.flip(
            torch.cumsum(torch.flip(prefix_products, dims=[-1]), dim=-1),
            dims=[-1],
        )
        return weights.to(dtype=confidences.dtype)


def _create_dflash_mask_mod(
    anchor_positions: torch.Tensor,
    block_keep_mask: torch.Tensor,
    ctx_len: int,
    block_size: int,
    safe_invalid_rows: bool = False,
    is_causal: bool = False,
    sliding_window: Optional[int] = None,
):
    """Create a mask_mod function for DFlash block-causal attention.

    KV: [Context (ctx_len tokens) | Block_0 | Block_1 | ... | Block_{n-1}]
    Q:  [Block_0 | Block_1 | ... | Block_{n-1}]

    Rules:
      1. Each block sees context strictly before its anchor (kv_idx < anchor_pos)
      3. Different blocks are invisible to each other
      4. Invalid blocks (block_keep_mask=False) see nothing
    """
    num_anchors = anchor_positions.shape[1]

    def dflash_mask_mod(b, h, q_idx, kv_idx):
        q_block_id = q_idx // block_size
        anchor_pos = anchor_positions[b, q_block_id]

        is_context = kv_idx < ctx_len
        mask_context = is_context & (kv_idx < anchor_pos)

        is_draft = kv_idx >= ctx_len
        kv_block_id = (kv_idx - ctx_len) // block_size
        mask_draft = is_draft & (q_block_id == kv_block_id)

        q_offset = q_idx % block_size
        kv_offset = (kv_idx - ctx_len) % block_size
        if is_causal:
            mask_draft = mask_draft & (kv_offset <= q_offset)
        if sliding_window is not None:
            query_position = anchor_pos + q_offset
            mask_context = mask_context & (query_position - kv_idx < sliding_window)
            mask_draft = mask_draft & (
                abs(query_position - (anchor_pos + kv_offset)) < sliding_window
            )

        is_valid_block = block_keep_mask[b, q_block_id]
        semantic_mask = (mask_context | mask_draft) & is_valid_block

        if safe_invalid_rows:
            safe_dummy = (~is_valid_block) & (kv_idx == 0)
            return semantic_mask | safe_dummy
        return semantic_mask

    dflash_mask_mod.__name__ = f"dflash_mask_A{num_anchors}_B{block_size}_C{ctx_len}"
    return dflash_mask_mod


class DFlashModel(nn.Module):
    """DFlash training wrapper.

    Wraps the DFlash draft model with training-specific logic:
      - Random anchor sampling with block_keep_mask
      - Block-causal attention mask via FlexAttention
      - Noise input construction (anchor + MASK)
      - Cross-entropy loss with configurable position weighting
      - Per-position loss_mask application
    """

    def __init__(
        self,
        draft_model,
        block_size: int = 16,
        num_anchors: int = 512,
        loss_objective: str = "decay",
        dpace_alpha: float = 0.5,
        loss_decay_gamma: float = 7.0,
        request_router: Optional[nn.Module] = None,
        ce_loss_alpha: float = 1.0,
        l1_loss_alpha: float = 0.0,
    ):
        super().__init__()
        loss_objective = loss_objective.lower()
        if loss_objective not in _VALID_DFLASH_LOSS_OBJECTIVES:
            valid = ", ".join(sorted(_VALID_DFLASH_LOSS_OBJECTIVES))
            raise ValueError(
                f"Unknown DFlash loss objective {loss_objective!r}; expected one of {valid}"
            )
        if not 0.0 <= dpace_alpha <= 1.0:
            raise ValueError(f"dflash_dpace_alpha must be in [0, 1], got {dpace_alpha}")

        self.draft_model = draft_model
        self.block_size = block_size
        self.num_anchors = num_anchors
        self.loss_objective = loss_objective
        self.dpace_alpha = dpace_alpha
        self.loss_decay_gamma = loss_decay_gamma
        self.request_router = request_router
        self.ce_loss_alpha = float(ce_loss_alpha)
        self.experts_fallback_weight = 0.0   # set by the trainer (dflash_experts_fallback_weight)
        if float(l1_loss_alpha) != 0.0:
            raise NotImplementedError("dflash_l1_loss_alpha is not supported in this version")
        self.l1_loss_alpha = 0.0
        self.domain_anchored_token_moe = bool(
            getattr(draft_model.config, "domain_anchored_token_moe", False)
        )
        if self.domain_anchored_token_moe and self.request_router is None:
            raise ValueError(
                "request_router must be provided when draft_model.config.domain_anchored_token_moe is true"
            )

    def _sample_anchor_positions(
        self,
        seq_len: int,
        loss_mask: torch.Tensor,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample anchor positions per sample; returns (anchors, keep_mask).



        Returns:
        """
        bs = self.block_size
        bsz = loss_mask.shape[0]
        max_anchor = max(seq_len - bs, 0)
        max_n = self.num_anchors

        if max_anchor == 0:
            logger.warning(
                f"Sequence too short for anchor sampling (seq_len={seq_len}, "
                f"block_size={bs}). Returning dummy anchors so loss is zero."
            )
            anchors = torch.zeros(bsz, max_n, dtype=torch.long, device=device)
            keep_mask = torch.zeros(bsz, max_n, dtype=torch.bool, device=device)
            return anchors, keep_mask

        valid = loss_mask[:, : max_anchor + 1] > 0.5
        valid_counts = valid.sum(dim=1)

        indices = torch.arange(max_anchor + 1, device=device).unsqueeze(0).expand(bsz, -1)
        masked_indices = torch.where(valid, indices, seq_len + 1)

        random_vals = torch.rand(bsz, max_anchor + 1, device=device)
        random_vals = torch.where(valid, random_vals, 2.0)

        _, sorted_idx = random_vals.sort(dim=1)
        gathered = torch.gather(masked_indices, 1, sorted_idx)

        take_n = min(max_n, gathered.shape[1])
        selected = gathered[:, :take_n].sort(dim=1).values
        if take_n < max_n:
            pad = torch.zeros(bsz, max_n - take_n, dtype=torch.long, device=device)
            selected = torch.cat([selected, pad], dim=1)
        anchors = selected

        keep_mask = torch.arange(max_n, device=device).unsqueeze(0) < valid_counts.unsqueeze(
            1
        ).clamp(max=max_n)
        anchors = torch.where(keep_mask, anchors, 0)

        return anchors, keep_mask

    def _create_position_ids(
        self, anchor_positions: torch.Tensor, seq_len: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Create position IDs for context and draft tokens."""
        bsz, n_blocks = anchor_positions.shape
        device = anchor_positions.device

        context_position_ids = torch.arange(seq_len, device=device).unsqueeze(0).expand(bsz, -1)
        offsets = torch.arange(self.block_size, device=device).view(1, 1, -1)
        draft_position_ids = anchor_positions.unsqueeze(-1) + offsets
        draft_position_ids = draft_position_ids.view(bsz, -1)

        return context_position_ids, draft_position_ids

    def _draft_domain_labels(self):
        return getattr(self.draft_model, "_domain_ids", None)

    def _create_noise_embed(
        self,
        input_ids: torch.Tensor,
        anchor_positions: torch.Tensor,
        block_keep_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Create noise embeddings: anchor token at block starts, MASK elsewhere.

        Matches SpecForge's OnlineDFlashModel._create_noise_embed().
        """
        bsz, seq_len = input_ids.shape
        n = anchor_positions.shape[1]
        bs = self.block_size
        device = input_ids.device

        noise_ids = torch.full(
            (bsz, n * bs), self.draft_model.mask_token_id, dtype=torch.long, device=device
        )

        block_starts = torch.arange(n, device=device) * bs
        block_starts = block_starts.unsqueeze(0).expand(bsz, -1)

        valid_anchor_positions = anchor_positions.clamp(0, seq_len - 1)
        anchor_tokens = torch.gather(input_ids, 1, valid_anchor_positions)

        flat_batch_idx = torch.arange(bsz, device=device).unsqueeze(1).expand(bsz, n)
        noise_ids[flat_batch_idx, block_starts] = torch.where(
            block_keep_mask,
            anchor_tokens,
            torch.tensor(self.draft_model.mask_token_id, dtype=torch.long, device=device),
        )

        return self.draft_model.embed_tokens(noise_ids)

    @property
    def uses_target_hidden_states(self) -> bool:
        return False

    def _block_mask_options(self) -> dict:
        return {}

    def _block_mask_options_for_layer(self, layer_id: int) -> dict:
        """Attention-mask options (is_causal, sliding_window) of one draft layer; DFlash2 overrides."""
        del layer_id
        return self._block_mask_options()

    def _compute_logits(self, draft_hidden: torch.Tensor, lm_head_weight: torch.Tensor) -> torch.Tensor:
        if hasattr(self.draft_model, "lm_head"):
            return self.draft_model.lm_head(draft_hidden)
        return F.linear(draft_hidden, lm_head_weight)

    def _extra_training_loss(
        self,
        draft_hidden: torch.Tensor,
        logits: torch.Tensor,
        target_ids: torch.Tensor,
        objective_weights: torch.Tensor,
    ) -> tuple[torch.Tensor, dict]:
        """Additional objective numerator and logged components; DFlash2 adds its selector loss."""
        return logits.new_zeros(()), {}

    @torch.no_grad()
    def _wta_pass_predictions(
        self, path_hidden: torch.Tensor, lm_head_weight: torch.Tensor, tgt: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Draft of one expert pass for the multiple-choice selection: each position's most probable
        token, and the per-position cross-entropy for the tie-break. [B, n_blocks, block_size] each.
        DFlash2Model drafts with its path selector's chain instead."""
        bsz, n_blocks, _ = tgt.shape
        rows = path_hidden.reshape(-1, path_hidden.shape[-1])
        preds, path_ce = [], []
        for c, t in zip(rows.split(2048), tgt.reshape(-1).split(2048)):
            lg = (self.draft_model.lm_head(c) if hasattr(self.draft_model, "lm_head")
                  else F.linear(c, lm_head_weight))
            preds.append(lg.argmax(-1))
            path_ce.append(F.cross_entropy(lg.float(), t, reduction="none"))
        pred = torch.cat(preds).view(bsz, n_blocks, self.block_size)
        ce = torch.cat(path_ce).view(bsz, n_blocks, self.block_size)
        return pred, ce

    def forward(
        self,
        input_ids: torch.Tensor,
        hidden_states_list: List[torch.Tensor],
        loss_mask: torch.Tensor,
        lm_head_weight: torch.Tensor,
        return_per_sample_loss: bool = False,
        last_hidden_states: Optional[torch.Tensor] = None,
        router_mode: Optional[RouterMode] = None,
        router_calibration_fraction: float = 1.0,
        attention_mask: Optional[torch.Tensor] = None,
        conditional_alpha: float = 0.0,
        router_base_seed: int = 0,
        router_optimizer_update: int = 0,
        router_microbatch_index: int = 0,
        router_dp_rank: int = 0,
        target_hidden: Optional[torch.Tensor] = None,
    ) -> DFlashForwardOutput:
        """Full DFlash training forward pass.


        Returns:
            loss: scalar training loss (objective-weighted)
            accuracy: scalar accuracy (binary mask, no decay)
            loss_per_position: [block_size] mean loss at each within-block position
                (index 0 is the anchor slot and always 0; indices 1..B-1 are the
                predicted tokens at 1..B-1 steps past the anchor)
            acc_per_position: [block_size] mean accuracy at each within-block position
            count_per_position: [block_size] valid label count at each within-block
                position before loss decay is applied
        """
        bsz, seq_len = input_ids.shape
        device = input_ids.device

        # 1. Extract context features from target hidden states
        context_feature = self.draft_model.extract_context_feature(hidden_states_list)

        conditional_request_probabilities = None
        if self.domain_anchored_token_moe:
            if attention_mask is None:
                raise ValueError(
                    "attention_mask is required when draft_model.config.domain_anchored_token_moe is true "
                    "(request_router reads prompt tokens only)"
                )
            router_logits, conditional_request_probabilities, _ = self.request_router(
                hidden_states_list,
                attention_mask,
                loss_mask,
            )
        else:
            router_logits = (
                self.draft_model.router_logits(hidden_states_list, loss_mask)
                if getattr(self.draft_model, "learned_router", False)
                else None
            )

        # 2. Sample anchor positions with validity mask
        anchor_positions, block_keep_mask = self._sample_anchor_positions(
            seq_len, loss_mask, device
        )
        n_blocks = anchor_positions.shape[1]
        dispatch_mask = dispatch_mask_from_block_keep(block_keep_mask, self.block_size)

        label_offsets = torch.arange(0, self.block_size, device=device).view(1, 1, -1)
        routing_label_indices = anchor_positions.unsqueeze(-1) + label_offsets
        routing_valid = routing_label_indices < seq_len
        routing_safe_indices = routing_label_indices.clamp(max=seq_len - 1)
        routing_supervised = torch.gather(
            loss_mask.unsqueeze(1).expand(-1, n_blocks, -1),
            2,
            routing_safe_indices,
        ).bool()
        routing_positions = torch.arange(
            self.block_size, device=device
        ).view(1, 1, -1)
        conditional_semantic_mask = (
            block_keep_mask.unsqueeze(-1)
            & routing_valid
            & routing_supervised
            & (routing_positions > 0)
        ).view(bsz, -1)

        # 3. Create noise embeddings (anchor token + MASK tokens)
        noise_embedding = self._create_noise_embed(input_ids, anchor_positions, block_keep_mask)

        # 4. Create position IDs
        context_position_ids, draft_position_ids = self._create_position_ids(
            anchor_positions, seq_len
        )

        # 5. Create block-causal attention mask
        draft_len = n_blocks * self.block_size
        kv_len = seq_len + draft_len

        block_mask = None
        if device.type == "cuda":
            attention_backend = getattr(
                self.draft_model.config, "attention_backend", "flex_attention"
            )
            # One mask per distinct attention policy (DFlash2 may mix full and sliding-window layers).
            mask_cache = {}
            block_masks = []
            for layer_id in range(len(self.draft_model.layers)):
                options = self._block_mask_options_for_layer(layer_id)
                cache_key = tuple(sorted(options.items()))
                if cache_key not in mask_cache:
                    if attention_backend == "fa4" and any(options.values()):
                        raise NotImplementedError(
                            "attention_backend=fa4 supports only the bidirectional block mask"
                        )
                    mask_mod = _create_dflash_mask_mod(
                        anchor_positions=anchor_positions,
                        block_keep_mask=block_keep_mask,
                        ctx_len=seq_len,
                        block_size=self.block_size,
                        safe_invalid_rows=attention_backend == "fa4",
                        **options,
                    )
                    mask_cache[cache_key] = DFlashAttentionMask(
                        block_mask=compile_friendly_create_block_mask(
                            mask_mod=mask_mod,
                            B=bsz,
                            H=None,
                            Q_LEN=draft_len,
                            KV_LEN=kv_len,
                            device=device,
                        ),
                        anchor_positions=anchor_positions,
                        block_keep_mask=block_keep_mask,
                        ctx_len=seq_len,
                        block_size=self.block_size,
                    )
                block_masks.append(mask_cache[cache_key])
            block_mask = block_masks[0] if len(mask_cache) == 1 else block_masks

        draft_domain_labels = self._draft_domain_labels()

        # 6. Draft model forward — pass embeddings directly
        if router_mode is None:
            router_mode = "hard_ste" if self.training else "hard_eval"
        draft_kwargs = dict(
            draft_input_ids=None,
            context_feature=context_feature,
            draft_position_ids=draft_position_ids,
            context_position_ids=context_position_ids,
            block_mask=block_mask,
            noise_embedding=noise_embedding,
            domain_labels=draft_domain_labels,
            dispatch_mask=dispatch_mask,
            router_mode=router_mode,
            router_calibration_fraction=router_calibration_fraction,
            conditional_request_probabilities=conditional_request_probabilities,
            conditional_alpha=conditional_alpha,
            conditional_semantic_mask=conditional_semantic_mask,
            router_base_seed=router_base_seed,
            router_optimizer_update=router_optimizer_update,
            router_microbatch_index=router_microbatch_index,
            router_dp_rank=router_dp_rank,
        )
        fallback = None
        # Multiple-choice objectives: in training each block trains only the winning expert; in eval each block is
        # scored with its winning expert too (best of the expert passes), never with the frozen router, which
        # these drafters never use.
        if self.loss_objective in ("wta", "wta_experts", "wta_experts_random"):
            _tlm.FORCE_EXPERT_BLOCK[0] = self.block_size
            with torch.no_grad():
                n_exp = len(self.draft_model.layers[0].specialists)
                offs = torch.arange(self.block_size, device=device).view(1, 1, -1)
                lab = anchor_positions.unsqueeze(-1) + offs
                lab_safe = lab.clamp(max=seq_len - 1)
                tgt = torch.gather(input_ids.unsqueeze(1).expand(-1, n_blocks, -1), 2, lab_safe)
                wm = (block_keep_mask.unsqueeze(-1) & (lab < seq_len) & (offs > 0)).float()
                wm = wm * torch.gather(loss_mask.unsqueeze(1).expand(-1, n_blocks, -1), 2, lab_safe).float()
                gamma = float(self.loss_decay_gamma) if self.loss_decay_gamma else 7.0
                dw = torch.exp(-(offs - 1).clamp(min=0).float() / gamma) * wm
                runs, ces = [], []
                for e in ([] if self.loss_objective in ("wta_experts", "wta_experts_random") else [-1]) + list(range(n_exp)):
                    _tlm.FORCE_EXPERT[0] = None if e < 0 else e
                    path_hidden = self.draft_model(**{**draft_kwargs, "router_mode": "hard_eval"}).hidden_states
                    _tlm.FORCE_EXPERT[0] = None
                    pred, ce = self._wta_pass_predictions(path_hidden, lm_head_weight, tgt)
                    ok = (pred == tgt) & (wm > 0)
                    runs.append(ok[..., 1:].long().cumprod(-1).sum(-1))
                    ces.append((ce * dw).sum(-1))
                path_runs = torch.stack(runs, -1)
                score = path_runs.double() * 1e6 - torch.stack(ces, -1).double()
                if self.loss_objective == "wta_experts_random" and self.training:   # control: one expert drawn uniformly per block
                    score = torch.rand_like(score)
                if self.loss_objective in ("wta_experts", "wta_experts_random"):
                    winner = score.argmax(-1)
                    path_runs = torch.cat([torch.zeros_like(path_runs[..., :1]), path_runs], -1)
                else:
                    winner = score.argmax(-1) - 1
                if self.training:
                    _wta_log(path_runs, winner, block_keep_mask)
                if self.training and self.experts_fallback_weight > 0 and self.loss_objective == "wta_experts" and n_exp > 1:
                    # fallback term: one expert that did not win, per block, and the drafter without experts as its teacher
                    loser = (winner + torch.randint(1, n_exp, winner.shape, device=winner.device)) % n_exp
                    _tlm.SPECIALISTS_OFF[0] = True
                    frozen_hidden = self.draft_model(**{**draft_kwargs, "router_mode": "hard_eval"}).hidden_states
                    _tlm.SPECIALISTS_OFF[0] = False
                    fallback = (loser, frozen_hidden)
            _tlm.FORCE_EXPERT[0] = winner.reshape(-1)
            draft_output = self.draft_model(**draft_kwargs)
            _tlm.FORCE_EXPERT[0] = None
        else:
            draft_output = self.draft_model(**draft_kwargs)
        draft_hidden = draft_output.hidden_states

        router_stats = None
        if draft_output.router_valid_counts.numel() > 0:
            router_stats = DFlashRouterStats(
                valid_counts=draft_output.router_valid_counts,
                hard_counts=draft_output.router_hard_counts,
                probability_sums=draft_output.router_probability_sums,
                z_loss_sums=draft_output.router_z_loss_sums,
                selected_probability_sums=draft_output.router_selected_probability_sums,
                logit_squared_sums=draft_output.router_logit_squared_sums,
                semantic_kl=draft_output.router_semantic_kl,
                semantic_request_count=draft_output.router_semantic_request_count,
                override_count=draft_output.router_override_count,
                request_hard_counts=draft_output.request_router_hard_counts,
            )

        # 7. Compute logits via frozen LM head
        logits = self._compute_logits(draft_hidden, lm_head_weight)

        # 8. Compute labels and weight mask (SpecForge pattern)
        # Labels: same-position prediction (position k predicts token at anchor+k)
        label_offsets = torch.arange(0, self.block_size, device=device).view(1, 1, -1)
        label_indices = anchor_positions.unsqueeze(-1) + label_offsets  # [B, n_blocks, block_size]
        valid_label_mask = label_indices < seq_len
        safe_label_indices = label_indices.clamp(max=seq_len - 1)

        target_ids = torch.gather(
            input_ids.unsqueeze(1).expand(-1, n_blocks, -1),
            2,
            safe_label_indices,
        )  # [B, n_blocks, block_size]

        # Weight mask: block validity × bounds × exclude anchor (pos 0) × loss_mask
        weight_mask = block_keep_mask.unsqueeze(-1).expand(-1, -1, self.block_size).float()
        weight_mask = weight_mask * valid_label_mask.float()

        pos_in_block = torch.arange(self.block_size, device=device).view(1, 1, -1)
        weight_mask = weight_mask * (pos_in_block > 0).float()

        # Gather original loss_mask at label positions
        original_loss_mask_gathered = torch.gather(
            loss_mask.unsqueeze(1).expand(-1, n_blocks, -1),
            2,
            safe_label_indices,
        )
        weight_mask = weight_mask * original_loss_mask_gathered

        # Capture binary mask BEFORE applying objective weights. Accuracy measures
        # "did we predict correctly?" uniformly across positions, while weighting
        # only shapes gradient contribution. SpecForge uses no decay at all;
        # our objective weighting is an addition to the training signal, not the metric.
        binary_eval_mask = weight_mask.view(-1)

        flat_logits = logits.view(-1, logits.size(-1))
        flat_targets = target_ids.view(-1)
        if target_hidden is None:
            loss_per_token = F.cross_entropy(flat_logits, flat_targets, reduction="none")
        else:
            # KL from the target's distribution: block position k predicts the token at anchor+k, the target's
            # distribution for it is its output at anchor+k-1 (speculators, sample_from_anchor=False)
            prev = (label_indices - 1).clamp(min=0, max=seq_len - 1).view(bsz, -1)
            th = torch.gather(target_hidden, 1, prev.unsqueeze(-1).expand(-1, -1, target_hidden.shape[-1]))
            th = th.reshape(-1, th.shape[-1])
            parts, agree = [], []
            for d, t in zip(flat_logits.split(2048), th.split(2048)):
                with torch.no_grad():
                    tl = F.linear(t, lm_head_weight).float()
                    agree.append(tl.argmax(-1))
                    tp = F.softmax(tl, dim=-1)
                    del tl
                parts.append(F.kl_div(F.log_softmax(d.float(), dim=-1), tp, reduction="none").sum(-1))
            loss_per_token = torch.cat(parts)
            if _TARGET_KL_CHECKS[0] < 3:   # the data are the target's greedy answers: its argmax should be the data token
                _TARGET_KL_CHECKS[0] += 1
                with torch.no_grad():
                    m = weight_mask.view(-1) > 0
                    same = (torch.cat(agree)[m] == flat_targets[m]).float().mean().item()
                logger.info("target KL loss: target argmax equals the data token at %.4f of %d positions",
                            same, int(m.sum()))
        loss_per_token_by_position = loss_per_token.view(bsz, n_blocks, self.block_size)

        objective_weights = weight_mask
        if (
            (self.loss_objective in ("decay", "wta", "wta_experts", "wta_experts_random") or (self.loss_objective == "ref_prefix" and not self.training))
            and self.loss_decay_gamma is not None
            and self.loss_decay_gamma > 0
        ):
            # Loss decay: exp(-(k-1)/γ) so k=1 (1st prediction) gets weight 1.0
            k = torch.arange(self.block_size, device=device).view(1, 1, -1)
            decay_weights = torch.exp(-(k - 1).clamp(min=0).float() / self.loss_decay_gamma)
            objective_weights = weight_mask * decay_weights
        elif self.loss_objective == "ref_prefix":
            with torch.no_grad():
                _tlm.SPECIALISTS_OFF[0] = True
                ref_hidden = self.draft_model(**{**draft_kwargs, "router_mode": "hard_eval"}).hidden_states
                _tlm.SPECIALISTS_OFF[0] = False
                ref_rows = ref_hidden.reshape(-1, ref_hidden.shape[-1])
                ref_pred = torch.cat([
                    (self.draft_model.lm_head(c) if hasattr(self.draft_model, "lm_head")
                     else F.linear(c, lm_head_weight)).argmax(-1)
                    for c in ref_rows.split(4096)
                ]).view(bsz, n_blocks, self.block_size)
                valid = weight_mask > 0
                ref_ok = (ref_pred == target_ids) & valid
                cur_ok = (logits.argmax(-1).view(bsz, n_blocks, self.block_size) == target_ids) & valid
                ref_run = ref_ok[..., 1:].long().cumprod(-1).sum(-1)
                cur_run = cur_ok[..., 1:].long().cumprod(-1).sum(-1)
                upto = torch.maximum(ref_run, cur_run) + 1
                k = torch.arange(self.block_size, device=device).view(1, 1, -1)
                fix_weights = ((k >= 1) & (k <= upto.unsqueeze(-1))).to(weight_mask.dtype)
                _ref_prefix_log(ref_run, cur_run, valid[..., 1])
            objective_weights = weight_mask * fix_weights
        elif self.loss_objective == "dpace":
            dpace_weights = torch.ones_like(weight_mask)
            if self.block_size > 1:
                with torch.no_grad():
                    target_confidences = torch.exp(-loss_per_token_by_position[..., 1:].float())
                    dpace_pred_weights = _dpace_position_weights(
                        target_confidences,
                        self.dpace_alpha,
                    ).to(dtype=weight_mask.dtype)
                dpace_weights[..., 1:] = dpace_pred_weights
            objective_weights = weight_mask * dpace_weights

        flat_weights = objective_weights.view(-1)
        loss_numerator = (self.ce_loss_alpha * loss_per_token * flat_weights).sum()
        loss_denominator = flat_weights.sum()
        if fallback is not None:
            loser, frozen_hidden = fallback
            _tlm.FORCE_EXPERT_BLOCK[0] = self.block_size
            _tlm.FORCE_EXPERT[0] = loser.reshape(-1)
            loser_hidden = self.draft_model(**draft_kwargs).hidden_states
            _tlm.FORCE_EXPERT[0] = None
            lh = loser_hidden.reshape(-1, loser_hidden.shape[-1])
            fh = frozen_hidden.reshape(-1, frozen_hidden.shape[-1])
            kl_num = loss_numerator.new_zeros(())
            for d, t, w in zip(lh.split(2048), fh.split(2048), flat_weights.split(2048)):
                if not bool((w > 0).any()):
                    continue
                with torch.no_grad():
                    tp = F.softmax(self._compute_logits(t, lm_head_weight).float(), dim=-1)
                kl = F.kl_div(F.log_softmax(self._compute_logits(d, lm_head_weight).float(), dim=-1), tp, reduction="none").sum(-1)
                kl_num = kl_num + (kl * w).sum()
            loss_numerator = loss_numerator + self.experts_fallback_weight * kl_num
            _FALLBACK_LOG[0] += 1
            if _FALLBACK_LOG[0] <= 3 or _FALLBACK_LOG[0] % 500 == 0:
                logger.info("experts fallback term: KL %.4f (weight %.2f), CE %.4f", float(kl_num / loss_denominator.clamp(min=1e-6)),
                            self.experts_fallback_weight, float(loss_numerator.detach() / loss_denominator.clamp(min=1e-6)) - self.experts_fallback_weight * float(kl_num / loss_denominator.clamp(min=1e-6)))
        extra_numerator, loss_components = self._extra_training_loss(
            draft_hidden=draft_hidden,
            logits=logits,
            target_ids=target_ids,
            objective_weights=objective_weights,
        )
        loss_numerator = loss_numerator + extra_numerator
        loss = loss_numerator / loss_denominator.clamp(min=1e-6)

        with torch.no_grad():
            sample_weights = objective_weights.view(bsz, -1)
            sample_losses = loss_per_token.view(bsz, -1)
            per_sample_loss = (sample_losses * sample_weights).sum(dim=1) / sample_weights.sum(
                dim=1
            ).clamp(min=1e-6)

        # 10. Accuracy (using binary mask without decay)
        with torch.no_grad():
            pred_ids = torch.argmax(flat_logits, dim=-1)
            correct = (pred_ids == flat_targets) & (binary_eval_mask > 0.5)
            actual_token_count = binary_eval_mask.sum().clamp(min=1e-6)
            accuracy = correct.sum().float() / actual_token_count

            # Per-position-within-block metrics (index 0 = anchor, masked out;
            # indices 1..block_size-1 correspond to 1..B-1 tokens past the anchor).
            # Matches Eagle3's per-TTT-position breakdown semantically.
            binary_weights = binary_eval_mask.view(bsz, n_blocks, self.block_size)
            count_per_position = binary_weights.sum(dim=(0, 1))
            count_per_pos = count_per_position.clamp(min=1.0)

            loss_per_position = (
                loss_per_token.view(bsz, n_blocks, self.block_size) * binary_weights
            ).sum(dim=(0, 1)) / count_per_pos
            acc_per_position = (correct.view(bsz, n_blocks, self.block_size).float()).sum(
                dim=(0, 1)
            ) / count_per_pos

            corr3 = correct.view(
                bsz, n_blocks, self.block_size
            )
            surv = torch.ones(bsz, n_blocks, device=device)
            run = torch.zeros(bsz, n_blocks, device=device)
            for k in range(1, self.block_size):
                surv = surv * corr3[:, :, k].float()
                run = run + surv
            block_valid = binary_weights[:, :, 1]
            accept_length = (run * block_valid).sum() / block_valid.sum().clamp(min=1.0)

        return DFlashForwardOutput(
            loss=loss,
            accuracy=accuracy,
            loss_per_position=loss_per_position,
            acc_per_position=acc_per_position,
            count_per_position=count_per_position,
            accept_length=accept_length,
            router_logits=router_logits,
            per_sample_loss=per_sample_loss,
            router_stats=router_stats,
            loss_components=loss_components,
            loss_terms=(loss_numerator, loss_denominator.detach()),
        )
