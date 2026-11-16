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

"""DFlash2 training wrapper."""

import math

import torch
import torch.nn.functional as F

from torchspec.models.dflash import DFlashModel
from torchspec.models.ops.anchors import sample_anchor_positions


class DFlash2Model(DFlashModel):
    def __init__(
        self,
        *args,
        selector_loss_alpha: float = 1.0,
        selector_objective: str = "ce",
        selector_tree_nodes: int = 16,
        selector_tree_temperature: float = 1.0,
        selector_tree_ce_weight: float = 0.1,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        # "ce": upstream's selector cross-entropy. "tree": the path scorer's objective, the tree loss
        # (the target path's prefixes must enter the N-node tree) plus selector_tree_ce_weight x the CE.
        if selector_objective not in ("ce", "tree"):
            raise ValueError(f"dflash2_selector_objective must be 'ce' or 'tree', got {selector_objective!r}")
        self.selector_objective = selector_objective
        self.selector_tree_nodes = int(selector_tree_nodes)
        self.selector_tree_temperature = float(selector_tree_temperature)
        self.selector_tree_ce_weight = float(selector_tree_ce_weight)
        selector_loss_alpha = float(selector_loss_alpha)
        if not math.isfinite(selector_loss_alpha) or selector_loss_alpha <= 0:
            raise ValueError(
                f"dflash2_selector_loss_alpha must be positive, got {selector_loss_alpha}"
            )
        self.selector_loss_alpha = selector_loss_alpha

        config = self.draft_model.config
        layer_types = list(getattr(config, "layer_types", []) or [])
        if layer_types and len(layer_types) != config.num_hidden_layers:
            raise ValueError(
                "DFlash2 layer_types must contain one entry per draft layer, got "
                f"{len(layer_types)} for {config.num_hidden_layers} layers"
            )
        attention_types = set(layer_types or ["full_attention"])
        if not attention_types <= {"full_attention", "sliding_attention"}:
            raise ValueError(f"Unsupported DFlash2 layer types: {sorted(attention_types)}")
        explicit_causality = getattr(config, "is_causal", None)
        configured_window = getattr(config, "sliding_window", None)
        if "sliding_attention" in attention_types:
            if configured_window is None:
                raise ValueError(
                    "DFlash2 sliding_attention layers require an explicit positive sliding_window"
                )
            configured_window = int(configured_window)
            if configured_window < 1:
                raise ValueError(f"sliding_window must be positive, got {configured_window}")

        normalized_layer_types = layer_types or ["full_attention"] * config.num_hidden_layers
        self.layer_block_mask_options = []
        for layer_type in normalized_layer_types:
            uses_sliding_window = layer_type == "sliding_attention"
            self.layer_block_mask_options.append(
                {
                    "is_causal": (
                        uses_sliding_window
                        if explicit_causality is None
                        else bool(explicit_causality)
                    ),
                    "sliding_window": configured_window if uses_sliding_window else None,
                }
            )

        # Retain the uniform-policy attributes for callers that inspect them.
        self.attention_is_causal = self.layer_block_mask_options[0]["is_causal"]
        self.sliding_window = self.layer_block_mask_options[0]["sliding_window"]

    def _sample_anchor_positions(self, seq_len, loss_mask, device):
        # Upstream DFlash2 anchor sampling; the DFlash wrapper keeps its own sampler.
        return sample_anchor_positions(
            seq_len, loss_mask, self.num_anchors, self.block_size, device
        )

    @torch.no_grad()
    def _wta_pass_predictions(self, path_hidden, lm_head_weight, tgt):
        """DFlash2 drafts a block with the path selector's chain: at each position the selector picks among the
        top-k candidates given the token it picked before (the anchor at position 1), as served. The multiple-choice
        loss compares this chain with the target, as the speculators Arbora experts did."""
        bsz, n_blocks, block_size = tgt.shape
        hidden = path_hidden.reshape(bsz * n_blocks, block_size, -1)
        targets = tgt.reshape(-1, block_size)
        selector = self.draft_model.candidate_selector
        preds, path_ce = [], []
        # 256 blocks at a time: the chain is serial over positions, so fewer, larger chunks cut kernel launches
        # (64 left the GPUs mostly idle); the full-vocabulary logits of a chunk stay a few GB
        for h, t in zip(hidden.split(256), targets.split(256)):
            logits = self._compute_logits(h, lm_head_weight)
            path_ce.append(
                F.cross_entropy(
                    logits.float().reshape(-1, logits.shape[-1]), t.reshape(-1), reduction="none"
                ).view_as(t)
            )
            pred = t.clone()
            previous = t[:, 0]
            for position in range(1, block_size):
                scores, candidates = selector.score_candidates(
                    h[:, position], logits[:, position], previous
                )
                previous = candidates.gather(-1, scores.argmax(dim=-1, keepdim=True)).squeeze(-1)
                pred[:, position] = previous
            preds.append(pred)
        shape = (bsz, n_blocks, block_size)
        return torch.cat(preds).view(shape), torch.cat(path_ce).view(shape)

    def _block_mask_options(self) -> dict:
        return self.layer_block_mask_options[0]

    def _block_mask_options_for_layer(self, layer_id: int) -> dict:
        return self.layer_block_mask_options[layer_id]

    def _compute_logits(
        self,
        draft_hidden: torch.Tensor,
        lm_head_weight: torch.Tensor,
    ) -> torch.Tensor:
        logits = super()._compute_logits(draft_hidden, lm_head_weight)
        logits = logits * self.draft_model.config.output_multiplier
        softcap = self.draft_model.config.final_logit_softcapping
        if softcap is not None and softcap > 0:
            logits = torch.tanh(logits / softcap) * softcap
        return logits

    def _extra_training_loss(
        self,
        draft_hidden: torch.Tensor,
        logits: torch.Tensor,
        target_ids: torch.Tensor,
        objective_weights: torch.Tensor,
    ) -> tuple[torch.Tensor, dict]:
        batch, num_blocks, block_size = target_ids.shape
        hidden = draft_hidden.reshape(batch, num_blocks, block_size, -1)[..., 1:, :]
        unary_logits = logits.reshape(batch, num_blocks, block_size, -1)[..., 1:, :]
        predecessor_ids = target_ids[..., :-1]
        successor_ids = target_ids[..., 1:]

        scores, candidate_ids = self.draft_model.candidate_selector.score_candidates(
            hidden,
            unary_logits,
            predecessor_ids,
            training_successor_ids=successor_ids,
        )
        matches = candidate_ids == successor_ids.unsqueeze(-1)
        eligible_weights = objective_weights[..., 1:]
        eligible_weights = eligible_weights * (eligible_weights > 0).cumprod(dim=-1)
        target_indices = matches.to(torch.int64).argmax(dim=-1)
        selector_ce = F.cross_entropy(
            scores.reshape(-1, scores.shape[-1]),
            target_indices.reshape(-1),
            reduction="none",
        ).reshape_as(eligible_weights)
        selector_num = (selector_ce * eligible_weights).sum()
        selector_den = eligible_weights.sum().detach()
        if self.selector_objective == "ce":
            return self.selector_loss_alpha * selector_num, {
                "selector_loss": (selector_num.detach(), selector_den),
            }

        # Tree objective on the unforced top-k lattice of each block (slot 0 = the anchor).
        from torchspec.models.ops.selector_tree import selector_tree_loss, selector_tree_tables

        selector = self.draft_model.candidate_selector
        blocks = batch * num_blocks
        block_logits = logits.reshape(blocks, block_size, -1)
        candidates = block_logits.topk(selector.top_k, dim=-1).indices
        first, trans = selector_tree_tables(
            selector,
            block_logits,
            draft_hidden.reshape(blocks, block_size, -1),
            target_ids.reshape(blocks, block_size)[:, 0],
            candidates,
        )
        reference = successor_ids.reshape(blocks, block_size - 1)
        match = candidates[:, 1:] == reference.unsqueeze(-1)
        usable = match.any(dim=-1) & (eligible_weights.reshape(blocks, block_size - 1) > 0)
        depth = usable.to(torch.int64).cumprod(dim=-1).sum(dim=-1)
        tree_loss, accepted = selector_tree_loss(
            first,
            trans,
            self.selector_tree_nodes,
            match.to(torch.int64).argmax(dim=-1),
            depth,
            temperature=self.selector_tree_temperature,
        )
        blocks_used = (eligible_weights.reshape(blocks, -1)[:, 0] > 0).float()
        tree_mean = (tree_loss * blocks_used).sum() / blocks_used.sum().clamp(min=1.0)
        ce_mean = selector_num / selector_den.clamp(min=1e-6)
        selector_loss = tree_mean + self.selector_tree_ce_weight * ce_mean
        # The wrapper divides the summed numerator by the drafter's weight sum; scale so the
        # selector term enters the per-micro-batch objective as selector_loss itself.
        weight_sum = objective_weights.sum().detach()
        return self.selector_loss_alpha * selector_loss * weight_sum, {
            "selector_loss": (selector_loss.detach() * blocks_used.sum(), blocks_used.sum()),
            "selector_tree_accepted": ((accepted.float() * blocks_used).sum(), blocks_used.sum()),
        }
