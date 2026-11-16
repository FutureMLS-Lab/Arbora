"""Tree search and tree loss of the path scorer (the DFlash2 candidate selector trained for the tree).

The same functions as training/path_scorer/tree_loss.py (the standalone path-scorer trainers) and as
speculators/models/dflash2/selector_tree.py of the speculators patch; used by DFlash2Model (selector objective "tree").

Per draft block, position 0 is the anchor and positions 1..G are drafted; C_i are the unary top-k candidates of
position i and pi_i(c | p) is the softmax over C_i of the selector score s_i(p, c). The serving tree holds the N - 1
prefixes with the highest cumulative log pi; a node's predecessor is its parent token in the tree.
"""

import torch
from torch.nn import functional

__all__ = [
    "selector_tree_loss",
    "selector_tree_search",
    "selector_tree_tables",
    "selector_tree_thresholds",
]


def selector_tree_tables(
    selector,
    unary_logits: torch.Tensor,
    hidden_states: torch.Tensor,
    anchor_ids: torch.Tensor,
    candidate_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Edge log-probs of every block's candidate lattice, float32.

    unary_logits [B, S, V], hidden_states [B, S, H], anchor_ids [B], candidate_ids [B, S, K] with S = block_size and
    slot 0 the anchor. Returns first [B, K] = log pi_1(. | anchor) and trans [B, S - 2, K, K] with
    trans[:, i - 1, p, c] = log pi_{i+1}(c | p-th candidate of position i). The scores are
    CandidateSelector.score_candidates for every parent x child pair: z_i(c) + <A[p] * W h_i, B[c]>.
    """
    with torch.autocast(device_type=unary_logits.device.type, enabled=False):
        candidates = candidate_ids[:, 1:].long()
        unary = unary_logits[:, 1:].gather(-1, candidates).float()
        projected = functional.linear(
            hidden_states[:, 1:].float(), selector.hidden_projection.weight.float()
        )
        successors = selector.successor_codebook[candidates].float()
        anchor = selector.predecessor_codebook[anchor_ids.long()].float() * projected[:, 0]
        first = unary[:, 0] + torch.einsum("br,bkr->bk", anchor, successors[:, 0])
        parents = selector.predecessor_codebook[candidates[:, :-1]].float()
        parents = parents * projected[:, 1:].unsqueeze(-2)
        trans = unary[:, 1:].unsqueeze(-2) + torch.einsum(
            "bgpr,bgcr->bgpc", parents, successors[:, 1:]
        )
    return first.log_softmax(dim=-1), trans.log_softmax(dim=-1)


def _top(scores: torch.Tensor, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The n highest scores and their indices; equal scores keep their order (stable sort, not topk)."""
    values, indices = scores.sort(dim=-1, descending=True, stable=True)
    return values[:, :n], indices[:, :n]


def selector_tree_search(
    first: torch.Tensor,
    trans: torch.Tensor,
    num_nodes: int,
    target_index: torch.Tensor,
    target_depth: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build the serving tree of num_nodes - 1 prefixes and find the target path in it.

    first [B, K] and trans [B, G - 1, K, K] are edge log-probs (selector_tree_tables). target_index [B, G] is the
    candidate index of the target token at each depth; only the first target_depth [B] depths are used.
    A prefix never scores above its parent, so every prefix of the tree has its parent in the tree; per depth the
    beam keeps the num_nodes - 1 best children of the previous depth's beam, which contains every tree node of that
    depth, and the tree is the top num_nodes - 1 over all prefixes scored on the way. Equal scores rank the shallower
    prefix first, then siblings by candidate index (as the best-first heap of the serving replay). Shapes are static,
    no loop over blocks.
    Returns, over the M prefixes scored: scores [B, M]; branch [B, M], the depth at which each prefix leaves the target
    path (G + 1 for target prefixes); the top num_nodes scores, sorted (the first num_nodes - 1 are the tree, the last
    is the best prefix outside it); and the number of leading target prefixes in the tree [B].
    """
    width = num_nodes - 1
    top_k = first.shape[-1]
    depth = trans.shape[1] + 1
    slots = torch.arange(top_k, device=first.device)
    usable = torch.arange(depth, device=first.device).lt(target_depth.unsqueeze(-1))
    on = slots.eq(target_index[:, :1]) & usable[:, :1]
    scores, on_target, branch = [first], [on], [torch.where(on, depth + 1, 1)]
    beam_score, beam_slot = _top(first, width)
    beam_on, beam_branch = on.gather(-1, beam_slot), branch[0].gather(-1, beam_slot)
    for d in range(1, depth):
        rows = trans[:, d - 1].gather(
            1, beam_slot.unsqueeze(-1).expand(-1, -1, top_k)
        )
        child = (beam_score.unsqueeze(-1) + rows).flatten(1)
        on = (
            beam_on.unsqueeze(-1)
            & slots.eq(target_index[:, d, None, None])
            & usable[:, d, None, None]
        )
        child_branch = torch.where(
            beam_on.unsqueeze(-1),
            torch.where(on, depth + 1, d + 1),
            beam_branch.unsqueeze(-1).expand_as(on),
        ).flatten(1)
        on = on.flatten(1)
        scores.append(child)
        on_target.append(on)
        branch.append(child_branch)
        beam_score, beam_index = _top(child, width)
        beam_slot = beam_index % top_k
        beam_on, beam_branch = on.gather(-1, beam_index), child_branch.gather(-1, beam_index)
    pad = width + 1 - sum(s.shape[1] for s in scores)
    if pad > 0:
        # a lattice with fewer than num_nodes prefixes: nothing is outside the tree, tau = -inf
        scores.append(first.new_full((first.shape[0], pad), float("-inf")))
        on_target.append(on.new_zeros(first.shape[0], pad))
        branch.append(branch[0].new_full((first.shape[0], pad), depth + 1))
    sizes = [s.shape[1] for s in scores]
    scores = torch.cat(scores, dim=-1)
    best, best_index = _top(scores, width + 1)
    on_target = torch.cat(on_target, dim=-1)
    in_tree = torch.zeros_like(on_target).scatter_(-1, best_index[:, :width], True)
    # target prefix of each depth in the tree; the accepted length is the leading run
    member = torch.stack(
        [seg.any(dim=-1) for seg in (on_target & in_tree).split(sizes, dim=-1)[:depth]], dim=-1
    )
    accepted = member.to(torch.int64).cumprod(dim=-1).sum(dim=-1)
    return scores, torch.cat(branch, dim=-1), best, accepted


def selector_tree_thresholds(
    scores: torch.Tensor,
    branch: torch.Tensor,
    best: torch.Tensor,
    num_nodes: int,
    depth: int,
    tau: str = "per_prefix",
) -> tuple[torch.Tensor, torch.Tensor]:
    """tau_k [B, depth] for the target prefixes x_{1:k}, k = 1..depth, and which k count [depth] (selector_tree_search
    outputs). "best_outside": tau_k = the highest score among prefixes outside the tree. "per_prefix": tau_k = the
    (num_nodes - k)-th highest score among prefixes that leave the target path at depth <= k, so S_k > tau_k exactly
    when x_{1:k} is in the tree; k > num_nodes - 1 does not count. A per_prefix tau_k can only come out too low, never
    too high, for an x_{1:k} in the tree (a prefix it needs may not have been scored by the beam); for x_{1:k} outside
    the tree every needed prefix is in the tree.
    """
    width = num_nodes - 1
    counted = torch.arange(depth, device=scores.device)
    if tau == "best_outside":
        return best[:, width : width + 1].expand(-1, depth), counted.ge(0)
    if tau != "per_prefix":
        raise ValueError(f"unknown selector tree tau {tau!r}")
    outside = scores.new_tensor(float("-inf"))
    threshold = torch.stack(
        [
            torch.where(branch.le(k), scores, outside).topk(max(num_nodes - k, 1), dim=-1).values[:, -1]
            for k in range(1, depth + 1)
        ],
        dim=-1,
    )
    return threshold, counted.lt(width)


def selector_tree_loss(
    first: torch.Tensor,
    trans: torch.Tensor,
    num_nodes: int,
    target_index: torch.Tensor,
    target_depth: torch.Tensor,
    temperature: float = 1.0,
    tau: str = "per_prefix",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-block -sum_k log sigmoid((S_k - tau_k) / T) over the first target_depth target prefixes x_{1:k}.

    S_k = sum_{i <= k} log pi_i(x_i | x_{i-1}), x_0 = the anchor; tau_k from selector_tree_thresholds, with its
    gradient. Returns (loss [B], target prefixes in the tree [B]).
    """
    top_k = first.shape[-1]
    scores, branch, best, accepted = selector_tree_search(
        first, trans, num_nodes, target_index, target_depth
    )
    index = target_index.clamp(0, top_k - 1)
    rows = trans.gather(
        2, index[:, :-1, None, None].expand(-1, -1, 1, top_k)
    ).squeeze(2)
    edges = torch.cat(
        [
            first.gather(-1, index[:, :1]),
            rows.gather(-1, index[:, 1:, None]).squeeze(-1),
        ],
        dim=-1,
    )
    prefix_scores = edges.cumsum(dim=-1)
    depth = prefix_scores.shape[-1]
    threshold, counted = selector_tree_thresholds(scores, branch, best, num_nodes, depth, tau)
    usable = torch.arange(depth, device=first.device).lt(target_depth.unsqueeze(-1)) & counted
    margin = (prefix_scores - threshold) / temperature
    loss = -(functional.logsigmoid(margin) * usable).sum(dim=-1)
    return loss, accepted
