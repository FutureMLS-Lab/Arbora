
import math
from typing import Literal, NamedTuple, Sequence

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

RouterMode = Literal["phase_a_soft", "hard_ste", "hard_eval"]


class RouterLocalSums(NamedTuple):

    valid_count: torch.Tensor
    hard_counts: torch.Tensor
    probability_sums: torch.Tensor
    z_loss_sum: torch.Tensor
    selected_probability_sum: torch.Tensor
    logit_squared_sum: torch.Tensor


class TokenExDOutput(NamedTuple):

    expert_branch: torch.Tensor
    logits_valid: torch.Tensor
    probabilities_valid: torch.Tensor
    route_ids_valid: torch.Tensor
    flat_valid_indices: torch.Tensor
    local_sums: RouterLocalSums


class SharedConditionalRoute(NamedTuple):

    combined_logits_valid: torch.Tensor
    residual_logits_valid: torch.Tensor
    probabilities_valid: torch.Tensor
    route_ids_valid: torch.Tensor
    flat_valid_indices: torch.Tensor
    request_probabilities: torch.Tensor
    request_route_ids: torch.Tensor
    local_sums: RouterLocalSums
    semantic_kl: torch.Tensor
    semantic_request_count: torch.Tensor
    override_count: torch.Tensor


class FP32TokenResidualRouter(nn.Module):

    def __init__(self, hidden_size: int, num_experts: int):
        super().__init__()
        if hidden_size <= 0:
            raise ValueError(f"hidden_size must be positive, got {hidden_size}")
        if num_experts <= 0:
            raise ValueError(f"num_experts must be positive, got {num_experts}")
        self.norm = nn.LayerNorm(hidden_size, dtype=torch.float32)
        self.proj = nn.Linear(hidden_size, num_experts, bias=True, dtype=torch.float32)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def _apply(self, fn):
        super()._apply(fn)
        for parameter in self.parameters():
            parameter.data = parameter.data.float()
            if parameter.grad is not None:
                parameter.grad.data = parameter.grad.data.float()
        return self

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.proj(self.norm(hidden_states.float()))


class RouterAuxLossOutput(NamedTuple):

    balance_loss: torch.Tensor
    z_loss: torch.Tensor
    global_valid_counts: torch.Tensor
    global_hard_counts: torch.Tensor
    global_probability_sums: torch.Tensor
    global_z_loss_sums: torch.Tensor
    global_selected_probability_sums: torch.Tensor
    global_logit_squared_sums: torch.Tensor


class FP32TokenRouter(nn.Linear):

    def __init__(self, hidden_size: int, num_experts: int, init_std: float = 0.02):
        if hidden_size <= 0:
            raise ValueError(f"hidden_size must be positive, got {hidden_size}")
        if num_experts <= 0:
            raise ValueError(f"num_experts must be positive, got {num_experts}")
        if init_std <= 0:
            raise ValueError(f"init_std must be positive, got {init_std}")
        super().__init__(hidden_size, num_experts, bias=True, dtype=torch.float32)
        nn.init.normal_(self.weight, mean=0.0, std=init_std)
        nn.init.zeros_(self.bias)

    def _apply(self, fn):
        super()._apply(fn)
        self.weight.data = self.weight.data.float()
        if self.weight.grad is not None:
            self.weight.grad.data = self.weight.grad.data.float()
        if self.bias is not None:
            self.bias.data = self.bias.data.float()
            if self.bias.grad is not None:
                self.bias.grad.data = self.bias.grad.data.float()
        return self

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if hidden_states.shape[-1] != self.in_features:
            raise ValueError(
                f"router expected hidden size {self.in_features}, got {hidden_states.shape[-1]}"
            )
        weight = self.weight.float()
        bias = None if self.bias is None else self.bias.float()
        return F.linear(hidden_states.float(), weight, bias)


SPECIALISTS_OFF = [False]

FORCE_EXPERT = [None]
FORCE_EXPERT_BLOCK = [16]


def router_mode_for_step(
    *,
    training: bool,
    optimizer_step: int,
    phase_a_steps: int,
) -> RouterMode:

    if optimizer_step < 0:
        raise ValueError(f"optimizer_step must be non-negative, got {optimizer_step}")
    if phase_a_steps < 0:
        raise ValueError(f"phase_a_steps must be non-negative, got {phase_a_steps}")
    if not training:
        return "hard_eval"
    return "phase_a_soft" if optimizer_step < phase_a_steps else "hard_ste"


def dispatch_mask_from_block_keep(
    block_keep_mask: torch.Tensor,
    block_size: int,
) -> torch.Tensor:

    if block_keep_mask.ndim != 2:
        raise ValueError(
            f"block_keep_mask must have shape [B, num_blocks], got {block_keep_mask.shape}"
        )
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    return block_keep_mask.bool().repeat_interleave(block_size, dim=-1)


def deterministic_min_tie_argmax(probabilities: torch.Tensor) -> torch.Tensor:

    if probabilities.ndim != 2:
        raise ValueError(f"probabilities must have shape [N, E], got {probabilities.shape}")
    if probabilities.shape[-1] == 0:
        raise ValueError("probabilities must contain at least one expert")
    max_values = probabilities.max(dim=-1, keepdim=True).values
    expert_ids = torch.arange(probabilities.shape[-1], device=probabilities.device)
    candidates = torch.where(
        probabilities == max_values,
        expert_ids.unsqueeze(0),
        torch.full_like(expert_ids.unsqueeze(0), probabilities.shape[-1]),
    )
    return candidates.min(dim=-1).values


def _gather_dispatch_valid(
    hidden_states: torch.Tensor,
    dispatch_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if hidden_states.ndim != 3:
        raise ValueError(f"hidden_states must have shape [B, S, H], got {hidden_states.shape}")
    if dispatch_mask.shape != hidden_states.shape[:2]:
        raise ValueError(
            "dispatch_mask must match hidden_states[:2], got "
            f"{dispatch_mask.shape} versus {hidden_states.shape[:2]}"
        )
    flat_indices = dispatch_mask.bool().reshape(-1).nonzero(as_tuple=False).flatten()
    flat_hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
    return flat_hidden.index_select(0, flat_indices), flat_indices


def _selected_expert_forward(
    hidden_valid: torch.Tensor,
    route_ids: torch.Tensor,
    experts: Sequence[nn.Module],
    *,
    ensure_all_expert_grads: bool = False,
) -> torch.Tensor:
    output = torch.zeros_like(hidden_valid)
    zero_touch = hidden_valid.new_zeros(())
    dummy_hidden = hidden_valid[:1].detach()
    for expert_id, expert in enumerate(experts):
        token_indices = (route_ids == expert_id).nonzero(as_tuple=False).flatten()
        if token_indices.numel() == 0:
            if ensure_all_expert_grads:
                zero_touch = zero_touch + expert(dummy_hidden).float().sum() * 0.0
            continue
        expert_input = hidden_valid.index_select(0, token_indices)
        expert_output = expert(expert_input)
        output = output.index_copy(0, token_indices, expert_output)
    return output + zero_touch.to(output.dtype)


def _all_expert_outputs(
    hidden_valid: torch.Tensor,
    experts: Sequence[nn.Module],
) -> torch.Tensor:
    return torch.stack([expert(hidden_valid) for expert in experts], dim=1)


def grouped_top2_dispatch(
    hidden_valid: torch.Tensor,
    k1: torch.Tensor,
    k2: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    experts: Sequence[nn.Module],
    *,
    ensure_all_expert_grads: bool = False,
) -> torch.Tensor:
    valid_count = hidden_valid.shape[0]
    num_experts = len(experts)
    device = hidden_valid.device
    token_rows = torch.arange(valid_count, device=device)
    rows = torch.cat([token_rows, token_rows])
    expert_ids = torch.cat([k1, k2])
    weights = torch.cat([w1, w2])
    keys = torch.where(weights != 0, expert_ids, torch.full_like(expert_ids, num_experts))
    order = torch.argsort(keys, stable=True)
    rows = rows.index_select(0, order)
    weights = weights.index_select(0, order)
    ones = torch.ones_like(keys)
    counts = torch.zeros(num_experts + 1, dtype=torch.long, device=device).index_add_(0, keys, ones)
    present = torch.zeros(num_experts, dtype=torch.long, device=device).index_add_(0, expert_ids, ones)
    host = torch.cat([counts[:num_experts], present]).tolist()
    counts_host, present_host = host[:num_experts], host[num_experts:]

    total = sum(counts_host)
    gathered = hidden_valid.index_select(0, rows[:total])
    outputs = []
    zero_touch = hidden_valid.new_zeros(())
    dummy_hidden = hidden_valid[:1].detach()
    start = 0
    for expert, count, seen in zip(experts, counts_host, present_host):
        if count == 0:
            if ensure_all_expert_grads or seen:
                zero_touch = zero_touch + expert(dummy_hidden).float().sum() * 0.0
            continue
        outputs.append(expert(gathered[start : start + count]))
        start += count
    correction = torch.zeros_like(hidden_valid)
    if outputs:
        mixed = torch.cat(outputs, dim=0)
        mixed = mixed * weights[:total].unsqueeze(-1).to(mixed.dtype)
        correction = correction.index_add(0, rows[:total], mixed)
    return correction + zero_touch.to(correction.dtype)


def _normalise_calibration_inputs(
    calibration_mask: torch.Tensor | None,
    inclusion_probability: torch.Tensor | float,
    dispatch_mask: torch.Tensor,
    flat_valid_indices: torch.Tensor,
    valid_count: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    if calibration_mask is None:
        calibration_valid = torch.ones(valid_count, dtype=torch.bool, device=device)
    else:
        calibration_mask = calibration_mask.to(device=device, dtype=torch.bool)
        if calibration_mask.shape == dispatch_mask.shape:
            calibration_valid = calibration_mask.reshape(-1).index_select(0, flat_valid_indices)
        elif calibration_mask.ndim == 1 and calibration_mask.numel() == valid_count:
            calibration_valid = calibration_mask
        else:
            raise ValueError(
                "calibration_mask must have shape [B, S] or [N_valid], got "
                f"{calibration_mask.shape}"
            )

    probability = torch.as_tensor(
        inclusion_probability,
        dtype=torch.float32,
        device=device,
    )
    if probability.ndim == 0:
        probability_valid = probability.expand(valid_count)
    elif probability.shape == dispatch_mask.shape:
        probability_valid = probability.reshape(-1).index_select(0, flat_valid_indices)
    elif probability.ndim == 1 and probability.numel() == valid_count:
        probability_valid = probability
    else:
        raise ValueError(
            f"inclusion_probability must be scalar, [B, S], or [N_valid], got {probability.shape}"
        )
    if torch.any((probability_valid <= 0) | (probability_valid > 1)):
        raise ValueError("all inclusion probabilities must satisfy 0 < pi <= 1")
    if calibration_mask is None and torch.any(probability_valid != 1):
        raise ValueError(
            "calibration_mask=None means every valid token is calibrated and therefore "
            "requires inclusion_probability=1"
        )
    return calibration_valid, probability_valid


def _empty_output(
    hidden_states: torch.Tensor,
    router: nn.Module,
    experts: Sequence[nn.Module],
    num_experts: int,
    flat_valid_indices: torch.Tensor,
) -> TokenExDOutput:
    device = hidden_states.device
    dummy_hidden = hidden_states.new_zeros((1, hidden_states.shape[-1]))
    dummy_logits = router(dummy_hidden).float()
    zero_touch = dummy_logits.sum() * 0.0
    for expert in experts:
        zero_touch = zero_touch + expert(dummy_hidden.detach()).float().sum() * 0.0
    empty_logits = dummy_logits[:0]
    zero_probability_sums = empty_logits.sum(dim=0)
    zero_z_sum = empty_logits.sum()
    expert_branch = torch.zeros_like(hidden_states) + zero_touch.to(hidden_states.dtype)
    return TokenExDOutput(
        expert_branch=expert_branch,
        logits_valid=empty_logits,
        probabilities_valid=empty_logits,
        route_ids_valid=torch.empty(0, dtype=torch.long, device=device),
        flat_valid_indices=flat_valid_indices,
        local_sums=RouterLocalSums(
            valid_count=torch.zeros((), dtype=torch.int64, device=device),
            hard_counts=torch.zeros(num_experts, dtype=torch.float32, device=device),
            probability_sums=zero_probability_sums,
            z_loss_sum=zero_z_sum,
            selected_probability_sum=zero_z_sum.detach(),
            logit_squared_sum=zero_z_sum.detach(),
        ),
    )


def confidence_gate(
    probabilities: torch.Tensor,
    route_ids: torch.Tensor,
) -> torch.Tensor:
    num_specialists = probabilities.shape[-1]
    if num_specialists < 2:
        raise ValueError("confidence gate requires at least two experts")
    chance = 1.0 / float(num_specialists)
    top = probabilities.gather(1, route_ids.unsqueeze(-1))
    return ((top - chance) / (1.0 - chance)).clamp(min=0.0, max=1.0)


def shared_specialist_reference(
    hidden_states: torch.Tensor,
    dispatch_mask: torch.Tensor,
    shared: nn.Module,
    router: nn.Module,
    specialists: Sequence[nn.Module],
    mode: RouterMode,
    *,
    router_reads_shared: bool = False,
    depth_block_size: "Optional[int]" = None,
    depth_bucket_edges: "Optional[Sequence[int]]" = None,
    gate_mode: str = "confidence",
    specialist_top_k: int = 1,
    specialist_top_k_tau: float = 0.9,
    domain_route_labels: "Optional[torch.Tensor]" = None,
    specialist_dispatch: str = "loop",
) -> TokenExDOutput:
    if mode not in {"phase_a_soft", "hard_ste", "hard_eval"}:
        raise ValueError(f"unsupported router mode: {mode}")
    if len(specialists) < 2:
        raise ValueError("at least two experts are required")
    if specialist_dispatch not in {"loop", "grouped"}:
        raise ValueError(f"unsupported specialist_dispatch: {specialist_dispatch}")

    hidden_valid, flat_valid_indices = _gather_dispatch_valid(hidden_states, dispatch_mask)
    num_specialists = len(specialists)
    valid_count = hidden_valid.shape[0]

    if valid_count == 0:
        zero_touch = hidden_states.new_zeros(())
        dummy = hidden_states.reshape(-1, hidden_states.shape[-1])[:1].detach()
        zero_touch = zero_touch + shared(dummy).float().sum() * 0.0
        zero_touch = zero_touch + router(dummy).float().sum() * 0.0
        for specialist in specialists:
            zero_touch = zero_touch + specialist(dummy).float().sum() * 0.0
        expert_branch = torch.zeros_like(hidden_states) + zero_touch.to(hidden_states.dtype)
        device = hidden_states.device
        empty_logits = hidden_states.new_zeros((0, num_specialists), dtype=torch.float32)
        local_sums = RouterLocalSums(
            valid_count=torch.tensor(0, dtype=torch.int64, device=device),
            hard_counts=torch.zeros(num_specialists, dtype=torch.float32, device=device),
            probability_sums=torch.zeros(num_specialists, dtype=torch.float32, device=device),
            z_loss_sum=empty_logits.sum(),
            selected_probability_sum=torch.zeros((), dtype=torch.float32, device=device),
            logit_squared_sum=torch.zeros((), dtype=torch.float32, device=device),
        )
        return TokenExDOutput(
            expert_branch=expert_branch,
            logits_valid=empty_logits,
            probabilities_valid=empty_logits,
            route_ids_valid=torch.zeros(0, dtype=torch.int64, device=device),
            flat_valid_indices=flat_valid_indices,
            local_sums=local_sums,
        )

    shared_valid = shared(hidden_valid)
    router_feature = shared_valid if router_reads_shared else hidden_valid

    logits = router(router_feature)
    if logits.shape != (valid_count, num_specialists):
        raise ValueError(
            f"router must return [N, K] = {(valid_count, num_specialists)}, got {logits.shape}"
        )
    logits = logits.float()
    logits = logits - logits.mean(dim=-1, keepdim=True)
    probabilities = torch.softmax(logits, dim=-1)
    route_ids = deterministic_min_tie_argmax(probabilities)
    gate = confidence_gate(probabilities, route_ids)
    if gate_mode == "softmax":
        gate = probabilities.gather(1, route_ids.unsqueeze(-1))
    if depth_block_size is not None:
        position = torch.remainder(flat_valid_indices, int(depth_block_size))
        edges = torch.as_tensor(
            list(depth_bucket_edges or []), device=position.device, dtype=position.dtype
        )
        route_ids = torch.bucketize(position, edges, right=False).clamp(
            max=num_specialists - 1
        )
        gate = torch.ones_like(gate)
    elif domain_route_labels is not None:
        route_ids = domain_route_labels.clamp(max=len(specialists) - 1)
        gate = torch.ones_like(gate)

    if mode == "phase_a_soft":
        specialist_outputs = _all_expert_outputs(hidden_valid, specialists)
        correction = torch.einsum(
            "nk,nkh->nh", probabilities.to(specialist_outputs.dtype), specialist_outputs
        ).to(shared_valid.dtype)
    else:
        top2 = (
            int(specialist_top_k) >= 2
            and depth_block_size is None
            and domain_route_labels is None
        )
        if top2:
            top2_idx = torch.topk(probabilities, k=2, dim=-1).indices
            k1 = route_ids
            k2 = torch.where(
                top2_idx[:, 0] != k1, top2_idx[:, 0], top2_idx[:, 1]
            )
            p1 = probabilities.gather(1, k1.unsqueeze(-1)).squeeze(-1)
            p2 = probabilities.gather(1, k2.unsqueeze(-1)).squeeze(-1)
            pair = p1 + p2
            w1 = p1 / pair
            w2 = p2 / pair
            need2 = p1 <= float(specialist_top_k_tau)
            w1 = torch.where(need2, w1, torch.ones_like(w1))
            w2 = torch.where(need2, w2, torch.zeros_like(w2))
        if specialist_dispatch == "grouped" and top2:
            correction = grouped_top2_dispatch(
                hidden_valid,
                k1,
                k2,
                w1.to(shared_valid.dtype),
                w2.to(shared_valid.dtype),
                specialists,
                ensure_all_expert_grads=mode == "hard_ste",
            ).to(shared_valid.dtype)
        else:
            selected = _selected_expert_forward(
                hidden_valid,
                route_ids,
                specialists,
                ensure_all_expert_grads=mode == "hard_ste",
            )
            if not top2:
                correction = (gate.to(selected.dtype) * selected).to(shared_valid.dtype)
            else:
                selected2 = _selected_expert_forward(
                    hidden_valid,
                    k2,
                    specialists,
                    ensure_all_expert_grads=False,
                )
                correction = (
                    w1.unsqueeze(-1).to(shared_valid.dtype) * selected
                    + w2.unsqueeze(-1).to(shared_valid.dtype) * selected2
                )

    if FORCE_EXPERT[0] is not None:
        forced_ids = FORCE_EXPERT[0]
        if isinstance(forced_ids, int):
            forced_ids = torch.full_like(flat_valid_indices, forced_ids)
        else:
            forced_ids = forced_ids.to(flat_valid_indices.device)[
                torch.div(flat_valid_indices, FORCE_EXPERT_BLOCK[0], rounding_mode="floor")
            ]
        forced_out = _selected_expert_forward(
            hidden_valid,
            forced_ids.clamp(min=0),
            specialists,
            ensure_all_expert_grads=mode == "hard_ste",
        )
        correction = torch.where(
            (forced_ids >= 0).unsqueeze(-1), forced_out.to(correction.dtype), correction
        )
    if SPECIALISTS_OFF[0]:
        correction = torch.zeros_like(correction)
    output_valid = shared_valid + correction

    flat_output = torch.zeros_like(hidden_states.reshape(-1, hidden_states.shape[-1]))
    flat_output = flat_output.index_copy(0, flat_valid_indices, output_valid)
    expert_branch = flat_output.view_as(hidden_states)

    hard_counts = torch.bincount(route_ids, minlength=num_specialists).to(torch.float32).detach()
    local_sums = RouterLocalSums(
        valid_count=torch.tensor(valid_count, dtype=torch.int64, device=hidden_states.device),
        hard_counts=hard_counts,
        probability_sums=probabilities.sum(dim=0),
        z_loss_sum=torch.logsumexp(logits, dim=-1).square().sum(),
        selected_probability_sum=probabilities.gather(1, route_ids.unsqueeze(-1)).sum(),
        logit_squared_sum=logits.square().sum().detach(),
    )
    return TokenExDOutput(
        expert_branch=expert_branch,
        logits_valid=logits,
        probabilities_valid=probabilities,
        route_ids_valid=route_ids,
        flat_valid_indices=flat_valid_indices,
        local_sums=local_sums,
    )


def token_exd_reference(
    hidden_states: torch.Tensor,
    dispatch_mask: torch.Tensor,
    router: nn.Module,
    experts: Sequence[nn.Module],
    mode: RouterMode,
    calibration_mask: torch.Tensor | None = None,
    inclusion_probability: torch.Tensor | float = 1.0,
) -> TokenExDOutput:

    if mode not in {"phase_a_soft", "hard_ste", "hard_eval"}:
        raise ValueError(f"unsupported router mode: {mode}")
    if len(experts) == 0:
        raise ValueError("at least one expert is required")

    hidden_valid, flat_valid_indices = _gather_dispatch_valid(hidden_states, dispatch_mask)
    num_experts = len(experts)
    valid_count = hidden_valid.shape[0]
    if valid_count == 0:
        return _empty_output(
            hidden_states,
            router,
            experts,
            num_experts,
            flat_valid_indices,
        )

    logits = router(hidden_valid)
    if logits.shape != (valid_count, num_experts):
        raise ValueError(
            f"router must return [N, E] = {(valid_count, num_experts)}, got {logits.shape}"
        )
    logits = logits.float()
    probabilities = torch.softmax(logits, dim=-1)
    route_ids = deterministic_min_tie_argmax(probabilities)

    if mode == "phase_a_soft":
        expert_outputs = _all_expert_outputs(hidden_valid, experts)
        output_valid = torch.einsum("ne,neh->nh", probabilities, expert_outputs.float()).to(
            hidden_states.dtype
        )
    else:
        output_valid = _selected_expert_forward(
            hidden_valid,
            route_ids,
            experts,
            ensure_all_expert_grads=mode == "hard_ste",
        )
        if mode == "hard_ste":
            calibration_valid, probability_valid = _normalise_calibration_inputs(
                calibration_mask,
                inclusion_probability,
                dispatch_mask,
                flat_valid_indices,
                valid_count,
                hidden_states.device,
            )
            calibration_indices = calibration_valid.nonzero(as_tuple=False).flatten()
            if calibration_indices.numel() > 0:
                calibration_hidden = hidden_valid.index_select(0, calibration_indices)
                with torch.no_grad():
                    counterfactual_outputs = _all_expert_outputs(
                        calibration_hidden,
                        experts,
                    )
                selected_probabilities = probabilities.index_select(0, calibration_indices)
                selected_inclusion = probability_valid.index_select(0, calibration_indices)
                gate_correction = (
                    selected_probabilities - selected_probabilities.detach()
                ) / selected_inclusion.unsqueeze(-1)
                correction = torch.einsum(
                    "ne,neh->nh",
                    gate_correction,
                    counterfactual_outputs.float(),
                ).to(output_valid.dtype)
                output_valid = output_valid.index_add(0, calibration_indices, correction)

    flat_output = torch.zeros_like(hidden_states.reshape(-1, hidden_states.shape[-1]))
    flat_output = flat_output.index_copy(0, flat_valid_indices, output_valid)
    expert_branch = flat_output.view_as(hidden_states)

    hard_counts = torch.bincount(route_ids, minlength=num_experts).to(torch.float32).detach()
    probability_sums = probabilities.sum(dim=0)
    z_loss_sum = torch.logsumexp(logits, dim=-1).square().sum()
    selected_probability_sum = probabilities.gather(1, route_ids.unsqueeze(-1)).sum().detach()
    logit_squared_sum = logits.square().sum().detach()
    local_sums = RouterLocalSums(
        valid_count=torch.tensor(valid_count, dtype=torch.int64, device=hidden_states.device),
        hard_counts=hard_counts,
        probability_sums=probability_sums,
        z_loss_sum=z_loss_sum,
        selected_probability_sum=selected_probability_sum,
        logit_squared_sum=logit_squared_sum,
    )
    return TokenExDOutput(
        expert_branch=expert_branch,
        logits_valid=logits,
        probabilities_valid=probabilities,
        route_ids_valid=route_ids,
        flat_valid_indices=flat_valid_indices,
        local_sums=local_sums,
    )


def conditional_alpha_for_update(
    one_based_update: int,
    *,
    request_only_end: int = 317,
    ramp_end: int = 476,
) -> float:

    if one_based_update < 0:
        raise ValueError(f"one_based_update must be non-negative, got {one_based_update}")
    if request_only_end < 0 or ramp_end <= request_only_end:
        raise ValueError(
            "alpha schedule requires 0 <= request_only_end < ramp_end, got "
            f"{request_only_end}, {ramp_end}"
        )
    if one_based_update <= request_only_end:
        return 0.0
    if one_based_update >= ramp_end:
        return 1.0
    return float(one_based_update - request_only_end) / float(ramp_end - request_only_end)


def _splitmix64(value: int) -> int:
    mask = (1 << 64) - 1
    value = (value + 0x9E3779B97F4A7C15) & mask
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & mask
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & mask
    return (value ^ (value >> 31)) & mask


def stateless_router_seed(
    *,
    base_seed: int,
    optimizer_step: int,
    microbatch_index: int,
    dp_rank: int,
    layer_id: int,
) -> int:

    values = (base_seed, optimizer_step, microbatch_index, dp_rank, layer_id)
    state = 0xD1B54A32D192ED03
    for value in values:
        if int(value) < 0:
            raise ValueError(f"stateless router seed components must be non-negative: {values}")
        state = _splitmix64(state ^ (int(value) & ((1 << 64) - 1)))
    return state & ((1 << 63) - 1)


def stateless_bernoulli_mask(
    shape: Sequence[int],
    probability: float,
    *,
    device: torch.device,
    base_seed: int,
    optimizer_step: int,
    microbatch_index: int,
    dp_rank: int,
    layer_id: int,
) -> torch.Tensor:

    if not 0.0 < probability <= 1.0:
        raise ValueError(f"probability must satisfy 0 < p <= 1, got {probability}")
    if probability == 1.0:
        return torch.ones(tuple(shape), dtype=torch.bool, device=device)
    generator = torch.Generator(device=device)
    generator.manual_seed(
        stateless_router_seed(
            base_seed=base_seed,
            optimizer_step=optimizer_step,
            microbatch_index=microbatch_index,
            dp_rank=dp_rank,
            layer_id=layer_id,
        )
    )
    return torch.rand(tuple(shape), device=device, generator=generator) < probability


def build_shared_conditional_route(
    hidden_states: torch.Tensor,
    dispatch_mask: torch.Tensor,
    request_probabilities: torch.Tensor,
    residual_router: nn.Module,
    *,
    alpha: float,
    semantic_mask: torch.Tensor | None = None,
) -> SharedConditionalRoute:

    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    hidden_valid, flat_valid_indices = _gather_dispatch_valid(hidden_states, dispatch_mask)
    bsz, seq_len = hidden_states.shape[:2]
    request_probabilities = request_probabilities.float().detach()
    if request_probabilities.ndim != 2 or request_probabilities.shape[0] != bsz:
        raise ValueError(
            "request_probabilities must have shape [B, E], got "
            f"{request_probabilities.shape} for batch size {bsz}"
        )
    num_experts = request_probabilities.shape[-1]
    if num_experts <= 0:
        raise ValueError("request_probabilities must contain at least one expert")
    if not torch.isfinite(request_probabilities).all():
        raise ValueError("request_probabilities contain NaN or Inf")
    if torch.any(request_probabilities < 0):
        raise ValueError("request_probabilities must be non-negative")
    probability_totals = request_probabilities.sum(dim=-1, keepdim=True)
    if torch.any(probability_totals <= 0):
        raise ValueError("every per-request probability vector must have positive probability mass")
    request_probabilities = request_probabilities / probability_totals
    request_route_ids = deterministic_min_tie_argmax(request_probabilities)

    valid_count = hidden_valid.shape[0]
    request_index_valid = torch.div(flat_valid_indices, seq_len, rounding_mode="floor")
    prior_valid = request_probabilities.index_select(0, request_index_valid)
    prior_logits_valid = prior_valid.clamp_min(1e-8).log()

    if alpha == 0.0:
        residual_logits_valid = torch.zeros_like(prior_logits_valid)
        combined_logits_valid = prior_logits_valid
    elif valid_count == 0:
        dummy_hidden = hidden_states.new_zeros((1, hidden_states.shape[-1]))
        dummy_logits = residual_router(dummy_hidden).float()
        residual_logits_valid = dummy_logits[:0]
        combined_logits_valid = prior_logits_valid + alpha * residual_logits_valid
    else:
        residual_logits_valid = residual_router(hidden_valid).float()
        if residual_logits_valid.shape != (valid_count, num_experts):
            raise ValueError(
                "residual router must return [N, E] = "
                f"{(valid_count, num_experts)}, got {residual_logits_valid.shape}"
            )
        combined_logits_valid = prior_logits_valid + alpha * residual_logits_valid

    probabilities_valid = torch.softmax(combined_logits_valid, dim=-1)
    route_ids_valid = deterministic_min_tie_argmax(probabilities_valid)
    hard_counts = torch.bincount(route_ids_valid, minlength=num_experts).float().detach()
    probability_sums = probabilities_valid.sum(dim=0)
    if alpha == 0.0:
        z_loss_sum = probability_sums.sum() * 0.0
    else:
        z_loss_sum = (
            torch.logsumexp(residual_logits_valid, dim=-1) - math.log(float(num_experts))
        ).square().sum()
    selected_probability_sum = (
        probabilities_valid.gather(1, route_ids_valid.unsqueeze(-1)).sum().detach()
    )
    logit_squared_sum = combined_logits_valid.square().sum().detach()

    request_routes_valid = request_route_ids.index_select(0, request_index_valid)
    override_count = (route_ids_valid != request_routes_valid).sum().detach()

    semantic_kl = probability_sums.sum() * 0.0
    semantic_request_count = torch.zeros(
        (), dtype=torch.int64, device=hidden_states.device
    )
    if alpha > 0.0:
        semantic_mask = dispatch_mask if semantic_mask is None else semantic_mask
        if semantic_mask.shape != dispatch_mask.shape:
            raise ValueError(
                f"semantic_mask must have shape {dispatch_mask.shape}, got {semantic_mask.shape}"
            )
        full_probabilities = probabilities_valid.new_zeros(
            (bsz * seq_len, num_experts)
        )
        full_probabilities = full_probabilities.index_copy(
            0, flat_valid_indices, probabilities_valid
        ).view(bsz, seq_len, num_experts)
        semantic_weights = semantic_mask.to(
            device=hidden_states.device, dtype=probabilities_valid.dtype
        )
        semantic_counts = semantic_weights.sum(dim=1)
        nonempty_requests = semantic_counts > 0
        if nonempty_requests.any():
            token_means = (
                full_probabilities * semantic_weights.unsqueeze(-1)
            ).sum(dim=1) / semantic_counts.clamp_min(1.0).unsqueeze(-1)
            q = request_probabilities[nonempty_requests].clamp_min(1e-8)
            p = token_means[nonempty_requests].clamp_min(1e-8)
            semantic_kl = (q * (q.log() - p.log())).sum(dim=-1).mean()
            semantic_request_count = nonempty_requests.sum()

    local_sums = RouterLocalSums(
        valid_count=torch.tensor(valid_count, dtype=torch.int64, device=hidden_states.device),
        hard_counts=hard_counts,
        probability_sums=probability_sums,
        z_loss_sum=z_loss_sum,
        selected_probability_sum=selected_probability_sum,
        logit_squared_sum=logit_squared_sum,
    )
    return SharedConditionalRoute(
        combined_logits_valid=combined_logits_valid,
        residual_logits_valid=residual_logits_valid,
        probabilities_valid=probabilities_valid,
        route_ids_valid=route_ids_valid,
        flat_valid_indices=flat_valid_indices,
        request_probabilities=request_probabilities,
        request_route_ids=request_route_ids,
        local_sums=local_sums,
        semantic_kl=semantic_kl,
        semantic_request_count=semantic_request_count,
        override_count=override_count,
    )


def dispatch_shared_conditional_route(
    hidden_states: torch.Tensor,
    dispatch_mask: torch.Tensor,
    route: SharedConditionalRoute,
    experts: Sequence[nn.Module],
    *,
    training: bool,
    calibration_mask: torch.Tensor | None = None,
    inclusion_probability: torch.Tensor | float = 1.0,
    use_counterfactual_ste: bool = False,
) -> torch.Tensor:

    hidden_valid, flat_valid_indices = _gather_dispatch_valid(hidden_states, dispatch_mask)
    if not torch.equal(flat_valid_indices, route.flat_valid_indices):
        raise ValueError("all DFlash expert layers must reuse the identical dispatch mask")
    if len(experts) != route.probabilities_valid.shape[-1]:
        raise ValueError(
            f"route has {route.probabilities_valid.shape[-1]} experts, got {len(experts)} modules"
        )
    if hidden_valid.shape[0] == 0:
        zero_touch = hidden_states.new_zeros(())
        dummy_hidden = hidden_states.new_zeros((1, hidden_states.shape[-1]))
        for expert in experts:
            zero_touch = zero_touch + expert(dummy_hidden).float().sum() * 0.0
        return torch.zeros_like(hidden_states) + zero_touch.to(hidden_states.dtype)

    output_valid = _selected_expert_forward(
        hidden_valid,
        route.route_ids_valid,
        experts,
        ensure_all_expert_grads=training,
    )
    if training and use_counterfactual_ste:
        calibration_valid, probability_valid = _normalise_calibration_inputs(
            calibration_mask,
            inclusion_probability,
            dispatch_mask,
            flat_valid_indices,
            hidden_valid.shape[0],
            hidden_states.device,
        )
        calibration_indices = calibration_valid.nonzero(as_tuple=False).flatten()
        if calibration_indices.numel() > 0:
            calibration_hidden = hidden_valid.index_select(0, calibration_indices)
            with torch.no_grad():
                counterfactual_outputs = _all_expert_outputs(calibration_hidden, experts)
            selected_probabilities = route.probabilities_valid.index_select(
                0, calibration_indices
            )
            selected_inclusion = probability_valid.index_select(0, calibration_indices)
            gate_correction = (
                selected_probabilities - selected_probabilities.detach()
            ) / selected_inclusion.unsqueeze(-1)
            correction = torch.einsum(
                "ne,neh->nh",
                gate_correction,
                counterfactual_outputs.float(),
            ).to(output_valid.dtype)
            output_valid = output_valid.index_add(0, calibration_indices, correction)

    flat_output = torch.zeros_like(hidden_states.reshape(-1, hidden_states.shape[-1]))
    flat_output = flat_output.index_copy(0, flat_valid_indices, output_valid)
    return flat_output.view_as(hidden_states)


def local_router_aux_losses(local_sums: RouterLocalSums) -> tuple[torch.Tensor, torch.Tensor]:

    valid_count = local_sums.valid_count.to(torch.float32)
    denominator = valid_count.clamp_min(1.0)
    num_experts = local_sums.hard_counts.numel()
    hard_fraction = local_sums.hard_counts.detach() / denominator
    probability_fraction = local_sums.probability_sums / denominator
    balance_loss = num_experts * (hard_fraction * probability_fraction).sum()
    z_loss = local_sums.z_loss_sum / denominator
    nonempty = (valid_count > 0).to(balance_loss.dtype)
    return balance_loss * nonempty, z_loss * nonempty


def _validate_router_stat_shapes(
    valid_counts: torch.Tensor,
    hard_counts: torch.Tensor,
    probability_sums: torch.Tensor,
    z_loss_sums: torch.Tensor,
) -> tuple[int, int]:
    if valid_counts.ndim != 1:
        raise ValueError(f"valid_counts must have shape [L], got {valid_counts.shape}")
    if hard_counts.ndim != 2:
        raise ValueError(f"hard_counts must have shape [L, E], got {hard_counts.shape}")
    if probability_sums.shape != hard_counts.shape:
        raise ValueError(
            "probability_sums must match hard_counts, got "
            f"{probability_sums.shape} versus {hard_counts.shape}"
        )
    if z_loss_sums.shape != valid_counts.shape:
        raise ValueError(
            f"z_loss_sums must match valid_counts, got {z_loss_sums.shape} "
            f"versus {valid_counts.shape}"
        )
    num_layers, num_experts = hard_counts.shape
    if valid_counts.shape[0] != num_layers:
        raise ValueError(f"valid_counts has {valid_counts.shape[0]} layers, expected {num_layers}")
    if num_experts <= 0:
        raise ValueError("router statistics must contain at least one expert")
    devices = {
        valid_counts.device,
        hard_counts.device,
        probability_sums.device,
        z_loss_sums.device,
    }
    if len(devices) != 1:
        raise ValueError(f"router statistics must share one device, got {devices}")
    return num_layers, num_experts


def _router_aux_from_global_sums(
    *,
    local_probability_sums: torch.Tensor,
    local_z_loss_sums: torch.Tensor,
    global_valid_counts: torch.Tensor,
    global_hard_counts: torch.Tensor,
    global_probability_sums: torch.Tensor,
    global_z_loss_sums: torch.Tensor,
    gradient_world_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:

    if gradient_world_size <= 0:
        raise ValueError(f"gradient_world_size must be positive, got {gradient_world_size}")

    valid = global_valid_counts.float()
    hard = global_hard_counts.float().detach()
    probabilities_global = global_probability_sums.float().detach()
    z_global = global_z_loss_sums.float().detach()
    nonempty = valid > 0
    num_nonempty = nonempty.sum().to(torch.float32).clamp_min(1.0)
    denominator = valid.clamp_min(1.0)
    num_experts = hard.shape[-1]

    balance_coefficients = num_experts * hard / denominator.square().unsqueeze(-1) / num_nonempty
    balance_coefficients = balance_coefficients * nonempty.unsqueeze(-1)
    balance_surrogate = (
        float(gradient_world_size) * (balance_coefficients * local_probability_sums.float()).sum()
    )
    balance_value = (balance_coefficients * probabilities_global).sum()
    balance_loss = balance_surrogate + (balance_value - balance_surrogate.detach())

    total_valid = valid.sum()
    z_denominator = total_valid.clamp_min(1.0)
    z_surrogate = float(gradient_world_size) * local_z_loss_sums.float().sum() / z_denominator
    z_value = z_global.sum() / z_denominator
    z_loss = z_surrogate + (z_value - z_surrogate.detach())

    any_valid = (total_valid > 0).to(balance_loss.dtype)
    return balance_loss * any_valid, z_loss * any_valid


def distributed_router_aux_losses(
    valid_counts: torch.Tensor,
    hard_counts: torch.Tensor,
    probability_sums: torch.Tensor,
    z_loss_sums: torch.Tensor,
    process_group=None,
    *,
    selected_probability_sums: torch.Tensor | None = None,
    logit_squared_sums: torch.Tensor | None = None,
) -> RouterAuxLossOutput:

    _validate_router_stat_shapes(valid_counts, hard_counts, probability_sums, z_loss_sums)
    num_layers = valid_counts.shape[0]
    num_experts = hard_counts.shape[1]
    if selected_probability_sums is None:
        selected_probability_sums = torch.zeros_like(z_loss_sums)
    if logit_squared_sums is None:
        logit_squared_sums = torch.zeros_like(z_loss_sums)
    for name, value in (
        ("selected_probability_sums", selected_probability_sums),
        ("logit_squared_sums", logit_squared_sums),
    ):
        if value.shape != valid_counts.shape:
            raise ValueError(
                f"{name} must match valid_counts, got {value.shape} versus {valid_counts.shape}"
            )
        if value.device != valid_counts.device:
            raise ValueError(
                f"{name} must share the router-statistics device, got "
                f"{value.device} versus {valid_counts.device}"
            )

    packed = torch.cat(
        [
            valid_counts.detach().float(),
            hard_counts.detach().float().reshape(-1),
            probability_sums.detach().float().reshape(-1),
            z_loss_sums.detach().float(),
            selected_probability_sums.detach().float(),
            logit_squared_sums.detach().float(),
        ]
    ).clone()

    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(packed, op=dist.ReduceOp.SUM, group=process_group)
        world_size = dist.get_world_size(process_group)
    else:
        if process_group is not None:
            raise RuntimeError("process_group was provided before torch.distributed initialisation")
        world_size = 1

    cursor = 0
    global_valid_counts = packed[cursor : cursor + num_layers]
    cursor += num_layers
    count_elements = num_layers * num_experts
    global_hard_counts = packed[cursor : cursor + count_elements].view(num_layers, num_experts)
    cursor += count_elements
    global_probability_sums = packed[cursor : cursor + count_elements].view(num_layers, num_experts)
    cursor += count_elements
    global_z_loss_sums = packed[cursor : cursor + num_layers]
    cursor += num_layers
    global_selected_probability_sums = packed[cursor : cursor + num_layers]
    cursor += num_layers
    global_logit_squared_sums = packed[cursor : cursor + num_layers]

    balance_loss, z_loss = _router_aux_from_global_sums(
        local_probability_sums=probability_sums,
        local_z_loss_sums=z_loss_sums,
        global_valid_counts=global_valid_counts,
        global_hard_counts=global_hard_counts,
        global_probability_sums=global_probability_sums,
        global_z_loss_sums=global_z_loss_sums,
        gradient_world_size=world_size,
    )
    return RouterAuxLossOutput(
        balance_loss=balance_loss,
        z_loss=z_loss,
        global_valid_counts=global_valid_counts,
        global_hard_counts=global_hard_counts,
        global_probability_sums=global_probability_sums,
        global_z_loss_sums=global_z_loss_sums,
        global_selected_probability_sums=global_selected_probability_sums,
        global_logit_squared_sums=global_logit_squared_sums,
    )
