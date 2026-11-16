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

"""DFlash trainer — extends Trainer with DFlash-specific model init, forward, and metrics."""

import hashlib
import json
import os
import re
from argparse import Namespace
from numbers import Integral
from typing import List, Optional, Tuple

import torch
import torch.distributed as dist
from safetensors.torch import save_file
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_model_state_dict,
)

from torchspec.models.dflash import DFlashForwardOutput, DFlashModel
from torchspec.models.draft.dflash import DFlashDraftModel
from torchspec.models.draft.token_level_moe import (
    conditional_alpha_for_update,
    distributed_router_aux_losses,
    router_mode_for_step,
)
from torchspec.training import checkpoint
from torchspec.training.fsdp import apply_fsdp2, fsdp2_load_full_state_dict
from torchspec.training.optimizer import BF16Optimizer
from torchspec.training.trainer import Trainer
from torchspec.utils.distributed import get_gloo_group
from torchspec.utils.logging import logger

_DFLASH_SGLANG_EXPORT_NAMES = {
    "context_proj.weight": "fc.weight",
    "context_norm.weight": "hidden_norm.weight",
    "final_norm.weight": "norm.weight",
}


def _token_moe_export_shapes(config) -> dict[str, tuple[int, ...]]:
    hidden_size = int(config.hidden_size)
    intermediate_size = int(config.intermediate_size)
    num_layers = int(config.num_hidden_layers)
    num_experts = int(config.num_experts)
    num_heads = int(config.num_attention_heads)
    num_kv_heads = int(config.num_key_value_heads)
    head_dim = int(config.head_dim)
    target_width = int(config.num_target_layers) * int(config.target_hidden_size)
    domain_anchored_token_moe = bool(getattr(config, "domain_anchored_token_moe", False))
    token_moe_shared = bool(getattr(config, "token_moe_shared", False))
    num_specialists = int(getattr(config, "num_specialists", 4))
    specialist_rank = int(getattr(config, "specialist_rank", 512))
    num_routed = num_specialists if token_moe_shared else num_experts

    expected = {
        "fc.weight": (hidden_size, target_width),
        "hidden_norm.weight": (hidden_size,),
        "norm.weight": (hidden_size,),
    }
    for layer_id in range(num_layers):
        prefix = f"layers.{layer_id}"
        expected.update(
            {
                f"{prefix}.self_attn.q_proj.weight": (
                    num_heads * head_dim,
                    hidden_size,
                ),
                f"{prefix}.self_attn.k_proj.weight": (
                    num_kv_heads * head_dim,
                    hidden_size,
                ),
                f"{prefix}.self_attn.v_proj.weight": (
                    num_kv_heads * head_dim,
                    hidden_size,
                ),
                f"{prefix}.self_attn.o_proj.weight": (
                    hidden_size,
                    num_heads * head_dim,
                ),
                f"{prefix}.self_attn.q_norm.weight": (head_dim,),
                f"{prefix}.self_attn.k_norm.weight": (head_dim,),
                f"{prefix}.input_layernorm.weight": (hidden_size,),
                f"{prefix}.post_attention_layernorm.weight": (hidden_size,),
            }
        )
        if not domain_anchored_token_moe:
            expected.update(
                {
                    f"{prefix}.token_router.weight": (num_routed, hidden_size),
                    f"{prefix}.token_router.bias": (num_routed,),
                }
            )
        if token_moe_shared:
            expected.update(
                {
                    f"{prefix}.shared_expert.gate_proj.weight": (
                        intermediate_size,
                        hidden_size,
                    ),
                    f"{prefix}.shared_expert.up_proj.weight": (
                        intermediate_size,
                        hidden_size,
                    ),
                    f"{prefix}.shared_expert.down_proj.weight": (
                        hidden_size,
                        intermediate_size,
                    ),
                }
            )
            for specialist_id in range(num_specialists):
                specialist_prefix = f"{prefix}.specialists.{specialist_id}"
                if bool(getattr(config, "specialist_full_width", False)):
                    spec_width = int(getattr(config, "specialist_intermediate_size", None) or intermediate_size)
                    expected.update(
                        {
                            f"{specialist_prefix}.gate_proj.weight": (
                                spec_width,
                                hidden_size,
                            ),
                            f"{specialist_prefix}.up_proj.weight": (
                                spec_width,
                                hidden_size,
                            ),
                            f"{specialist_prefix}.down_proj.weight": (
                                hidden_size,
                                spec_width,
                            ),
                        }
                    )
                    continue
                expected.update(
                    {
                        f"{specialist_prefix}.down.weight": (
                            specialist_rank,
                            hidden_size,
                        ),
                        f"{specialist_prefix}.up.weight": (
                            hidden_size,
                            specialist_rank,
                        ),
                    }
                )
        else:
            for expert_id in range(num_experts):
                expert_prefix = f"{prefix}.experts.{expert_id}"
                expected.update(
                    {
                        f"{expert_prefix}.gate_proj.weight": (
                            intermediate_size,
                            hidden_size,
                        ),
                        f"{expert_prefix}.up_proj.weight": (
                            intermediate_size,
                            hidden_size,
                        ),
                        f"{expert_prefix}.down_proj.weight": (
                            hidden_size,
                            intermediate_size,
                        ),
                    }
                )
    if domain_anchored_token_moe:
        expected.update(
            {
                "token_residual_router.norm.weight": (hidden_size,),
                "token_residual_router.norm.bias": (hidden_size,),
                "token_residual_router.proj.weight": (num_experts, hidden_size),
                "token_residual_router.proj.bias": (num_experts,),
            }
        )
    return expected


def _validate_token_moe_export(
    exported: dict[str, torch.Tensor],
    config,
) -> None:
    expected = _token_moe_export_shapes(config)
    missing = sorted(set(expected).difference(exported))
    unexpected = sorted(set(exported).difference(expected))
    if missing or unexpected:
        raise ValueError(
            "serving export tensor schema mismatch: "
            f"missing={missing}, unexpected={unexpected}"
        )

    shape_mismatches = {
        name: (tuple(exported[name].shape), shape)
        for name, shape in expected.items()
        if tuple(exported[name].shape) != shape
    }
    if shape_mismatches:
        raise ValueError(
            f"serving export tensor shape mismatch: {shape_mismatches}"
        )

    router_dtype_mismatches = {
        name: str(tensor.dtype)
        for name, tensor in exported.items()
        if (
            ".token_router." in name
            or name.startswith("token_residual_router.")
        )
        and tensor.dtype != torch.float32
    }
    if router_dtype_mismatches:
        raise ValueError(
            "serving export requires FP32 router tensors: "
            f"{router_dtype_mismatches}"
        )


def _export_schema_sha256(exported: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(exported.items()):
        record = f"{name}|{list(tensor.shape)}|{tensor.dtype}\n"
        digest.update(record.encode("utf-8"))
    return f"sha256:{digest.hexdigest()}"


def export_dflash_state_dict_for_sglang(
    state_dict: dict[str, torch.Tensor],
    config=None,
) -> dict[str, torch.Tensor]:

    exported = {}
    for name, tensor in state_dict.items():
        if name == "embed_tokens.weight":
            continue
        exported_name = _DFLASH_SGLANG_EXPORT_NAMES.get(name, name)
        if exported_name in exported:
            raise ValueError(f"duplicate DFlash export key {exported_name!r}")
        exported[exported_name] = tensor.detach().cpu().contiguous()

    required = {"fc.weight", "hidden_norm.weight", "norm.weight"}
    missing = sorted(required.difference(exported))
    if missing:
        raise ValueError(f"DFlash serving export is missing required tensors: {missing}")
    contains_token_moe = any(
        ".token_router." in name
        or ".experts." in name
        or name.startswith("token_residual_router.")
        for name in exported
    )
    if contains_token_moe and config is None:
        raise ValueError("serving export with expert tensors requires the draft config")
    if bool(getattr(config, "token_moe", False)):
        _validate_token_moe_export(exported, config)
    elif contains_token_moe:
        raise ValueError("expert tensors conflict with draft config token_moe=false")
    return exported


def assemble_dflash_feature_states(
    hidden_states: torch.Tensor,
    last_hidden_states: Optional[torch.Tensor],
    *,
    capture_layer_ids: List[int],
    feature_layer_ids: List[int],
    final_hidden_layer_id: int,
    target_hidden_size: int,
) -> List[torch.Tensor]:

    expected_aux_dim = len(capture_layer_ids) * target_hidden_size
    if hidden_states.shape[-1] != expected_aux_dim:
        raise ValueError(
            "DFlash online aux hidden-state width mismatch: "
            f"expected {len(capture_layer_ids)} x {target_hidden_size} = {expected_aux_dim}, "
            f"got {hidden_states.shape[-1]}"
        )

    captured_tensors = hidden_states.split(target_hidden_size, dim=-1)
    captured_by_id = dict(zip(capture_layer_ids, captured_tensors))
    if len(captured_by_id) != len(capture_layer_ids):
        raise ValueError(f"capture_layer_ids must be unique, got {capture_layer_ids}")

    if final_hidden_layer_id in feature_layer_ids:
        if last_hidden_states is None:
            raise ValueError(
                "DFlash feature contract requires the post-final-norm state, but the batch "
                "does not contain last_hidden_states"
            )
        if last_hidden_states.shape[-1] != target_hidden_size:
            raise ValueError(
                "DFlash last_hidden_states width mismatch: "
                f"expected {target_hidden_size}, got {last_hidden_states.shape[-1]}"
            )

    restored = []
    for layer_id in feature_layer_ids:
        if layer_id == final_hidden_layer_id:
            restored.append(last_hidden_states)
        elif layer_id in captured_by_id:
            restored.append(captured_by_id[layer_id])
        else:
            raise ValueError(
                f"DFlash feature layer {layer_id} is absent from online captures "
                f"{capture_layer_ids}"
            )
    return restored


class DFlashTrainer(Trainer):
    """DFlash-specific trainer.

    Extends ``Trainer`` with DFlash model initialisation (dual-source KV draft model),
    forward/backward with anchor sampling + block-causal mask, and metric aggregation.
    """

    # Build hooks overridden by DFlash2Trainer (upstream): config class, draft network and the
    # training wrapper. DFlash2 also pools its loss over the accumulation window and DP group
    # (upstream #160); the DFlash objective keeps the per-micro-batch mean it was trained with.
    _draft_config_class = None
    _anchor_slot_offset = 1
    _extra_loss_component_keys: list[str] = []
    _pool_loss_terms = False

    def _build_draft_model(self, config):
        """Instantiate the draft network. Overridden by subclasses."""
        return DFlashDraftModel(config)

    def _build_training_wrapper(self, draft_model):
        """Wrap the draft network with the training-objective module."""
        return DFlashModel(
            draft_model=draft_model,
            block_size=self.block_size,
            num_anchors=self.num_anchors,
            loss_objective=self.loss_objective,
            dpace_alpha=self.dpace_alpha,
            loss_decay_gamma=self.loss_decay_gamma,
            request_router=self._request_router,
            ce_loss_alpha=self.ce_loss_alpha,
            l1_loss_alpha=self.l1_loss_alpha,
        )

    def __init__(self, args: Namespace):
        super().__init__(args)
        self.target_lm_head: Optional[torch.nn.Module] = None
        self._request_router = None
        self.ce_loss_alpha = getattr(args, "dflash_ce_loss_alpha", 1.0)
        self.target_kl = bool(getattr(args, "dflash_target_kl", False))
        self.l1_loss_alpha = getattr(args, "dflash_l1_loss_alpha", 0.0)
        self.num_target_layers = getattr(args, "dflash_num_target_layers", 5)
        self.feature_layer_ids = list(getattr(args, "dflash_feature_layer_ids", []) or [])
        self.capture_layer_ids = list(getattr(args, "aux_hidden_states_layers", []) or [])
        self.final_hidden_layer_id = getattr(args, "dflash_final_hidden_layer_id", None)
        self.target_hidden_size = None
        self.block_size = getattr(args, "dflash_block_size", 16)
        self.num_anchors = getattr(args, "dflash_num_anchors", 512)
        self.loss_objective = getattr(args, "dflash_loss_objective", "decay")
        self.dpace_alpha = getattr(args, "dflash_dpace_alpha", 0.5)
        self.loss_decay_gamma = getattr(args, "dflash_loss_decay_gamma", 7.0)
        self.num_domains = int(getattr(args, "num_domains", 1) or 1)
        self.token_moe = False
        self.domain_anchored_token_moe = False
        router_phase_a_steps = getattr(args, "dflash_router_phase_a_steps", None)
        self.router_phase_a_steps_configured = router_phase_a_steps is not None
        self.router_phase_a_steps = 0 if router_phase_a_steps is None else int(router_phase_a_steps)
        self.router_balance_weight = float(getattr(args, "dflash_router_balance_weight", 1e-2))
        self.router_z_loss_weight = float(getattr(args, "dflash_router_z_loss_weight", 1e-3))
        self.router_gate_penalty_weight = float(
            getattr(args, "dflash_router_gate_penalty_weight", 0.0)
        )
        self.router_semantic_kl_weight = float(
            getattr(args, "dflash_router_semantic_kl_weight", 0.1)
        )
        self.router_calibration_fraction = float(
            getattr(args, "dflash_router_calibration_fraction", 1.0)
        )
        self.router_lr_multiplier = float(getattr(args, "dflash_router_lr_multiplier", 1.0))
        self.specialist_lr_multiplier = float(
            getattr(args, "dflash_specialist_lr_multiplier", 1.0)
        )
        self.request_prior_only_end = int(
            getattr(args, "dflash_request_prior_only_end", 317)
        )
        self.token_residual_ramp_end = int(
            getattr(args, "dflash_token_residual_ramp_end", 476)
        )
        if self.router_phase_a_steps < 0:
            raise ValueError("dflash_router_phase_a_steps must be non-negative")
        if self.router_balance_weight < 0:
            raise ValueError("dflash_router_balance_weight must be non-negative")
        if self.router_z_loss_weight < 0:
            raise ValueError("dflash_router_z_loss_weight must be non-negative")
        if self.router_semantic_kl_weight < 0:
            raise ValueError("dflash_router_semantic_kl_weight must be non-negative")
        if not 0.0 < self.router_calibration_fraction <= 1.0:
            raise ValueError("dflash_router_calibration_fraction must satisfy 0 < p <= 1")
        if self.router_lr_multiplier <= 0:
            raise ValueError("dflash_router_lr_multiplier must be positive")
        if self.specialist_lr_multiplier <= 0:
            raise ValueError("dflash_specialist_lr_multiplier must be positive")
        if (
            self.request_prior_only_end < 0
            or self.token_residual_ramp_end <= self.request_prior_only_end
        ):
            raise ValueError(
                "ramp boundaries must satisfy "
                "0 <= dflash_request_prior_only_end < dflash_token_residual_ramp_end"
            )

    def init_model(
        self,
        draft_model_config,
        target_model_path: str,
        mooncake_config=None,
    ) -> int:
        if mooncake_config is not None:
            from torchspec.transfer.mooncake.utils import (
                check_mooncake_master_available,
            )

            check_mooncake_master_available(
                mooncake_config.master_server_address, mooncake_config.metadata_server
            )

        init_context = self._get_init_weight_context_manager()

        with init_context():
            from torchspec.models.draft.dflash import DFlashConfig

            cfg_cls = self._draft_config_class or DFlashConfig
            if isinstance(draft_model_config, str):
                config = cfg_cls.from_pretrained(draft_model_config)
            elif isinstance(draft_model_config, dict):
                config = cfg_cls(**draft_model_config)
            elif isinstance(draft_model_config, cfg_cls):
                config = draft_model_config
            else:
                raise TypeError(
                    f"Unsupported draft_model_config type: {type(draft_model_config).__name__}. "
                    f"Expected str, dict, or {cfg_cls.__name__}."
                )

            if not hasattr(config, "num_target_layers") or config.num_target_layers is None:
                config.num_target_layers = self.num_target_layers
            if not hasattr(config, "target_hidden_size") or config.target_hidden_size is None:
                config.target_hidden_size = config.hidden_size
            if (
                not hasattr(config, "target_num_hidden_layers")
                or config.target_num_hidden_layers is None
            ):
                from transformers import AutoConfig

                target_config = AutoConfig.from_pretrained(
                    target_model_path,
                    trust_remote_code=getattr(self.args, "trust_remote_code", True),
                )
                config.target_num_hidden_layers = target_config.num_hidden_layers

            self.target_hidden_size = int(config.target_hidden_size)
            if not self.feature_layer_ids:
                self.feature_layer_ids = list(config.target_layer_ids or [])
            if self.feature_layer_ids:
                self.num_target_layers = len(self.feature_layer_ids)

            cfg_num_domains = int(getattr(config, "num_domains", 1) or 1)
            if cfg_num_domains == 1 and self.num_domains > 1:
                cfg_num_domains = self.num_domains
            config.num_domains = cfg_num_domains
            self.num_domains = cfg_num_domains
            self.token_moe = bool(getattr(config, "token_moe", False))
            self.domain_anchored_token_moe = bool(
                getattr(config, "domain_anchored_token_moe", False)
            )
            if (
                self.token_moe
                and not self.domain_anchored_token_moe
                and not self.router_phase_a_steps_configured
            ):
                raise ValueError(
                    "DFlash with experts requires an explicit dflash_router_phase_a_steps"
                )

            draft_model = self._build_draft_model(config)
            initial_path = getattr(self.args, "initial_draft_model_path", None)
            if initial_path:
                checkpoint.load_initial_dflash_weights(draft_model, initial_path)

        if dist.get_rank() == 0:
            draft_model.load_embedding(
                target_model_path,
                embedding_key=getattr(self.args, "embedding_key", "model.embed_tokens.weight"),
            )
            warmstart = getattr(self.args, "dflash_warmstart_path", None)
            if warmstart:
                from torchspec.models.draft.dflash import warmstart_experts_from_checkpoint

                miss, unexp = warmstart_experts_from_checkpoint(
                    draft_model,
                    warmstart,
                    self.num_domains,
                    strict_expected=getattr(self.args, "dflash_strict_warmstart", False),
                )
                logger.info(
                    f"[Rank 0] Warm-started DFlash draft from {warmstart} "
                    f"(num_domains={self.num_domains}, missing={miss}, unexpected={unexp})"
                )

        draft_model.freeze_embedding()
        draft_model = draft_model.to(torch.bfloat16)

        request_router = None
        if self.domain_anchored_token_moe:
            from torchspec.models.draft.request_router import (
                FrozenRequestRouter,
                load_request_router_manifest,
            )

            manifest = load_request_router_manifest(
                getattr(self.args, "dflash_request_router_manifest"),
                expected_sha256=getattr(
                    self.args, "dflash_request_router_manifest_sha256"
                ),
                expected_target_revision=getattr(
                    self.args, "dflash_request_router_target_revision"
                ),
                expected_chat_template_sha256=getattr(
                    self.args, "dflash_request_router_chat_template_sha256"
                ),
            )
            request_router = FrozenRequestRouter.from_manifest(manifest)
            if dist.get_rank() == 0:
                request_router.load_frozen_checkpoint(
                    getattr(self.args, "dflash_request_router_checkpoint"),
                    expected_sha256=getattr(
                        self.args, "dflash_request_router_checkpoint_sha256"
                    ),
                )
            request_router.requires_grad_(False)
            request_router.eval()

        dist.barrier(group=get_gloo_group())

        frozen_count = sum(p.numel() for p in draft_model.parameters() if not p.requires_grad)
        trainable_count = sum(p.numel() for p in draft_model.parameters() if p.requires_grad)
        logger.info(
            f"[Rank {self.dp_rank}] DFlash draft model: {trainable_count:,} trainable, "
            f"{frozen_count:,} frozen (embedding) parameters"
        )

        self._request_router = request_router
        dflash_model = self._build_training_wrapper(draft_model)
        dflash_model.experts_fallback_weight = float(getattr(self.args, "dflash_experts_fallback_weight", 0.0) or 0.0)

        full_state = dflash_model.state_dict() if dist.get_rank() == 0 else {}

        dflash_model = apply_fsdp2(
            dflash_model,
            mesh=self.dp_mesh,
            cpu_offload=self.fsdp_cpu_offload,
            args=self.args,
            modules_to_shard=list(draft_model.layers),
            fp32_modules_to_shard=(
                (
                    [draft_model.token_residual_router]
                    if self.domain_anchored_token_moe
                    else [layer.token_router for layer in draft_model.layers]
                )
                if self.token_moe
                else None
            ),
        )

        dflash_model = fsdp2_load_full_state_dict(
            dflash_model,
            full_state,
            self.dp_mesh,
            cpu_offload=True if self.fsdp_cpu_offload else None,
        )

        fsdp_layers = (
            list(draft_model.layers)
            if str(getattr(self.args, "fsdp_strategy", "REPLICATE")).upper() == "FULL_SHARD"
            else []
        )
        keep_n = int(getattr(self.args, "fsdp_keep_unsharded_layers", 0) or 0)
        if keep_n < 0 or keep_n > len(fsdp_layers):
            raise ValueError(
                f"fsdp_keep_unsharded_layers={keep_n} outside 0..{len(fsdp_layers)}"
            )
        self._fsdp_keep_unsharded_modules = fsdp_layers[:keep_n]
        if bool(getattr(self.args, "fsdp_explicit_prefetch", False)) and fsdp_layers:
            for i, layer in enumerate(fsdp_layers):
                if i + 1 < len(fsdp_layers):
                    layer.set_modules_to_forward_prefetch([fsdp_layers[i + 1]])
                if i > 0:
                    layer.set_modules_to_backward_prefetch([fsdp_layers[i - 1]])
        logger.info(
            f"[Rank {self.dp_rank}] FSDP2 comm switches: keep_unsharded_layers="
            f"{len(self._fsdp_keep_unsharded_modules)}/{len(fsdp_layers)} "
            f"explicit_prefetch={bool(getattr(self.args, 'fsdp_explicit_prefetch', False))}"
        )

        if getattr(self.args, "compile_model", False):
            logger.info("Compiling DFlash model with torch.compile (inductor backend)")
            dflash_model = torch.compile(dflash_model)

        self.model = dflash_model
        # Unwrap torch.compile and/or DDP module wrappers to access underlying DFlashModel
        _unwrapped = getattr(self.model, "_orig_mod", self.model)  # torch.compile
        self.dflash = getattr(_unwrapped, "module", _unwrapped)  # DDP/replicate
        self.draft_model = self.dflash.draft_model

        total_steps = self.args.lr_total_steps
        decay_style = getattr(self.args, "lr_decay_style", "cosine")
        warmup_ratio = getattr(self.args, "warmup_ratio", 0.1)

        parameter_groups = None
        if self.domain_anchored_token_moe:
            parameter_groups = {
                "router": {
                    "params": list(
                        self.draft_model.token_residual_router.parameters()
                    ),
                    "lr_multiplier": self.router_lr_multiplier,
                    "update_start_step": self.request_prior_only_end,
                }
            }
        elif self.token_moe:
            parameter_groups = {
                "router": (
                    [
                        parameter
                        for layer in self.draft_model.layers
                        for parameter in layer.token_router.parameters()
                    ],
                    self.router_lr_multiplier,
                )
            }
            if self.specialist_lr_multiplier != 1.0:
                specialist_parameters = [
                    parameter
                    for name, parameter in self.draft_model.named_parameters()
                    if ".specialists." in name
                ]
                if not specialist_parameters:
                    raise ValueError(
                        "dflash_specialist_lr_multiplier set but no .specialists. parameters"
                    )
                parameter_groups["specialists"] = (
                    specialist_parameters,
                    self.specialist_lr_multiplier,
                )
                logger.info(
                    f"[dflash] expert lr multiplier {self.specialist_lr_multiplier}: "
                    f"{len(specialist_parameters)} tensors"
                )

        if bool(getattr(self.args, "dflash_freeze_non_specialist", False)):
            frozen = kept = 0
            for name, parameter in self.draft_model.named_parameters():
                if ".specialists." in name or ".extra_mlp." in name or (".token_router." in name and getattr(
                        self.args, "dflash_loss_objective", "") not in ("wta_experts", "wta_experts_random")):
                    kept += 1
                else:
                    parameter.requires_grad = False
                    frozen += 1
            print(
                f"[dflash] freeze_non_specialist: {frozen} params frozen, "
                f"{kept} trainable (expert and router parameters)",
                flush=True,
            )
        if bool(getattr(self.args, "dflash2_train_selector_only", False)):
            # Path scorer / selector on a frozen drafter: only the three candidate_selector tensors learn.
            kept = 0
            for name, parameter in self.draft_model.named_parameters():
                parameter.requires_grad = "candidate_selector." in name
                kept += int(parameter.requires_grad)
            if kept == 0:
                raise ValueError("dflash2_train_selector_only needs a DFlash2 draft config")
        if getattr(self.args, "dflash_loss_objective", "") in ("wta_experts", "wta_experts_random") and parameter_groups:
            parameter_groups.pop("router", None)
        self.optimizer = BF16Optimizer(
            self.draft_model,
            lr=self.args.learning_rate,
            weight_decay=getattr(self.args, "weight_decay", 0.0),
            max_grad_norm=self.args.max_grad_norm,
            warmup_ratio=warmup_ratio,
            total_steps=total_steps,
            decay_style=decay_style if decay_style != "WSD" else "cosine",
            min_lr=getattr(self.args, "min_lr", 0.0),
            parameter_groups=parameter_groups,
        )

        if decay_style == "WSD" and total_steps:
            from torchspec.training.lr_scheduler import LRSchedulerWithWarmup

            wsd_ratio = getattr(self.args, "wsd_decay_ratio", 0.2)
            self.optimizer.scheduler = LRSchedulerWithWarmup(
                self.optimizer.optimizer,
                max_lr=self.args.learning_rate,
                total_steps=total_steps,
                warmup_steps=int(warmup_ratio * total_steps),
                decay_style="WSD",
                min_lr=getattr(self.args, "min_lr", 0.0),
                wsd_decay_steps=int(wsd_ratio * total_steps),
                wsd_decay_style=getattr(self.args, "wsd_decay_style", "cosine"),
            )

        self.lr_scheduler = self.optimizer.lr_scheduler

        checkpoint_payload = checkpoint.load(self)
        self._init_target_lm_head(target_model_path)

        if self.target_lm_head is None:
            raise ValueError(
                "target_lm_head is required but was None. Ensure _init_target_lm_head succeeded."
            )
        self.target_lm_head_weight = self.target_lm_head.lm_head.weight

        self.prof.on_init_end()

        checkpoint.finalize_load(self, checkpoint_payload)

        logger.info(f"[Rank {self.dp_rank}] DFlash model initialized with FSDP2")

        return 0

    # ------------------------------------------------------------------
    # Target LM head (same as Eagle3Trainer)
    # ------------------------------------------------------------------

    def _init_target_lm_head(self, target_model_path: str) -> None:
        from torchspec.models.target.target_utils import TargetLMHead

        if dist.get_rank() == 0:
            self.target_lm_head = TargetLMHead.from_pretrained(
                model_path=target_model_path,
                lm_head_key=getattr(self.args, "lm_head_key", "lm_head.weight"),
                norm_key=getattr(self.args, "norm_key", "model.norm.weight"),
                load_norm=self.target_kl,
                device="cuda",
                dtype=torch.bfloat16,
                trust_remote_code=getattr(self.args, "trust_remote_code", True),
            )
            logger.info(f"[Rank 0] TargetLMHead loaded from {target_model_path}")
        else:
            from transformers import AutoConfig

            config = AutoConfig.from_pretrained(
                target_model_path,
                trust_remote_code=getattr(self.args, "trust_remote_code", True),
            )
            self.target_lm_head = TargetLMHead(config)
            if self.target_kl:
                self.target_lm_head._init_norm_structure()
            self.target_lm_head.to(device="cuda", dtype=torch.bfloat16)
            self.target_lm_head.eval()
            self.target_lm_head.requires_grad_(False)

        dist.barrier()

        for param in self.target_lm_head.parameters():
            dist.broadcast(param.data, src=0)

        if self.target_kl:
            logger.info(f"[Rank {self.dp_rank}] target final norm for the KL loss: "
                        f"{type(self.target_lm_head.norm).__name__}")
        logger.info(f"[Rank {self.dp_rank}] TargetLMHead initialized and synced")

    # ------------------------------------------------------------------
    # Forward / backward
    # ------------------------------------------------------------------

    _FORBIDDEN_ORACLE_ROUTE_FIELDS = frozenset(
        {
            "domain",
            "domain_id",
            "expert_id",
            "oracle_expert_id",
            "oracle_route",
            "route_id",
        }
    )

    @classmethod
    def _find_forbidden_oracle_route_fields(
        cls, batch: dict, *, allow_domain_id: bool = False
    ) -> list:
        return sorted(
            key
            for key in batch
            if str(key).lower() in cls._FORBIDDEN_ORACLE_ROUTE_FIELDS
            and not (allow_domain_id and str(key).lower() == "domain_id")
        )

    def _prepare_eval_model_batch(
        self, batch: dict
    ) -> Tuple[dict, Optional[torch.Tensor]]:
        domain_ids = batch.get("domain_id")
        if not self.domain_anchored_token_moe:
            return batch, domain_ids

        leaked = self._find_forbidden_oracle_route_fields(
            batch, allow_domain_id=True
        )
        if leaked:
            raise ValueError(
                "domain_anchored_token_moe evaluation received forbidden oracle route "
                f"fields: {leaked}"
            )

        model_batch = {
            key: value
            for key, value in batch.items()
            if str(key).lower() != "domain_id"
        }
        return model_batch, domain_ids

    def _split_hidden_states(
        self,
        hidden_states: torch.Tensor,
        last_hidden_states: Optional[torch.Tensor] = None,
    ) -> List[torch.Tensor]:
        """Split concatenated hidden states [B, seq_len, num_layers*D] into per-layer list.

        The target model concatenates hidden states from `num_target_layers` layers
        along the last dimension. We split them back into a list of [B, seq_len, D] tensors.
        """
        if self.feature_layer_ids:
            if self.target_hidden_size is None or self.final_hidden_layer_id is None:
                raise ValueError("DFlash online feature plan was not initialized")
            return assemble_dflash_feature_states(
                hidden_states,
                last_hidden_states,
                capture_layer_ids=self.capture_layer_ids,
                feature_layer_ids=self.feature_layer_ids,
                final_hidden_layer_id=self.final_hidden_layer_id,
                target_hidden_size=self.target_hidden_size,
            )

        total_dim = hidden_states.shape[-1]
        if total_dim % self.num_target_layers != 0:
            raise ValueError(
                "DFlash hidden-state width is not divisible by num_target_layers: "
                f"width={total_dim}, num_target_layers={self.num_target_layers}"
            )
        per_layer_dim = total_dim // self.num_target_layers
        return list(hidden_states.split(per_layer_dim, dim=-1))

    def _forward(
        self, batch: dict, *, router_microbatch_index: int = 0
    ) -> DFlashForwardOutput:
        device = torch.device("cuda")
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        hidden_states = batch["hidden_states"].to(device, non_blocking=True)
        last_hidden_states = batch.get("last_hidden_states")
        if last_hidden_states is not None:
            last_hidden_states = last_hidden_states.to(device, non_blocking=True)

        loss_mask = batch["loss_mask"]
        if loss_mask.dim() == 3:
            loss_mask = loss_mask.squeeze(-1)
        loss_mask = loss_mask.to(device, non_blocking=True)
        attention_mask = batch["attention_mask"]
        if attention_mask.dim() == 3:
            attention_mask = attention_mask.squeeze(-1)
        attention_mask = attention_mask.to(device, non_blocking=True)

        hidden_states_list = self._split_hidden_states(
            hidden_states,
            last_hidden_states,
        )
        del hidden_states
        target_hidden = None
        if self.target_kl:
            if last_hidden_states is None:
                raise ValueError("dflash_target_kl needs last_hidden_states (inference.store_last_hidden_states=true)")
            with torch.no_grad():
                target_hidden = self.target_lm_head.norm(last_hidden_states)

        if self.domain_anchored_token_moe:
            leaked = self._find_forbidden_oracle_route_fields(batch)
            if leaked:
                raise ValueError(
                    "domain_anchored_token_moe dispatch received forbidden oracle route "
                    f"fields: {leaked}"
                )

        domain_ids = None
        oracle_routing = bool(
            getattr(getattr(self.draft_model, "config", None), "specialist_domain_oracle", False)
        )
        if self.num_domains > 1 or oracle_routing:
            domain_ids = batch.get("domain_id")
            if domain_ids is None:
                raise ValueError(
                    "num_domains>1 requires a per-sample 'domain_id' in each batch."
                )
            domain_ids = domain_ids.to(device, non_blocking=True).view(-1)
            self.draft_model.set_domain_ids(domain_ids)

        if self.domain_anchored_token_moe:
            is_training = bool(self.draft_model.training)
            router_optimizer_update = (
                self.global_step + 1 if is_training else self.global_step
            )
            conditional_alpha = conditional_alpha_for_update(
                router_optimizer_update,
                request_only_end=self.request_prior_only_end,
                ramp_end=self.token_residual_ramp_end,
            )
            router_mode = "hard_ste" if is_training else "hard_eval"
        else:
            router_optimizer_update = self.global_step
            conditional_alpha = 0.0
            router_mode = router_mode_for_step(
                training=self.model.training,
                optimizer_step=self.global_step,
                phase_a_steps=self.router_phase_a_steps,
            )
        outputs = self.model(
            input_ids=input_ids,
            hidden_states_list=hidden_states_list,
            loss_mask=loss_mask,
            attention_mask=attention_mask,
            lm_head_weight=self.target_lm_head_weight,
            return_per_sample_loss=(domain_ids is not None),
            router_mode=router_mode,
            router_calibration_fraction=self.router_calibration_fraction,
            conditional_alpha=conditional_alpha,
            router_base_seed=int(getattr(self.args, "seed", 42)),
            router_optimizer_update=router_optimizer_update,
            router_microbatch_index=router_microbatch_index,
            router_dp_rank=self.dp_rank,
            target_hidden=target_hidden,
        )

        if domain_ids is not None and self.num_domains > 1:
            self._accumulate_domain_loss(outputs.per_sample_loss, domain_ids)
        return outputs

    def checkpoint_data_state(self) -> Optional[dict]:
        """Return the exact online replay cursor when strict mode is enabled.

        """

        if not getattr(self.args, "strict_online_replay", False):
            return None
        return {
            "version": 1,
            "mode": "strict_online_replay",
            "completed_optimizer_steps": int(self.global_step),
            "global_batch_size": int(self.args.global_batch_size),
            "dataset_fingerprint": self.args.dataset_fingerprint,
            "train_data_path": self.args.train_data_path,
            "target_model_path": self.args.target_model_path,
            "chat_template": self.args.chat_template,
            "prompt_key": self.args.prompt_key,
            "defer_tokenization": bool(self.args.defer_tokenization),
            "last_turn_loss_only": self.args.last_turn_loss_only,
            "min_loss_tokens": int(self.args.min_loss_tokens),
            "seed": int(self.args.seed),
            "shuffle_dataset": bool(self.args.shuffle_dataset),
            "max_seq_length": int(self.args.max_seq_length),
            "resume_contract_fingerprint": getattr(
                self.args, "resume_contract_fingerprint", None
            ),
        }

    def restore_checkpoint_data_state(self, state: dict) -> None:

        if not getattr(self.args, "strict_online_replay", False):
            raise RuntimeError(
                "checkpoint contains a strict online cursor but "
                "training.strict_online_replay is disabled"
            )
        expected = {
            "version": 1,
            "mode": "strict_online_replay",
            "global_batch_size": int(self.args.global_batch_size),
            "dataset_fingerprint": self.args.dataset_fingerprint,
            "train_data_path": self.args.train_data_path,
            "target_model_path": self.args.target_model_path,
            "chat_template": self.args.chat_template,
            "prompt_key": self.args.prompt_key,
            "defer_tokenization": bool(self.args.defer_tokenization),
            "last_turn_loss_only": self.args.last_turn_loss_only,
            "min_loss_tokens": int(self.args.min_loss_tokens),
            "seed": int(self.args.seed),
            "shuffle_dataset": bool(self.args.shuffle_dataset),
            "max_seq_length": int(self.args.max_seq_length),
            "resume_contract_fingerprint": getattr(
                self.args, "resume_contract_fingerprint", None
            ),
        }
        mismatches = {
            key: (state.get(key), value)
            for key, value in expected.items()
            if state.get(key) != value
        }
        if mismatches:
            raise RuntimeError(
                "strict online replay checkpoint/config mismatch: "
                + ", ".join(
                    f"{key}=saved:{saved!r}/current:{current!r}"
                    for key, (saved, current) in mismatches.items()
                )
            )
        completed = state.get("completed_optimizer_steps")
        if not isinstance(completed, int) or completed < 0:
            raise RuntimeError(
                "strict online replay checkpoint has an invalid "
                f"completed_optimizer_steps={completed!r}"
            )
        self.global_step = completed

    def save_draft_model_for_serving(self, output_dir: str) -> None:
        """Save one portable DFlash checkpoint beside the distributed checkpoint.

        """

        os.makedirs(output_dir, exist_ok=True)
        state_dict = get_model_state_dict(
            self.draft_model,
            options=StateDictOptions(full_state_dict=True, cpu_offload=True),
        )

        if self.dp_rank == 0:
            exported = export_dflash_state_dict_for_sglang(
                state_dict,
                self.draft_model.config,
            )
            self.draft_model.config.save_pretrained(output_dir)
            save_file(exported, os.path.join(output_dir, "model.safetensors"))
            manifest = {
                "format": "dflash-hf-sglang",
                "token_moe": bool(self.token_moe),
                "domain_anchored_token_moe": bool(self.domain_anchored_token_moe),
                "num_experts": int(getattr(self.draft_model.config, "num_experts", 1) or 1),
                "num_hidden_layers": int(self.draft_model.config.num_hidden_layers),
                "router_top_k": int(getattr(self.draft_model.config, "router_top_k", 1) or 1),
                "router_semantics": (
                    (
                        "external-prior-plus-token-residual-hard-top1"
                        if self.domain_anchored_token_moe
                        else "per-token-per-layer-hard-top1"
                    )
                    if self.token_moe
                    else "dense-shared-mlp"
                ),
                "requires_external_request_router": bool(self.domain_anchored_token_moe),
                "request_router_manifest_sha256": (
                    getattr(self.args, "dflash_request_router_manifest_sha256", None)
                    if self.domain_anchored_token_moe
                    else None
                ),
                "trainer_global_step": int(self.global_step),
                "request_router_checkpoint_sha256": (
                    getattr(self.args, "dflash_request_router_checkpoint_sha256", None)
                    if self.domain_anchored_token_moe
                    else None
                ),
                "tensor_count": len(exported),
                "tensor_schema_sha256": _export_schema_sha256(exported),
                "distributed_checkpoint_is_resume_authority": True,
            }
            with open(
                os.path.join(output_dir, "export_manifest.json"),
                "w",
                encoding="utf-8",
            ) as handle:
                json.dump(manifest, handle, indent=2, sort_keys=True)
                handle.write("\n")
            logger.info(f"[Rank {self.dp_rank}] Saved portable DFlash export to {output_dir}")

        if dist.is_initialized():
            dist.barrier()

    def _accumulate_domain_loss(
        self, per_sample_loss: torch.Tensor, domain_ids: torch.Tensor
    ) -> None:
        if not hasattr(self, "_domain_loss_sum"):
            self._domain_loss_sum = [0.0] * self.num_domains
            self._domain_loss_count = [0] * self.num_domains
        for loss_val, d in zip(per_sample_loss.tolist(), domain_ids.tolist()):
            self._domain_loss_sum[int(d)] += float(loss_val)
            self._domain_loss_count[int(d)] += 1

    def _normalize_accumulated_gradients(
        self,
        local_denominator: torch.Tensor,
        accumulation_steps: int,
    ) -> torch.Tensor:
        """Rescale accumulated gradients into a globally token-pooled mean.

        Backward ran on raw loss numerators, so gradients currently carry
        ``sum(numerator) / accumulation_steps``, and FSDP additionally *means*
        them over the shard group — hence the ``world_size * accumulation_steps``
        factor over the pooled denominator.

        The empty-window case goes through ``torch.where`` rather than a Python
        branch: a fully masked accumulation window is legal here (see the
        all-zero ``loss_mask`` fallback in ``DFlashModel``) and must not cost a
        device-to-host sync on every optimizer step.
        """
        denominator = local_denominator.detach().clone()
        group = getattr(self, "dp_group", None)
        world_size = 1
        if dist.is_available() and dist.is_initialized():
            world_size = dist.get_world_size(group=group)
            if world_size > 1:
                dist.all_reduce(denominator, op=dist.ReduceOp.SUM, group=group)

        scale = torch.where(
            denominator > 0,
            (world_size * accumulation_steps) / denominator.clamp(min=1e-6),
            torch.zeros_like(denominator),
        )
        with torch.no_grad():
            for parameter in self.optimizer.model_params:
                if parameter.grad is not None:
                    parameter.grad.mul_(scale)
        return denominator

    def _reduce_loss_components(self, all_step_metrics: list[dict], prefix: str) -> dict:
        """Reduce extra loss components into ``{prefix}{key}`` token-pooled means.

        Components arrive as ``(numerator, denominator)`` pairs and are pooled the
        same way the optimized objective is: sum both sides over the accumulation
        window and the data-parallel group, then divide once. Averaging pre-divided
        per-micro-batch means instead would weight a sparsely supervised
        micro-batch the same as a dense one, so the component curves could diverge
        from the loss actually being optimized.

        All keys share one all-reduce and one host sync.
        """
        keys: list[str] = []
        totals: list[torch.Tensor] = []
        for key in self._extra_loss_component_keys:
            pairs = [m[key] for m in all_step_metrics if key in m]
            if not pairs:
                continue
            keys.append(key)
            totals.append(
                torch.stack(
                    [
                        torch.stack(
                            (
                                numerator.detach().float().reshape(()),
                                denominator.detach().float().reshape(()),
                            )
                        )
                        for numerator, denominator in pairs
                    ]
                ).sum(dim=0)
            )
        if not keys:
            return {}

        packed = torch.stack(totals)
        if dist.is_initialized() and dist.get_world_size() > 1:
            dist.all_reduce(packed, op=dist.ReduceOp.SUM)
        pooled = (packed[:, 0] / packed[:, 1].clamp(min=1e-6)).tolist()
        return {f"{prefix}{key}": value for key, value in zip(keys, pooled, strict=True)}

    def _backward(self, loss: torch.Tensor, accumulation_steps: int = 1) -> torch.Tensor:
        scaled_loss = loss / accumulation_steps
        scaled_loss.backward()
        return loss

    # ------------------------------------------------------------------
    # Eval (no-grad forward on CPU-cached data) — mirrors Eagle3Trainer
    # ------------------------------------------------------------------

    def eval_forward(self, batch: dict) -> dict:
        """Single forward pass without backward.

        """
        model_batch, domain_id = self._prepare_eval_model_batch(batch)
        if domain_id is not None and bool(
            getattr(getattr(self.draft_model, "config", None), "specialist_domain_oracle", False)
        ):
            self.draft_model.set_domain_ids(
                domain_id.to(torch.cuda.current_device(), non_blocking=True).view(-1)
            )
        with torch.no_grad():
            outputs = self._forward(model_batch)
        block_count = outputs.count_per_position[1].detach()
        return {
            "loss_pp": outputs.loss_per_position.detach(),
            "acc_pp": outputs.acc_per_position.detach(),
            "count_pp": outputs.count_per_position.detach(),
            "accepted_draft_tokens_sum": outputs.accept_length.detach() * block_count,
            "accepted_draft_tokens_count": block_count,
            "prompt_count": torch.tensor(
                batch["input_ids"].shape[0],
                device=block_count.device,
                dtype=block_count.dtype,
            ),
            "domain_id": domain_id.detach() if isinstance(domain_id, torch.Tensor) else domain_id,
            **outputs.loss_components,
        }

    _EXPECTED_DOMAIN_ORDER = (
        "code",
        "creative_writing",
        "factual_qa",
        "general",
        "math",
    )

    def _eval_domain_names(self) -> tuple[str, ...]:
        domain_map = getattr(self.args, "domain_map", None)
        if domain_map is None:
            return ()
        if not isinstance(domain_map, dict):
            try:
                domain_map = dict(domain_map)
            except (TypeError, ValueError) as exc:
                raise ValueError("eval domain_map must be a mapping of name to integer id") from exc
        if len(domain_map) != 5:
            raise ValueError(f"eval domain_map must contain exactly five domains, got {domain_map}")

        names_by_id: dict[int, str] = {}
        for name, domain_id in domain_map.items():
            if not isinstance(name, str) or re.fullmatch(r"[A-Za-z0-9_.-]+", name) is None:
                raise ValueError(f"invalid eval domain name {name!r}")
            if isinstance(domain_id, bool) or not isinstance(domain_id, Integral):
                raise ValueError(f"eval domain id for {name!r} must be an integer, got {domain_id!r}")
            domain_id = int(domain_id)
            if domain_id in names_by_id:
                raise ValueError(f"duplicate eval domain id {domain_id} in domain_map")
            names_by_id[domain_id] = name
        if set(names_by_id) != set(range(5)):
            raise ValueError(
                "eval domain_map ids must be exactly [0, 1, 2, 3, 4], "
                f"got {sorted(names_by_id)}"
            )
        actual_order = tuple(names_by_id[idx] for idx in range(5))
        if self.domain_anchored_token_moe and actual_order != self._EXPECTED_DOMAIN_ORDER:
            raise ValueError(
                "domain_anchored_token_moe eval domain order must be exactly "
                f"{self._EXPECTED_DOMAIN_ORDER}, got {actual_order}"
            )

        eval_mbs = getattr(self.args, "eval_micro_batch_size", None) or getattr(
            self.args, "micro_batch_size", 1
        )
        if eval_mbs != 1:
            raise ValueError(
                "five-domain eval requires eval_micro_batch_size=1 so every "
                "forward metric has one unambiguous domain_id"
            )
        return actual_order

    def _eval_metric_device(self, all_step_metrics: list[dict]) -> torch.device:
        for metric in all_step_metrics:
            value = metric.get("loss_pp")
            if isinstance(value, torch.Tensor):
                return value.device
        if getattr(self, "model", None) is not None:
            try:
                return next(self.model.parameters()).device
            except StopIteration:
                pass
        return torch.device("cuda", torch.cuda.current_device())

    def _reduce_position_metrics(
        self,
        all_step_metrics: list[dict],
        *,
        loss_key: str,
        acc_key: str,
        count_key: str,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        loss_sum_pp = torch.stack([m[loss_key] * m[count_key] for m in all_step_metrics]).sum(dim=0)
        correct_sum_pp = torch.stack([m[acc_key] * m[count_key] for m in all_step_metrics]).sum(
            dim=0
        )
        count_pp = torch.stack([m[count_key] for m in all_step_metrics]).sum(dim=0)

        dist.all_reduce(loss_sum_pp, op=dist.ReduceOp.SUM)
        dist.all_reduce(correct_sum_pp, op=dist.ReduceOp.SUM)
        dist.all_reduce(count_pp, op=dist.ReduceOp.SUM)

        safe_count_pp = count_pp.clamp(min=1.0)
        avg_loss_pp = loss_sum_pp / safe_count_pp
        avg_acc_pp = correct_sum_pp / safe_count_pp
        return avg_loss_pp, avg_acc_pp, count_pp

    def _compute_scalar_metrics(
        self,
        pred_loss_pp: torch.Tensor,
        pred_acc_pp: torch.Tensor,
        pred_count_pp: torch.Tensor,
    ) -> Tuple[float, float]:
        safe_total_count = pred_count_pp.sum().clamp(min=1.0)
        avg_acc = ((pred_acc_pp * pred_count_pp).sum() / safe_total_count).item()

        gamma = self.loss_decay_gamma
        if gamma is not None and gamma > 0:
            k = torch.arange(pred_loss_pp.shape[0], device=pred_loss_pp.device)
            weights = torch.exp(-k.float() / gamma)
        else:
            weights = torch.ones_like(pred_loss_pp)

        weighted_counts = pred_count_pp * weights
        safe_weighted_count = weighted_counts.sum().clamp(min=1.0)
        avg_loss = ((pred_loss_pp * weighted_counts).sum() / safe_weighted_count).item()
        return avg_loss, avg_acc

    def eval_from_cache(self) -> dict:
        """Run forward-only eval over all CPU-cached eval samples.

        Samples are stored individually (no padding). Re-collate into batches
        of ``eval_micro_batch_size`` (or ``micro_batch_size``) so the eval
        forward batch size is independent of cache generation throughput.
        """
        eval_mbs = getattr(self.args, "eval_micro_batch_size", None) or getattr(
            self.args, "micro_batch_size", 1
        )
        self._eval_domain_names()

        eval_seed = getattr(self.args, "eval_seed", None)
        if eval_seed is None:
            eval_seed = getattr(self.args, "seed", 0)
        eval_seed = int(eval_seed) + int(self.cache_rank)
        current_cuda = torch.cuda.current_device()

        with torch.random.fork_rng(devices=[current_cuda]):
            torch.random.default_generator.manual_seed(eval_seed)
            torch.cuda.manual_seed(eval_seed)
            self.model.eval()
            try:
                all_metrics: list[dict] = []
                local_chunks = (len(self._eval_cache) + eval_mbs - 1) // eval_mbs
                max_chunks = local_chunks
                if dist.is_available() and dist.is_initialized():
                    counts = torch.tensor(
                        [local_chunks], device=torch.cuda.current_device()
                    )
                    dist.all_reduce(counts, op=dist.ReduceOp.MAX)
                    max_chunks = int(counts.item())
                if max_chunks > local_chunks and not self._eval_cache:
                    raise RuntimeError(
                        "eval-shard parity needs at least one cached eval "
                        "sample on every trainer rank"
                    )
                for j in range(max_chunks):
                    i = j * eval_mbs
                    real = i < len(self._eval_cache)
                    chunk = (
                        self._eval_cache[i : i + eval_mbs]
                        if real
                        else self._eval_cache[:eval_mbs]
                    )
                    batch = self._eval_collator(chunk)
                    gpu_batch = {
                        k: v.cuda() if isinstance(v, torch.Tensor) else v
                        for k, v in batch.items()
                    }
                    step_metrics = self.eval_forward(gpu_batch)
                    if real:
                        all_metrics.append(step_metrics)

                return self._aggregate_eval_metrics(all_metrics)
            finally:
                self.model.train()

    def _aggregate_eval_metrics(self, all_step_metrics: list[dict]) -> dict:
        domain_names = self._eval_domain_names()
        num_domains = len(domain_names)
        block_size = int(self.block_size)
        device = self._eval_metric_device(all_step_metrics)

        position_width = 3 * block_size
        scalar_offset = position_width
        domain_offset = scalar_offset + 4
        domain_width = 7
        packed = torch.zeros(
            domain_offset + num_domains * domain_width,
            device=device,
            dtype=torch.float64,
        )

        gamma = self.loss_decay_gamma
        if gamma is not None and gamma > 0:
            loss_weights = torch.exp(
                -torch.arange(block_size - 1, device=device, dtype=torch.float64) / gamma
            )
        else:
            loss_weights = torch.ones(block_size - 1, device=device, dtype=torch.float64)

        for step_metric in all_step_metrics:
            loss_pp = step_metric.get("loss_pp")
            acc_pp = step_metric.get("acc_pp")
            count_pp = step_metric.get("count_pp")
            accepted_draft_sum = step_metric.get("accepted_draft_tokens_sum")
            accepted_draft_count = step_metric.get("accepted_draft_tokens_count")
            prompt_count = step_metric.get("prompt_count")
            tensors = (
                loss_pp,
                acc_pp,
                count_pp,
                accepted_draft_sum,
                accepted_draft_count,
                prompt_count,
            )
            valid = all(isinstance(value, torch.Tensor) for value in tensors)
            valid = valid and all(
                tuple(value.shape) == (block_size,)
                for value in (loss_pp, acc_pp, count_pp)
            )
            valid = valid and all(
                value.numel() == 1
                for value in (
                    accepted_draft_sum,
                    accepted_draft_count,
                    prompt_count,
                )
            )
            if not valid:
                packed[scalar_offset + 3] += 1
                continue

            loss_pp = loss_pp.detach().to(device=device, dtype=torch.float64)
            acc_pp = acc_pp.detach().to(device=device, dtype=torch.float64)
            count_pp = count_pp.detach().to(device=device, dtype=torch.float64)
            accepted_draft_sum = (
                accepted_draft_sum.detach().to(device=device, dtype=torch.float64).reshape(())
            )
            accepted_draft_count = (
                accepted_draft_count.detach()
                .to(device=device, dtype=torch.float64)
                .reshape(())
            )
            prompt_count = (
                prompt_count.detach().to(device=device, dtype=torch.float64).reshape(())
            )
            finite = all(
                bool(torch.isfinite(value).all().item())
                for value in (
                    loss_pp,
                    acc_pp,
                    count_pp,
                    accepted_draft_sum,
                    accepted_draft_count,
                    prompt_count,
                )
            )
            finite = finite and bool((count_pp >= 0).all().item())
            finite = finite and bool((accepted_draft_count >= 0).item())
            finite = finite and bool((accepted_draft_sum >= 0).item())
            finite = finite and bool(
                (
                    accepted_draft_sum
                    <= accepted_draft_count * (block_size - 1)
                ).item()
            )
            finite = finite and bool((prompt_count > 0).item())
            if not finite:
                packed[scalar_offset + 3] += 1
                continue

            packed[:block_size] += loss_pp * count_pp
            packed[block_size : 2 * block_size] += acc_pp * count_pp
            packed[2 * block_size : 3 * block_size] += count_pp
            packed[scalar_offset] += accepted_draft_sum
            packed[scalar_offset + 1] += accepted_draft_count
            packed[scalar_offset + 2] += prompt_count

            if not domain_names:
                continue

            raw_domain_id = step_metric.get("domain_id")
            if not isinstance(raw_domain_id, torch.Tensor) or raw_domain_id.numel() != 1:
                packed[scalar_offset + 3] += prompt_count
                continue
            raw_domain_value = raw_domain_id.detach().reshape(()).item()
            domain_id = int(raw_domain_value)
            if raw_domain_value != domain_id or not 0 <= domain_id < num_domains:
                packed[scalar_offset + 3] += prompt_count
                continue
            if prompt_count.item() != 1:
                packed[scalar_offset + 3] += prompt_count
                continue

            pred_count = count_pp[1:]
            domain_loss_sum = (loss_pp[1:] * pred_count * loss_weights).sum()
            domain_loss_count = (pred_count * loss_weights).sum()
            domain_correct_sum = (acc_pp[1:] * pred_count).sum()
            domain_token_count = pred_count.sum()
            offset = domain_offset + domain_id * domain_width
            packed[offset : offset + domain_width] += torch.stack(
                (
                    accepted_draft_sum,
                    accepted_draft_count,
                    domain_loss_sum,
                    domain_loss_count,
                    domain_correct_sum,
                    domain_token_count,
                    prompt_count,
                )
            )

        dist.all_reduce(packed, op=dist.ReduceOp.SUM)

        invalid_count = packed[scalar_offset + 3].item()
        if invalid_count != 0:
            raise RuntimeError(
                f"eval aggregation received {invalid_count:g} malformed or invalid-domain records"
            )

        loss_sum_pp = packed[:block_size]
        correct_sum_pp = packed[block_size : 2 * block_size]
        count_pp = packed[2 * block_size : 3 * block_size]
        avg_loss_pp = torch.where(count_pp > 0, loss_sum_pp / count_pp, 0.0)
        avg_acc_pp = torch.where(count_pp > 0, correct_sum_pp / count_pp, 0.0)

        pred_count_pp = count_pp[1:]
        weighted_count = (pred_count_pp * loss_weights).sum()
        token_count = pred_count_pp.sum()
        accepted_draft_count = packed[scalar_offset + 1]
        prompt_count = packed[scalar_offset + 2]
        denominators = {
            "weighted loss": weighted_count,
            "token": token_count,
            "accepted-draft block": accepted_draft_count,
            "prompt": prompt_count,
        }
        zero_denominators = [
            name for name, value in denominators.items() if value.item() <= 0
        ]
        if zero_denominators:
            raise RuntimeError(
                "eval aggregation has zero final denominator(s): "
                + ", ".join(zero_denominators)
            )

        weighted_avg_loss = (
            (loss_sum_pp[1:] * loss_weights).sum() / weighted_count
        ).item()
        avg_acc = (correct_sum_pp[1:].sum() / token_count).item()
        accepted_draft_tokens = (
            packed[scalar_offset] / accepted_draft_count
        ).item()
        accept_length = accepted_draft_tokens + 1.0

        metrics: dict = {
            "eval/avg_loss": weighted_avg_loss,
            "eval/avg_acc": avg_acc,
            "eval/accept_length": accept_length,
            "eval/accepted_draft_tokens": accepted_draft_tokens,
            "eval/prompt_count": int(round(prompt_count.item())),
            "eval/block_count": int(round(accepted_draft_count.item())),
        }
        for i in range(block_size - 1):
            metrics[f"eval/ploss_{i}"] = avg_loss_pp[i + 1].item()
            metrics[f"eval/acc_{i}"] = avg_acc_pp[i + 1].item()

        if domain_names:
            domain_accept_lengths = []
            domain_accepted_draft_tokens = []
            domain_losses = []
            domain_accs = []
            for domain_id, name in enumerate(domain_names):
                offset = domain_offset + domain_id * domain_width
                (
                    domain_accepted_draft_sum,
                    domain_block_count,
                    domain_loss_sum,
                    domain_loss_count,
                    domain_correct_sum,
                    domain_token_count,
                    domain_prompt_count,
                ) = packed[offset : offset + domain_width]
                domain_denominators = {
                    "block": domain_block_count,
                    "loss": domain_loss_count,
                    "token": domain_token_count,
                    "prompt": domain_prompt_count,
                }
                missing = [
                    key for key, value in domain_denominators.items() if value.item() <= 0
                ]
                if missing:
                    raise RuntimeError(
                        f"eval domain {name!r} is missing or has zero denominator(s): "
                        + ", ".join(missing)
                    )

                domain_accepted_draft = (
                    domain_accepted_draft_sum / domain_block_count
                ).item()
                domain_accept_length = domain_accepted_draft + 1.0
                domain_loss = (domain_loss_sum / domain_loss_count).item()
                domain_acc = (domain_correct_sum / domain_token_count).item()
                prefix = f"eval/domain/{name}"
                metrics[f"{prefix}/accept_length"] = domain_accept_length
                metrics[f"{prefix}/accepted_draft_tokens"] = domain_accepted_draft
                metrics[f"{prefix}/avg_loss"] = domain_loss
                metrics[f"{prefix}/avg_acc"] = domain_acc
                metrics[f"{prefix}/prompt_count"] = int(round(domain_prompt_count.item()))
                metrics[f"{prefix}/block_count"] = int(round(domain_block_count.item()))
                domain_accept_lengths.append(domain_accept_length)
                domain_accepted_draft_tokens.append(domain_accepted_draft)
                domain_losses.append(domain_loss)
                domain_accs.append(domain_acc)

            metrics["eval/macro5/accept_length"] = sum(domain_accept_lengths) / 5
            metrics["eval/macro5/accepted_draft_tokens"] = (
                sum(domain_accepted_draft_tokens) / 5
            )
            metrics["eval/macro5/avg_loss"] = sum(domain_losses) / 5
            metrics["eval/macro5/avg_acc"] = sum(domain_accs) / 5

        if dist.get_rank() == 0:
            macro = metrics.get("eval/macro5/accept_length")
            macro_suffix = f", macro5_al={macro:.2f}" if macro is not None else ""
            logger.info(
                f"eval: loss={weighted_avg_loss:.4f}, acc={avg_acc:.4f}, "
                f"accept_length={accept_length:.2f}{macro_suffix}"
            )

        metrics.update(self._reduce_loss_components(all_step_metrics, "eval/"))
        return metrics

    # ------------------------------------------------------------------
    # Subclass contract implementations
    # ------------------------------------------------------------------

    def _train_step(
        self,
        batch: dict,
        accumulation_steps: int,
        step: int,
        batch_idx: int,
        num_batches: int,
    ) -> dict:
        milestones = sorted(
            int(value) for value in getattr(self.args, "checkpoint_milestone_steps", [])
        )
        if (
            getattr(self.args, "strict_online_replay", False)
            and milestones
            and self.global_step == milestones[0]
            and batch_idx == 0
            and not getattr(self, "_post_split_fingerprint_written", False)
        ):
            evidence_path = checkpoint.write_post_split_batch_fingerprint(
                self,
                batch,
                split_step=milestones[0],
            )
            self._post_split_fingerprint_written = True
            logger.info(
                "[Rank %s] Wrote first post-milestone online batch fingerprint to %s",
                self.dp_rank,
                evidence_path,
            )

        evt_fwd_s = torch.cuda.Event(enable_timing=True)
        evt_fwd_e = torch.cuda.Event(enable_timing=True)
        evt_bwd_s = torch.cuda.Event(enable_timing=True)
        evt_bwd_e = torch.cuda.Event(enable_timing=True)

        evt_fwd_s.record()
        outputs = self._forward(batch, router_microbatch_index=batch_idx)
        evt_fwd_e.record()

        training_loss = outputs.loss
        router_aux = None
        router_semantic_kl = None
        if outputs.router_stats is not None:
            router_aux = distributed_router_aux_losses(
                valid_counts=outputs.router_stats.valid_counts,
                hard_counts=outputs.router_stats.hard_counts,
                probability_sums=outputs.router_stats.probability_sums,
                z_loss_sums=outputs.router_stats.z_loss_sums,
                process_group=self.dp_group,
                selected_probability_sums=(
                    outputs.router_stats.selected_probability_sums.detach()
                ),
                logit_squared_sums=outputs.router_stats.logit_squared_sums,
            )
            hard_mode = self.global_step >= self.router_phase_a_steps
            balance_weight = self.router_balance_weight if hard_mode else 0.0
            training_loss = (
                training_loss
                + balance_weight * router_aux.balance_loss
                + self.router_z_loss_weight * router_aux.z_loss
            )
            gate_penalty_active = self.router_gate_penalty_weight > 0.0 and hard_mode
            if gate_penalty_active:
                num_specialists = int(outputs.router_stats.probability_sums.shape[-1])
                chance = 1.0 / float(num_specialists)
                selected_sums = outputs.router_stats.selected_probability_sums
                observed = (
                    outputs.router_stats.valid_counts.sum().clamp(min=1).to(selected_sums.dtype)
                )
                gate_mean = (
                    (selected_sums.sum() / observed - chance) / (1.0 - chance)
                ).clamp(min=0.0)
                training_loss = training_loss + self.router_gate_penalty_weight * gate_mean
            if self.domain_anchored_token_moe:
                router_semantic_kl = outputs.router_stats.semantic_kl
                training_loss = (
                    training_loss
                    + self.router_semantic_kl_weight * router_semantic_kl
                )

        evt_bwd_s.record()
        if self._pool_loss_terms:
            if router_aux is not None:
                raise NotImplementedError("pooled loss terms do not support router losses")
            loss_numerator, loss_denominator = outputs.loss_terms
            if batch_idx == 0:
                self._accumulated_loss_denominator = loss_denominator.detach().clone()
            else:
                self._accumulated_loss_denominator.add_(loss_denominator.detach())
            self._backward(loss_numerator, accumulation_steps=accumulation_steps)
            if batch_idx == num_batches - 1:
                self._normalize_accumulated_gradients(
                    self._accumulated_loss_denominator, accumulation_steps
                )
            total_loss = outputs.loss
        else:
            total_loss = self._backward(training_loss, accumulation_steps=accumulation_steps)
        evt_bwd_e.record()

        metrics = {
            "loss": outputs.loss.detach(),
            "accuracy": outputs.accuracy.detach(),
            "loss_per_position": outputs.loss_per_position.detach(),
            "acc_per_position": outputs.acc_per_position.detach(),
            "count_per_position": outputs.count_per_position.detach(),
            "total_loss": total_loss.detach(),
            "_fwd_events": (evt_fwd_s, evt_fwd_e),
            "_bwd_events": (evt_bwd_s, evt_bwd_e),
            **outputs.loss_components,
        }
        if router_aux is not None:
            global_override_count = outputs.router_stats.override_count.detach().clone()
            global_request_hard_counts = (
                outputs.router_stats.request_hard_counts.detach().clone()
            )
            if global_request_hard_counts.numel() > 0:
                dist.all_reduce(
                    global_override_count,
                    op=dist.ReduceOp.SUM,
                    group=self.dp_group,
                )
                dist.all_reduce(
                    global_request_hard_counts,
                    op=dist.ReduceOp.SUM,
                    group=self.dp_group,
                )
            metrics.update(
                {
                    "router_balance_loss": router_aux.balance_loss.detach(),
                    "router_z_loss": router_aux.z_loss.detach(),
                    "router_valid_counts": router_aux.global_valid_counts.detach(),
                    "router_hard_counts": router_aux.global_hard_counts.detach(),
                    "router_selected_probability_sums": (
                        router_aux.global_selected_probability_sums.detach()
                    ),
                    "router_logit_squared_sums": router_aux.global_logit_squared_sums.detach(),
                    "router_override_count": global_override_count,
                    "request_router_hard_counts": global_request_hard_counts,
                }
            )
            if router_semantic_kl is not None:
                metrics["router_semantic_kl"] = router_semantic_kl.detach()
                metrics["router_semantic_request_count"] = (
                    outputs.router_stats.semantic_request_count.detach()
                )
        return metrics

    def _aggregate_metrics(
        self, all_step_metrics: list[dict], step: int, *, grad_norm: torch.Tensor = None
    ) -> dict:
        if not all_step_metrics:
            return {}

        avg_loss_pp, avg_acc_pp, count_pp = self._reduce_position_metrics(
            all_step_metrics,
            loss_key="loss_per_position",
            acc_key="acc_per_position",
            count_key="count_per_position",
        )

        # Skip index 0 (anchor slot, always zero); indices 1..B-1 are the
        # predicted tokens at 1..B-1 steps past the anchor. Re-index to 0..B-2
        # so the naming matches Eagle3 (acc_0 = first predicted token).
        pred_loss_pp = avg_loss_pp[1:]
        pred_acc_pp = avg_acc_pp[1:]
        pred_count_pp = count_pp[1:]

        # Simulated accepted length: acc_0 + acc_0*acc_1 + ... + prod(acc_0..acc_{B-2})
        # Models the expected number of consecutively accepted draft tokens.
        cumulative = 1.0
        simulated_acc_len = 0.0
        for i in range(pred_acc_pp.shape[0]):
            cumulative *= pred_acc_pp[i].item()
            simulated_acc_len += cumulative

        avg_loss, avg_acc = self._compute_scalar_metrics(pred_loss_pp, pred_acc_pp, pred_count_pp)

        metrics = {
            "train/avg_loss": avg_loss,
            "train/avg_acc": avg_acc,
            "train/simulated_acc_len": simulated_acc_len,
            "train/grad_norm": grad_norm.item() if grad_norm is not None else 0.0,
            "train/global_step": self.global_step,
            "train/lr": self.optimizer.get_learning_rate(),
            "train/step": step,
        }

        for i in range(pred_loss_pp.shape[0]):
            metrics[f"train/ploss_{i}"] = pred_loss_pp[i].item()
            metrics[f"train/acc_{i}"] = pred_acc_pp[i].item()

        router_steps = [m for m in all_step_metrics if "router_hard_counts" in m]
        if router_steps:
            if self.domain_anchored_token_moe:
                metrics["train/router_alpha"] = conditional_alpha_for_update(
                    self.global_step,
                    request_only_end=self.request_prior_only_end,
                    ramp_end=self.token_residual_ramp_end,
                )
                metrics["train/router_semantic_kl"] = torch.stack(
                    [m["router_semantic_kl"] for m in router_steps]
                ).mean().item()
            else:
                metrics["train/router_phase_id"] = (
                    0 if self.global_step <= self.router_phase_a_steps else 1
                )
            metrics["train/router_balance_loss"] = (
                torch.stack([m["router_balance_loss"] for m in router_steps]).mean().item()
            )
            metrics["train/router_z_loss"] = (
                torch.stack([m["router_z_loss"] for m in router_steps]).mean().item()
            )
            metrics["train/router_calibration_fraction"] = getattr(
                self, "router_calibration_fraction", 1.0
            )
            try:
                metrics["train/router_lr"] = self.optimizer.get_learning_rate("router")
            except (KeyError, TypeError):
                metrics["train/router_lr"] = self.optimizer.get_learning_rate()
            hard_counts = torch.stack([m["router_hard_counts"] for m in router_steps]).sum(0)
            valid_counts = torch.stack([m["router_valid_counts"] for m in router_steps]).sum(0)
            selected_probability_sums = torch.stack(
                [m["router_selected_probability_sums"] for m in router_steps]
            ).sum(0)
            logit_squared_sums = torch.stack(
                [m["router_logit_squared_sums"] for m in router_steps]
            ).sum(0)
            nonempty = valid_counts > 0
            fractions = hard_counts / valid_counts.clamp_min(1.0).unsqueeze(-1)
            num_experts = hard_counts.shape[-1]
            total_valid = valid_counts.sum()
            if total_valid > 0:
                metrics["train/router_selected_probability"] = (
                    selected_probability_sums.sum() / total_valid
                ).item()
                metrics["train/router_logit_rms"] = torch.sqrt(
                    logit_squared_sums.sum() / (total_valid * num_experts)
                ).item()
            else:
                metrics["train/router_selected_probability"] = 0.0
                metrics["train/router_logit_rms"] = 0.0
            if self.domain_anchored_token_moe:
                override_count = torch.stack(
                    [m["router_override_count"] for m in router_steps]
                ).sum()
                metrics["train/router_override_rate"] = (
                    override_count.float() / total_valid.clamp_min(1).float()
                ).item()
                request_counts = torch.stack(
                    [m["request_router_hard_counts"] for m in router_steps]
                ).sum(0)
                request_total = request_counts.sum().clamp_min(1.0)
                for expert_id in range(request_counts.numel()):
                    metrics[
                        f"train/request_router_expert{expert_id}_share"
                    ] = (request_counts[expert_id] / request_total).item()
            metrics["train/router_dead_experts"] = int(
                ((hard_counts == 0) & nonempty.unsqueeze(-1)).sum().item()
            )
            if nonempty.any():
                metrics["train/router_max_load_factor"] = (
                    num_experts * fractions[nonempty].max()
                ).item()
            else:
                metrics["train/router_max_load_factor"] = 0.0
            if num_experts > 1 and nonempty.any():
                entropy = -(fractions.clamp_min(1e-12) * fractions.clamp_min(1e-12).log()).sum(
                    dim=-1
                )
                entropy = entropy / torch.log(
                    torch.tensor(float(num_experts), device=entropy.device)
                )
                metrics["train/router_load_entropy"] = entropy[nonempty].mean().item()
            elif nonempty.any():
                metrics["train/router_load_entropy"] = 1.0
            else:
                metrics["train/router_load_entropy"] = 0.0
            for layer_id in range(hard_counts.shape[0]):
                if not nonempty[layer_id]:
                    continue
                metrics[f"train/router_l{layer_id}_selected_probability"] = (
                    selected_probability_sums[layer_id] / valid_counts[layer_id]
                ).item()
                metrics[f"train/router_l{layer_id}_logit_rms"] = torch.sqrt(
                    logit_squared_sums[layer_id] / (valid_counts[layer_id] * num_experts)
                ).item()
                for expert_id in range(num_experts):
                    metrics[f"train/router_l{layer_id}_expert{expert_id}_share"] = fractions[
                        layer_id, expert_id
                    ].item()

        if getattr(self, "num_domains", 1) > 1 and hasattr(self, "_domain_loss_sum"):
            stats = torch.tensor(
                self._domain_loss_sum + self._domain_loss_count,
                dtype=torch.float64,
                device="cuda",
            )
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
            sums = stats[: self.num_domains]
            counts = stats[self.num_domains :]
            for d in range(self.num_domains):
                if counts[d] > 0:
                    metrics[f"train/domain_loss_{d}"] = (sums[d] / counts[d]).item()
                    metrics[f"train/domain_count_{d}"] = int(counts[d].item())
            self._domain_loss_sum = [0.0] * self.num_domains
            self._domain_loss_count = [0] * self.num_domains

        # Sub-timing breakdown (forward vs backward)
        fwd_ms = sum(
            m["_fwd_events"][0].elapsed_time(m["_fwd_events"][1])
            for m in all_step_metrics
            if "_fwd_events" in m
        )
        bwd_ms = sum(
            m["_bwd_events"][0].elapsed_time(m["_bwd_events"][1])
            for m in all_step_metrics
            if "_bwd_events" in m
        )
        metrics["perf/forward_time"] = fwd_ms / 1000.0
        metrics["perf/backward_time"] = bwd_ms / 1000.0

        if dist.get_rank() == 0 and (step % 5 == 0 or step <= 5):
            logger.info(
                f"COMPUTE_BREAKDOWN step={step}: forward={fwd_ms:.1f}ms backward={bwd_ms:.1f}ms"
            )

        if dist.get_rank() == 0 and router_steps:
            router_metrics = {
                key: value for key, value in metrics.items() if key.startswith("train/router_")
            }
            logger.info(f"ROUTER_METRICS {json.dumps(router_metrics, sort_keys=True)}")

        if dist.get_rank() == 0:
            logger.debug(f"step {step}: {metrics}")

        metrics.update(self._reduce_loss_components(all_step_metrics, "train/"))
        return metrics
