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

"""DFlash draft model: block-diffusion drafter with dual-source KV injection.

Architecture overview:
  - W_proj projects concatenated multi-layer target hidden states into context features
  - Each decoder layer uses dual-source KV: context KV (from target) + draft KV (from draft)
  - Bidirectional attention within each block; no inter-block attention
  - Shared embedding and LM head from target model (frozen)
"""

import copy
import json
import os
from typing import List, NamedTuple, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import PretrainedConfig, PreTrainedModel

from torchspec.config.utils import resolve_rope_theta

from torchspec.models.draft.token_level_moe import (
    FP32TokenResidualRouter,
    FP32TokenRouter,
    shared_specialist_reference,
    RouterLocalSums,
    RouterMode,
    SharedConditionalRoute,
    build_shared_conditional_route,
    dispatch_shared_conditional_route,
    stateless_bernoulli_mask,
    token_exd_reference,
)


class DFlashConfig(PretrainedConfig):
    """Configuration for DFlash draft model."""

    model_type = "dflash"

    def __init__(
        self,
        hidden_size: int = 4096,
        intermediate_size: int = 14336,
        num_hidden_layers: int = 1,
        num_attention_heads: int = 32,
        num_key_value_heads: int = 8,
        head_dim: Optional[int] = None,
        vocab_size: int = 152064,
        rms_norm_eps: float = 1e-6,
        max_position_embeddings: int = 32768,
        rope_theta: float = 10000.0,
        num_target_layers: int = 5,
        target_hidden_size: int = 4096,
        target_num_hidden_layers: int = 36,
        target_layer_ids: Optional[List[int]] = None,
        fc_norm: bool = False,
        mask_token_id: int = 151669,
        tie_word_embeddings: bool = False,
        num_domains: int = 1,
        per_domain_context_proj: bool = False,
        per_domain_layer: bool = False,
        learned_router: bool = False,
        token_moe: bool = False,
        domain_anchored_token_moe: bool = False,
        num_experts: int = 1,
        router_top_k: int = 1,
        router_init_std: float = 0.02,
        domain_order: Optional[List[str]] = None,
        attention_backend: str = "flex_attention",
        token_moe_shared: bool = False,
        num_specialists: int = 4,
        specialist_rank: int = 512,
        specialist_init_std: float = 0.02,
        specialist_up_init_std: float = 0.0,
        router_reads_shared: bool = False,
        **kwargs,
    ):
        self.max_position_embeddings = max_position_embeddings
        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim if head_dim is not None else hidden_size // num_attention_heads
        self.vocab_size = vocab_size
        self.rms_norm_eps = rms_norm_eps
        self.max_position_embeddings = max_position_embeddings
        self.rope_theta = rope_theta
        self.num_target_layers = num_target_layers
        self.target_hidden_size = target_hidden_size
        self.target_num_hidden_layers = target_num_hidden_layers
        self.target_layer_ids = target_layer_ids
        self.fc_norm = bool(fc_norm)
        self.mask_token_id = mask_token_id
        self.token_moe_shared = bool(token_moe_shared)
        self.num_specialists = int(num_specialists)
        self.specialist_rank = int(specialist_rank)
        self.specialist_init_std = float(specialist_init_std)
        self.specialist_up_init_std = float(specialist_up_init_std)
        self.router_reads_shared = bool(router_reads_shared)
        self.num_domains = int(num_domains or 1)
        self.per_domain_context_proj = bool(per_domain_context_proj)
        self.per_domain_layer = bool(per_domain_layer)
        self.learned_router = bool(learned_router)
        self.token_moe = bool(token_moe)
        self.domain_anchored_token_moe = bool(domain_anchored_token_moe)
        self.num_experts = int(num_experts)
        self.router_top_k = int(router_top_k)
        self.router_init_std = float(router_init_std)
        self.domain_order = list(domain_order) if domain_order is not None else None
        self.attention_backend = str(attention_backend)

        if self.num_experts <= 0:
            raise ValueError(f"num_experts must be positive, got {self.num_experts}")
        if self.router_top_k != 1:
            raise ValueError(
                f"DFlash expert routing currently requires router_top_k=1, got {self.router_top_k}"
            )
        if self.router_init_std <= 0:
            raise ValueError(f"router_init_std must be positive, got {self.router_init_std}")
        if self.attention_backend not in {"flex_attention", "fa4"}:
            raise ValueError(
                "attention_backend must be 'flex_attention' or 'fa4', "
                f"got {self.attention_backend!r}"
            )
        if self.token_moe and (
            self.num_domains != 1
            or self.per_domain_context_proj
            or self.per_domain_layer
            or self.learned_router
        ):
            raise ValueError(
                "token_moe is incompatible with the per-domain fields; "
                "use num_domains=1 and disable per_domain_context_proj, per_domain_layer and learned_router"
            )
        if self.domain_anchored_token_moe and not self.token_moe:
            raise ValueError("domain_anchored_token_moe requires token_moe=true")
        if self.domain_anchored_token_moe and self.num_experts != 5:
            raise ValueError(
                "domain_anchored_token_moe requires "
                f"num_experts=5, got {self.num_experts}"
            )
        if self.domain_anchored_token_moe and self.domain_order != [
            "code",
            "creative_writing",
            "factual_qa",
            "general",
            "math",
        ]:
            raise ValueError(
                "domain_anchored_token_moe requires domain_order="
                "['code','creative_writing','factual_qa','general','math']"
            )


class DFlashRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


class DFlashRotaryEmbedding(nn.Module):
    def __init__(self, dim: int, max_position_embeddings: int = 32768, base: float = 10000.0):
        super().__init__()
        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base
        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2).float() / self.dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        # +20 buffer avoids cache rebuild if sequences slightly exceed the configured limit.
        self._set_cos_sin_cache(max_position_embeddings + 20, self.inv_freq.device, torch.float32)

    def _set_cos_sin_cache(self, seq_len: int, device: torch.device, dtype: torch.dtype):
        self.max_seq_len_cached = seq_len
        t = torch.arange(self.max_seq_len_cached, device=device, dtype=self.inv_freq.dtype)
        freqs = torch.einsum("i,j->ij", t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos()[None, None, :, :].to(dtype), persistent=False)
        self.register_buffer("sin_cached", emb.sin()[None, None, :, :].to(dtype), persistent=False)

    def forward(self, x: torch.Tensor, seq_len: int = None) -> Tuple[torch.Tensor, torch.Tensor]:
        if seq_len and seq_len > self.max_seq_len_cached:
            self._set_cos_sin_cache(seq_len=seq_len, device=x.device, dtype=x.dtype)
        return (
            self.cos_cached[:, :, :seq_len, ...].to(dtype=x.dtype),
            self.sin_cached[:, :, :seq_len, ...].to(dtype=x.dtype),
        )


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


# NOTE: Not called in DFlashAttention.forward() (RoPE is applied inline there),
# but kept as a standard utility matching SpecForge's apply_rotary_pos_emb.
def _apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    cos = cos.squeeze(1).squeeze(0)
    sin = sin.squeeze(1).squeeze(0)
    cos = cos[position_ids].unsqueeze(1)
    sin = sin[position_ids].unsqueeze(1)
    q_embed = (q * cos) + (_rotate_half(q) * sin)
    k_embed = (k * cos) + (_rotate_half(k) * sin)
    return q_embed, k_embed


def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return hidden_states
    batch, num_kv_heads, slen, head_dim = hidden_states.shape
    hidden_states = hidden_states[:, :, None, :, :].expand(
        batch, num_kv_heads, n_rep, slen, head_dim
    )
    return hidden_states.reshape(batch, num_kv_heads * n_rep, slen, head_dim)


class DFlashAttention(nn.Module):
    """Dual-source KV attention for DFlash.

    K/V come from two sources concatenated along the sequence dimension:
      1. Context KV: projected from target model's context features (via shared W_k/W_v)
      2. Draft KV: projected from draft model's own hidden states (via same W_k/W_v)

    Q comes only from the draft model's hidden states.
    """

    def __init__(self, config: PretrainedConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = getattr(config, "head_dim", self.hidden_size // self.num_heads)
        self.num_kv_heads = config.num_key_value_heads
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.max_position_embeddings = getattr(config, "max_position_embeddings", 32768)
        self.attention_backend = getattr(config, "attention_backend", "flex_attention")

        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)

        # Q-norm and K-norm (Qwen3 architecture requirement)
        self.q_norm = DFlashRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = DFlashRMSNorm(self.head_dim, eps=config.rms_norm_eps)

        self.rotary_emb = DFlashRotaryEmbedding(
            self.head_dim,
            max_position_embeddings=self.max_position_embeddings,
            base=resolve_rope_theta(config),
        )

    def forward(
        self,
        draft_hidden: torch.Tensor,
        context_hidden: torch.Tensor,
        draft_position_ids: torch.Tensor,
        context_position_ids: torch.Tensor,
        block_mask=None,
    ) -> torch.Tensor:
        """Forward pass with dual-source KV.

        Args:
            draft_hidden: [B, draft_len, D] — hidden states of draft tokens
            context_hidden: [B, ctx_len, D] — context features from target
            draft_position_ids: [B, draft_len] — position IDs for draft tokens
            context_position_ids: [B, ctx_len] — position IDs for context tokens
            block_mask: FlexAttention BlockMask for block-causal attention
        """
        bsz, draft_len, _ = draft_hidden.shape
        ctx_len = context_hidden.shape[1]

        # Q only from draft
        q = self.q_proj(draft_hidden)
        q = q.view(bsz, draft_len, self.num_heads, self.head_dim)
        q = self.q_norm(q).transpose(1, 2)  # [B, num_heads, draft_len, head_dim]

        # K/V from both context and draft (shared projections)
        k_ctx = self.k_proj(context_hidden)
        v_ctx = self.v_proj(context_hidden)
        k_draft = self.k_proj(draft_hidden)
        v_draft = self.v_proj(draft_hidden)

        # Concatenate K and V along sequence dimension BEFORE normalization
        # This matches SpecForge: concat → K-norm → RoPE
        k = torch.cat([k_ctx, k_draft], dim=1)  # [B, ctx+draft, kv_dim]
        v = torch.cat([v_ctx, v_draft], dim=1)

        total_len = ctx_len + draft_len
        k = k.view(bsz, total_len, self.num_kv_heads, self.head_dim)
        k = self.k_norm(k).transpose(1, 2)  # [B, num_kv_heads, ctx+draft, head_dim]
        v = v.view(bsz, total_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        # RoPE with concatenated position IDs (context + draft)
        full_position_ids = torch.cat([context_position_ids, draft_position_ids], dim=1)
        cos, sin = self.rotary_emb(q, seq_len=total_len)
        cos = cos.to(q.device)
        sin = sin.to(q.device)

        # Apply RoPE to Q (using draft positions only — last draft_len of full_position_ids)
        cos_q = cos.squeeze(1).squeeze(0)[draft_position_ids].unsqueeze(1)
        sin_q = sin.squeeze(1).squeeze(0)[draft_position_ids].unsqueeze(1)
        q = (q * cos_q) + (_rotate_half(q) * sin_q)

        # Apply RoPE to K (using full concatenated positions)
        cos_k = cos.squeeze(1).squeeze(0)[full_position_ids].unsqueeze(1)
        sin_k = sin.squeeze(1).squeeze(0)[full_position_ids].unsqueeze(1)
        k = (k * cos_k) + (_rotate_half(k) * sin_k)

        if block_mask is not None:
            from torchspec.models.ops.masked_flash_attention import DFlashAttentionMask

            attention_mask = (
                block_mask
                if isinstance(block_mask, DFlashAttentionMask)
                else DFlashAttentionMask(block_mask, None, None, ctx_len, 0)
            )
            if self.attention_backend == "flex_attention":
                from torchspec.models.ops.flex_attention import compile_friendly_flex_attention

                attn_output = compile_friendly_flex_attention(
                    query=q,
                    key=k,
                    value=v,
                    block_mask=attention_mask.block_mask,
                    enable_gqa=True,
                )
            elif self.attention_backend == "fa4":
                if attention_mask.anchor_positions is None:
                    raise ValueError(
                        "DFlash FA4 requires anchors and block validity in DFlashAttentionMask"
                    )
                from torchspec.models.ops.masked_flash_attention import (
                    dflash_masked_flash_attention,
                )

                attn_output = dflash_masked_flash_attention(q, k, v, attention_mask)
            else:
                raise ValueError(f"Unknown DFlash attention backend {self.attention_backend!r}")
        else:
            # Fallback: bidirectional attention (no mask) — expand KV for SDPA
            k = _repeat_kv(k, self.num_kv_groups)
            v = _repeat_kv(v, self.num_kv_groups)
            attn_output = F.scaled_dot_product_attention(q, k, v, is_causal=False, dropout_p=0.0)

        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(bsz, draft_len, self.num_heads * self.head_dim)
        return self.o_proj(attn_output)


class DFlashMLP(nn.Module):
    def __init__(self, config: PretrainedConfig, intermediate_size=None):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = int(intermediate_size or config.intermediate_size)
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DFlashLowRankSpecialist(nn.Module):
    """Low-rank correction B @ A (down then up projection) added to the shared MLP output.


    """

    def __init__(self, config: PretrainedConfig, rank: int):
        super().__init__()
        hidden_size = int(config.hidden_size)
        if rank <= 0 or rank > hidden_size:
            raise ValueError(f"specialist_rank must be in (0, {hidden_size}], got {rank}")
        self.hidden_size = hidden_size
        self.rank = int(rank)
        self.down = nn.Linear(hidden_size, self.rank, bias=False)
        self.up = nn.Linear(self.rank, hidden_size, bias=False)
        nn.init.normal_(self.down.weight, mean=0.0, std=float(
            getattr(config, "specialist_init_std", 0.02)
        ))
        up_std = float(getattr(config, "specialist_up_init_std", 0.0))
        if up_std > 0.0:
            nn.init.normal_(self.up.weight, mean=0.0, std=up_std)
        else:
            nn.init.zeros_(self.up.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(self.down(x))


class DFlashLayerOutput(NamedTuple):
    hidden_states: torch.Tensor
    router_sums: Optional[RouterLocalSums]
    shared_conditional_route: Optional[SharedConditionalRoute]


class DFlashDecoderLayer(nn.Module):
    # Subclasses (e.g. K3 MLA in DFlash2) swap the attention implementation only.
    attention_class = None
    """Single transformer decoder layer for DFlash draft model."""

    def __init__(self, config: PretrainedConfig):
        super().__init__()
        self.token_moe = bool(getattr(config, "token_moe", False))
        self.domain_anchored_token_moe = bool(
            getattr(config, "domain_anchored_token_moe", False)
        )
        self.num_experts = int(getattr(config, "num_experts", 1))
        self.num_domains = int(getattr(config, "num_domains", 1) or 1)
        self.per_domain_layer = self.num_domains > 1 and bool(
            getattr(config, "per_domain_layer", False)
        )
        eps = config.rms_norm_eps
        self.token_moe_shared = self.token_moe and bool(
            getattr(config, "token_moe_shared", False)
        )
        if self.token_moe_shared:
            self.self_attn = DFlashAttention(config)
            self.shared_expert = DFlashMLP(config)
            self.num_specialists = int(getattr(config, "num_specialists", 4))
            self.specialist_gate_mode = str(
                getattr(config, "specialist_gate_mode", "confidence")
            )
            self.specialist_top_k = int(getattr(config, "specialist_top_k", 1))
            self.specialist_top_k_tau = float(
                getattr(config, "specialist_top_k_tau", 0.9)
            )
            self.specialist_dispatch = str(
                getattr(config, "specialist_dispatch", "loop") or "loop"
            )
            self.specialist_domain_oracle = bool(getattr(config, "specialist_domain_oracle", False))
            self.depth_block_size = (
                int(getattr(config, "depth_block_size", 16) or 16)
                if bool(getattr(config, "depth_routing", False))
                else None
            )
            self.depth_bucket_edges = list(
                getattr(config, "depth_bucket_edges", None) or [2, 4, 6, 9]
            )
            self.specialists = nn.ModuleList(
                [
                    DFlashMLP(config, getattr(config, "specialist_intermediate_size", None))
                    if bool(getattr(config, "specialist_full_width", False))
                    else DFlashLowRankSpecialist(
                        config, int(getattr(config, "specialist_rank", 512))
                    )
                    for _ in range(self.num_specialists)
                ]
            )
            self.router_reads_shared = bool(getattr(config, "router_reads_shared", False))
            self.token_router = FP32TokenRouter(
                config.hidden_size,
                self.num_specialists,
                init_std=float(
                    getattr(config, "router_init_std", 0.02)
                ),
            )
            self.experts = None
            self.mlp = None
            self.input_layernorm = DFlashRMSNorm(config.hidden_size, eps=eps)
            self.post_attention_layernorm = DFlashRMSNorm(config.hidden_size, eps=eps)
        elif self.token_moe:
            self.self_attn = DFlashAttention(config)
            base_mlp = DFlashMLP(config)
            self.experts = nn.ModuleList(
                [base_mlp] + [copy.deepcopy(base_mlp) for _ in range(self.num_experts - 1)]
            )
            if not self.domain_anchored_token_moe:
                self.token_router = FP32TokenRouter(
                    config.hidden_size,
                    self.num_experts,
                    init_std=float(getattr(config, "router_init_std", 0.02)),
                )
            self.mlp = None
            self.input_layernorm = DFlashRMSNorm(config.hidden_size, eps=eps)
            self.post_attention_layernorm = DFlashRMSNorm(config.hidden_size, eps=eps)
        elif self.per_domain_layer:
            self.domain_self_attn = nn.ModuleList(
                [DFlashAttention(config) for _ in range(self.num_domains)]
            )
            self.domain_input_ln = nn.ModuleList(
                [DFlashRMSNorm(config.hidden_size, eps=eps) for _ in range(self.num_domains)]
            )
            self.domain_post_ln = nn.ModuleList(
                [DFlashRMSNorm(config.hidden_size, eps=eps) for _ in range(self.num_domains)]
            )
            self.domain_mlps = nn.ModuleList([DFlashMLP(config) for _ in range(self.num_domains)])
            self.self_attn = self.mlp = self.input_layernorm = self.post_attention_layernorm = None
        else:
            self.self_attn = (self.attention_class or DFlashAttention)(config)
            if self.num_domains > 1:
                self.domain_mlps = nn.ModuleList(
                    [DFlashMLP(config) for _ in range(self.num_domains)]
                )
                self.mlp = None
            else:
                self.mlp = DFlashMLP(config)
                # one extra always-on MLP next to the drafter's MLP, only with this key in the draft config
                extra = int(getattr(config, "extra_mlp_intermediate_size", 0) or 0)
                if extra > 0:
                    self.extra_mlp = DFlashMLP(config, extra)
            self.input_layernorm = DFlashRMSNorm(config.hidden_size, eps=eps)
            self.post_attention_layernorm = DFlashRMSNorm(config.hidden_size, eps=eps)

    def _domain_oracle_flat(self, domain_labels, dispatch_mask):
        if domain_labels is None:
            raise ValueError(
                "specialist_domain_oracle requires per-sample domain_labels; "
                "the batch carried none (check the dataset's domain field and the domain map)"
            )
        expanded = domain_labels.view(-1, 1).expand(dispatch_mask.shape).reshape(-1)
        flat_valid = dispatch_mask.reshape(-1).nonzero(as_tuple=True)[0]
        return expanded.index_select(0, flat_valid).long()

    def _routed_mlp(self, x: torch.Tensor, domain_labels: Optional[torch.Tensor]) -> torch.Tensor:
        """Run each sample through the MLP of its own domain, chosen by the given domain label.

        """
        if domain_labels is None:
            raise ValueError(
                "num_domains>1 requires domain ids via set_domain_ids() "
                "before forward."
            )
        labels = [int(d) for d in domain_labels.view(-1).tolist()]
        groups: dict = {}
        for b, d in enumerate(labels):
            groups.setdefault(d, []).append(b)
        if len(groups) == 1:
            (d,) = groups
            return self.domain_mlps[d](x)
        out = torch.empty_like(x)
        for d, idxs in groups.items():
            idx = torch.as_tensor(idxs, device=x.device, dtype=torch.long)
            out = out.index_copy(0, idx, self.domain_mlps[d](x.index_select(0, idx)))
        return out

    def forward(
        self,
        draft_hidden: torch.Tensor,
        context_hidden: torch.Tensor,
        draft_position_ids: torch.Tensor,
        context_position_ids: torch.Tensor,
        block_mask=None,
        domain_labels: Optional[torch.Tensor] = None,
        dispatch_mask: Optional[torch.Tensor] = None,
        router_mode: RouterMode = "hard_eval",
        router_calibration_fraction: float = 1.0,
        shared_conditional_route: Optional[SharedConditionalRoute] = None,
        conditional_training: bool = False,
        conditional_use_ste: bool = False,
        conditional_calibration_mask: Optional[torch.Tensor] = None,
        conditional_residual_router: Optional[nn.Module] = None,
        conditional_request_probabilities: Optional[torch.Tensor] = None,
        conditional_alpha: float = 0.0,
        conditional_semantic_mask: Optional[torch.Tensor] = None,
    ) -> DFlashLayerOutput:
        if self.per_domain_layer:
            if domain_labels is None:
                raise ValueError(
                    "per_domain_layer (num_domains>1) requires set_domain_ids() before forward."
                )
            labels = domain_labels.view(-1).tolist()
            if len(set(int(x) for x in labels)) != 1:
                raise NotImplementedError(
                    "per_domain_layer expects one domain per forward (all samples in the batch share one domain)."
                )
            d = int(labels[0])
            residual = draft_hidden
            h = self.domain_input_ln[d](draft_hidden)
            h = self.domain_self_attn[d](
                draft_hidden=h,
                context_hidden=context_hidden,
                draft_position_ids=draft_position_ids,
                context_position_ids=context_position_ids,
                block_mask=block_mask,
            )
            draft_hidden = residual + h
            residual = draft_hidden
            h = self.domain_post_ln[d](draft_hidden)
            return DFlashLayerOutput(
                hidden_states=residual + self.domain_mlps[d](h),
                router_sums=None,
                shared_conditional_route=None,
            )

        residual = draft_hidden
        draft_hidden = self.input_layernorm(draft_hidden)

        draft_hidden = self.self_attn(
            draft_hidden=draft_hidden,
            context_hidden=context_hidden,
            draft_position_ids=draft_position_ids,
            context_position_ids=context_position_ids,
            block_mask=block_mask,
        )
        draft_hidden = residual + draft_hidden

        residual = draft_hidden
        draft_hidden = self.post_attention_layernorm(draft_hidden)
        router_sums = None
        if self.token_moe:
            if dispatch_mask is None:
                raise ValueError("token_moe requires a [B, draft_len] dispatch_mask")
            if not 0.0 < router_calibration_fraction <= 1.0:
                raise ValueError(
                    "router_calibration_fraction must satisfy 0 < p <= 1, "
                    f"got {router_calibration_fraction}"
                )
            if self.domain_anchored_token_moe:
                if shared_conditional_route is None:
                    if (
                        conditional_residual_router is None
                        or conditional_request_probabilities is None
                    ):
                        raise ValueError(
                            "the first DFlash layer requires conditional_residual_router "
                            "and conditional_request_probabilities"
                        )
                    shared_conditional_route = build_shared_conditional_route(
                        hidden_states=draft_hidden,
                        dispatch_mask=dispatch_mask,
                        request_probabilities=conditional_request_probabilities,
                        residual_router=conditional_residual_router,
                        alpha=conditional_alpha,
                        semantic_mask=conditional_semantic_mask,
                    )
                draft_hidden = dispatch_shared_conditional_route(
                    hidden_states=draft_hidden,
                    dispatch_mask=dispatch_mask,
                    route=shared_conditional_route,
                    experts=self.experts,
                    training=conditional_training,
                    calibration_mask=conditional_calibration_mask,
                    inclusion_probability=router_calibration_fraction,
                    use_counterfactual_ste=conditional_use_ste,
                )
            elif self.token_moe_shared:
                routed = shared_specialist_reference(
                    hidden_states=draft_hidden,
                    dispatch_mask=dispatch_mask,
                    shared=self.shared_expert,
                    router=self.token_router,
                    specialists=self.specialists,
                    mode=router_mode,
                    router_reads_shared=self.router_reads_shared,
                    depth_block_size=getattr(self, "depth_block_size", None),
                    depth_bucket_edges=getattr(self, "depth_bucket_edges", None),
                    gate_mode=getattr(self, "specialist_gate_mode", "confidence"),
                    specialist_top_k=getattr(self, "specialist_top_k", 1),
                    specialist_top_k_tau=getattr(self, "specialist_top_k_tau", 0.9),
                    specialist_dispatch=getattr(self, "specialist_dispatch", "loop"),
                    domain_route_labels=(
                        self._domain_oracle_flat(domain_labels, dispatch_mask)
                        if getattr(self, "specialist_domain_oracle", False)
                        else None
                    ),
                )
                draft_hidden = routed.expert_branch
                router_sums = routed.local_sums
            else:
                calibration_mask = None
                if router_mode == "hard_ste" and router_calibration_fraction < 1.0:
                    calibration_mask = (
                        torch.rand(dispatch_mask.shape, device=dispatch_mask.device)
                        < router_calibration_fraction
                    )
                routed = token_exd_reference(
                    hidden_states=draft_hidden,
                    dispatch_mask=dispatch_mask,
                    router=self.token_router,
                    experts=self.experts,
                    mode=router_mode,
                    calibration_mask=calibration_mask,
                    inclusion_probability=router_calibration_fraction,
                )
                draft_hidden = routed.expert_branch
                router_sums = routed.local_sums
        elif self.num_domains > 1:
            draft_hidden = self._routed_mlp(draft_hidden, domain_labels)
        else:
            mlp_in = draft_hidden
            draft_hidden = self.mlp(mlp_in)
            if getattr(self, "extra_mlp", None) is not None:
                from torchspec.models.draft import token_level_moe as _tlm_wide
                if not _tlm_wide.SPECIALISTS_OFF[0]:
                    draft_hidden = draft_hidden + self.extra_mlp(mlp_in)
        draft_hidden = residual + draft_hidden

        return DFlashLayerOutput(
            hidden_states=draft_hidden,
            router_sums=router_sums,
            shared_conditional_route=shared_conditional_route,
        )


def build_target_layer_ids(num_target_layers: int, num_hidden_layers: int) -> List[int]:
    """Compute uniformly spaced layer IDs from the target model.

    Matches SpecForge's build_target_layer_ids() exactly:
      start = 1, end = num_hidden_layers - 3, span = end - start
      For num_target_layers=5 and num_hidden_layers=36:
        start=1, end=33, span=32
        → [1, 9, 17, 25, 33]

    Note: SpecForge convention — num_target_layers here is the number of layers
    to capture (called num_draft_layers in SpecForge). num_hidden_layers is the
    total number of target model decoder layers.
    """
    if num_target_layers == 1:
        return [num_hidden_layers // 2]
    start = 1
    end = num_hidden_layers - 3
    span = end - start
    return [
        int(round(start + (i * span) / (num_target_layers - 1))) for i in range(num_target_layers)
    ]


class DFlashOnlineFeaturePlan(NamedTuple):
    """Bridge an offline activation contract to SGLang's online outputs.

    """

    feature_layer_ids: Tuple[int, ...]
    capture_layer_ids: Tuple[int, ...]
    final_hidden_layer_id: int
    uses_last_hidden_states: bool


def resolve_dflash_online_feature_plan(
    target_layer_ids: List[int], target_num_hidden_layers: int
) -> DFlashOnlineFeaturePlan:
    """Resolve the exact online capture/reconstruction plan for DFlash.

    """

    final_hidden_layer_id = int(target_num_hidden_layers)
    if final_hidden_layer_id <= 0:
        raise ValueError(
            f"target_num_hidden_layers must be positive, got {target_num_hidden_layers}"
        )
    if not target_layer_ids:
        raise ValueError("DFlash target_layer_ids must be a non-empty list")

    feature_layer_ids = tuple(int(layer_id) for layer_id in target_layer_ids)
    for layer_id in feature_layer_ids:
        if layer_id < 0 or layer_id > final_hidden_layer_id:
            raise ValueError(
                "DFlash target layer is outside the online hidden-state contract: "
                f"layer_id={layer_id}, valid range=0..{final_hidden_layer_id} "
                f"({final_hidden_layer_id} is the post-final-norm state)"
            )

    capture_layer_ids = tuple(
        sorted({layer_id for layer_id in feature_layer_ids if layer_id < final_hidden_layer_id})
    )
    if not capture_layer_ids:
        raise ValueError(
            "DFlash online training requires at least one decoder-layer feature in addition "
            "to the post-final-norm state"
        )

    return DFlashOnlineFeaturePlan(
        feature_layer_ids=feature_layer_ids,
        capture_layer_ids=capture_layer_ids,
        final_hidden_layer_id=final_hidden_layer_id,
        uses_last_hidden_states=final_hidden_layer_id in feature_layer_ids,
    )


class DFlashDraftOutput(NamedTuple):
    hidden_states: torch.Tensor
    router_valid_counts: torch.Tensor
    router_hard_counts: torch.Tensor
    router_probability_sums: torch.Tensor
    router_z_loss_sums: torch.Tensor
    router_selected_probability_sums: torch.Tensor
    router_logit_squared_sums: torch.Tensor
    router_semantic_kl: torch.Tensor
    router_semantic_request_count: torch.Tensor
    router_override_count: torch.Tensor
    request_router_hard_counts: torch.Tensor

    @classmethod
    def without_router(cls, hidden_states: torch.Tensor) -> "DFlashDraftOutput":
        """Output of a draft model with no token router (empty router statistics)."""
        device = hidden_states.device
        empty_counts = torch.empty(0, 0, dtype=torch.float32, device=device)
        empty_sums = torch.empty(0, dtype=torch.float32, device=device)
        zero = torch.zeros((), dtype=torch.int64, device=device)
        return cls(
            hidden_states=hidden_states,
            router_valid_counts=torch.empty(0, dtype=torch.int64, device=device),
            router_hard_counts=empty_counts,
            router_probability_sums=torch.empty_like(empty_counts),
            router_z_loss_sums=empty_sums,
            router_selected_probability_sums=torch.empty_like(empty_sums),
            router_logit_squared_sums=torch.empty_like(empty_sums),
            router_semantic_kl=hidden_states.float().sum() * 0.0,
            router_semantic_request_count=zero,
            router_override_count=zero.clone(),
            request_router_hard_counts=torch.empty(0, dtype=torch.float32, device=device),
        )


class DFlashDraftModel(PreTrainedModel):
    """DFlash draft model with dual-source KV injection.

    Trainable parameters:
      - W_proj: Linear(num_target_layers * target_hidden_size, hidden_size)
      - proj_norm: RMSNorm after projection
      - N decoder layers (each with attention + FFN)

    Frozen (from target):
      - embed_tokens: token embedding
      - LM head is external (loaded separately in trainer)
    """

    config_class = DFlashConfig
    decoder_layer_class = DFlashDecoderLayer
    # See Eagle3DraftModel.all_tied_weights_keys.
    all_tied_weights_keys = {}

    def __init__(self, config: PretrainedConfig):
        super().__init__(config)
        self.config = config
        self.hidden_size = config.hidden_size
        self.num_layers = config.num_hidden_layers

        target_hidden_size = getattr(config, "target_hidden_size", config.hidden_size)
        num_target_layers = getattr(config, "num_target_layers", 5)
        self.num_target_layers = num_target_layers
        self.mask_token_id = getattr(config, "mask_token_id", 151669)

        # Target layer IDs for hidden state extraction
        target_num_hidden = getattr(config, "target_num_hidden_layers", 36)
        self.target_layer_ids = getattr(config, "target_layer_ids", None)
        if self.target_layer_ids is None:
            self.target_layer_ids = build_target_layer_ids(num_target_layers, target_num_hidden)

        proj_input_dim = num_target_layers * target_hidden_size
        _nd = int(getattr(config, "num_domains", 1) or 1)
        self.per_domain_context = _nd > 1 and bool(
            getattr(config, "per_domain_context_proj", False)
        )
        if self.per_domain_context:
            self.domain_context_projs = nn.ModuleList(
                [nn.Linear(proj_input_dim, self.hidden_size, bias=False) for _ in range(_nd)]
            )
            self.context_proj = None
        else:
            self.context_proj = nn.Linear(proj_input_dim, self.hidden_size, bias=False)
        self.context_norm = DFlashRMSNorm(self.hidden_size, eps=config.rms_norm_eps)
        if getattr(config, "fc_norm", False):
            self.fc_norm = nn.ModuleList(
                [
                    DFlashRMSNorm(target_hidden_size, eps=config.rms_norm_eps)
                    for _ in range(num_target_layers)
                ]
            )
        else:
            self.fc_norm = None

        # Token embedding (shared from target, frozen)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)

        # Decoder layers
        self.layers = nn.ModuleList(
            [self.decoder_layer_class(config) for _ in range(self.num_layers)]
        )

        # Final norm
        self.final_norm = DFlashRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        self.token_moe = bool(getattr(config, "token_moe", False))
        self.domain_anchored_token_moe = bool(
            getattr(config, "domain_anchored_token_moe", False)
        )
        self.num_experts = int(getattr(config, "num_experts", 1))
        if self.domain_anchored_token_moe:
            self.token_residual_router = FP32TokenResidualRouter(
                config.hidden_size,
                self.num_experts,
            )
        self.num_domains = int(getattr(config, "num_domains", 1) or 1)
        self._domain_ids: Optional[torch.Tensor] = None
        self.per_domain_layer = self.num_domains > 1 and bool(
            getattr(config, "per_domain_layer", False)
        )
        self.learned_router = self.num_domains > 1 and bool(
            getattr(config, "learned_router", False)
        )
        if self.learned_router:
            self.router = nn.Sequential(
                nn.Linear(config.target_hidden_size, 512),
                nn.GELU(),
                nn.Linear(512, self.num_domains),
            )

    def set_domain_ids(self, domain_ids: Optional[torch.Tensor]) -> None:
        self._domain_ids = domain_ids

    def router_logits(
        self, all_hidden_states: List[torch.Tensor], loss_mask: torch.Tensor
    ) -> torch.Tensor:
        h = (
            all_hidden_states[1] if len(all_hidden_states) > 1 else all_hidden_states[0]
        )
        m = (loss_mask > 0.5).to(h.dtype).unsqueeze(-1)
        pooled = (h * m).sum(1) / m.sum(1).clamp(min=1.0)
        return self.router(pooled.to(self.router[0].weight.dtype))

    def _route_context_proj(self, x: torch.Tensor) -> torch.Tensor:
        domain_labels = self._domain_ids
        if domain_labels is None:
            raise ValueError(
                "per-domain context proj (num_domains>1) requires set_domain_ids() before forward."
            )
        labels = [int(d) for d in domain_labels.view(-1).tolist()]
        groups: dict = {}
        for b, d in enumerate(labels):
            groups.setdefault(d, []).append(b)
        if len(groups) == 1:
            (d,) = groups
            return self.domain_context_projs[d](x)
        out = x.new_empty(x.shape[0], x.shape[1], self.hidden_size)
        for d, idxs in groups.items():
            idx = torch.as_tensor(idxs, device=x.device, dtype=torch.long)
            out = out.index_copy(0, idx, self.domain_context_projs[d](x.index_select(0, idx)))
        return out

    def extract_context_feature(self, all_hidden_states: List[torch.Tensor]) -> torch.Tensor:
        """Extract and project context features from target hidden states.

        Args:
            all_hidden_states: list of [B, seq_len, D] tensors from target layers

        Returns:
            context_feature: [B, seq_len, hidden_size]
        """
        if self.fc_norm is not None:
            all_hidden_states = [
                norm(hidden_states)
                for norm, hidden_states in zip(self.fc_norm, all_hidden_states, strict=True)
            ]
        if self.per_domain_context:
            w_dtype = self.domain_context_projs[0].weight.dtype
            projected = self._route_context_proj(torch.cat(all_hidden_states, dim=-1).to(w_dtype))
        else:
            concatenated = torch.cat(all_hidden_states, dim=-1).to(self.context_proj.weight.dtype)
            projected = self.context_proj(concatenated)
        return self.context_norm(projected)

    def forward(
        self,
        draft_input_ids: Optional[torch.Tensor],
        context_feature: torch.Tensor,
        draft_position_ids: torch.Tensor,
        context_position_ids: torch.Tensor,
        block_mask=None,
        noise_embedding: Optional[torch.Tensor] = None,
        domain_labels: Optional[torch.Tensor] = None,
        dispatch_mask: Optional[torch.Tensor] = None,
        router_mode: RouterMode = "hard_eval",
        router_calibration_fraction: float = 1.0,
        conditional_request_probabilities: Optional[torch.Tensor] = None,
        conditional_alpha: float = 0.0,
        conditional_semantic_mask: Optional[torch.Tensor] = None,
        router_base_seed: int = 0,
        router_optimizer_update: int = 0,
        router_microbatch_index: int = 0,
        router_dp_rank: int = 0,
    ) -> DFlashDraftOutput:
        """Forward pass through draft model.

        Args:
            draft_input_ids: [B, draft_len] — token IDs (anchor + MASK tokens).
                Ignored if noise_embedding is provided.
            context_feature: [B, ctx_len, D] — projected context from target
            draft_position_ids: [B, draft_len]
            context_position_ids: [B, ctx_len]
            noise_embedding: [B, draft_len, D] — pre-computed embeddings (from training wrapper)

        Returns:
            hidden_states: [B, draft_len, D] — pre-norm hidden states
        """
        if noise_embedding is not None:
            draft_hidden = noise_embedding.to(context_feature.dtype)
        else:
            draft_hidden = self.embed_tokens(draft_input_ids).to(context_feature.dtype)

        if domain_labels is None:
            domain_labels = self._domain_ids

        if self.domain_anchored_token_moe and conditional_request_probabilities is None:
            raise ValueError(
                "domain_anchored_token_moe requires conditional_request_probabilities"
            )

        layer_router_sums = []
        shared_conditional_route = None
        for layer_id, layer in enumerate(self.layers):
            conditional_calibration_mask = None
            conditional_use_ste = (
                self.training
                and self.domain_anchored_token_moe
                and conditional_alpha > 0.0
            )
            if conditional_use_ste and router_calibration_fraction < 1.0:
                if dispatch_mask is None:
                    raise ValueError("domain_anchored_token_moe requires dispatch_mask")
                conditional_calibration_mask = stateless_bernoulli_mask(
                    dispatch_mask.shape,
                    router_calibration_fraction,
                    device=dispatch_mask.device,
                    base_seed=router_base_seed,
                    optimizer_step=router_optimizer_update,
                    microbatch_index=router_microbatch_index,
                    dp_rank=router_dp_rank,
                    layer_id=layer_id,
                )
            layer_output = layer(
                draft_hidden=draft_hidden,
                context_hidden=context_feature,
                draft_position_ids=draft_position_ids,
                context_position_ids=context_position_ids,
                block_mask=(
                    block_mask[layer_id] if isinstance(block_mask, list) else block_mask
                ),
                domain_labels=domain_labels,
                dispatch_mask=dispatch_mask,
                router_mode=router_mode,
                router_calibration_fraction=router_calibration_fraction,
                shared_conditional_route=shared_conditional_route,
                conditional_training=self.training and self.domain_anchored_token_moe,
                conditional_use_ste=conditional_use_ste,
                conditional_calibration_mask=conditional_calibration_mask,
                conditional_residual_router=(
                    self.token_residual_router
                    if self.domain_anchored_token_moe and layer_id == 0
                    else None
                ),
                conditional_request_probabilities=(
                    conditional_request_probabilities
                    if self.domain_anchored_token_moe and layer_id == 0
                    else None
                ),
                conditional_alpha=conditional_alpha,
                conditional_semantic_mask=conditional_semantic_mask,
            )
            draft_hidden = layer_output.hidden_states
            if layer_output.shared_conditional_route is not None:
                if (
                    shared_conditional_route is not None
                    and layer_output.shared_conditional_route is not shared_conditional_route
                ):
                    raise RuntimeError("a DFlash layer replaced the shared_conditional_route")
                shared_conditional_route = layer_output.shared_conditional_route
            if layer_output.router_sums is not None:
                layer_router_sums.append(layer_output.router_sums)

        draft_hidden = self.final_norm(draft_hidden)
        if shared_conditional_route is not None:
            layer_router_sums = [shared_conditional_route.local_sums]
        if layer_router_sums:
            router_valid_counts = torch.stack([s.valid_count for s in layer_router_sums])
            router_hard_counts = torch.stack([s.hard_counts for s in layer_router_sums])
            router_probability_sums = torch.stack([s.probability_sums for s in layer_router_sums])
            router_z_loss_sums = torch.stack([s.z_loss_sum for s in layer_router_sums])
            router_selected_probability_sums = torch.stack(
                [s.selected_probability_sum for s in layer_router_sums]
            )
            router_logit_squared_sums = torch.stack(
                [s.logit_squared_sum for s in layer_router_sums]
            )
        else:
            router_valid_counts = torch.empty(0, dtype=torch.int64, device=draft_hidden.device)
            router_hard_counts = torch.empty(
                0,
                0,
                dtype=torch.float32,
                device=draft_hidden.device,
            )
            router_probability_sums = torch.empty_like(router_hard_counts)
            router_z_loss_sums = torch.empty(0, dtype=torch.float32, device=draft_hidden.device)
            router_selected_probability_sums = torch.empty_like(router_z_loss_sums)
            router_logit_squared_sums = torch.empty_like(router_z_loss_sums)

        if shared_conditional_route is not None:
            router_semantic_kl = shared_conditional_route.semantic_kl
            router_semantic_request_count = (
                shared_conditional_route.semantic_request_count
            )
            router_override_count = shared_conditional_route.override_count
            request_router_hard_counts = torch.bincount(
                shared_conditional_route.request_route_ids,
                minlength=self.num_experts,
            ).float()
        else:
            router_semantic_kl = draft_hidden.float().sum() * 0.0
            router_semantic_request_count = torch.zeros(
                (), dtype=torch.int64, device=draft_hidden.device
            )
            router_override_count = torch.zeros(
                (), dtype=torch.int64, device=draft_hidden.device
            )
            request_router_hard_counts = torch.empty(
                0, dtype=torch.float32, device=draft_hidden.device
            )

        return DFlashDraftOutput(
            hidden_states=draft_hidden,
            router_valid_counts=router_valid_counts,
            router_hard_counts=router_hard_counts,
            router_probability_sums=router_probability_sums,
            router_z_loss_sums=router_z_loss_sums,
            router_selected_probability_sums=router_selected_probability_sums,
            router_logit_squared_sums=router_logit_squared_sums,
            router_semantic_kl=router_semantic_kl,
            router_semantic_request_count=router_semantic_request_count,
            router_override_count=router_override_count,
            request_router_hard_counts=request_router_hard_counts,
        )

    def freeze_embedding(self) -> None:
        self.embed_tokens.weight.requires_grad = False

    @torch.no_grad()
    def load_embedding(
        self, model_path: str, embedding_key: str = "model.embed_tokens.weight"
    ) -> None:
        """Load embedding weights from target model checkpoint."""
        if os.path.exists(model_path):
            glob_path = os.path.join(model_path, "*.index.json")
            import glob as glob_mod

            index_json_path = glob_mod.glob(glob_path)

            if len(index_json_path) == 0:
                safetensors_path = os.path.join(model_path, "model.safetensors")
                if os.path.exists(safetensors_path):
                    with safe_open(safetensors_path, framework="pt") as f:
                        self.embed_tokens.weight.copy_(f.get_tensor(embedding_key))
                    return
                pytorch_model_path = os.path.join(model_path, "pytorch_model.bin")
                if os.path.exists(pytorch_model_path):
                    state_dict = torch.load(
                        pytorch_model_path, map_location="cpu", weights_only=True
                    )
                    self.embed_tokens.weight.copy_(state_dict[embedding_key])
                    return
                raise FileNotFoundError(
                    f"No index.json, model.safetensors or pytorch_model.bin found in {model_path}"
                )
            index_json_path = index_json_path[0]
            with open(index_json_path, "r") as f:
                index_json = json.load(f)
            ckpt_file = index_json["weight_map"][embedding_key]
            if ckpt_file.endswith(".safetensors"):
                with safe_open(os.path.join(model_path, ckpt_file), framework="pt") as f:
                    self.embed_tokens.weight.copy_(f.get_tensor(embedding_key))
            else:
                state_dict = torch.load(
                    os.path.join(model_path, ckpt_file), map_location="cpu", weights_only=True
                )
                self.embed_tokens.weight.copy_(state_dict[embedding_key])
        else:
            local_cache_path = snapshot_download(repo_id=model_path)
            self.load_embedding(local_cache_path, embedding_key)


def _load_full_state_dict(model_path: str) -> dict:
    import glob as glob_mod

    if not os.path.exists(model_path):
        model_path = snapshot_download(repo_id=model_path)
    sd = {}
    idx = glob_mod.glob(os.path.join(model_path, "*.index.json"))
    if idx:
        files = sorted(set(json.load(open(idx[0]))["weight_map"].values()))
    else:
        files = [
            os.path.basename(p) for p in glob_mod.glob(os.path.join(model_path, "*.safetensors"))
        ]
    if not files:
        raise FileNotFoundError(f"no *.safetensors found in {model_path}")
    for fn in files:
        with safe_open(os.path.join(model_path, fn), framework="pt") as f:
            for k in f.keys():
                sd[k] = f.get_tensor(k)
    return sd


_EXPORT_TO_INTERNAL_KEYS = {
    "fc.weight": "context_proj.weight",
    "hidden_norm.weight": "context_norm.weight",
    "norm.weight": "final_norm.weight",
}


@torch.no_grad()
def warmstart_experts_from_checkpoint(
    draft_model,
    model_path: str,
    num_domains: int,
    *,
    strict_expected: bool = False,
) -> Tuple[int, int]:
    """Warm-start a DFlash draft that has several MLPs per layer from a single-MLP DFlash checkpoint.

    """
    sd = _load_full_state_dict(model_path)
    sd = {_EXPORT_TO_INTERNAL_KEYS.get(k, k): v for k, v in sd.items()}
    sd.pop("embed_tokens.weight", None)
    if getattr(draft_model, "config", None) is not None and getattr(
        draft_model.config, "token_moe_shared", False
    ):
        sd = {k.replace(".mlp.", ".shared_expert."): v for k, v in sd.items()}
    elif getattr(draft_model, "config", None) is not None and getattr(
        draft_model.config, "token_moe", False
    ):
        num_experts = int(draft_model.config.num_experts)
        remapped = {}
        for k, v in sd.items():
            if ".mlp." in k:
                for expert_id in range(num_experts):
                    remapped[k.replace(".mlp.", f".experts.{expert_id}.")] = v
            else:
                remapped[k] = v
        sd = remapped
    elif num_domains > 1:
        per_dom_ctx = getattr(draft_model, "per_domain_context", False)
        per_dom_layer = getattr(draft_model, "per_domain_layer", False)
        layer_map = {
            ".self_attn.": ".domain_self_attn.{d}.",
            ".input_layernorm.": ".domain_input_ln.{d}.",
            ".post_attention_layernorm.": ".domain_post_ln.{d}.",
        }
        remapped = {}
        for k, v in sd.items():
            if ".mlp." in k:
                for d in range(num_domains):
                    remapped[k.replace(".mlp.", f".domain_mlps.{d}.")] = v
            elif per_dom_layer and any(s in k for s in layer_map):
                s = next(s for s in layer_map if s in k)
                for d in range(num_domains):
                    remapped[k.replace(s, layer_map[s].format(d=d))] = v
            elif per_dom_ctx and k == "context_proj.weight":
                for d in range(num_domains):
                    remapped[f"domain_context_projs.{d}.weight"] = v
            else:
                remapped[k] = v
        sd = remapped
    tgt_dtype = next(draft_model.parameters()).dtype
    sd = {k: v.to(tgt_dtype) for k, v in sd.items()}
    missing, unexpected = draft_model.load_state_dict(sd, strict=False)
    if strict_expected:
        expected_missing = {"embed_tokens.weight"}
        if getattr(draft_model, "config", None) is not None and getattr(
            draft_model.config, "token_moe", False
        ):
            expected_missing.update(
                key
                for key in draft_model.state_dict()
                if ".token_router." in key or "token_residual_router." in key
            )
            expected_missing.update(
                key for key in draft_model.state_dict() if ".specialists." in key
            )
        if set(missing) != expected_missing or unexpected:
            raise RuntimeError(
                "DFlash strict warm-start contract failed: "
                f"missing={sorted(missing)}, expected_missing={sorted(expected_missing)}, "
                f"unexpected={sorted(unexpected)}"
            )
    return len(missing), len(unexpected)
