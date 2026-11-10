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


import math
from typing import NamedTuple, Optional

import torch


class DFlashAttentionMask(NamedTuple):

    block_mask: object
    anchor_positions: Optional[torch.Tensor]
    block_keep_mask: Optional[torch.Tensor]
    ctx_len: int
    block_size: int


_fa4_backend = None
_cute = None
_cutlass = None
_fa_cute_utils = None
_dflash_mask_mod_cache: dict[tuple[int, int, int], object] = {}


def _require_fa4():

    global _fa4_backend, _cute, _cutlass, _fa_cute_utils
    if _fa4_backend is None:
        from torchspec.models.draft import llama3_eagle as backend
        if not backend._has_cute_dsl or backend._flash_attn_fwd is None:
            raise RuntimeError(
                "DFlash attention_backend='fa4' requires flash-attn-4 with "
                "flash_attn.cute and the NVIDIA CUTLASS DSL; install the 'fa' extra. "
                f"Import error: {backend._flash_attn_import_error!r}"
            )
        if not torch.cuda.is_available():
            raise RuntimeError("DFlash FA4 requires CUDA")
        if torch.cuda.get_device_capability()[0] != 9:
            raise RuntimeError(
                "DFlash masked FA4 is currently validated only on SM90 H100/H200 GPUs"
            )
        _fa4_backend = backend
        _cute = backend.cute
        _cutlass = backend.cutlass
        _fa_cute_utils = backend.fa_cute_utils
    return _fa4_backend


def _make_dflash_flash_mask_mod(ctx_len: int, block_size: int, num_blocks: int):

    cache_key = (int(ctx_len), int(block_size), int(num_blocks))
    if cache_key in _dflash_mask_mod_cache:
        return _dflash_mask_mod_cache[cache_key]

    _require_fa4()

    @_cute.jit
    def _dflash_mask_mod(
        batch: _cute.TensorSSA,
        head: _cute.TensorSSA,
        q_idx: _cute.TensorSSA,
        kv_idx: _cute.TensorSSA,
        seqlen_info,
        aux_tensors,
    ) -> _cute.TensorSSA:
        ctx_len_ssa = _fa_cute_utils.scalar_to_ssa(ctx_len, _cutlass.Int32)
        block_size_ssa = _fa_cute_utils.scalar_to_ssa(block_size, _cutlass.Int32)
        num_blocks_ssa = _fa_cute_utils.scalar_to_ssa(num_blocks, _cutlass.Int32)
        zero_ssa = _fa_cute_utils.scalar_to_ssa(0, _cutlass.Int32)

        q_block = q_idx // block_size_ssa
        flat_idx = batch * num_blocks_ssa + q_block
        flat_idx_scalar = _fa_cute_utils.ssa_to_scalar(flat_idx)
        anchor = _fa_cute_utils.scalar_to_ssa(
            aux_tensors[0][flat_idx_scalar], _cutlass.Int32
        )
        keep_value = _fa_cute_utils.scalar_to_ssa(
            aux_tensors[1][flat_idx_scalar], _cutlass.Int32
        )
        is_valid = keep_value != zero_ssa

        is_context = kv_idx < ctx_len_ssa
        context_visible = is_context & (kv_idx < anchor)
        is_draft = kv_idx >= ctx_len_ssa
        kv_block = (kv_idx - ctx_len_ssa) // block_size_ssa
        draft_visible = is_draft & (kv_block == q_block)

        semantic_mask = is_valid & (context_visible | draft_visible)
        safe_dummy = (keep_value == zero_ssa) & (kv_idx == zero_ssa)
        return semantic_mask | safe_dummy

    _dflash_mask_mod.__name__ = (
        f"dflash_fa4_C{ctx_len}_B{block_size}_A{num_blocks}"
    )
    _dflash_mask_mod_cache[cache_key] = _dflash_mask_mod
    return _dflash_mask_mod


def _validate_attention_heads(tensor: Optional[torch.Tensor], num_heads: int):
    if tensor is None:
        return None
    if tensor.shape[1] not in {1, num_heads}:
        raise ValueError(
            f"DFlash BlockMask has {tensor.shape[1]} heads; expected 1 or {num_heads}"
        )
    return tensor.contiguous()


def _block_sparse_from_mask(block_mask, num_heads: int, direction: str):

    backend = _require_fa4()
    fields = block_mask.as_tuple()
    if direction == "kv":
        cnt, idx, full_cnt, full_idx = fields[2:6]
    elif direction == "q":
        cnt, idx, full_cnt, full_idx = fields[6:10]
    else:
        raise ValueError(f"Unknown block-sparse direction {direction!r}")

    block_size = (int(fields[11]), int(fields[10]))
    if block_size != (128, 128):
        raise ValueError(
            "DFlash FA4 on SM90 requires a 128x128 BlockMask, "
            f"got {block_size[0]}x{block_size[1]}"
        )

    return backend.BlockSparseTensorsTorch(
        mask_block_cnt=_validate_attention_heads(cnt, num_heads),
        mask_block_idx=_validate_attention_heads(idx, num_heads),
        full_block_cnt=_validate_attention_heads(full_cnt, num_heads),
        full_block_idx=_validate_attention_heads(full_idx, num_heads),
        block_size=block_size,
    )


class _DFlashMaskedFlashAttnFunc(torch.autograd.Function):

    @staticmethod
    def forward(ctx, q, k, v, mask_mod, fwd_sparse, bwd_sparse, softmax_scale, aux_tensors):
        backend = _require_fa4()
        fwd_result = backend._flash_attn_fwd(
            q,
            k,
            v,
            softmax_scale=softmax_scale,
            causal=False,
            mask_mod=mask_mod,
            block_sparse_tensors=fwd_sparse,
            return_lse=True,
            aux_tensors=aux_tensors,
        )
        out, lse = fwd_result[:2]
        ctx.save_for_backward(q, k, v, out, lse)
        ctx.mask_mod = mask_mod
        ctx.bwd_sparse = bwd_sparse
        ctx.softmax_scale = softmax_scale
        ctx.aux_tensors = aux_tensors
        ctx.deterministic = torch.are_deterministic_algorithms_enabled()
        return out

    @staticmethod
    def backward(ctx, dout):
        backend = _require_fa4()
        q, k, v, out, lse = ctx.saved_tensors
        dq, dk, dv = backend._flash_attn_bwd(
            q,
            k,
            v,
            out,
            dout.contiguous(),
            lse,
            softmax_scale=ctx.softmax_scale,
            causal=False,
            mask_mod=ctx.mask_mod,
            block_sparse_tensors=ctx.bwd_sparse,
            aux_tensors=ctx.aux_tensors,
            deterministic=ctx.deterministic,
        )
        return dq, dk, dv, None, None, None, None, None


def dflash_masked_flash_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: DFlashAttentionMask,
) -> torch.Tensor:

    if attention_mask.anchor_positions is None or attention_mask.block_keep_mask is None:
        raise ValueError("DFlash FA4 requires anchor_positions and block_keep_mask")
    if query.device.type != "cuda":
        raise RuntimeError("DFlash FA4 requires CUDA tensors")
    if query.dtype not in {torch.float16, torch.bfloat16}:
        raise TypeError(f"DFlash FA4 requires FP16 or BF16 tensors, got {query.dtype}")

    bsz, num_heads, q_len, head_dim = query.shape
    num_blocks = attention_mask.anchor_positions.shape[1]
    expected_q_len = num_blocks * attention_mask.block_size
    if q_len != expected_q_len:
        raise ValueError(f"DFlash FA4 expected Q_LEN={expected_q_len}, got {q_len}")

    q = query.transpose(1, 2).contiguous()
    k = key.transpose(1, 2).contiguous()
    v = value.transpose(1, 2).contiguous()
    anchors = attention_mask.anchor_positions.to(dtype=torch.int32).reshape(-1).contiguous()
    keep = attention_mask.block_keep_mask.to(dtype=torch.int32).reshape(-1).contiguous()
    aux_tensors = [anchors, keep]

    mask_mod = _make_dflash_flash_mask_mod(
        attention_mask.ctx_len,
        attention_mask.block_size,
        num_blocks,
    )
    if torch.are_deterministic_algorithms_enabled():
        fwd_sparse = None
        bwd_sparse = None
    else:
        fwd_sparse = _block_sparse_from_mask(attention_mask.block_mask, num_heads, "kv")
        bwd_sparse = _block_sparse_from_mask(attention_mask.block_mask, num_heads, "q")
    out = _DFlashMaskedFlashAttnFunc.apply(
        q,
        k,
        v,
        mask_mod,
        fwd_sparse,
        bwd_sparse,
        1.0 / math.sqrt(head_dim),
        aux_tensors,
    )

    valid_queries = attention_mask.block_keep_mask.repeat_interleave(
        attention_mask.block_size, dim=1
    )
    out = torch.where(valid_queries[:, :, None, None], out, torch.zeros_like(out))
    return out.transpose(1, 2).contiguous()
