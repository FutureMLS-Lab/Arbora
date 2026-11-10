
from __future__ import annotations

import torch

from torchspec.data.utils import pack_loss_mask, serialize_packed_loss_mask

TEMPLATE_KEY = "qwen3-8b-target-trajectory-v1"


def _id_list(encoded):
    if hasattr(encoded, "tolist"):
        encoded = encoded.tolist()
    return list(encoded)


def preprocess_target_trajectory(
    tokenizer,
    conversations,
    chat_template,
    max_length=2048,
    is_preformatted=False,
    include_attention_mask=True,
    use_packed_loss_mask=True,
    add_generation_prompt=False,
    return_formatted_text=False,
    last_turn_loss_only=False,
    min_loss_tokens=0,
    **kwargs,
):
    if is_preformatted:
        raise ValueError(f"{TEMPLATE_KEY} rejects preformatted input")
    if add_generation_prompt:
        raise ValueError(f"{TEMPLATE_KEY} rejects generation mode")

    if use_packed_loss_mask:
        results = {"input_ids": [], "packed_loss_mask": []}
    else:
        results = {"input_ids": [], "loss_mask": []}
    if include_attention_mask:
        results["attention_mask"] = []
    if return_formatted_text:
        results["formatted_text"] = []

    min_loss = max(1, min_loss_tokens)
    for source in conversations:
        if not source:
            continue
        if (
            len(source) != 2
            or source[0].get("role") != "user"
            or source[1].get("role") != "assistant"
        ):
            raise ValueError(f"{TEMPLATE_KEY} requires one user turn and one assistant turn")
        body = source[1]["content"]
        if not isinstance(body, str):
            raise ValueError(f"{TEMPLATE_KEY} requires string assistant content")
        prefix = tokenizer.apply_chat_template(
            [source[0]],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        prefix_ids = _id_list(tokenizer.encode(prefix, add_special_tokens=False))
        body_ids = _id_list(tokenizer.encode(body, add_special_tokens=False))
        ids = (prefix_ids + body_ids)[:max_length]
        n_prefix = min(len(prefix_ids), len(ids))
        loss_mask = torch.zeros(len(ids), dtype=torch.long)
        loss_mask[n_prefix:] = 1
        if loss_mask.sum() < min_loss:
            continue
        results["input_ids"].append(torch.tensor(ids, dtype=torch.long)[None, :])
        if use_packed_loss_mask:
            results["packed_loss_mask"].append(
                serialize_packed_loss_mask(pack_loss_mask(loss_mask))
            )
        else:
            results["loss_mask"].append(loss_mask[None, :])
        if include_attention_mask:
            results["attention_mask"].append(torch.ones_like(loss_mask)[None, :])
        if return_formatted_text:
            results["formatted_text"].append(prefix + body)
    return results
