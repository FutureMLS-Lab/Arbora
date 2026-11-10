"""qwen3-8b-target-trajectory-mt-v1: the Qwen3-8B target-trajectory loader extended to multi-turn SWE contexts.
Copied into torchspec/data/ by add_multiturn_template.py.

- A row that starts with a system message is an SWE sample: [system, user, (assistant, user)*, assistant]. The prefix is
  the Qwen3 chat template of every message but the last with the generation prompt and thinking off (the prompt
  format of the SWE evaluation set); the loss covers only the final assistant turn (the Qwen3-8B answer generated for that context).
- A [user, assistant] row is handled exactly as qwen3-8b-target-trajectory-v1 (thinking on), so the training-time
  evaluation on single-turn prompts is unchanged.
"""

from __future__ import annotations

import torch

from torchspec.data.utils import pack_loss_mask, serialize_packed_loss_mask

TEMPLATE_KEY = "qwen3-8b-target-trajectory-mt-v1"


def _id_list(encoded):
    if hasattr(encoded, "tolist"):
        encoded = encoded.tolist()
    return list(encoded)


def _prefix(tokenizer, source):
    roles = [m.get("role") for m in source]
    if roles and roles[0] == "system":
        inner = roles[1:-1]
        if not (len(roles) >= 3 and roles[-1] == "assistant" and len(inner) % 2 == 1
                and all(r == ("user" if i % 2 == 0 else "assistant") for i, r in enumerate(inner))):
            raise ValueError(f"{TEMPLATE_KEY}: multi-turn row must be system, user, (assistant, user)*, assistant")
        context = [{"role": m["role"], "content": m["content"]} for m in source[:-1]]
        return tokenizer.apply_chat_template(context, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    if roles != ["user", "assistant"]:
        raise ValueError(f"{TEMPLATE_KEY}: row must be [user, assistant] or start with system")
    return tokenizer.apply_chat_template([source[0]], tokenize=False, add_generation_prompt=True, enable_thinking=True)


def preprocess_target_trajectory_mt(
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
        body = source[-1]["content"]
        if not isinstance(body, str):
            raise ValueError(f"{TEMPLATE_KEY} requires string assistant content")
        prefix = _prefix(tokenizer, source)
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
