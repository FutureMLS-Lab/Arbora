"""SWE context selection and truncation shared by the SWE-500 evaluation set and the SWE training data.
One rule for both:

- the target is one assistant turn of an SWE-agent trajectory ([system, task, assistant, observation, ...]),
  picked at a relative position of the assistant-turn sequence;
- the context keeps the system and task messages, then adds (assistant, observation) pairs going back from the
  target until the rendered prompt (Qwen3 chat template, generation prompt, thinking off) reaches CONTEXT_TOKENS;
- if even the most recent pair does not fit, its observation keeps only its end, after OMITTED_MARK.

Token counts are exact: each message renders as <|im_start|>role\\n...<|im_end|>\\n, special tokens never merge with
their neighbours, so the prompt length is the sum of the segment lengths plus the generation prompt.
"""

from __future__ import annotations

CONTEXT_TOKENS = 2560
OMITTED_MARK = "[earlier output omitted]\n"
GEN_PROMPT = "<|im_start|>assistant\n<think>\n\n</think>\n\n"  # Qwen3, add_generation_prompt=True, enable_thinking=False

# SWE-bench (the SWE-500 source) repositories, in SWE-smith owner__repo form; their SWE-smith trajectories are dropped
SWE_BENCH_REPOS = frozenset({
    "astropy__astropy", "django__django", "matplotlib__matplotlib", "mwaskom__seaborn", "pallets__flask",
    "psf__requests", "pydata__xarray", "pylint-dev__pylint", "pytest-dev__pytest", "scikit-learn__scikit-learn",
    "sphinx-doc__sphinx", "sympy__sympy",
})


def text_of(content) -> str:
    if isinstance(content, str):
        return content
    return "".join(part.get("text", "") for part in content if isinstance(part, dict))


def normalize(messages: list[dict]) -> list[dict]:
    """[system, user(task), assistant, user(observation), ...] with string contents, or ValueError."""
    msgs = [{"role": m["role"], "content": text_of(m["content"])} for m in messages]
    if len(msgs) < 3 or msgs[0]["role"] != "system" or msgs[1]["role"] != "user":
        raise ValueError("trajectory must start with system, user")
    for i, m in enumerate(msgs[2:]):
        if m["role"] != ("assistant" if i % 2 == 0 else "user"):
            raise ValueError(f"role order broken at message {i + 2}: {m['role']}")
    return msgs


def assistant_index(msgs: list[dict], position: float) -> int:
    """Message index of the assistant turn at the given relative position of the assistant-turn sequence."""
    turns = [i for i, m in enumerate(msgs) if m["role"] == "assistant"]
    k = min(len(turns) - 1, int(position * len(turns)))
    return turns[k]


class Segmenter:
    def __init__(self, tokenizer):
        self.tok = tokenizer
        self.gen = len(tokenizer.encode(GEN_PROMPT, add_special_tokens=False))

    def seg(self, role: str, content: str) -> int:
        return len(self.tok.encode(f"<|im_start|>{role}\n{content}<|im_end|>\n", add_special_tokens=False))


def build_context(msgs: list[dict], target: int, seg: Segmenter, seg_cache: dict | None = None,
                  limit: int = CONTEXT_TOKENS) -> tuple[list[dict], int]:
    """Context messages for the assistant turn msgs[target] and its rendered prompt length."""
    cache = {} if seg_cache is None else seg_cache

    def length(i: int) -> int:
        if i not in cache:
            cache[i] = seg.seg(msgs[i]["role"], msgs[i]["content"])
        return cache[i]

    total = length(0) + length(1) + seg.gen
    pairs: list[list[dict]] = []
    j = target - 2  # assistant message of the most recent (assistant, observation) pair
    while j >= 2:
        add = length(j) + length(j + 1)
        if total + add <= limit:
            pairs.append([msgs[j], msgs[j + 1]])
            total += add
            j -= 2
            continue
        if not pairs:  # most recent pair: keep the end of its observation
            room = limit - total - length(j) - seg.seg("user", OMITTED_MARK)
            if room > 0:
                ids = seg.tok.encode(msgs[j + 1]["content"], add_special_tokens=False)[-room:]
                obs = {"role": "user", "content": OMITTED_MARK + seg.tok.decode(ids)}
                pairs.append([msgs[j], obs])
                total += length(j) + seg.seg("user", obs["content"])
        break
    context = msgs[:2] + [m for pair in reversed(pairs) for m in pair]
    return context, total
