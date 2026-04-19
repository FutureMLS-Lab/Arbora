"""OnlineSD per-domain benchmarker.

Reads ./cache/dataset/onlinesd_eval_{domain}.jsonl and feeds the first user
turn of each sample to the target via a single-turn SGL function.

Used by draft-demo2's 6×5 accept-length matrix:

    python benchmarks/bench_eagle3.py \\
        --benchmark-list onlinesd:200:chat onlinesd:400:code ...

The jsonl file is produced by experiments/draft-demo2/prepare_data.py.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .base import Benchmarker
from .registry import BENCHMARKS
from .utils import create_simple_sgl_function

DEFAULT_CACHE_DIR = Path("./cache/dataset")
VALID_DOMAINS = {"chat", "code", "commonsense", "finance", "math"}


def _extract_first_user(conversations: List[Dict[str, Any]]) -> Optional[str]:
    """Take the first user turn's content. Falls back to first non-system turn."""
    for turn in conversations:
        if turn.get("role") == "user":
            return turn.get("content", "")
    for turn in conversations:
        if turn.get("role") != "system":
            return turn.get("content", "")
    return None


@BENCHMARKS.register("onlinesd")
class OnlineSDBenchmarker(Benchmarker):
    """Single-turn accept-length benchmark over an onlinesd eval split.

    Format: onlinesd:<num_prompts>:<domain>
      e.g. onlinesd:200:chat, onlinesd:400:math

    Data path: ./cache/dataset/onlinesd_eval_{domain}.jsonl
    """

    def __init__(
        self,
        num_samples: Optional[int] = None,
        subset: Optional[List[str]] = None,
        cache_dir: Optional[str] = None,
    ):
        super().__init__(num_samples, subset)
        if not subset:
            raise ValueError(
                "onlinesd requires a domain subset, e.g. onlinesd:200:chat"
            )
        self.domain = subset[0]
        if self.domain not in VALID_DOMAINS:
            raise ValueError(
                f"unknown onlinesd domain '{self.domain}', "
                f"expected one of {sorted(VALID_DOMAINS)}"
            )
        self.cache_dir = Path(cache_dir or DEFAULT_CACHE_DIR)

    def load_data(self) -> Tuple[List[Dict[str, Any]], List[None]]:
        path = self.cache_dir / f"onlinesd_eval_{self.domain}.jsonl"
        if not path.exists():
            raise FileNotFoundError(
                f"onlinesd eval jsonl not found: {path}\n"
                "Run: python experiments/draft-demo2/prepare_data.py"
            )

        questions: List[Dict[str, Any]] = []
        with path.open() as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                q = _extract_first_user(row.get("conversations", []))
                if not q:
                    continue
                questions.append({"question": q})
                if (
                    self.num_samples is not None
                    and len(questions) >= self.num_samples
                ):
                    break

        labels = [None] * len(questions)
        return questions, labels

    def create_sgl_function(self):
        return create_simple_sgl_function(
            function_name=f"answer_onlinesd_{self.domain}",
            answer_key="answer",
            max_tokens=self.get_max_new_tokens(),
        )

    def get_max_new_tokens(self) -> int:
        # Commonsense answers are very short (MCQ); others can be long.
        # 512 tokens is plenty for accept_length measurement per plan §7.3.
        return 512
