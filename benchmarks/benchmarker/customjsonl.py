"""Custom jsonl benchmarker — load any jsonl path as a single bench split.

Usage (in --benchmark-list):
    customjsonl:<num_prompts>:<path_to_jsonl>

Example:
    --benchmark-list "customjsonl:24000:cache/dataset/aurora_segments/round1/math.jsonl"

The path goes through the existing 3-token parser
``bench_name:num_prompts:subset`` so the subset list ends up = [path]. We
then load that single jsonl and treat each row's first user-turn content
as a prompt — same convention as `onlinesd`.

Used by §6 MoS / B2 bench wave (`experiments/Aurora-demo1/bench_mos.sh`)
where prompts come from §4.2 sequential 240K segments
(`cache/dataset/aurora_segments/round{1,2}/{domain}.jsonl`) rather than the
fixed `onlinesd_eval_<domain>.jsonl` files.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .base import Benchmarker
from .registry import BENCHMARKS
from .utils import create_simple_sgl_function


def _extract_first_user(conversations: List[Dict[str, Any]]) -> Optional[str]:
    """Mirror of onlinesd._extract_first_user."""
    for turn in conversations:
        if turn.get("role") == "user":
            return turn.get("content", "")
    for turn in conversations:
        if turn.get("role") != "system":
            return turn.get("content", "")
    return None


@BENCHMARKS.register("customjsonl")
class CustomJsonlBenchmarker(Benchmarker):
    """Single-turn accept-length bench over an arbitrary jsonl path.

    Format: customjsonl:<num_prompts>:<path>
      e.g. customjsonl:24000:cache/dataset/aurora_segments/round1/math.jsonl
    """

    def __init__(
        self,
        num_samples: Optional[int] = None,
        subset: Optional[List[str]] = None,
    ):
        super().__init__(num_samples, subset)
        if not subset:
            raise ValueError(
                "customjsonl needs a path: customjsonl:<N>:<jsonl_path>"
            )
        self.path = Path(subset[0])

    def load_data(self) -> Tuple[List[Dict[str, Any]], List[None]]:
        if not self.path.exists():
            raise FileNotFoundError(
                f"customjsonl path not found: {self.path}"
            )
        questions: List[Dict[str, Any]] = []
        with self.path.open() as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                q = _extract_first_user(row.get("conversations", []))
                if not q:
                    continue
                questions.append({"question": q})
                if self.num_samples is not None and len(questions) >= self.num_samples:
                    break
        labels = [None] * len(questions)
        return questions, labels

    def create_sgl_function(self):
        # Sanitize path → safe function name (SGL needs alnum/_).
        safe = "".join(c if c.isalnum() else "_" for c in self.path.stem)[:48]
        return create_simple_sgl_function(
            function_name=f"answer_customjsonl_{safe}",
            answer_key="answer",
            max_tokens=self.get_max_new_tokens(),
        )

    def get_max_new_tokens(self) -> int:
        return 512
