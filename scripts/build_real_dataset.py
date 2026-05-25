"""
Build a 5-domain real-data dataset from HF caches under /shared/huggingface.

Sources:
  math        → togethercomputer___math_problems   (prompt + extra_info.solution)
  code        → agentica-org___deep_coder-preview-dataset/primeintellect (problem + solutions[0])
  commonsense → allenai___sciq train (question + correct_answer + support)
  finance     → cais___mmlu/all test filtered to econ/business subjects (question + choices[answer])
  chat        → baber___paul_graham_essays (text → chunked into Q/A pairs)

Outputs (under --output-dir):
  aurora_baseline_round1_shuffled.jsonl       (all train domains shuffled, with `domain_id`)
  aurora_segments_train/{domain}.jsonl        (per-domain train; with `domain_id`)
  aurora_segments_eval/{domain}.jsonl         (per-domain eval; with `domain_id`)

Row format: {"conversations": [{"role": "user"|"assistant", "content": "..."}], "domain_id": 0..4}

This is real, distinguishable data per domain — enough learning signal for the
router (Stage 2) and for the EAGLE3 draft loss (Stages 1/3) to pick up.
"""

import argparse
import glob
import json
import os
import random
from pathlib import Path
from typing import Iterable, List, Optional

import pyarrow as pa
from pyarrow import ipc

DOMAINS = ["math", "code", "commonsense", "finance", "chat"]
DOMAIN_ID = {d: i for i, d in enumerate(DOMAINS)}


# ---- Arrow loader helpers ----

def _open_arrow(path: str) -> pa.Table:
    f = pa.memory_map(path, "r")
    try:
        rd = ipc.open_stream(f)
    except Exception:
        rd = ipc.open_file(f)
    return rd.read_all()


def _list_data_arrows(root: str) -> List[str]:
    return sorted(
        a for a in glob.glob(f"{root}/**/*.arrow", recursive=True)
        if "cache-" not in os.path.basename(a)
        and "indices" not in os.path.basename(a)
    )


def _emit(rows: Iterable[dict]) -> List[dict]:
    out: List[dict] = []
    for r in rows:
        out.append(r)
    return out


# ---- Per-domain extractors ----

def extract_math(limit: Optional[int]) -> List[dict]:
    root = "/shared/huggingface/datasets/togethercomputer___math_problems"
    out: List[dict] = []
    for path in _list_data_arrows(root):
        tbl = _open_arrow(path)
        for row in tbl.to_pylist():
            prompt = row["prompt"]  # list[{role, content}]
            user = next((m["content"] for m in prompt if m.get("role") == "user"), None)
            solution = (row.get("extra_info") or {}).get("solution")
            if not user or not solution:
                continue
            out.append({
                "conversations": [
                    {"role": "user", "content": user},
                    {"role": "assistant", "content": solution},
                ],
                "domain_id": DOMAIN_ID["math"],
                "source": "math_problems",
            })
            if limit and len(out) >= limit:
                return out
    return out


def extract_code(limit: Optional[int]) -> List[dict]:
    root = "/shared/huggingface/datasets/agentica-org___deep_coder-preview-dataset/primeintellect"
    out: List[dict] = []
    for path in _list_data_arrows(root):
        tbl = _open_arrow(path)
        for row in tbl.to_pylist():
            problem = row.get("problem") or ""
            solutions = row.get("solutions") or []
            if not problem or not solutions:
                continue
            solution = solutions[0] if isinstance(solutions, list) else solutions
            if not solution:
                continue
            out.append({
                "conversations": [
                    {"role": "user", "content": problem},
                    {"role": "assistant", "content": solution},
                ],
                "domain_id": DOMAIN_ID["code"],
                "source": "deep_coder_primeintellect",
            })
            if limit and len(out) >= limit:
                return out
    return out


def extract_commonsense(limit: Optional[int]) -> List[dict]:
    root = "/shared/huggingface/datasets/allenai___sciq"
    out: List[dict] = []
    for path in _list_data_arrows(root):
        if "train" not in os.path.basename(path):
            continue
        tbl = _open_arrow(path)
        for row in tbl.to_pylist():
            q = row.get("question") or ""
            ans = row.get("correct_answer") or ""
            sup = (row.get("support") or "").strip()
            if not q or not ans:
                continue
            assistant = ans if not sup else f"{ans}\n\nSupporting context: {sup}"
            out.append({
                "conversations": [
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": assistant},
                ],
                "domain_id": DOMAIN_ID["commonsense"],
                "source": "sciq",
            })
            if limit and len(out) >= limit:
                return out
    return out


_FIN_SUBJECTS = {
    "business_ethics", "econometrics",
    "high_school_macroeconomics", "high_school_microeconomics",
    "professional_accounting",
}


def extract_finance(limit: Optional[int]) -> List[dict]:
    root = "/shared/huggingface/datasets/cais___mmlu/all"
    out: List[dict] = []
    for path in _list_data_arrows(root):
        tbl = _open_arrow(path)
        if "subject" not in tbl.column_names:
            continue
        for row in tbl.to_pylist():
            subj = row.get("subject", "")
            if subj not in _FIN_SUBJECTS:
                continue
            q = row.get("question") or ""
            choices = row.get("choices") or []
            ans = row.get("answer")
            if not q or not isinstance(choices, list) or len(choices) == 0:
                continue
            try:
                ans_idx = int(ans)
            except Exception:
                continue
            if ans_idx < 0 or ans_idx >= len(choices):
                continue
            letters = ["A", "B", "C", "D", "E", "F"][: len(choices)]
            user = q + "\n" + "\n".join(f"{l}. {c}" for l, c in zip(letters, choices))
            assistant = (
                f"The answer is {letters[ans_idx]}: {choices[ans_idx]}. "
                f"This is a {subj.replace('_', ' ')} question."
            )
            out.append({
                "conversations": [
                    {"role": "user", "content": user},
                    {"role": "assistant", "content": assistant},
                ],
                "domain_id": DOMAIN_ID["finance"],
                "source": f"mmlu_{subj}",
            })
            if limit and len(out) >= limit:
                return out
    return out


def extract_chat(limit: Optional[int]) -> List[dict]:
    """Paul Graham essays — chunk each essay into ~400-word slices, frame as
    'tell me about X' → '<excerpt>' conversation. Gives diverse natural-prose text."""
    root = "/shared/huggingface/datasets/baber___paul_graham_essays"
    out: List[dict] = []
    chunk_words = 400
    for path in _list_data_arrows(root):
        tbl = _open_arrow(path)
        for row in tbl.to_pylist():
            text = (row.get("text") or "").strip()
            if not text:
                continue
            words = text.split()
            for i in range(0, len(words), chunk_words):
                chunk = " ".join(words[i : i + chunk_words]).strip()
                if len(chunk) < 200:
                    continue
                # Use the first sentence as a topical hook
                first_sentence = chunk.split(".")[0]
                user = f"Continue this essay excerpt: {first_sentence[:120]}..."
                out.append({
                    "conversations": [
                        {"role": "user", "content": user},
                        {"role": "assistant", "content": chunk},
                    ],
                    "domain_id": DOMAIN_ID["chat"],
                    "source": "paul_graham_essays",
                })
                if limit and len(out) >= limit:
                    return out
    return out


EXTRACTORS = {
    "math": extract_math,
    "code": extract_code,
    "commonsense": extract_commonsense,
    "finance": extract_finance,
    "chat": extract_chat,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--per-domain-train", type=int, default=1000,
                    help="upper bound on train rows per domain")
    ap.add_argument("--per-domain-eval", type=int, default=64)
    ap.add_argument("--max-chars", type=int, default=4096,
                    help="truncate user+assistant content individually to this many chars")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out_root = Path(args.output_dir)
    train_dir = out_root / "aurora_segments_train"
    eval_dir = out_root / "aurora_segments_eval"
    train_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    all_train: List[dict] = []
    summary = []
    for d in DOMAINS:
        # Overprovision so we can split train + eval cleanly
        total_needed = args.per_domain_train + args.per_domain_eval
        rows = EXTRACTORS[d](limit=total_needed)
        # Truncate long content (real samples can be 10k+ chars and blow up tokenization)
        for r in rows:
            for m in r["conversations"]:
                if len(m["content"]) > args.max_chars:
                    m["content"] = m["content"][: args.max_chars]
        rng.shuffle(rows)
        eval_rows = rows[: args.per_domain_eval]
        train_rows = rows[args.per_domain_eval : args.per_domain_eval + args.per_domain_train]
        with open(train_dir / f"{d}.jsonl", "w") as f:
            for r in train_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        with open(eval_dir / f"{d}.jsonl", "w") as f:
            for r in eval_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        all_train.extend(train_rows)
        summary.append((d, len(train_rows), len(eval_rows)))

    rng.shuffle(all_train)
    shuffled_path = out_root / "aurora_baseline_round1_shuffled.jsonl"
    with open(shuffled_path, "w") as f:
        for r in all_train:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"[real-data] wrote shuffled train ({len(all_train)} rows) → {shuffled_path}")
    for d, n_tr, n_ev in summary:
        print(f"  {d:<11s}  train={n_tr:>5d}  eval={n_ev:>4d}")


if __name__ == "__main__":
    main()
