#!/usr/bin/env python3
"""Convert one staged public dataset (parquet) into an evaluation JSONL and its contract.

    build_public_eval.py --public arbora/data/public/source --dataset gsm8k --output arbora/data/public/built/gsm8k.jsonl
    build_public_eval.py --public arbora/data/public/source --dataset mt_bench_turn2 \\
        --output arbora/data/public/built/mt_bench_turn2_qwen3-8b.jsonl \\
        --frozen-turn1 arbora/data/public/frozen/mtbench_turn1_qwen3-8b_thinkon.jsonl \\
        --expect-target Qwen/Qwen3-8B --expect-thinking true

Rows: {"id", "domain": <dataset>, "conversations": [{"role": "user", ...}, {"role": "assistant", "content": ""}]};
the trailing empty assistant turn is a placeholder that the serving client never sends. Prompts:
  gsm8k           question (ids "0".."1318", row order)
  math500         problem (id unique_id)
  humaneval       prompt (id task_id)
  mbpp_full       text + "\\nYour code should pass these tests:\\n" + the test asserts, one per line (id task_id)
  mt_bench_turn1  first turn (id prompt_id)
  mt_bench_turn2  [turn 1, the target's own frozen turn-1 answer, turn 2]; the frozen file must come with a
                  manifest naming --expect-target and --expect-thinking (written by generate_mtbench_turn1.py)
<output>.contract.json is written next to the output (file sha256, ordered id/prompt sha256, counts, roles);
the serving client checks an evaluation file against it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

DATASETS = {
    "gsm8k": {"file": "gsm8k/test.parquet", "prompt_column": "question", "id_column": None, "first_turn": False},
    "math500": {"file": "math500/test.parquet", "prompt_column": "problem", "id_column": "unique_id",
                "first_turn": False},
    "humaneval": {"file": "humaneval/test.parquet", "prompt_column": "prompt", "id_column": "task_id",
                  "first_turn": False},
    "mbpp_full": {"file": "mbpp/full_test.parquet", "prompt_column": "text", "id_column": "task_id",
                  "first_turn": False, "has_test_list": True},
    "mt_bench_turn1": {"file": "mt_bench/prompts.parquet", "prompt_column": "prompt", "id_column": "prompt_id",
                       "first_turn": True},
    "mt_bench_turn2": {"file": "mt_bench/prompts.parquet", "prompt_column": "prompt", "id_column": "prompt_id",
                       "first_turn": False, "second_turn": True},
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return f"sha256:{digest.hexdigest()}"


def load_frozen_turn1(path: Path, *, expect_target: str, expect_thinking: bool) -> dict[str, str]:
    # a frozen turn-1 context is valid only for the (target, thinking) pair that generated it
    manifest_path = path.with_suffix(".manifest.json")
    if not manifest_path.is_file():
        raise SystemExit(f"frozen turn-1 has no manifest at {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    got_target = str(manifest.get("target_path", ""))
    if "enable_thinking" not in manifest:
        raise SystemExit(f"{manifest_path} has no enable_thinking field")
    got_thinking = bool(manifest["enable_thinking"])
    if got_target != expect_target:
        raise SystemExit(f"frozen turn-1 target mismatch: file was generated with {got_target!r}, "
                         f"this run expects {expect_target!r}")
    if got_thinking != expect_thinking:
        raise SystemExit(f"frozen turn-1 thinking mismatch: file was generated with "
                         f"enable_thinking={got_thinking}, this run expects {expect_thinking}")
    answers: dict[str, str] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            answers[str(row["id"])] = row["answer"]
    return answers


def load_rows(public: Path, dataset: str, frozen_turn1: Path | None = None, *,
              expect_target: str | None = None, expect_thinking: bool | None = None) -> list[dict]:
    import pyarrow.parquet as pq

    spec = DATASETS[dataset]
    path = public / spec["file"]
    if not path.is_file():
        raise SystemExit(f"missing parquet: {path}")
    table = pq.read_table(path)
    columns = table.to_pydict()
    n = table.num_rows
    prompts = columns[spec["prompt_column"]]
    if spec["id_column"] is None:
        ids = [str(index) for index in range(n)]
    else:
        ids = [str(value) for value in columns[spec["id_column"]]]
    test_lists = columns.get("test_list") if spec.get("has_test_list") else None
    frozen_answers = None
    if spec.get("second_turn"):
        if frozen_turn1 is None:
            raise SystemExit("--frozen-turn1 is required for mt_bench_turn2")
        if expect_target is None or expect_thinking is None:
            raise SystemExit("mt_bench_turn2 requires --expect-target and --expect-thinking")
        frozen_answers = load_frozen_turn1(frozen_turn1, expect_target=expect_target,
                                           expect_thinking=expect_thinking)
    rows: list[dict] = []
    missing_frozen: list[str] = []
    for index, (item_id, raw) in enumerate(zip(ids, prompts)):
        if spec.get("second_turn"):
            try:
                turn1 = raw[0]
                turn2 = raw[1]
            except (TypeError, IndexError) as error:
                raise SystemExit(f"{dataset} id={item_id}: prompt turns are missing") from error
            if not isinstance(turn1, str) or not turn1:
                raise SystemExit(f"{dataset} id={item_id}: invalid user prompt")
            if not isinstance(turn2, str) or not turn2:
                raise SystemExit(f"{dataset} id={item_id}: invalid turn-2 prompt")
            answer = None if frozen_answers is None else frozen_answers.get(item_id)
            if not isinstance(answer, str) or not answer:
                missing_frozen.append(item_id)
                continue
            rows.append({
                "id": item_id,
                "prompt": turn1,
                "unique": turn2,
                "conversations": [
                    {"role": "user", "content": turn1},
                    {"role": "assistant", "content": answer},
                    {"role": "user", "content": turn2},
                    {"role": "assistant", "content": ""},
                ],
            })
            continue
        prompt = raw
        if spec["first_turn"]:
            try:
                prompt = prompt[0]
            except (TypeError, IndexError) as error:
                raise SystemExit(f"{dataset} id={item_id}: prompt[0] is missing") from error
        if not isinstance(prompt, str) or not prompt:
            raise SystemExit(f"{dataset} id={item_id}: invalid user prompt")
        if spec.get("has_test_list"):
            if test_lists is None:
                raise SystemExit(f"{dataset} id={item_id}: test_list is missing")
            tests = test_lists[index]
            if tests is None or len(tests) == 0:
                raise SystemExit(f"{dataset} id={item_id}: test_list is empty or missing")
            prompt = f"{prompt}\nYour code should pass these tests:\n" + "\n".join(str(item) for item in tests)
        rows.append({
            "id": item_id,
            "prompt": prompt,
            "unique": prompt,
            "conversations": [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": ""},
            ],
        })
    if missing_frozen:
        raise SystemExit(f"{dataset}: missing or empty frozen turn-1 answers for ids " + ", ".join(missing_frozen))
    return rows


def assert_unique(rows: list[dict]) -> None:
    seen_ids: set[str] = set()
    prompt_ids: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        item_id = row["id"]
        if item_id in seen_ids:
            raise SystemExit(f"duplicate id {item_id!r} in source")
        seen_ids.add(item_id)
        prompt_ids[row["unique"]].append(item_id)
    duplicates = {prompt: ids for prompt, ids in prompt_ids.items() if len(ids) > 1}
    if duplicates:
        parts = [f"{prompt!r} used by ids {ids}" for prompt, ids in duplicates.items()]
        raise SystemExit("duplicate user prompts in source: " + "; ".join(parts))


def write_eval(output: Path, dataset: str, rows: list[dict]) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    ordered_digest = hashlib.sha256()
    with output.open("w", encoding="utf-8") as handle:
        for row in rows:
            record = {"id": row["id"], "domain": dataset, "conversations": row["conversations"]}
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            ordered = json.dumps({"id": row["id"], "prompt": row["prompt"]}, ensure_ascii=False,
                                 separators=(",", ":")).encode()
            ordered_digest.update(ordered + b"\n")
    counts = Counter(dataset for _ in rows)
    required_roles = (["user", "assistant", "user", "assistant"] if dataset == "mt_bench_turn2"
                      else ["user", "assistant"])
    contract = {
        "domain_counts": dict(sorted(counts.items())),
        "eval_dataset_fingerprint": sha256_file(output),
        "ordered_id_prompt_sha256": f"sha256:{ordered_digest.hexdigest()}",
        "prompt_count": len(rows),
        "required_roles": required_roles,
        "schema_version": 1,
    }
    contract_path = output.with_suffix(".contract.json")
    contract_path.write_text(json.dumps(contract, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return contract_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--public", type=Path, default=Path(__file__).resolve().parent / "source",
                        help="staged parquet directory (default: arbora/data/public/source)")
    parser.add_argument("--dataset", required=True, choices=list(DATASETS))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frozen-turn1", type=Path)
    parser.add_argument("--expect-target", help="target the frozen turn-1 answers must have been generated with")
    parser.add_argument("--expect-thinking", choices=("true", "false"),
                        help="thinking setting the frozen turn-1 answers must have used")
    args = parser.parse_args()
    rows = load_rows(args.public, args.dataset, frozen_turn1=args.frozen_turn1, expect_target=args.expect_target,
                     expect_thinking=None if args.expect_thinking is None else args.expect_thinking == "true")
    assert_unique(rows)
    write_eval(args.output, args.dataset, rows)
    print(json.dumps({"dataset": args.dataset, "written": str(args.output), "kept": len(rows)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
