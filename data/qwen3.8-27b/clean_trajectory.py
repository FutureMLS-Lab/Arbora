#!/usr/bin/env python3
"""Qwen3.8-27B response file -> training trajectories (speculators-format rows).

    clean_trajectory.py --input responses.jsonl --out-dir <dir> --model Qwen/Qwen3.8-27B \
        --known-overlap-json public-overlap.json --eval-prompts eval.jsonl --workers 32

1. filter (train.jsonl, manifest.json, removed-rows.jsonl): same rules as data/qwen3-8b/filter_rows.py; invalid
   rows, structure other than [user, assistant] (exit 4), empty prompt/answer, public-set overlap (from
   data/common/scan_public_overlap.py run on this response file), evaluation-prompt overlap, duplicate id, duplicate
   whitespace-normalized prompt. Kept rows are written as their raw bytes, in order.
2. traj (traj.jsonl, effective_counts.json): no chat-template re-render of the stored answer.
   prefix = tokenizer.apply_chat_template([user], add_generation_prompt=True, enable_thinking=True), i.e. exactly
   the prompt the target saw when it generated the row (ending in "<|im_start|>assistant\n<think>\n");
   body = stored assistant text minus the leading "<think>\n" that gen_self_distill.py prepended;
   input_ids = encode(prefix) + encode(body), loss_mask = 0 on the prefix and 1 on the body, truncated to
   --seq-length. Nothing is added: no system turn, no empty think block, no closing </think>, no <|im_end|>.
3. check (loader-check.json): recomputes ids and mask for --check-rows sampled rows (exit 5 on a mismatch) and
   records what rendering the whole [user, assistant] conversation with the chat template would have added.

Output rows of traj.jsonl: {"id", "input_ids", "loss_mask"}.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

THINK_PREFIX = "<think>\n"
REASONS = ("invalid_json", "invalid_row", "unsupported_structure", "empty_prompt", "empty_assistant",
           "known_overlap", "eval_prompt_overlap", "duplicate_id", "duplicate_prompt")


def norm(text: str) -> str:
    return " ".join(text.split())


def parse_row(row):
    if not isinstance(row, dict):
        return None
    rid, conv = row.get("id"), row.get("conversations")
    if rid is None or not str(rid).strip() or not isinstance(conv, list) or not conv:
        return None
    if len(conv) != 2 or not all(isinstance(t, dict) for t in conv) or [t.get("role") for t in conv] != ["user", "assistant"]:
        return "unsupported_structure"
    u, a = conv[0].get("content"), conv[1].get("content")
    if not isinstance(u, str) or not isinstance(a, str):
        return None
    return str(rid), u, a


def load_overlap(path: Path):
    data = json.loads(path.read_text(encoding="utf-8"))
    ids, evals = set(), {}
    for payload in data["sets"].values():
        for m in payload["matches"]:
            tid = str(m["train_id"]); ids.add(tid)
            if m.get("eval_id") is not None:
                evals.setdefault(tid, []).append(str(m["eval_id"]))
    return ids, evals


def load_eval_prompts(path: Path):
    prompts = set()
    for n, raw in enumerate(path.open("rb"), 1):
        if not raw.strip():
            continue
        row = json.loads(raw)
        parts = [norm(t["content"]) for t in row["conversations"] if t.get("role") == "user" and isinstance(t.get("content"), str)]
        prompt = "\n".join(parts)
        if not prompt:
            sys.exit(f"empty user prompt in eval-prompts {path}:{n}")
        prompts.add(prompt)
    return prompts


# ---------------------------------------------------------------- stage 1: filter
def filter_rows(inp: Path, out_dir: Path, overlap_path: Path, eval_path: Path) -> dict:
    out, ledger = out_dir / "train.jsonl", out_dir / "removed-rows.jsonl"
    for p in (out, ledger):
        if p.exists():
            sys.exit(f"refusing to overwrite {p}")
    known, evals = load_overlap(overlap_path)
    eval_prompts = load_eval_prompts(eval_path)
    n_src = n_out = 0
    removed, seen_ids, seen_prompts, known_ex, pub_ex = Counter(), {}, {}, [], []
    audit = Counter()
    with inp.open("rb") as inf, out.open("wb") as outf, ledger.open("w", encoding="utf-8") as remf:
        def drop(line_no, rid, reason, kept=None):
            rec = {"line": line_no, "id": rid, "reason": reason, **({} if kept is None else {"kept_id": kept})}
            remf.write(json.dumps(rec, ensure_ascii=False) + "\n"); removed[reason] += 1
        for line_no, raw in enumerate(inf, 1):
            n_src += 1
            try:
                row = json.loads(raw)
            except json.JSONDecodeError:
                drop(line_no, None, "invalid_json"); continue
            parsed = parse_row(row)
            if parsed is None or parsed == "unsupported_structure":
                rid = str(row["id"]) if isinstance(row, dict) and row.get("id") is not None else None
                drop(line_no, rid, "invalid_row" if parsed is None else "unsupported_structure"); continue
            rid, user, asst = parsed
            prompt = norm(user)
            reason = ("empty_prompt" if not user.strip() else
                      "empty_assistant" if not asst.strip() else
                      "known_overlap" if rid in known else
                      "eval_prompt_overlap" if prompt in eval_prompts else
                      "duplicate_id" if rid in seen_ids else
                      "duplicate_prompt" if prompt in seen_prompts else None)
            if reason is None:
                seen_ids[rid] = seen_prompts[prompt] = rid
                outf.write(raw); n_out += 1
                # audit of the stored assistant text
                audit["starts_with_think_prefix"] += asst.startswith(THINK_PREFIX)
                audit["has_close_think"] += "</think>" in asst
                audit["ends_with_im_end"] += asst.rstrip().endswith("<|im_end|>")
                audit["contains_im_start"] += "<|im_start|>" in asst
                audit[f"finish_{row.get('finish_reason')}"] += 1
                continue
            kept = seen_ids[rid] if reason == "duplicate_id" else seen_prompts[prompt] if reason == "duplicate_prompt" else None
            drop(line_no, rid, reason, kept)
            if reason == "known_overlap":
                known_ex.append(rid); pub_ex.extend(e for e in evals.get(rid, ()) if e not in pub_ex)
    manifest = {
        "input": str(inp), "output": str(out), "removed_rows": str(ledger),
        "known_overlap_json": str(overlap_path), "eval_prompts": str(eval_path),
        "source_bytes": inp.stat().st_size, "output_bytes": out.stat().st_size,
        "source_rows": n_src, "output_rows": n_out, "modified_content_rows": 0,
        "removed_by_reason": {k: int(removed[k]) for k in REASONS},
        "output_distinct_ids": len(seen_ids), "output_distinct_prompts": len(seen_prompts),
        "original_relative_order_preserved": True,
        "known_overlap_train_ids_excluded": known_ex, "known_overlap_public_eval_ids_excluded": pub_ex,
        "eval_prompt_count": len(eval_prompts),
        "stored_assistant_text_audit": dict(audit),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest


# ---------------------------------------------------------------- stage 2: trajectories
_TOK = None
_ARGS = None


def _init(model_path: str, seq_len: int):
    global _TOK, _ARGS
    from transformers import AutoTokenizer
    _TOK = AutoTokenizer.from_pretrained(model_path)
    _ARGS = seq_len


def build_one(raw: bytes):
    row = json.loads(raw)
    user, asst = row["conversations"][0]["content"], row["conversations"][1]["content"]
    prefix = _TOK.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                      add_generation_prompt=True, enable_thinking=True)
    stripped = asst.startswith(THINK_PREFIX)
    body = asst[len(THINK_PREFIX):] if stripped else asst
    p_ids = _TOK.encode(prefix, add_special_tokens=False)
    b_ids = _TOK.encode(body, add_special_tokens=False)
    ids = (p_ids + b_ids)[:_ARGS]
    n_p = min(len(p_ids), len(ids))
    mask = [0] * n_p + [1] * (len(ids) - n_p)
    stats = {"prefix_tokens": len(p_ids), "body_tokens": len(b_ids), "kept_tokens": len(ids),
             "truncated": len(p_ids) + len(b_ids) > _ARGS, "supervised": len(ids) - n_p,
             "think_prefix_stripped": stripped}
    return json.dumps({"id": row["id"], "input_ids": ids, "loss_mask": mask}) + "\n", stats


def build_trajectories(train_jsonl: Path, out_path: Path, model_path: str, seq_len: int, workers: int) -> dict:
    if out_path.exists():
        sys.exit(f"refusing to overwrite {out_path}")
    t0 = time.time()
    agg = Counter(); n = 0
    with train_jsonl.open("rb") as inf, out_path.open("w", encoding="utf-8") as outf, \
            Pool(workers, initializer=_init, initargs=(model_path, seq_len)) as pool:
        for line, st in pool.imap(build_one, inf, chunksize=64):
            outf.write(line); n += 1
            for k, v in st.items():
                agg[k] += int(v)
            if n % 100000 == 0:
                print(json.dumps({"rows": n, "seconds": round(time.time() - t0)}), flush=True)
    counts = {
        "trajectory_jsonl": str(out_path), "rows": n, "seq_length": seq_len,
        "rows_truncated_at_seq_length": agg["truncated"], "rows_think_prefix_stripped": agg["think_prefix_stripped"],
        "rows_without_think_prefix": n - agg["think_prefix_stripped"],
        "prefix_tokens_total": agg["prefix_tokens"], "body_tokens_total": agg["body_tokens"],
        "kept_tokens_total": agg["kept_tokens"], "supervised_tokens_total": agg["supervised"],
        "mean_kept_tokens": round(agg["kept_tokens"] / max(n, 1), 1), "seconds": round(time.time() - t0),
        "note": "stored text re-encoded, not the original generation ids",
    }
    (out_path.parent / "effective_counts.json").write_text(json.dumps(counts, ensure_ascii=False, indent=2) + "\n")
    return counts


# ---------------------------------------------------------------- stage 3: checks
def check_sample(train_jsonl: Path, traj_jsonl: Path, model_path: str, out_dir: Path, n_check: int, seq_len: int) -> dict:
    """Recompute the expected ids/mask for sampled rows (incl. truncated ones) and record what a full
    chat-template render would have added. Also checks both files have the same row count and ids."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_path)
    n_rows = sum(1 for _ in train_jsonl.open("rb"))
    n_traj = sum(1 for _ in traj_jsonl.open("rb"))
    step = max(1, n_rows // n_check)
    want = set(range(0, n_rows, step))
    ok = Counter(); problems = []; examples = []; kinds = Counter()
    with train_jsonl.open("rb") as a, traj_jsonl.open("rb") as b:
        for i, (raw, traw) in enumerate(zip(a, b, strict=True)):
            if i not in want:
                continue
            row, trow = json.loads(raw), json.loads(traw)
            user, asst = row["conversations"][0]["content"], row["conversations"][1]["content"]
            ids, mask = trow["input_ids"], trow["loss_mask"]
            prefix = tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=True)
            body = asst[len(THINK_PREFIX):] if asst.startswith(THINK_PREFIX) else asst
            p_ids = tok.encode(prefix, add_special_tokens=False); b_ids = tok.encode(body, add_special_tokens=False)
            exp_ids = (p_ids + b_ids)[:seq_len]; n_p = min(len(p_ids), len(exp_ids))
            exp_mask = [0] * n_p + [1] * (len(exp_ids) - n_p)
            truncated = len(p_ids) + len(b_ids) > seq_len
            kinds["truncated" if truncated else "full"] += 1
            kinds["open_thinking" if "</think>" not in asst else "closed_thinking"] += 1
            kinds["zero_supervision"] += (len(exp_ids) - n_p) == 0
            full = tok.apply_chat_template(row["conversations"], tokenize=False)
            checks = {
                "id_match": row["id"] == trow["id"],
                "ids_equal_expected": ids == exp_ids,
                "mask_equal_expected": mask == exp_mask,
                "prefix_ends_with_assistant_think": prefix.endswith("<|im_start|>assistant\n<think>\n"),
                "prefix_no_empty_think_block": "<think>\n\n</think>" not in prefix,
                "body_decodes_back": truncated or tok.decode(ids[n_p:]) == body,
                "no_eos_added": truncated or tok.decode(ids[-1:]) != "<|im_end|>" or asst.rstrip().endswith("<|im_end|>"),
                "full_render_inserted_empty_think": "<think>\n\n</think>\n\n<think>" in full,
                "full_render_appended_im_end": full.rstrip("\n").endswith("<|im_end|>") and not asst.rstrip().endswith("<|im_end|>"),
            }
            for k, v in checks.items():
                ok[k] += bool(v)
            if len(examples) < 3:
                examples.append({"id": row["id"], "prefix": prefix, "body_head": body[:120],
                                 "full_render_after_prefix": full[len(prefix) - len("<think>\n"):][:160]})
            bad = [k for k, v in checks.items() if not v and not k.startswith("full_render")]
            if bad:
                problems.append({"row": i, "id": row["id"], "failed": bad})
    report = {"train_rows": n_rows, "traj_rows": n_traj, "row_counts_equal": n_rows == n_traj,
              "checked_rows": len(want), "row_kinds": dict(kinds), "passed": dict(ok),
              "problems": problems, "examples": examples, "seq_length": seq_len}
    if n_rows != n_traj:
        report["problems"].append({"row_count_mismatch": [n_rows, n_traj]})
    (out_dir / "loader-check.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3.8-27B", help="target tokenizer and chat template (HF id or local directory)")
    ap.add_argument("--known-overlap-json", required=True)
    ap.add_argument("--eval-prompts", required=True)
    ap.add_argument("--seq-length", type=int, default=8192)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--check-rows", type=int, default=64)
    ap.add_argument("--stage", choices=["all", "filter", "traj", "check"], default="all")
    a = ap.parse_args()
    out_dir = Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    train_jsonl, traj_jsonl = out_dir / "train.jsonl", out_dir / "traj.jsonl"
    if a.stage in ("all", "filter"):
        m = filter_rows(Path(a.input), out_dir, Path(a.known_overlap_json), Path(a.eval_prompts))
        print(json.dumps({k: m[k] for k in ("source_rows", "output_rows", "removed_by_reason", "stored_assistant_text_audit")}), flush=True)
        if m["removed_by_reason"]["unsupported_structure"]:
            sys.exit(4)
    if a.stage in ("all", "traj"):
        c = build_trajectories(train_jsonl, traj_jsonl, a.model, a.seq_length, a.workers)
        print(json.dumps(c), flush=True)
    if a.stage in ("all", "check"):
        r = check_sample(train_jsonl, traj_jsonl, a.model, out_dir, a.check_rows, a.seq_length)
        print(json.dumps({"checked_rows": r["checked_rows"], "passed": r["passed"], "problems": len(r["problems"])}), flush=True)
        if r["problems"]:
            sys.exit(5)


if __name__ == "__main__":
    main()
