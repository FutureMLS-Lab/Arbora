#!/usr/bin/env python3
"""Row filter of a Qwen3-8B response file; kept rows are written as their original raw bytes, in order.

    filter_rows.py --input responses.jsonl --output train.jsonl --manifest manifest.json \
        --known-overlap-json public-overlap.json --eval-prompts eval.jsonl

Drops invalid rows, empty prompts/answers, rows matched by scan_public_overlap.py, rows whose normalized prompt is
an evaluation prompt, duplicate ids and duplicate whitespace-normalized prompts; every removal is listed in
removed-rows.jsonl next to the output. Rows whose structure is not exactly [user, assistant] are listed as
unsupported_structure and make the script exit 4 (the training loader is single-turn)."""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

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
    user, asst = conv
    u, a = user.get("content"), asst.get("content")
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
    with path.open("rb") as fh:
        for n, raw in enumerate(fh, 1):
            if not raw.strip():
                continue
            try:
                row = json.loads(raw)
            except json.JSONDecodeError as exc:
                sys.exit(f"invalid JSON in eval-prompts {path}:{n}: {exc}")
            conv = row.get("conversations")
            if not isinstance(conv, list):
                sys.exit(f"eval-prompts {path}:{n} must have a conversations list")
            parts = [norm(t["content"]) for t in conv if isinstance(t, dict) and t.get("role") == "user" and isinstance(t.get("content"), str)]
            prompt = "\n".join(parts)
            if not prompt:
                sys.exit(f"empty normalized user prompt for eval-prompts id {row.get('id', n)}")
            prompts.add(prompt)
    return prompts

def drop(handle, line_no, row_id, reason, kept_id=None):
    rec = {"line": line_no, "id": row_id, "reason": reason, **({} if kept_id is None else {"kept_id": kept_id})}
    handle.write(json.dumps(rec, ensure_ascii=False) + "\n")

def run(inp: Path, out: Path, man: Path, overlap_path: Path, eval_path: Path) -> dict:
    inp, out, man, overlap_path, eval_path = [p.resolve() for p in (inp, out, man, overlap_path, eval_path)]
    ledger = (out.parent / "removed-rows.jsonl").resolve()
    if len({inp, out, man, overlap_path, eval_path, ledger}) != 6:
        sys.exit("input, output, manifest, known-overlap-json, eval-prompts, and removed-rows resolved paths must be distinct")
    for path, label in ((out, "output"), (man, "manifest"), (ledger, "removed-rows")):
        if path.exists():
            sys.exit(f"refusing to overwrite existing {label}: {path}")
    known, evals = load_overlap(overlap_path); eval_prompts = load_eval_prompts(eval_path)
    out.parent.mkdir(parents=True, exist_ok=True); man.parent.mkdir(parents=True, exist_ok=True)
    n_src = n_out = 0; removed, seen_ids, seen_prompts, known_ex, pub_ex = Counter(), {}, {}, [], []
    with inp.open("rb") as inf, out.open("wb") as outf, ledger.open("w", encoding="utf-8") as remf:
        for line_no, raw in enumerate(inf, 1):
            n_src += 1
            try:
                row = json.loads(raw)
            except json.JSONDecodeError:
                drop(remf, line_no, None, "invalid_json"); removed["invalid_json"] += 1
                continue
            parsed = parse_row(row)
            if parsed is None or parsed == "unsupported_structure":
                rid = str(row["id"]) if isinstance(row, dict) and row.get("id") is not None and str(row.get("id")).strip() else None
                reason = "invalid_row" if parsed is None else "unsupported_structure"
                drop(remf, line_no, rid, reason); removed[reason] += 1
                continue
            rid, user, asst = parsed
            prompt = norm(user)
            reason = (
                "empty_prompt" if not user.strip() else
                "empty_assistant" if not asst.strip() else
                "known_overlap" if rid in known else
                "eval_prompt_overlap" if prompt in eval_prompts else
                "duplicate_id" if rid in seen_ids else
                "duplicate_prompt" if prompt in seen_prompts else None
            )
            if reason is None:
                seen_ids[rid] = seen_prompts[prompt] = rid
                outf.write(raw); n_out += 1
                continue
            kept = seen_ids[rid] if reason == "duplicate_id" else seen_prompts[prompt] if reason == "duplicate_prompt" else None
            drop(remf, line_no, rid, reason, kept_id=kept)
            removed[reason] += 1
            if reason == "known_overlap":
                known_ex.append(rid)
                pub_ex.extend(eid for eid in evals.get(rid, ()) if eid not in pub_ex)
    manifest = {
        "input": str(inp), "output": str(out), "manifest": str(man),
        "known_overlap_json": str(overlap_path), "eval_prompts": str(eval_path), "removed_rows": str(ledger),
        "outputs": {"jsonl": str(out), "manifest": str(man), "removed_rows": str(ledger)},
        "source_bytes": inp.stat().st_size, "output_bytes": out.stat().st_size,
        "source_rows": n_src, "output_rows": n_out, "modified_content_rows": 0,
        "removed_by_reason": {k: int(removed[k]) for k in REASONS},
        "output_distinct_ids": len(seen_ids), "output_distinct_prompts": len(seen_prompts),
        "original_relative_order_preserved": True,
        "known_overlap_train_ids_listed": sorted(known), "known_overlap_train_ids_excluded": known_ex,
        "known_overlap_public_eval_ids_excluded": pub_ex, "eval_prompt_count": len(eval_prompts),
    }
    man.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for flag in ("--input", "--output", "--manifest", "--known-overlap-json", "--eval-prompts"):
        p.add_argument(flag, required=True)
    a = p.parse_args(argv)
    m = run(Path(a.input), Path(a.output), Path(a.manifest), Path(a.known_overlap_json), Path(a.eval_prompts))
    print(json.dumps({k: m[k] for k in ("source_rows", "output_rows", "removed_by_reason")}))
    if m["removed_by_reason"]["unsupported_structure"]:
        sys.exit(4)

if __name__ == "__main__":
    main()
