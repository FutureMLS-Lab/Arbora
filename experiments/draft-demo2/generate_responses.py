"""Pre-generate assistant responses for onlinesd user prompts.

onlinesd merged/*_train_shuffled.jsonl only contains user prompts (dataset
is designed for online speculative decoding — response generated at runtime).
SpecForge's trainer needs user+assistant pairs so loss_mask covers the
assistant span; without it loss=0 and the draft never learns.

This script runs the target (Qwen3-4B) greedy-decoded once per prompt,
appends {"role":"assistant","content":...} to each row, and writes a new
jsonl. Parallelized across GPUs via CUDA_VISIBLE_DEVICES + shard splitting.

Usage (one-GPU worker; call 8× in parallel via generate_responses.sh):
  python generate_responses.py \\
      --input  cache/dataset/onlinesd_chat_50k.jsonl \\
      --output cache/dataset/onlinesd_chat_50k_with_resp.part0.jsonl \\
      --num-shards 8 --shard-id 0 \\
      --target Qwen/Qwen3-4B \\
      --max-new-tokens 1024

Resumable: if output file exists, skip rows whose 'id' is already there.
"""

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")


def load_shard(input_jsonl, num_shards, shard_id):
    rows = []
    with open(input_jsonl) as f:
        for i, line in enumerate(f):
            if i % num_shards != shard_id:
                continue
            rows.append(json.loads(line))
    return rows


def already_done_ids(output_jsonl):
    """Return set of ids whose generation has been persisted.

    [F2 codex fix] Accept any non-empty scalar id (str or int) and store as
    str. Previously only non-empty str was kept; rows with integer ids
    would lose their resume protection.
    """
    if not Path(output_jsonl).exists():
        return set()
    done = set()
    with open(output_jsonl) as f:
        for line in f:
            try:
                row_id = json.loads(line).get("id")
            except Exception:
                continue
            if row_id is None:
                continue
            # Normalise to str so resume works regardless of input id type
            s = str(row_id).strip()
            if s:
                done.add(s)
    return done


def _row_id_key(row):
    """Same normalisation as already_done_ids — str(id).strip() or empty."""
    rid = row.get("id")
    if rid is None:
        return ""
    return str(rid).strip()


def _extract_user_prompt(convs):
    """Pick the user prompt. Prefer role='user', fall back to first non-system
    turn. [F3 codex fix] Matches benchmarks/benchmarker/onlinesd.py semantics
    so α_k and bench use the same prompt extraction rule across the pipeline.
    """
    if not convs:
        return ""
    for turn in convs:
        if turn.get("role") == "user":
            return turn.get("content", "") or ""
    for turn in convs:
        if turn.get("role") != "system":
            return turn.get("content", "") or ""
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--num-shards", type=int, required=True)
    ap.add_argument("--shard-id", type=int, required=True)
    ap.add_argument("--target", default="Qwen/Qwen3-4B")
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=64,
                    help="prompts fed to sglang engine per batch")
    ap.add_argument("--mem-fraction-static", type=float, default=0.85)
    args = ap.parse_args()

    rows = load_shard(args.input, args.num_shards, args.shard_id)
    done = already_done_ids(args.output)
    # Rows without an id never enter `done` → always retried.
    todo = [r for r in rows if _row_id_key(r) == "" or _row_id_key(r) not in done]
    print(f"[shard {args.shard_id}/{args.num_shards}] total={len(rows)} "
          f"done={len(done)} todo={len(todo)}")

    if not todo:
        print(f"[shard {args.shard_id}] nothing to do")
        return

    # Lazy imports so --help works without sglang
    import sglang as sgl
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.target)

    # Build target-model chat-templated prompts
    def to_chat_prompt(user_msg):
        return tok.apply_chat_template(
            [{"role": "user", "content": user_msg}],
            tokenize=False,
            add_generation_prompt=True,
        )

    print(f"[shard {args.shard_id}] loading sglang Engine ({args.target})...")
    engine = sgl.Engine(
        model_path=args.target,
        tp_size=1,
        dtype="bfloat16",
        mem_fraction_static=args.mem_fraction_static,
        trust_remote_code=False,
        log_level="warning",
    )

    sampling = {
        "temperature": 0.0,
        "top_p": 1.0,
        "max_new_tokens": args.max_new_tokens,
    }

    # Stream-append so resume works even after a crash mid-batch
    t0 = time.time()
    total_tokens = 0
    mode = "a" if Path(args.output).exists() else "w"
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    fout = open(args.output, mode)

    try:
        for start in range(0, len(todo), args.batch_size):
            batch = todo[start : start + args.batch_size]
            prompts = []
            for r in batch:
                # Use shared helper so this script, onlinesd benchmarker,
                # and eval_per_token_accept.py all see the same prompt.
                user_content = _extract_user_prompt(r.get("conversations", []))
                prompts.append(to_chat_prompt(user_content))

            outs = engine.generate(prompts, sampling)
            # sglang returns list[dict] with "text" field
            for r, out in zip(batch, outs):
                response = out.get("text", "") if isinstance(out, dict) else str(out)
                r.setdefault("conversations", [])
                r["conversations"].append(
                    {"role": "assistant", "content": response}
                )
                fout.write(json.dumps(r, ensure_ascii=False) + "\n")
                total_tokens += len(tok.encode(response))
            fout.flush()

            done_n = start + len(batch)
            dt = time.time() - t0
            tok_s = total_tokens / max(dt, 1e-6)
            eta = (len(todo) - done_n) / max(done_n, 1) * dt
            print(
                f"[shard {args.shard_id}] {done_n}/{len(todo)} "
                f"tok/s={tok_s:.0f} elapsed={dt:.0f}s ETA={eta:.0f}s",
                flush=True,
            )
    finally:
        fout.close()
        try:
            engine.shutdown()
        except Exception:
            pass

    print(f"[shard {args.shard_id}] done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
