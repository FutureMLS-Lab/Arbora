#!/usr/bin/env python3
"""SWE-500 evaluation set: the 500 SWE-bench Verified trajectories of SWE-agent-LM-32B
(s3://swe-bench-submissions/verified/20250511_sweagent_lm_32b/trajs/, public HTTPS), one assistant turn each at
position 0.1/0.3/0.5/0.7/0.9 by i mod 5 of the instance order, context by swe_context.build_context.

Writes the evaluation JSONL (id, domain "swe", conversations = context + the reference assistant turn, which is never
sent; the server receives the context only) and a small fingerprint file <output>.contract.json.

usage: build_swe500.py --cache <download dir> --output swe500.jsonl --tokenizer <Qwen3-8B dir>
"""

import argparse, hashlib, json, re, sys, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import swe_context as sc

BUCKET = "https://swe-bench-submissions.s3.amazonaws.com"
PREFIX = "verified/20250511_sweagent_lm_32b/trajs/"
POSITIONS = (0.1, 0.3, 0.5, 0.7, 0.9)


def list_keys():
    keys, token = [], None
    while True:
        q = {"list-type": "2", "prefix": PREFIX}
        if token:
            q["continuation-token"] = token
        xml = urllib.request.urlopen(f"{BUCKET}/?{urllib.parse.urlencode(q)}", timeout=60).read().decode()
        keys += re.findall(r"<Key>([^<]+\.traj)</Key>", xml)
        m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", xml)
        if not m:
            return sorted(keys)
        token = m.group(1)


def fetch(key, cache: Path):
    path = cache / key.rsplit("/", 1)[1]
    if not path.exists():
        path.write_bytes(urllib.request.urlopen(f"{BUCKET}/{urllib.parse.quote(key)}", timeout=120).read())
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cache", type=Path, required=True, help="directory for the downloaded .traj files")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--tokenizer", required=True, help="Qwen/Qwen3-8B directory or id")
    a = ap.parse_args()
    if a.output.exists():
        sys.exit(f"refusing to overwrite {a.output}")
    a.cache.mkdir(parents=True, exist_ok=True)
    keys = list_keys()
    if len(keys) != 500:
        sys.exit(f"expected 500 trajectories, listed {len(keys)}")
    with ThreadPoolExecutor(32) as ex:
        paths = list(ex.map(lambda k: fetch(k, a.cache), keys))
    from transformers import AutoTokenizer
    seg = sc.Segmenter(AutoTokenizer.from_pretrained(a.tokenizer))
    rows, lengths, digest = [], [], hashlib.sha256()
    for i, path in enumerate(paths):
        instance = path.stem
        msgs = sc.normalize(json.loads(path.read_text())["history"])
        t = sc.assistant_index(msgs, POSITIONS[i % 5])
        ctx, n = sc.build_context(msgs, t, seg)
        lengths.append(n)
        conv = ctx + [{"role": "assistant", "content": msgs[t]["content"]}]
        rows.append({"id": instance, "domain": "swe", "position": POSITIONS[i % 5], "target": t, "prompt_tokens": n,
                     "conversations": conv})
        prompt = json.dumps(conv[1:-1], ensure_ascii=False, separators=(",", ":"))
        digest.update(json.dumps({"id": instance, "prompt": prompt}, ensure_ascii=False,
                                 separators=(",", ":")).encode("utf-8") + b"\n")
    with a.output.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    file_sha = hashlib.sha256(a.output.read_bytes()).hexdigest()
    contract = {"name": "swe500", "prompt_count": 500, "required_roles": "system-multiturn", "domain_counts": {"swe": 500},
                "eval_dataset_fingerprint": f"sha256:{file_sha}", "ordered_id_prompt_sha256": f"sha256:{digest.hexdigest()}",
                "source": f"{BUCKET}/{PREFIX}", "positions": POSITIONS, "context_tokens": sc.CONTEXT_TOKENS}
    a.output.with_suffix(".contract.json").write_text(json.dumps(contract, indent=1) + "\n")
    lengths.sort()
    print(json.dumps({"rows": len(rows), "prompt_tokens_p50_p90_max": [lengths[250], lengths[450], lengths[-1]],
                      "over_limit": sum(x > sc.CONTEXT_TOKENS for x in lengths)}))


if __name__ == "__main__":
    main()
