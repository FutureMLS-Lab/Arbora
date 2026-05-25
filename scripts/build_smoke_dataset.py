"""
Build a tiny synthetic conversations dataset for the routed-EAGLE3 smoke
pipeline. Produces:
    <out>/aurora_baseline_round1_shuffled.jsonl   (Stage 1, all domains mixed)
    <out>/aurora_segments_train/{domain}.jsonl    (Stage 2/3, per-domain)
    <out>/aurora_segments_eval/{domain}.jsonl     (5×5 eval, per-domain)

Each jsonl row: {"conversations": [{"role": "...", "content": "..."}, ...],
                 "domain_id": int}

The conversations are deterministic templated text — not real chat data, but
sufficient to exercise the full training + eval pipeline end-to-end. Real
Aurora data plugs in by overriding --train-data-path and --domains-root
in the K8s job; this script only runs when no real data is provided.
"""

import argparse
import json
import random
from pathlib import Path

DOMAINS = ["math", "code", "commonsense", "finance", "chat"]
DOMAIN_TEMPLATES = {
    "math": [
        ("Solve for x: 3x + {a} = {b}.", "We have 3x = {bma}. So x = {x}."),
        ("Compute {a} + {b} step by step.", "{a} plus {b} equals {s}."),
        ("Factor x^2 - {a}.", "x^2 - {a} = (x - r)(x + r) where r^2 = {a}."),
    ],
    "code": [
        ("Write Python that adds two ints.", "def add(a, b):\n    return a + b"),
        ("In Python, reverse a list xs.", "return xs[::-1]"),
        ("Sort a list ascending in Python.", "return sorted(xs)"),
    ],
    "commonsense": [
        ("Why does ice float?", "Ice is less dense than liquid water."),
        ("Why is the sky blue?", "Shorter blue wavelengths scatter more in the atmosphere."),
        ("Why does a heavy ball sink?", "Its density exceeds the water it displaces."),
    ],
    "finance": [
        ("Compound interest formula.", "A = P * (1 + r/n)^(n*t)."),
        ("What is a P/E ratio?", "Price per share divided by earnings per share."),
        ("Define net present value.", "Sum of discounted future cash flows minus initial cost."),
    ],
    "chat": [
        ("Tell me a friendly hello.", "Hello! Hope your day is going well."),
        ("Can you help me draft an email?", "Of course — what is the topic and recipient?"),
        ("Suggest a weekend plan.", "How about a hike followed by a quiet dinner?"),
    ],
}


def _gen_conversation(domain: str, rng: random.Random) -> dict:
    user_t, assistant_t = rng.choice(DOMAIN_TEMPLATES[domain])
    a = rng.randint(2, 25)
    b = rng.randint(a + 1, a + 60)
    fields = {"a": a, "b": b, "bma": b - a, "x": round((b - a) / 3, 3), "s": a + b}
    user = user_t.format(**fields)
    assistant = assistant_t.format(**fields)
    return {
        "conversations": [
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
        "domain_id": DOMAINS.index(domain),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--per-domain-train", type=int, default=200)
    ap.add_argument("--per-domain-eval", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out_root = Path(args.output_dir)
    train_dir = out_root / "aurora_segments_train"
    eval_dir = out_root / "aurora_segments_eval"
    train_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)
    out_root.mkdir(parents=True, exist_ok=True)

    all_train: list = []
    for d in DOMAINS:
        train_rows = [_gen_conversation(d, rng) for _ in range(args.per_domain_train)]
        eval_rows = [_gen_conversation(d, rng) for _ in range(args.per_domain_eval)]
        with open(train_dir / f"{d}.jsonl", "w") as f:
            for r in train_rows:
                f.write(json.dumps(r) + "\n")
        with open(eval_dir / f"{d}.jsonl", "w") as f:
            for r in eval_rows:
                f.write(json.dumps(r) + "\n")
        all_train.extend(train_rows)

    rng.shuffle(all_train)
    with open(out_root / "aurora_baseline_round1_shuffled.jsonl", "w") as f:
        for r in all_train:
            f.write(json.dumps(r) + "\n")

    print(f"[smoke-data] wrote {len(all_train)} shuffled train rows + 5 domain train/eval splits → {out_root}")


if __name__ == "__main__":
    main()
