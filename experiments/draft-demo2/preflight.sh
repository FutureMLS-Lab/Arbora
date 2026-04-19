#!/bin/bash
# ============================================================================
# Preflight for draft-demo2 — only checks what demo2 adds on top of demo1.
# demo1 already validated: conda env, target model, tokenizer, trainer, sglang,
# GPU cluster. Do NOT re-check those.
#
# NO GPU required. Run on login node before submitting training.
# ============================================================================

set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"

PASS=0; FAIL=0
ok()   { echo "  [PASS] $1"; PASS=$((PASS+1)); }
fail() { echo "  [FAIL] $1"; FAIL=$((FAIL+1)); }

echo ">> [1/3] onlinesd jsonls"
CACHE_DS="cache/dataset"
TRAIN_DS=(chat code commonsense finance math mixed)
EVAL_DS=(chat code commonsense finance math)
for d in "${TRAIN_DS[@]}"; do
    f="$CACHE_DS/onlinesd_${d}_50k.jsonl"
    if [[ -s "$f" ]]; then
        n=$(wc -l < "$f")
        [[ $n -ge 49000 ]] && ok "train $f (N=$n)" || fail "train $f only N=$n — expected ~50K, normalize() maybe dropped too many rows"
    else
        fail "missing $f — run prepare_data.py"
    fi
done
for d in "${EVAL_DS[@]}"; do
    f="$CACHE_DS/onlinesd_eval_${d}.jsonl"
    [[ -s "$f" ]] && ok "eval  $f (N=$(wc -l < $f))" || fail "missing $f"
done

echo ">> [2/3] jsonl schema"
python - <<'PY' || fail "jsonl schema invalid"
import json, sys
for p in ["cache/dataset/onlinesd_chat_50k.jsonl",
         "cache/dataset/onlinesd_eval_chat.jsonl"]:
    with open(p) as f:
        row = json.loads(next(f))
    assert "conversations" in row and row["conversations"], p
    assert row["conversations"][0].get("role") in ("user", "system"), p
    assert row["conversations"][0].get("content"), p
print("  schema OK")
PY
[[ $? -eq 0 ]] && ok "jsonl schema OK"

echo ">> [3/3] OnlineSD benchmarker registers + reads our jsonl"
python - <<'PY' || fail "OnlineSD benchmarker broken"
from benchmarks.benchmarker import BENCHMARKS
assert "onlinesd" in BENCHMARKS.benchmarks
bm = BENCHMARKS.get("onlinesd")(num_samples=3, subset=["chat"])
questions, _ = bm.load_data()
assert len(questions) == 3 and questions[0]["question"]
print("  onlinesd benchmarker OK, sample q len:", len(questions[0]["question"]))
PY
[[ $? -eq 0 ]] && ok "OnlineSD benchmarker OK"

echo ""
echo "preflight: PASS=$PASS  FAIL=$FAIL"
[[ $FAIL -gt 0 ]] && { echo "fix above before training"; exit 1; }
echo "green — submit training"
