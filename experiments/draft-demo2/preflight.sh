#!/bin/bash
# ============================================================================
# Pre-flight validation for draft-demo2.
#
# Run this ONCE before kicking off the 14h training run.  It checks every
# moving part that could silently fail overnight:
#   1. HF access + mirror reachability
#   2. Target model cache warm-up + tokenizer + chat template
#   3. onlinesd data jsonls exist & are non-empty & well-formed
#   4. draft config loads via AutoDraftModelConfig
#   5. 1-step training dry-run (no real optimizer, catches OOM/config errors)
#   6. OnlineSD benchmarker registration & jsonl path discovery
#
# Usage:
#   bash experiments/draft-demo2/preflight.sh          # full check
#   bash experiments/draft-demo2/preflight.sh --quick  # skip train dry-run
# ============================================================================

set -euo pipefail
QUICK=0
[[ "${1:-}" == "--quick" ]] && QUICK=1

eval "$(/data/home/chuyi2024/miniconda3/bin/conda shell.bash hook)" 2>/dev/null || true
conda activate specforge 2>/dev/null || true
export HF_ENDPOINT=https://hf-mirror.com
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"

PASS=0
FAIL=0
ok()   { echo "  [PASS] $1"; PASS=$((PASS+1)); }
fail() { echo "  [FAIL] $1"; FAIL=$((FAIL+1)); }

echo "================================================================"
echo " draft-demo2 preflight | $(date)"
echo "================================================================"

# ---- 1. HF mirror reachability ---------------------------------------------
echo ">> [1/6] HF mirror reachability"
if curl -sS --max-time 8 -o /dev/null -w "%{http_code}" "$HF_ENDPOINT/api/models/Qwen/Qwen3-4B" | grep -q "^200$"; then
    ok "HF mirror reachable ($HF_ENDPOINT)"
else
    fail "HF mirror NOT reachable — set HF_ENDPOINT or fix network"
fi

# ---- 2. Target model + tokenizer + chat template ---------------------------
echo ">> [2/6] Target model & tokenizer"
python - <<'PY' || fail "target load failed"
import os
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
from transformers import AutoTokenizer, AutoConfig
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")
cfg = AutoConfig.from_pretrained("Qwen/Qwen3-4B")
assert cfg.num_hidden_layers == 36, f"expected 36 layers got {cfg.num_hidden_layers}"
# exercise qwen chat template
msgs = [{"role": "user", "content": "hello"}]
ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
assert len(ids) > 0
print(f"    tokenizer vocab={len(tok)} cfg.num_layers={cfg.num_hidden_layers}")
PY
[[ $? -eq 0 ]] && ok "target tokenizer + chat template OK"

# ---- 3. onlinesd data jsonls ----------------------------------------------
echo ">> [3/6] onlinesd data files"
CACHE_DS="cache/dataset"
ALL_DOMAINS=(chat code commonsense finance math)
MISS=0
for d in "${ALL_DOMAINS[@]}"; do
    f="$CACHE_DS/onlinesd_${d}_50k.jsonl"
    if [[ -s "$f" ]]; then
        n=$(wc -l < "$f")
        if [[ $n -ge 40000 ]]; then
            ok "train  $f  (N=$n)"
        else
            fail "train  $f only N=$n — expected ~50K"
            MISS=$((MISS+1))
        fi
    else
        fail "missing train file $f  — run prepare_data.py"
        MISS=$((MISS+1))
    fi
done
f="$CACHE_DS/onlinesd_mixed_50k.jsonl"
if [[ -s "$f" ]]; then ok "train  $f  (N=$(wc -l < $f))"; else fail "missing $f"; MISS=$((MISS+1)); fi

for d in "${ALL_DOMAINS[@]}"; do
    f="$CACHE_DS/onlinesd_eval_${d}.jsonl"
    if [[ -s "$f" ]]; then
        n=$(wc -l < "$f")
        ok "eval   $f  (N=$n)"
    else
        fail "missing eval file $f — run prepare_data.py"
        MISS=$((MISS+1))
    fi
done

# Sanity: first row shape
if [[ -f "$CACHE_DS/onlinesd_chat_50k.jsonl" ]]; then
    python - <<'PY' || fail "jsonl format invalid"
import json
with open("cache/dataset/onlinesd_chat_50k.jsonl") as f:
    row = json.loads(next(f))
assert "conversations" in row and isinstance(row["conversations"], list)
assert row["conversations"][0].get("role") in ("user", "system")
print("    first train row OK:", list(row.keys()))
PY
    [[ $? -eq 0 ]] && ok "jsonl schema OK"
fi

# ---- 4. draft config + benchmarker import ---------------------------------
echo ">> [4/6] draft config + OnlineSD benchmarker"
python - <<'PY' || fail "draft config / benchmarker import failed"
import os
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
from specforge import AutoDraftModelConfig
cfg = AutoDraftModelConfig.from_file("configs/qwen3-4b-eagle3.json")
assert cfg.hidden_size == 2560, cfg.hidden_size
print(f"    draft cfg: hidden={cfg.hidden_size}, draft_vocab={cfg.draft_vocab_size}")

from benchmarks.benchmarker import BENCHMARKS
assert "onlinesd" in BENCHMARKS.benchmarks, "onlinesd not registered"
bm = BENCHMARKS.get("onlinesd")(num_samples=3, subset=["chat"])
questions, _ = bm.load_data()
assert len(questions) > 0
print(f"    onlinesd benchmarker: loaded {len(questions)} chat prompts")
PY
[[ $? -eq 0 ]] && ok "draft cfg + benchmarker OK"

# ---- 5. 1-step training dry-run (quick mode skips this) -------------------
if [[ $QUICK -eq 0 ]]; then
    echo ">> [5/6] 1-step training dry-run (requires 8 GPUs, ~2 min)"
    if [[ ! -f "cache/dataset/onlinesd_chat_50k.jsonl" ]]; then
        fail "skip dry-run — missing cache/dataset/onlinesd_chat_50k.jsonl"
    else
        TMP_OUT=$(mktemp -d -t sfdemo2-XXXX)
        set +e
        torchrun --standalone --nproc_per_node 8 scripts/train_eagle3.py \
            --target-model-path Qwen/Qwen3-4B \
            --draft-model-config ./configs/qwen3-4b-eagle3.json \
            --train-data-path ./cache/dataset/onlinesd_chat_50k.jsonl \
            --output-dir "$TMP_OUT" \
            --num-epochs 1 --max-num-steps 2 \
            --batch-size 2 --learning-rate 1e-4 \
            --max-length 4096 --warmup-ratio 0.03 --max-grad-norm 0.5 \
            --ttt-length 7 --chat-template qwen --cache-dir ./cache \
            --tp-size 1 --target-model-backend sglang \
            --log-interval 1 --save-interval 100000 \
            --report-to none --seed 42 \
            > "$TMP_OUT/dryrun.log" 2>&1
        RC=$?
        set -e
        if [[ $RC -eq 0 ]]; then
            ok "2-step training dry-run OK"
        else
            fail "training dry-run FAILED rc=$RC — see $TMP_OUT/dryrun.log"
            tail -50 "$TMP_OUT/dryrun.log"
        fi
    fi
else
    echo ">> [5/6] training dry-run SKIPPED (--quick)"
fi

# ---- 6. ckpt-glob pattern sanity (used in bench/alpha shells) ------------
echo ">> [6/6] ckpt-glob regex on dummy paths"
mkdir -p /tmp/demo2-ckpt-test/chat/epoch_0_step_3125
mkdir -p /tmp/demo2-ckpt-test/chat/epoch_5_step_18750
touch /tmp/demo2-ckpt-test/chat/epoch_5_step_18750/config.json
touch /tmp/demo2-ckpt-test/chat/epoch_0_step_3125/config.json
last=""
for d in $(ls -d /tmp/demo2-ckpt-test/chat/epoch_*_step_* 2>/dev/null | sort -V); do
    [[ -f "$d/config.json" ]] && last="$d"
done
rm -rf /tmp/demo2-ckpt-test
if [[ "$(basename "$last")" == "epoch_5_step_18750" ]]; then
    ok "ckpt-glob picks the final epoch correctly"
else
    fail "ckpt-glob returned unexpected last='$last'"
fi

echo "================================================================"
echo " preflight: PASS=$PASS  FAIL=$FAIL"
echo "================================================================"
if [[ $FAIL -gt 0 ]]; then
    echo "FIX the failures above before running the 14h training matrix."
    exit 1
fi
echo "All green — safe to submit experiments/draft-demo2/train.sh"
