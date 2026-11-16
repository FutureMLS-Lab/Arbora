#!/usr/bin/env bash
# Build the six public evaluation sets: HumanEval, MT-Bench turn 1, MT-Bench turn 2, GSM8K, MATH-500, MBPP.
set -euo pipefail

usage() {
  cat <<'EOF'
usage: build_public_sets.sh base
       build_public_sets.sh turn2 <qwen3-8b|qwen3.8-27b>

base   (CPU, network) download the five datasets to arbora/data/public/source/ and build
       arbora/data/public/built/{gsm8k,math500,humaneval,mbpp_full,mt_bench_turn1}.jsonl (+ .contract.json).
turn2  (GPU) start the target alone on SGLang, generate its frozen MT-Bench turn-1 answers (thinking on, greedy,
       up to 512 tokens) into arbora/data/public/frozen/mtbench_turn1_<target>_thinkon.jsonl, then build
       arbora/data/public/built/mt_bench_turn2_<target>.jsonl. For qwen3.8-27b it also writes arbora/data/public/built/pub6.jsonl,
       the six Qwen3.8-27B sets in one file (domain = set name).
Server settings: qwen3-8b on 1 H100 80GB with the qwen3-8b serving stack (bf16, fa4 attention, mem fraction 0.85,
CUDA graphs and radix cache off); qwen3.8-27b on 2 H100 80GB with envs/sglang-main (tensor parallel 2, bf16,
mem fraction 0.85, radix cache off).
Environment:
  PYTHON_AURORA        python of the aurora env (default: <repo>/envs/aurora/bin/python)
  PYTHON_SGLANG_MAIN   python of the sglang-main env (default: <repo>/envs/sglang-main/bin/python)
  ARBORA_BUILD         serving stacks (default: <repo>/build); the qwen3-8b stack is <ARBORA_BUILD>/serving/qwen3-8b
  ARBORA_FA_SITE       optional extra site directory with flash_attn (cute) and the CUTLASS DSL
  TARGET               target model, HF id or local directory (default: Qwen/Qwen3-8B or Qwen/Qwen3.8-27B); the
                       same string is recorded in the turn-1 manifest and checked when turn 2 is built
  PORT                 server port (default: 31000)
  CUDA_VISIBLE_DEVICES GPUs for the server (default: 0, or 0,1 for qwen3.8-27b)
EOF
}

case "${1:-}" in -h|--help|"") usage; [[ -n "${1:-}" ]] && exit 0 || exit 2;; esac
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../../.." && pwd)
SRC=$HERE/source
BUILT=$HERE/built
FROZEN_DIR=$HERE/frozen
PY_AURORA=${PYTHON_AURORA:-${ARBORA_ENVS:-$REPO/envs}/aurora/bin/python}

case "$1" in
  base)
    "$PY_AURORA" "$HERE/stage_public_parquet.py" --public "$SRC"
    for s in gsm8k math500 humaneval mbpp_full mt_bench_turn1; do
      "$PY_AURORA" "$HERE/build_public_eval.py" --public "$SRC" --dataset "$s" --output "$BUILT/$s.jsonl"
    done
    ;;
  turn2)
    M=${2:?target: qwen3-8b or qwen3.8-27b}
    PORT=${PORT:-31000}
    export TOKENIZERS_PARALLELISM=false PYTHONNOUSERSITE=1
    case "$M" in
      qwen3-8b)
        T=${TARGET:-Qwen/Qwen3-8B}
        PY=$PY_AURORA
        PP=${ARBORA_BUILD:-$REPO/build}/serving/qwen3-8b
        if [[ -n "${ARBORA_FA_SITE:-}" ]]; then
          PP="$PP:$ARBORA_FA_SITE:$ARBORA_FA_SITE/nvidia_cutlass_dsl/python_packages"
        fi
        export PYTHONPATH="$PP${PYTHONPATH:+:$PYTHONPATH}" SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1
        export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
        SERVER=(--tp-size 1 --dtype bfloat16 --attention-backend fa4 --mem-fraction-static 0.85
                --disable-cuda-graph --disable-radix-cache --skip-server-warmup) ;;
      qwen3.8-27b)
        T=${TARGET:-Qwen/Qwen3.8-27B}
        PY=${PYTHON_SGLANG_MAIN:-${ARBORA_ENVS:-$REPO/envs}/sglang-main/bin/python}
        export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
        SERVER=(--tp-size 2 --dtype bfloat16 --mem-fraction-static 0.85 --disable-radix-cache --skip-server-warmup) ;;
      *) usage; exit 2 ;;
    esac
    FROZEN=$FROZEN_DIR/mtbench_turn1_${M}_thinkon.jsonl
    OUT=$BUILT/mt_bench_turn2_$M.jsonl
    mkdir -p "$FROZEN_DIR"
    if [[ ! -e "$FROZEN" ]]; then
      setsid "$PY" -m sglang.launch_server --model-path "$T" --host 127.0.0.1 --port "$PORT" "${SERVER[@]}" \
        > "$FROZEN_DIR/server_$M.log" 2>&1 &
      SPID=$!
      trap 'kill -TERM -- -"$SPID" 2>/dev/null || kill -TERM "$SPID" 2>/dev/null || true' EXIT
      for _ in $(seq 1 450); do curl -fsS "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break; sleep 2; done
      curl -fsS "http://127.0.0.1:$PORT/health" >/dev/null || { echo "server never became healthy" >&2; exit 4; }
      "$PY" "$HERE/generate_mtbench_turn1.py" --public "$SRC" --server-url "http://127.0.0.1:$PORT" --model "$T" \
        --target-path "$T" --enable-thinking true --max-tokens 512 --output "$FROZEN"
      kill -TERM -- -"$SPID" 2>/dev/null || true
    fi
    "$PY" "$HERE/build_public_eval.py" --public "$SRC" --dataset mt_bench_turn2 --output "$OUT" \
      --frozen-turn1 "$FROZEN" --expect-target "$T" --expect-thinking true
    if [[ "$M" == qwen3.8-27b ]]; then
      python3 "$HERE/build_pub6.py" --built-dir "$BUILT" --turn2 "$OUT" --output "$BUILT/pub6.jsonl"
    fi
    ;;
  *) usage; exit 2 ;;
esac
