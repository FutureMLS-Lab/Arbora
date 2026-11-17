#!/usr/bin/env bash
# Start one SGLang server for a target and one row (method); runs in the foreground. 16 positions
# drafted and 16 tokens verified per step.
#
#   TARGET_MODEL=<dir> DRAFT=<dir> arbora/serving/serve.sh TARGET ROW [extra sglang args]
#
#   TARGET  qwen3-8b, qwen3.8-27b   stacks d2-* (SGLang main f5866545), environment sglang-main, TP 1 / 2
#           minimax-m3.1-flash      stack minimax (SGLang main 03aba9e), environment sglang-glm, TP 8
#   ROW     target                  the target alone (DRAFT not used)
#           dflash2                 DRAFT: a DFlash2 drafter (released, or the hf/ export of a run); its selector, one chain
#           ddtree                  DRAFT: the same; a tree from the drafter's per-position probabilities (DDTree)
#           arbora-no-experts       DRAFT: run.sh serving-files' drafter-path-scorer; the path scorer's tree
#           arbora                  DRAFT: run.sh serving-files' experts-path-scorer; every expert drafts a pass, one tree
#                                   scored by the path scorer
# Environment: GPUS (CUDA_VISIBLE_DEVICES; default 0, 0,1 and 0-7 by target), PORT (31000), ARBORA_ENVS, ARBORA_BUILD,
#   CUDA_DRIVER_LIB_DIR (a directory holding only the CUDA driver libraries; becomes LD_LIBRARY_PATH), SAMPLE_TEMP and
#   SAMPLE_SEED (Qwen rows with a drafter: the target samples at this temperature, stacks d2-*-samp), ONLINE=1 (Qwen
#   rows dflash2 and arbora: the stack with the in-place reload of online learning, arbora/online/run_live.sh),
#   EXPERT_IDS (Qwen row arbora: the experts that draft, comma-separated; default all) and FIRST_DRAFT_SHARED=1 (the
#   first draft is the drafter without an expert; e.g. EXPERT_IDS=0,8 FIRST_DRAFT_SHARED=1 serves two drafts, the
#   drafter alone and the drafter with expert 8).
set -euo pipefail
[[ ${1:-} == -h || ${1:-} == --help || $# -lt 2 ]] && { sed -n '2,/^set /{/^#/p}' "$0"; [[ $# -ge 2 ]] || exit 2; exit 0; }
TARGET=$1 ROW=$2; shift 2
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); ROOT=$(cd "$HERE/../.." && pwd)
ENVS=${ARBORA_ENVS:-$ROOT/envs}; BUILD=${ARBORA_BUILD:-$ROOT/build}
: "${TARGET_MODEL:?set TARGET_MODEL}"
case $ROW in target|dflash2|ddtree|arbora-no-experts|arbora) ;; *) echo "unknown row $ROW" >&2; exit 2 ;; esac
[[ $ROW == target ]] || : "${DRAFT:?set DRAFT}"
experts() { python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['num_specialists'])" "$DRAFT/config.json"; }

ENVS_ROW=()
case $TARGET in
  qwen3-8b|qwen3.8-27b)
    PY=$ENVS/sglang-main/bin/python
    if [[ $TARGET == qwen3-8b ]]; then TP=1; DEF_GPUS=0; else TP=2; DEF_GPUS=0,1; fi
    case $ROW in
      target|dflash2) STACK=d2-chain ;;
      ddtree) STACK=d2-tree; ENVS_ROW=(ARBORA_D2_TREE=1 ARBORA_D2_TREE_SCORE=ddtree ARBORA_D2M_BUILD=sort) ;;
      arbora-no-experts) STACK=d2-tree
        ENVS_ROW=(ARBORA_D2_TREE=1 ARBORA_D2_TREE_SCORE=selector ARBORA_D2M_BUILD=sort ARBORA_D2M_TAIL=fused) ;;
      arbora) STACK=d2-arbora-experts; N=$(experts); IDS=${EXPERT_IDS:-$(seq -s, 0 $((N - 1)))}
        ENVS_ROW=(ARBORA_D2_TREE=1 ARBORA_D2_TREE_SCORE=selector ARBORA_D2_DRAFTERS=$(tr ',' '\n' <<< "$IDS" | grep -c .)
                  ARBORA_D2_NO_DRAFTER0=1 ARBORA_D2_DRAFTER_EXPERTS=$IDS ARBORA_D2M_EXPERTS=marlin ARBORA_D2M_STREAM=1
                  ARBORA_D2M_BUILD=sort ARBORA_D2M_TAIL=fused ARBORA_D2M_EXPAND=triton ARBORA_D2M_LMH=triton
                  ARBORA_D2M_TARGET_OPT=1 ARBORA_D2M_FEXP=1)
        # the INT4 experts in their own fused kernels on a second CUDA stream, beside the frozen MLP on cuBLAS (FEXP,
        # compiled for the model's dimensions); Qwen3-8B is also
        # faster with the fused q/k norm (QKNR) and, at TP 1, with the fused lm_head + top-16 kernel that TP 2 already
        # uses (LMH_TP1; Qwen3.8-27B's path is unchanged)
        [[ $TARGET == qwen3-8b ]] && ENVS_ROW+=(ARBORA_D2M_QKNR=1 ARBORA_D2M_LMH_TP1=1)
        [[ -z ${FIRST_DRAFT_SHARED:-} ]] || ENVS_ROW+=(ARBORA_D2_SHARED_DRAFTER=1) ;;
    esac
    ARGS=(--dtype bfloat16 --mem-fraction-static 0.85 --disable-radix-cache --max-running-requests 16 --cuda-graph-max-bs 16)
    SPEC=() ;;
  minimax-m3.1-flash)
    PY=$ENVS/sglang-glm/bin/python; STACK=minimax; TP=8; DEF_GPUS=0,1,2,3,4,5,6,7
    case $ROW in
      ddtree) ENVS_ROW=(ARBORA_D2_TREE=1 ARBORA_D2_TREE_SCORE=ddtree ARBORA_D2M_BUILD=sort ARBORA_D2_GLM_HOST=1) ;;
      arbora-no-experts)
        ENVS_ROW=(ARBORA_D2_TREE=1 ARBORA_D2_TREE_SCORE=selector ARBORA_D2M_BUILD=sort ARBORA_D2M_TAIL=fused ARBORA_D2_GLM_HOST=1) ;;
      arbora) N=$(experts)
        ENVS_ROW=(ARBORA_D2_TREE=1 ARBORA_D2_TREE_SCORE=selector ARBORA_D2M_BUILD=sort ARBORA_D2M_TAIL=fused ARBORA_D2_GLM_HOST=1
                  ARBORA_D2_DRAFTERS=$N ARBORA_D2_NO_DRAFTER0=1 ARBORA_D2_DRAFTER_EXPERTS=$(seq -s, 0 $((N - 1)))
                  ARBORA_D2M_EXPERTS=marlin ARBORA_D2M_STREAM=1) ;;
    esac
    ARGS=(--trust-remote-code --mem-fraction-static 0.85 --context-length 16384 --cuda-graph-backend-prefill breakable
          --disable-radix-cache --max-running-requests 16 --cuda-graph-max-bs-decode 16)
    SPEC=(--speculative-draft-model-quantization unquant) ;;
  *) echo "unknown target $TARGET" >&2; exit 2 ;;
esac
if [[ -n ${SAMPLE_TEMP:-} ]]; then
  [[ $STACK == d2-* && $ROW != target ]] || { echo "SAMPLE_TEMP: Qwen rows with a drafter" >&2; exit 2; }
  STACK=$STACK-samp; ENVS_ROW+=(ARBORA_SAMPLE_TEMP=$SAMPLE_TEMP ARBORA_SAMPLE_SEED=${SAMPLE_SEED:-0})
fi
if [[ ${ONLINE:-0} == 1 ]]; then
  [[ $STACK == d2-chain || $STACK == d2-arbora-experts ]] || { echo "ONLINE=1: rows dflash2 and arbora of the Qwen targets" >&2; exit 2; }
  STACK=$STACK-online
fi
[[ -d $BUILD/serving/$STACK/sglang ]] || { echo "missing $BUILD/serving/$STACK (arbora/serving/build_serving.py $STACK)" >&2; exit 3; }
ARGS=(--model-path "$TARGET_MODEL" --host 127.0.0.1 --port "${PORT:-31000}" --tp-size "$TP" "${ARGS[@]}")
[[ $ROW == target ]] || ARGS+=(--speculative-algorithm DFLASH --speculative-draft-model-path "$DRAFT"
                               --speculative-num-draft-tokens 16 "${SPEC[@]}")
export PYTHONPATH=$BUILD/serving/$STACK PYTHONNOUSERSITE=1 SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1 TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=${GPUS:-$DEF_GPUS} PATH="$(dirname "$PY"):$PATH"
[[ -z ${CUDA_DRIVER_LIB_DIR:-} ]] || export LD_LIBRARY_PATH=$CUDA_DRIVER_LIB_DIR TRITON_LIBCUDA_PATH=$CUDA_DRIVER_LIB_DIR
echo "$TARGET $ROW: stack $STACK, TP $TP, draft ${DRAFT:-none}"
exec env "${ENVS_ROW[@]}" "$PY" -m sglang.launch_server "${ARGS[@]}" "$@"
