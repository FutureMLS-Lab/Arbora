# Serving configuration of every (model, method) pair of the paper (sourced by launch_server.sh, not executed).
#
# configure_method MODEL METHOD sets:
#   STACK            build/serving/<STACK>: the patched SGLang tree put first on PYTHONPATH
#   PYENV            Python environment (aurora | sglang-main | sglang-glm)
#   TP               tensor-parallel size
#   CLIENT           chat (model qwen3-8b-dflash: /v1/chat/completions, AL from the server's acceptance trace)
#                    or generate (/generate, AL = completion tokens / verify steps from the response metadata)
#   TARGET_PATH, DRAFT_PATH   model and draft (DRAFT_PATH empty without a drafter)
#   METHOD_ENV       array of NAME=VALUE switches exported to the server
#   SERVER_ARGS      array of server flags besides --model-path / --host / --port / --tp-size
#   HEALTH_TIMEOUT   seconds to wait for the server
#   WARM_PROMPTS, FLUSH_BEFORE   upstream runs (n-gram reference): uncounted prompts before the measured pass, then
#                    POST /flush_cache
#
# Inputs (environment, all optional):
#   TOKENS_PER_STEP  tokens verified per step N (default 16). On Qwen3-8B and Qwen3.8-27B setting it selects the
#                    configuration of the tokens-per-step sweep (draft block fixed at 16, own stack for the Arbora experts).
#   EXPERTS          comma-separated expert indices for the methods with Arbora experts (default: all eight)
#   MAX_CONCURRENCY  qwen3-8b-dflash: largest number of concurrent requests the server will see (CUDA-graph range; default 1)
#   MAX_RUNNING      Qwen3-8B and Qwen3.8-27B: --max-running-requests and CUDA-graph range (default 16)
#   SAMPLE_TEMP, SAMPLE_SEED   target sampling on the server (ARBORA_SAMPLE_TEMP, ARBORA_SAMPLE_SEED): the four main
#                    targets at 16 tokens per step, on the *-samp stacks. Clients still send temperature 0.
#   PLAIN_CHAIN      qwen3-8b-dflash dflash2 only: the drafter's most probable token per position as one chain, no path selector
#   TARGET, DRAFT, PATH_SCORER, CHAIN_SELECTOR, RELEASED_DRAFTER   override the model, draft, or score files below
#
# Methods (display names are the rows of the paper's tables):
#   target             target alone, autoregressive decoding
#   dflash2            DFlash2: the chain of the path selector
#   ddtree             DFlash2 + DDTree: best-first tree scored by the drafter's per-position marginals
#   arbora-no-experts  Arbora w/o experts: the path scorer's tree on the frozen drafter
#   arbora-no-scorer   Arbora w/o path scorer: eight Arbora experts, tree scored by their own probabilities
#   arbora             Arbora: eight Arbora experts, tree of the path scorer
#   ngram              n-gram lookup, no drafter (models qwen3-8b-upstream and qwen3.8-27b-upstream only)
# The three more targets (qwen3.6-35b-a3b, muse-glimmer-30b, gemma-4-31b-it) and the released drafters
# (qwen3.8-27b-released, qwen3-8b-released) have target, dflash2, ddtree and arbora-no-experts; qwen3.6-35b-a3b and
# gemma-4-31b-it also have arbora (stacks d2-arbora-experts and d2-gemma-experts). Models qwen3-8b-upstream
# and qwen3.8-27b-upstream are the same targets on unpatched SGLang: target, dflash2 with the released drafter, and ngram.
#
# Checkpoints of this paper: arbora-anon/<name> on Hugging Face; every script also takes local
# directories. A repository that holds a model (config.json, model.safetensors) is downloaded into a directory
# with the local name; a single .safetensors file is linked or renamed to its local name. Default local names under
# ARBORA_MODELS (override with TARGET, DRAFT, PATH_SCORER, CHAIN_SELECTOR):
#   qwen3-8b-drafter                       arbora-anon/arbora-qwen3-8b-dflash2-drafter: the Qwen3-8B DFlash2 drafter in
#                                          the SGLang layout, with its own path selector (the DFlash2 chain)
#   qwen3-8b-drafter-path-scorer           the same with the path scorer of arbora-anon/arbora-qwen3-8b-path-scorer-v2
#                                          in place of the selector (arbora/path_scorer/build_scorer_export.py)
#   qwen3-8b-experts-path-scorer           arbora-anon/arbora-qwen3-8b-experts-v2: the Qwen3-8B Arbora experts on that
#                                          drafter, with the same path scorer
#   qwen3-8b-experts                       the same file serves the row without the path scorer (the tree is then scored
#                                          by the drafts' own probabilities and the selector is not read)
# Model qwen3-8b-dflash (the DFlash drafter of the experiments that use it):
#   qwen3-8b-dflash-drafter                arbora-anon/arbora-qwen3-8b-drafter (HF format)
#   qwen3-8b-dflash-selector.safetensors   arbora-anon/arbora-qwen3-8b-selector-ce: CE-trained DFlash2 path selector for it,
#                                          used by the DFlash2 chain (the repository's qwen3-8b-selector.safetensors,
#                                          linked or renamed to this name)
#   qwen3-8b-dflash-path-scorer.safetensors  arbora-anon/arbora-qwen3-8b-path-scorer (tree loss, step 12,000; the
#                                          repository's qwen3-8b-path-scorer.safetensors, linked or renamed to this name)
#   qwen3-8b-dflash-experts                arbora-anon/arbora-qwen3-8b-experts (HF format)
#   qwen3.8-27b-drafter                    arbora-anon/arbora-qwen3.8-27b-drafter converted to the SGLang layout
#                                          (arbora/path_scorer/export_d2_for_sglang.py)
#   qwen3.8-27b-drafter-path-scorer        the same with the path scorer of arbora-anon/arbora-qwen3.8-27b-path-scorer-v2
#                                          in place of the selector (arbora/path_scorer/build_scorer_export.py)
#   qwen3.8-27b-experts                    arbora-anon/arbora-qwen3.8-27b-experts-v2 (SGLang layout, with the same path
#                                          scorer); this file serves the row without the path scorer
#   qwen3.8-27b-experts-path-scorer        the same file, arbora-anon/arbora-qwen3.8-27b-experts-v2
#   minimax-m3.1-flash-drafter-path-scorer the released drafter (RELEASED_DRAFTER) with the path scorer of
#                                          arbora-anon/arbora-minimax-m3.1-flash-path-scorer-v2 in place of its path
#                                          selector (arbora/path_scorer/build_scorer_export.py)
#   minimax-m3.1-flash-experts-path-scorer arbora-anon/arbora-minimax-m3.1-flash-experts-v2 (with the same path scorer;
#                                          serves the rows with and without the path scorer)
#   qwen3.6-35b-a3b-drafter-path-scorer    the released drafter (incoai/Qwen3.6-35B-A3B-DFlash2) with the path scorer of
#                                          arbora-anon/arbora-qwen3.6-35b-a3b-path-scorer-v2 in place of its path
#                                          selector (arbora/path_scorer/build_scorer_export.py)
#   qwen3.6-35b-a3b-experts-path-scorer    arbora-anon/arbora-qwen3.6-35b-a3b-experts (the drafter, the Arbora experts
#                                          and the same path scorer)
#   muse-glimmer-30b-drafter-path-scorer   the released drafter with arbora-anon/arbora-muse-glimmer-30b-path-scorer
#   gemma-4-31b-it-drafter-path-scorer     gemma-4-31b-it-drafter with the path scorer trained by
#                                          arbora/run.sh gemma-4-31b-it path-scorer
#   gemma-4-31b-it-experts-path-scorer     the Arbora experts trained by arbora/run.sh gemma-4-31b-it experts, with the
#                                          same path scorer; arbora/run.sh gemma-4-31b-it serving-files writes both
#                                          (drafter-path-scorer, experts-path-scorer). The path scorer and the Arbora
#                                          experts of these two rows are trained with these commands.
# No weights derived from the GLM-5.3-Flash drafter are distributed. Train them with arbora/run.sh glm-5.3-flash
# path-scorer and experts (two nodes, preset arbora/configs/targets/glm-5.3-flash.sh) and export them with
# arbora/run.sh glm-5.3-flash serving-files (drafter-path-scorer, experts-path-scorer) to:
#   glm-5.3-flash-drafter-path-scorer      the released drafter with your trained path scorer
#   glm-5.3-flash-experts-path-scorer      your Arbora experts on the released drafter, with the same path scorer
# Released drafters in the speculators format are converted with arbora/path_scorer/export_d2_for_sglang.py into
#   gemma-4-31b-it-drafter and qwen3-8b-released-drafter.

configure_method() {
  local model=$1 method=$2 n=${TOKENS_PER_STEP:-16} m=${ARBORA_MODELS}
  METHOD_ENV=(); SERVER_ARGS=(); DRAFT_PATH=""; HEALTH_TIMEOUT=900; WARM_PROMPTS=0; FLUSH_BEFORE=0
  case $method in target|dflash2|ddtree|arbora-no-experts|arbora-no-scorer|arbora|ngram) ;;
    *) echo "unknown method $method" >&2; return 2 ;; esac
  case $model in
    qwen3-8b|qwen3.8-27b) _cfg_qwen_d2 "$model" "$method" "$n" "$m" ;;
    qwen3-8b-dflash) _cfg_qwen3_8b "$method" "$n" "$m" ;;
    glm-5.3-flash) _cfg_glm "$method" "$n" "$m" ;;
    minimax-m3.1-flash) _cfg_minimax "$method" "$n" "$m" ;;
    qwen3.6-35b-a3b|muse-glimmer-30b|gemma-4-31b-it|qwen3.8-27b-released|qwen3-8b-released)
      _cfg_released "$model" "$method" "$m" ;;
    qwen3-8b-upstream|qwen3.8-27b-upstream) _cfg_upstream "$model" "$method" "$m" ;;
    *) echo "unknown model $model" >&2; return 2 ;;
  esac
  [[ -z ${PLAIN_CHAIN:-} || ($model == qwen3-8b-dflash && $method == dflash2) ]] \
    || { echo "--plain-chain is set up for qwen3-8b-dflash dflash2" >&2; return 2; }
  _cfg_sampling "$model" "$method"
}

# Target sampling: the same rows on the stacks with the sampling layer.
_cfg_sampling() {
  [[ -n ${SAMPLE_TEMP:-} ]] || return 0
  case $1 in qwen3-8b|qwen3.8-27b|glm-5.3-flash|minimax-m3.1-flash) ;;
    *) echo "sampling is set up for qwen3-8b, qwen3.8-27b, glm-5.3-flash and minimax-m3.1-flash" >&2; return 2 ;; esac
  [[ $2 != target ]] || { echo "sampling acts on the verification step: it needs a method with a drafter" >&2; return 2; }
  [[ -z ${TOKENS_PER_STEP:-} ]] || { echo "sampling is set up for the default 16 tokens per step" >&2; return 2; }
  STACK=$STACK-samp
  METHOD_ENV+=(ARBORA_SAMPLE_TEMP="$SAMPLE_TEMP" ARBORA_SAMPLE_SEED="${SAMPLE_SEED:-0}")
}

# Qwen3-8B with the DFlash drafter and its Arbora experts (model qwen3-8b-dflash), one GPU, SGLang 0.5.12.post1 +
# qwen3-8b patch.
_cfg_qwen3_8b() {
  local method=$1 n=$2 m=$3 c=${MAX_CONCURRENCY:-1}
  STACK=qwen3-8b; PYENV=aurora; TP=1; CLIENT=chat
  TARGET_PATH=${TARGET:-Qwen/Qwen3-8B}
  local drafter=${DRAFT:-$m/qwen3-8b-dflash-drafter} experts=${DRAFT:-$m/qwen3-8b-dflash-experts}
  local scorer=${PATH_SCORER:-$m/qwen3-8b-dflash-path-scorer.safetensors}
  local chain=${CHAIN_SELECTOR:-$m/qwen3-8b-dflash-selector.safetensors}
  # the same implementation for every part the methods share
  local base=(ARBORA_DFLASH_FUSED_SHARED=0 ARBORA_DFLASH_FUSE_NORM=0 ARBORA_DFLASH_ROUTER_KERNEL=0
              ARBORA_DFLASH_FIXED_VERIFY=1 ARBORA_DFLASH_GRAPH_SAMPLE=1)
  # Arbora experts: INT4 experts (Marlin-based kernel fused with the frozen MLP), first layer computed once,
  # whole-block output head
  local exd=(ARBORA_DFLASH_FUSED_SHARED=1 ARBORA_DFLASH_FUSE_NORM=0 ARBORA_DFLASH_ROUTER_KERNEL=1
             ARBORA_DFLASH_ROUTER_GEMV=1 ARBORA_DFLASH_EXPERT_QUANT=int4 ARBORA_DFLASH_QUANT_KERNEL=marlin
             ARBORA_DFLASH_FIXED_VERIFY=1 ARBORA_DFLASH_GRAPH_SAMPLE=1 ARBORA_DFLASH_EXPERT_STREAM=1
             ARBORA_DFLASH_ROUTER_SPLIT=1 ARBORA_DFLASH_MARLIN_PACK=1 ARBORA_DFLASH_ROUTER_PACK=1
             ARBORA_DFLASH_MARLIN_ATOMIC=1 ARBORA_DFLASH_ACT_TRITON=1 ARBORA_DFLASH_ROUTER_SPLIT_BLOCK_H=64
             ARBORA_DFLASH_QUANT_MAX_ROWS=0 ARBORA_DFLASH_PATHS_L0_OFFICIAL=1 ARBORA_DFLASH_HEAD_FULLBLOCK=1
             ARBORA_DFLASH_HEAD_LMH_TRITON=1 ARBORA_DFLASH_EXD_FUSED_MLP=1)
  # one draft pass per expert; with an expert subset (concurrency table) the first layer is not shared across draft
  # passes (the setting of the paper's concurrency runs)
  local paths
  if [[ -z "${EXPERTS:-}" ]]; then
    paths=(ARBORA_DFLASH_PATHS_L0=1 ARBORA_DFLASH_PATH0=none ARBORA_DFLASH_TREE_PATHS=8
           ARBORA_DFLASH_TREE_EXPERTS=0,1,2,3,4,5,6,7 ARBORA_DFLASH_FORCED_FAST=1)
  else
    local k; k=$(tr ',' '\n' <<< "$EXPERTS" | grep -c .)
    paths=(ARBORA_DFLASH_PATH0=none ARBORA_DFLASH_FORCED_FAST=1 ARBORA_DFLASH_TREE_EXPERTS=$EXPERTS
           ARBORA_DFLASH_TREE_PATHS=$k)
  fi
  local ddt=(ARBORA_TREE_FUSED=3 ARBORA_DFLASH_TREE_SCORE=bestfirst ARBORA_DFLASH_TREE_RANKS=7 ARBORA_DFLASH_TREE_N=$n)
  local sel=(ARBORA_TREE_FUSED=2 ARBORA_DFLASH_TREE_SCORE=selector ARBORA_DFLASH_TREE_RANKS=15
             ARBORA_DFLASH_SELECTOR=$scorer ARBORA_DFLASH_TREE_N=$n)
  case $method in
    target)            METHOD_ENV=("${base[@]}") ;;
    dflash2)           DRAFT_PATH=$drafter; METHOD_ENV=("${base[@]}")
                       [[ -n ${PLAIN_CHAIN:-} ]] || METHOD_ENV+=(ARBORA_DFLASH_TREE_SCORE=selector ARBORA_DFLASH_TREE_RANKS=15
                         ARBORA_DFLASH_TREE_N=16 ARBORA_DFLASH_SELECTOR_CHAIN=1 ARBORA_DFLASH_SELECTOR=$chain) ;;
    ddtree)            DRAFT_PATH=$drafter; METHOD_ENV=("${base[@]}" "${ddt[@]}") ;;
    arbora-no-experts) DRAFT_PATH=$drafter; METHOD_ENV=("${base[@]}" "${sel[@]}") ;;
    arbora-no-scorer)  DRAFT_PATH=$experts; METHOD_ENV=("${exd[@]}" "${paths[@]}" "${ddt[@]}") ;;
    arbora)            DRAFT_PATH=$experts; METHOD_ENV=("${exd[@]}" "${paths[@]}" "${sel[@]}") ;;
    *) echo "method $method is not configured for qwen3-8b-dflash" >&2; return 2 ;;
  esac
  METHOD_ENV+=(SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1 PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false
               OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 SGLANG_DFLASH_BENCH_ROUTE_TRACE=0)
  SERVER_ARGS=(--dtype bfloat16 --attention-backend fa4 --mem-fraction-static 0.70)
  [[ $method != target ]] && SERVER_ARGS+=(--speculative-algorithm DFLASH --speculative-draft-model-path "$DRAFT_PATH"
    --speculative-dflash-block-size 16 --speculative-num-draft-tokens 16 --speculative-draft-attention-backend fa4)
  SERVER_ARGS+=(--disable-radix-cache --skip-server-warmup --cuda-graph-max-bs $(( c > 8 ? c : 8 )))
}

# Qwen3-8B (one GPU) and Qwen3.8-27B (two GPUs, TP2) with DFlash2 drafters, SGLang main f5866545 + patches.
_cfg_qwen_d2() {
  local model=$1 method=$2 n=$3 m=$4 mr=${MAX_RUNNING:-16} sweep=${TOKENS_PER_STEP:+1}
  PYENV=sglang-main; CLIENT=generate
  local exd=(ARBORA_D2_DRAFTERS=8 ARBORA_D2_NO_DRAFTER0=1 ARBORA_D2_DRAFTER_EXPERTS=0,1,2,3,4,5,6,7
             ARBORA_D2M_EXPERTS=marlin ARBORA_D2M_STREAM=1 ARBORA_D2M_BUILD=sort ARBORA_D2M_EXPAND=triton
             ARBORA_D2M_LMH=triton ARBORA_D2M_TARGET_OPT=1 ARBORA_D2M_FEXP=1)
  if [[ $model == qwen3-8b ]]; then
    TP=1; TARGET_PATH=${TARGET:-Qwen/Qwen3-8B}
    # Qwen3-8B is also faster with the fused q/k norm and, at TP 1, with the fused lm_head + top-16 kernel that TP 2
    # already uses
    exd+=(ARBORA_D2M_QKNR=1 ARBORA_D2M_LMH_TP1=1)
  else
    TP=2; TARGET_PATH=${TARGET:-Qwen/Qwen3.8-27B}
  fi
  if [[ -n "${EXPERTS:-}" ]]; then
    local k; k=$(tr ',' '\n' <<< "$EXPERTS" | grep -c .)
    exd[0]=ARBORA_D2_DRAFTERS=$k; exd[2]=ARBORA_D2_DRAFTER_EXPERTS=$EXPERTS
  fi
  case $method in
    target)            STACK=d2-chain ;;
    dflash2)           STACK=d2-chain; DRAFT_PATH=${DRAFT:-$m/$model-drafter} ;;
    ddtree)            STACK=d2-tree; DRAFT_PATH=${DRAFT:-$m/$model-drafter}
                       METHOD_ENV=(ARBORA_D2_TREE=1 ARBORA_D2_TREE_SCORE=ddtree ARBORA_D2M_BUILD=sort) ;;
    arbora-no-experts) STACK=d2-tree; DRAFT_PATH=${DRAFT:-$m/$model-drafter-path-scorer}
                       METHOD_ENV=(ARBORA_D2_TREE=1 ARBORA_D2_TREE_SCORE=selector ARBORA_D2M_BUILD=sort ARBORA_D2M_TAIL=fused) ;;
    arbora-no-scorer)  STACK=d2-arbora-experts; DRAFT_PATH=${DRAFT:-$m/$model-experts}
                       METHOD_ENV=(ARBORA_D2_TREE=1 ARBORA_D2_TREE_SCORE=ddtree "${exd[@]}") ;;
    arbora)            STACK=d2-arbora-experts; DRAFT_PATH=${DRAFT:-$m/$model-experts-path-scorer}
                       METHOD_ENV=(ARBORA_D2_TREE=1 ARBORA_D2_TREE_SCORE=selector "${exd[@]}" ARBORA_D2M_TAIL=fused) ;;
    *) echo "method $method is not configured for $model" >&2; return 2 ;;
  esac
  # tokens-per-step sweep: the tree verifies N tokens while the drafter keeps its block of 16 positions
  if [[ -n $sweep && $method != target && $method != dflash2 ]]; then
    METHOD_ENV+=(ARBORA_D2_DRAFT_BLOCK=16)
    [[ $method == arbora-no-scorer || $method == arbora ]] && { STACK=d2-arbora-experts-nsweep; METHOD_ENV+=(ARBORA_D2M_TREEN=1); }
  else
    n=16
  fi
  METHOD_ENV+=(PYTHONNOUSERSITE=1)
  SERVER_ARGS=(--dtype bfloat16)
  [[ $method != target ]] && SERVER_ARGS+=(--speculative-algorithm DFLASH --speculative-draft-model-path "$DRAFT_PATH"
    --speculative-num-draft-tokens "$n")
  SERVER_ARGS+=(--mem-fraction-static 0.85 --disable-radix-cache --max-running-requests "$mr" --cuda-graph-max-bs "$mr")
}

# GLM-5.3-Flash (FP8 as released), eight GPUs (TP8), SGLang main 03aba9e + glm patches. The drafter runs on fa3 and the
# context is 16K on every row: eight draft passes need both, and the other rows use the same setting.
_cfg_glm() {
  local method=$1 n=$2 m=$3
  STACK=glm; PYENV=sglang-glm; TP=8; CLIENT=generate; HEALTH_TIMEOUT=5400
  TARGET_PATH=${TARGET:-zai-org/GLM-5.3-Flash}
  local released=${RELEASED_DRAFTER:-incoai/GLM-5.3-Flash-DFlash2}
  local host=(ARBORA_D2_GLM_HOST=1 ARBORA_D2_GLM_GRAPH=1 ARBORA_D2_GLM_POST=1)
  local dd=(ARBORA_D2_TREE=1 ARBORA_D2_TREE_SCORE=ddtree ARBORA_D2M_BUILD=sort)
  local sel=(ARBORA_D2_TREE=1 ARBORA_D2_TREE_SCORE=selector ARBORA_D2M_BUILD=sort ARBORA_D2M_TAIL=fused)
  local exd=(ARBORA_D2_DRAFTERS=8 ARBORA_D2_NO_DRAFTER0=1 ARBORA_D2_DRAFTER_EXPERTS=0,1,2,3,4,5,6,7
             ARBORA_D2M_EXPERTS=marlin ARBORA_D2M_STREAM=1)
  METHOD_ENV=(ARBORA_D2_DSA_TREE_FUSED=1 ARBORA_D2_KDA_TREE_FUSED=0 ARBORA_D2_MLA_MOVE_FUSED=1 ARBORA_D2_KDA_TREE_DFS=1
              ARBORA_D2_KDA_TREE_CONV=1)
  case $method in
    target) ;;
    dflash2)           DRAFT_PATH=${DRAFT:-$released}; METHOD_ENV+=(ARBORA_D2_KDA_CHAIN_AS_TREE=1) ;;
    ddtree)            DRAFT_PATH=${DRAFT:-$released}; METHOD_ENV+=("${host[@]}" "${dd[@]}") ;;
    arbora-no-experts) DRAFT_PATH=${DRAFT:-$m/glm-5.3-flash-drafter-path-scorer}; METHOD_ENV+=("${host[@]}" "${sel[@]}") ;;
    arbora-no-scorer)  DRAFT_PATH=${DRAFT:-$m/glm-5.3-flash-experts-path-scorer}; METHOD_ENV+=("${host[@]}" "${dd[@]}" "${exd[@]}") ;;
    arbora)            DRAFT_PATH=${DRAFT:-$m/glm-5.3-flash-experts-path-scorer}; METHOD_ENV+=("${host[@]}" "${sel[@]}" "${exd[@]}") ;;
    *) echo "method $method is not configured for glm-5.3-flash" >&2; return 2 ;;
  esac
  SERVER_ARGS=(--mem-fraction-static 0.85 --max-running-requests 16 --cuda-graph-max-bs-decode 16)
  [[ $method != target ]] && SERVER_ARGS+=(--context-length 16384 --speculative-draft-attention-backend fa3
    --speculative-algorithm DFLASH --speculative-draft-model-path "$DRAFT_PATH" --speculative-num-draft-tokens "$n")
  return 0
}

# MiniMax-M3.1-Flash, eight GPUs (TP8), SGLang main 03aba9e + minimax patches. The released drafter serves DFlash2 and
# DFlash2 + DDTree; Arbora w/o experts runs it with the trained path scorer, Arbora w/o path scorer and Arbora run the
# Arbora experts with the same path scorer (Arbora w/o path scorer does not read it).
_cfg_minimax() {
  local method=$1 n=$2 m=$3
  STACK=minimax; PYENV=sglang-glm; TP=8; CLIENT=generate; HEALTH_TIMEOUT=5400
  TARGET_PATH=${TARGET:-MiniMaxAI/MiniMax-M3.1-Flash}
  local released=${RELEASED_DRAFTER:-incoai/MiniMax-M3.1-Flash-DFlash2}
  local dd=(ARBORA_D2_TREE=1 ARBORA_D2_TREE_SCORE=ddtree ARBORA_D2M_BUILD=sort ARBORA_D2_GLM_HOST=1)
  local sel=(ARBORA_D2_TREE=1 ARBORA_D2_TREE_SCORE=selector ARBORA_D2M_BUILD=sort ARBORA_D2M_TAIL=fused ARBORA_D2_GLM_HOST=1)
  local exd=(ARBORA_D2_DRAFTERS=8 ARBORA_D2_NO_DRAFTER0=1 ARBORA_D2_DRAFTER_EXPERTS=0,1,2,3,4,5,6,7
             ARBORA_D2M_EXPERTS=marlin ARBORA_D2M_STREAM=1)
  case $method in
    target) ;;
    dflash2)           DRAFT_PATH=${DRAFT:-$released} ;;
    ddtree)            DRAFT_PATH=${DRAFT:-$released}; METHOD_ENV=("${dd[@]}") ;;
    arbora-no-experts) DRAFT_PATH=${DRAFT:-$m/minimax-m3.1-flash-drafter-path-scorer}; METHOD_ENV=("${sel[@]}") ;;
    arbora-no-scorer)  DRAFT_PATH=${DRAFT:-$m/minimax-m3.1-flash-experts-path-scorer}; METHOD_ENV=("${dd[@]}" "${exd[@]}") ;;
    arbora)            DRAFT_PATH=${DRAFT:-$m/minimax-m3.1-flash-experts-path-scorer}; METHOD_ENV=("${sel[@]}" "${exd[@]}") ;;
    *) echo "method $method is not configured for minimax-m3.1-flash" >&2; return 2 ;;
  esac
  SERVER_ARGS=(--trust-remote-code --mem-fraction-static 0.85 --context-length 16384
               --cuda-graph-backend-prefill breakable --disable-radix-cache
               --max-running-requests 16 --cuda-graph-max-bs-decode 16)
  [[ $method != target ]] && SERVER_ARGS+=(--speculative-algorithm DFLASH --speculative-draft-model-path "$DRAFT_PATH"
    --speculative-num-draft-tokens "$n" --speculative-draft-model-quantization unquant)
  return 0
}

# The three more targets and the released Qwen3.8-27B and Qwen3-8B drafters: DFlash2 on the base stack, DDTree and
# Arbora w/o experts on the tree stack; 16 positions drafted and 16 tokens verified per step. Arbora w/o experts runs the
# released drafter with the trained path scorer on the three more targets, and with its released path selector on the
# released Qwen3.8-27B and Qwen3-8B drafters. Arbora on Qwen3.6-35B-A3B and Gemma-4-31B-it runs eight Arbora experts and
# the path scorer (stacks d2-arbora-experts, d2-gemma-experts). RELEASED_DRAFTER replaces the released drafter, DRAFT the
# draft of every row.
_cfg_released() {
  local model=$1 method=$2 m=$3 chain=d2-chain tree=d2-tree mem=0.85 radix=(--disable-radix-cache) released scorer=""
  local experts="" running=16
  PYENV=sglang-main; TP=2; CLIENT=generate
  case $model in
    qwen3.6-35b-a3b)      TARGET_PATH=${TARGET:-Qwen/Qwen3.6-35B-A3B}; released=${RELEASED_DRAFTER:-incoai/Qwen3.6-35B-A3B-DFlash2}
                          scorer=$m/qwen3.6-35b-a3b-drafter-path-scorer; experts=d2-arbora-experts ;;
    qwen3.8-27b-released) TARGET_PATH=${TARGET:-Qwen/Qwen3.8-27B}; released=${RELEASED_DRAFTER:-z-lab/Qwen3.8-27B-DFlash2} ;;
    # the server does not start with the radix cache off (out of memory after the KV pools); the tree stack runs out
    # of memory at --mem-fraction-static 0.85, so every row uses 0.70
    muse-glimmer-30b)     TARGET_PATH=${TARGET:-meta-models/Muse-Glimmer-30B}; released=${RELEASED_DRAFTER:-z-lab/Muse-Glimmer-30B-DFlash2}
                          scorer=$m/muse-glimmer-30b-drafter-path-scorer; tree=d2-tree-swa; mem=0.70; radix=() ;;
    gemma-4-31b-it)       TARGET_PATH=${TARGET:-google/gemma-4-31B-it}; released=${RELEASED_DRAFTER:-$m/gemma-4-31b-it-drafter}
                          scorer=$m/gemma-4-31b-it-drafter-path-scorer; chain=d2-gemma; tree=d2-gemma-tree; mem=0.80
                          # with 16 running requests the Arbora server's KV pools do not fit: every row of this
                          # target is served with 8
                          experts=d2-gemma-experts; running=8 ;;
    qwen3-8b-released)    TARGET_PATH=${TARGET:-Qwen/Qwen3-8B}; released=${RELEASED_DRAFTER:-$m/qwen3-8b-released-drafter}; TP=1 ;;
  esac
  DRAFT_PATH=${DRAFT:-$released}
  case $method in
    target)            STACK=$chain; DRAFT_PATH="" ;;
    dflash2)           STACK=$chain ;;
    ddtree)            STACK=$tree; METHOD_ENV=(ARBORA_D2_TREE=1 ARBORA_D2_TREE_SCORE=ddtree ARBORA_D2M_BUILD=sort) ;;
    arbora-no-experts) STACK=$tree; DRAFT_PATH=${DRAFT:-${scorer:-$released}}
                       METHOD_ENV=(ARBORA_D2_TREE=1 ARBORA_D2_TREE_SCORE=selector ARBORA_D2M_BUILD=sort ARBORA_D2M_TAIL=fused) ;;
    # Arbora on Qwen3.6-35B-A3B and Gemma-4-31B-it: eight Arbora experts and the path scorer, the switches of
    # Qwen3.8-27B
    arbora)            [[ -n $experts ]] || { echo "method arbora is not configured for $model" >&2; return 2; }
                       STACK=$experts; DRAFT_PATH=${DRAFT:-$m/$model-experts-path-scorer}
                       METHOD_ENV=(ARBORA_D2_TREE=1 ARBORA_D2_TREE_SCORE=selector ARBORA_D2_DRAFTERS=8 ARBORA_D2_NO_DRAFTER0=1
                                   ARBORA_D2_DRAFTER_EXPERTS=0,1,2,3,4,5,6,7 ARBORA_D2M_EXPERTS=marlin ARBORA_D2M_STREAM=1
                                   ARBORA_D2M_BUILD=sort ARBORA_D2M_TAIL=fused ARBORA_D2M_EXPAND=triton ARBORA_D2M_LMH=triton
                                   ARBORA_D2M_TARGET_OPT=1 ARBORA_D2M_FEXP=1) ;;
    *) echo "method $method is not configured for $model" >&2; return 2 ;;
  esac
  METHOD_ENV+=(PYTHONNOUSERSITE=1)
  SERVER_ARGS=(--dtype bfloat16)
  [[ $method != target ]] && SERVER_ARGS+=(--speculative-algorithm DFLASH --speculative-draft-model-path "$DRAFT_PATH"
    --speculative-num-draft-tokens 16)
  SERVER_ARGS+=(--mem-fraction-static "$mem" "${radix[@]}" --max-running-requests "$running" --cuda-graph-max-bs "$running")
}

# The n-gram reference: SGLang main 03aba9e without patches, against DFlash2 with the released drafter in the same
# runtime. 50 uncounted prompts, then /flush_cache (which also resets the n-gram table), then the measured pass.
_cfg_upstream() {
  local model=$1 method=$2 m=$3 mem running
  STACK=ngram; PYENV=sglang-glm; CLIENT=generate; WARM_PROMPTS=50; FLUSH_BEFORE=1
  case $model in
    qwen3-8b-upstream)    TARGET_PATH=${TARGET:-Qwen/Qwen3-8B}; DRAFT_PATH=${DRAFT:-$m/qwen3-8b-released-drafter}
                          TP=1; mem=0.80; running=8 ;;
    qwen3.8-27b-upstream) TARGET_PATH=${TARGET:-Qwen/Qwen3.8-27B}; DRAFT_PATH=${DRAFT:-z-lab/Qwen3.8-27B-DFlash2}
                          TP=2; mem=0.85; running=16 ;;
  esac
  METHOD_ENV=(PYTHONNOUSERSITE=1 SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1)
  SERVER_ARGS=(--dtype bfloat16 --disable-radix-cache --skip-server-warmup --random-seed 42
               --mem-fraction-static "$mem" --max-running-requests "$running" --cuda-graph-max-bs-decode "$running")
  case $method in
    target)  DRAFT_PATH="" ;;
    dflash2) SERVER_ARGS+=(--speculative-algorithm DFLASH --speculative-draft-model-path "$DRAFT_PATH"
                           --speculative-num-draft-tokens 16) ;;
    ngram)   DRAFT_PATH=""
             SERVER_ARGS+=(--speculative-algorithm NGRAM --speculative-num-draft-tokens 16
                           --speculative-ngram-max-bfs-breadth 10) ;;
    *) echo "method $method is not configured for $model" >&2; return 2 ;;
  esac
}
