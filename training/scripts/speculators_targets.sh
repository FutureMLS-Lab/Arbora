# Per-target settings of the speculators trainer and the hidden-state server (sourced by train_speculators.sh,
# run_verifier.sh and prepare_experts_inputs.sh). Every value can be set from the environment instead.
#
#   TARGET_LAYERS     hidden-state slots of the target the drafter reads (vLLM numbering: slot k is the residual stream
#                     entering layer k). A released drafter's target layer id is slot - 1 on GLM-5.3-Flash and
#                     MiniMax-M3.1-Flash; on Qwen3.8-27B the slot equals the released drafter's id.
#   VERIFIER_LAST     slot of the last layer, which the server also exports for the training targets (empty: launch_vllm.py)
#   EXPERT_WIDTH      width of one Arbora expert (1/8 of the drafter MLP)
#   VERIFIER_GPUS     GPUs of the hidden-state server
#   TRAIN_GPUS        GPUs of the trainer, one rank per GPU
#   NUM_WORKERS       data loader workers per rank
#   EXPERTS_STEPS     steps of the constant-LR stage
#   DECAY_MAX_STEPS   steps run of the 2,000-step decay
#   DECAY_SAVE_EVERY  model-only checkpoints in the decay stage, 0 for none
#   TRUST_REMOTE_CODE --trust-remote-code for the trainer, or empty
speculators_target() {
  case $1 in
    qwen3.8-27b)
      TARGET_LAYERS=${TARGET_LAYERS:-5 19 33 47 61}; VERIFIER_LAST=${VERIFIER_LAST:-}
      EXPERT_WIDTH=${EXPERT_WIDTH:-2176}
      VERIFIER_GPUS=${VERIFIER_GPUS:-0,1,2}; TRAIN_GPUS=${TRAIN_GPUS:-3,4,5,6,7}; NUM_WORKERS=${NUM_WORKERS:-8}
      EXPERTS_STEPS=${EXPERTS_STEPS:-16000}; DECAY_MAX_STEPS=${DECAY_MAX_STEPS:-2000}
      DECAY_SAVE_EVERY=${DECAY_SAVE_EVERY:-1000}; TRUST_REMOTE_CODE=${TRUST_REMOTE_CODE:-} ;;
    glm-5.3-flash)
      TARGET_LAYERS=${TARGET_LAYERS:-6 15 25 34 43}; VERIFIER_LAST=${VERIFIER_LAST:-45}
      EXPERT_WIDTH=${EXPERT_WIDTH:-1536}
      VERIFIER_GPUS=${VERIFIER_GPUS:-0,1,2,3,4,5,6,7}; TRAIN_GPUS=${TRAIN_GPUS:-0,1,2,3}; NUM_WORKERS=${NUM_WORKERS:-4}
      EXPERTS_STEPS=${EXPERTS_STEPS:-4000}; DECAY_MAX_STEPS=${DECAY_MAX_STEPS:-1000}
      DECAY_SAVE_EVERY=${DECAY_SAVE_EVERY:-0}; TRUST_REMOTE_CODE=${TRUST_REMOTE_CODE:-} ;;
    minimax-m3.1-flash)
      TARGET_LAYERS=${TARGET_LAYERS:-6 17 27 38 48 59}; VERIFIER_LAST=${VERIFIER_LAST:-60}
      EXPERT_WIDTH=${EXPERT_WIDTH:-1536}
      VERIFIER_GPUS=${VERIFIER_GPUS:-0,1,2,3}; TRAIN_GPUS=${TRAIN_GPUS:-4,5,6,7}; NUM_WORKERS=${NUM_WORKERS:-4}
      EXPERTS_STEPS=${EXPERTS_STEPS:-4000}; DECAY_MAX_STEPS=${DECAY_MAX_STEPS:-1000}
      DECAY_SAVE_EVERY=${DECAY_SAVE_EVERY:-0}; TRUST_REMOTE_CODE=${TRUST_REMOTE_CODE:---trust-remote-code} ;;
    custom)
      : "${TARGET_LAYERS:?target custom: set TARGET_LAYERS}" "${EXPERT_WIDTH:?target custom: set EXPERT_WIDTH}"
      VERIFIER_LAST=${VERIFIER_LAST:-};
      VERIFIER_GPUS=${VERIFIER_GPUS:-0,1,2,3}; TRAIN_GPUS=${TRAIN_GPUS:-4,5,6,7}; NUM_WORKERS=${NUM_WORKERS:-4}
      EXPERTS_STEPS=${EXPERTS_STEPS:-4000}; DECAY_MAX_STEPS=${DECAY_MAX_STEPS:-1000}
      DECAY_SAVE_EVERY=${DECAY_SAVE_EVERY:-0}; TRUST_REMOTE_CODE=${TRUST_REMOTE_CODE:-} ;;
    *) echo "unknown target $1 (qwen3.8-27b, glm-5.3-flash, minimax-m3.1-flash, custom)" >&2; return 2 ;;
  esac
}
