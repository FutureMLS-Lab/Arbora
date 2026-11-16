# GLM-5.3-Flash, two nodes: the FP8 target fills an 8-GPU node (one vLLM engine, TP8), so the trainer runs on a second
# node (6 training GPUs, 10 accumulation steps: 60 sequences per step) and the hidden states travel between the nodes
# through Mooncake over TCP. vLLM flags: eager mode, 0.90 of GPU memory, no image or video inputs; at most 8 requests
# at once. The drafter's target layers 5/14/24/33/42 are captured as vLLM's 6/15/25/34/43 plus the last layer.
#
# Start one Ray cluster over the two nodes before arbora/run.sh, with this environment on both (the actors inherit it):
#   export PATH=<envs>/vllm/bin:$PATH PYTHONPATH=<checkout> PYTHONNOUSERSITE=1 VLLM_USE_V2_MODEL_RUNNER=0 \
#          PYTORCH_CUDA_ALLOC_CONF= SGLANG_TARGET=none TOKENIZERS_PARALLELISM=false
#   trainer node:  ray start --head --node-ip-address $TRAIN_NODE_IP --port 6380 --num-gpus 8
#   target node:   ray start --address $TRAIN_NODE_IP:6380 --node-ip-address $TARGET_NODE_IP --num-gpus 8
# Then, on the trainer node: RAY_ADDRESS=$TRAIN_NODE_IP:6380 TRAIN_NODE_IP=... TARGET_NODE_IP=... arbora/run.sh
# glm-5.3-flash path-scorer|experts OUT. The target model, the checkout and the environments sit at the same paths on
# both nodes.
PYTHON=${PYTHON_VLLM:-$ENVS/vllm/bin/python}
if [[ $STEP != serving-files ]]; then
  : "${TRAIN_NODE_IP:?set TRAIN_NODE_IP to the address of the node that trains}"
  : "${TARGET_NODE_IP:?set TARGET_NODE_IP to the address of the node that serves the target}"
  : "${RAY_ADDRESS:?set RAY_ADDRESS to the Ray cluster over the two nodes (TRAIN_NODE_IP:port)}"
fi
ENGINE_ARGS=(model.embedding_key=model.language_model.embed_tokens.weight model.norm_key=model.language_model.norm.weight
  model.lm_head_key=lm_head.weight
  inference.inference_engine_type=vllm inference.vllm.tp_size=8 inference.inference_num_gpus=8
  inference.inference_num_gpus_per_engine=8 inference.inference_num_gpus_per_node=8 inference.vllm.mem_fraction_static=0.90
  "inference.inference_node_ips=[${TARGET_NODE_IP:-}]" "training.training_node_ips=[${TRAIN_NODE_IP:-}]"
  training.placement_strategy=custom
  inference.vllm.extra_args.max_model_len=8192 inference.vllm.extra_args.max_num_seqs=8
  inference.vllm.extra_args.enforce_eager=true inference.vllm.extra_args.limit_mm_per_prompt.image=0
  inference.vllm.extra_args.limit_mm_per_prompt.video=0
  training.training_num_gpus_per_node=6 training.draft_accumulation_steps=10
  dataset.domain_map=null mooncake.hidden_dim=4096 mooncake.global_segment_size=192GB training.max_seq_length=8191)
EXPERT_WIDTH=1536                       # one eighth of the drafter MLP (12,288)
PATH_SCORER_ARGS=(training.num_train_steps=1000 training.lr_total_steps=1000 dataset.eval_interval=250)
# Arbora experts (CE on the data token); LR 6e-4, warm-up 11 steps, constant to step 800, cosine to 0 (schedule of 1,200
# steps), stop at 1,000
EXPERTS_ARGS=(training.learning_rate=6e-4 training.num_train_steps=1000 training.lr_total_steps=1200
              training.lr_decay_style=WSD training.wsd_decay_ratio=0.33334 training.wsd_decay_style=cosine
              training.warmup_ratio=0.0092 "training.checkpoint_milestone_steps=[800,1000]" training.max_checkpoints=2
              dataset.eval_interval=200)
