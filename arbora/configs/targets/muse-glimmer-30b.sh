# Muse-Glimmer-30B: target hidden states from vLLM (2 engines of 2 GPUs, TP2, on 4 GPUs), 4 training GPUs,
# 15 accumulation steps (60 sequences per step).
# Expert width: one eighth of the drafter MLP (19,968) is 2,496; served at TP2 each rank holds half an expert and the
# INT4 expert kernels need a multiple of 64 there (1,248 is not), so the experts are 2,560 wide, the nearest width above.
PYTHON=${PYTHON_VLLM:-$ENVS/vllm/bin/python}
ENGINE_ARGS=(model.embedding_key=model.language_model.embed_tokens.weight model.norm_key=model.language_model.norm.weight
  inference.vllm.extra_args.max_num_seqs=3 inference.vllm.extra_args.max_model_len=8448 training.max_seq_length=8192
  inference.inference_engine_type=vllm inference.vllm.tp_size=2 inference.inference_num_gpus=4
  inference.inference_num_gpus_per_engine=2
  training.training_num_gpus_per_node=4 training.draft_accumulation_steps=15
  dataset.domain_map=null mooncake.hidden_dim=6656 mooncake.global_segment_size=128GB)
EXPERT_WIDTH=2560                       # see above (one eighth of the drafter MLP is 2,496)
PATH_SCORER_ARGS=(training.num_train_steps=1000 training.lr_total_steps=1000 dataset.eval_interval=250)
# Arbora experts (CE on the data token); LR 6e-4, warm-up 11 steps, constant to step 800, cosine to 0 (schedule of 1,200
# steps), stop at 1,000
EXPERTS_ARGS=(training.learning_rate=6e-4 training.num_train_steps=1000 training.lr_total_steps=1200
              training.lr_decay_style=WSD training.wsd_decay_ratio=0.33334 training.wsd_decay_style=cosine
              training.warmup_ratio=0.0092 "training.checkpoint_milestone_steps=[800,1000]" training.max_checkpoints=2
              dataset.eval_interval=200)
