# Qwen3.6-35B-A3B: target hidden states from vLLM (2 engines of 2 GPUs, TP2, on 4 GPUs), 4 training GPUs,
# 15 accumulation steps (60 sequences per step).
PYTHON=${PYTHON_VLLM:-$ENVS/vllm/bin/python}
ENGINE_ARGS=(model.embedding_key=model.language_model.embed_tokens.weight model.norm_key=model.language_model.norm.weight
  inference.vllm.extra_args.max_num_seqs=3 inference.vllm.extra_args.max_model_len=8192 training.max_seq_length=8191
  inference.inference_engine_type=vllm inference.vllm.tp_size=2 inference.inference_num_gpus=4
  inference.inference_num_gpus_per_engine=2
  training.training_num_gpus_per_node=4 training.draft_accumulation_steps=15
  dataset.domain_map=null mooncake.hidden_dim=2048 mooncake.global_segment_size=128GB)
EXPERT_WIDTH=768                       # one eighth of the drafter MLP (6,144)
PATH_SCORER_ARGS=(training.num_train_steps=1000 training.lr_total_steps=1000 dataset.eval_interval=250)
# Arbora experts (CE on the data token); LR 6e-4, warm-up 11 steps, constant to step 800, cosine to 0 (schedule of 1,200
# steps), stop at 1,000
EXPERTS_ARGS=(training.learning_rate=6e-4 training.num_train_steps=1000 training.lr_total_steps=1200
              training.lr_decay_style=WSD training.wsd_decay_ratio=0.33334 training.wsd_decay_style=cosine
              training.warmup_ratio=0.0092 "training.checkpoint_milestone_steps=[800,1000]" training.max_checkpoints=2
              dataset.eval_interval=200)
