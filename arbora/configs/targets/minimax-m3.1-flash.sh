# MiniMax-M3.1-Flash: target hidden states from vLLM (one engine of 4 GPUs, TP4), 4 training GPUs, 15 accumulation
# steps (60 sequences per step). vLLM flags of its MiniMax-M3.1 recipe: Marlin MoE kernels, cache block 128, fp8 KV and
# fp8 indexer cache (the hidden-state cache stays bf16), eager mode, no video inputs, 0.90 of GPU memory, hybrid KV
# manager off; at most 8 requests at once (the KV cache holds 8 requests of 8,448 tokens; no preemption).
PYTHON=${PYTHON_VLLM:-$ENVS/vllm/bin/python}
ENGINE_ARGS=(model.embedding_key=language_model.model.embed_tokens.weight model.norm_key=language_model.model.norm.weight
  model.lm_head_key=language_model.lm_head.weight
  inference.inference_engine_type=vllm inference.vllm.tp_size=4 inference.inference_num_gpus=4
  inference.inference_num_gpus_per_engine=4 inference.vllm.mem_fraction_static=0.90
  inference.vllm.extra_args.max_model_len=8448 inference.vllm.extra_args.max_num_seqs=8
  inference.vllm.extra_args.disable_hybrid_kv_cache_manager=true inference.vllm.extra_args.moe_backend=marlin
  inference.vllm.extra_args.block_size=128 inference.vllm.extra_args.kv_cache_dtype=fp8
  inference.vllm.extra_args.attention_config.indexer_kv_dtype=fp8 inference.vllm.extra_args.enforce_eager=true
  inference.vllm.extra_args.limit_mm_per_prompt.video=0
  training.training_num_gpus_per_node=4 training.draft_accumulation_steps=15
  dataset.domain_map=null mooncake.hidden_dim=6144 mooncake.global_segment_size=192GB training.max_seq_length=8192)
EXPERT_WIDTH=1536                       # one eighth of the drafter MLP (12,288)
PATH_SCORER_ARGS=(training.num_train_steps=1000 training.lr_total_steps=1000 dataset.eval_interval=250)
# Arbora experts (CE on the data token; add training.dflash_target_kl=true inference.store_last_hidden_states=true for
# the KL loss); LR 6e-4, warm-up 11 steps, constant to step 800, cosine to 0 (schedule of 1,200 steps), stop at 1,000
EXPERTS_ARGS=(training.learning_rate=6e-4 training.num_train_steps=1000 training.lr_total_steps=1200
              training.lr_decay_style=WSD training.wsd_decay_ratio=0.33334 training.wsd_decay_style=cosine
              training.warmup_ratio=0.0092 "training.checkpoint_milestone_steps=[800,1000]" training.max_checkpoints=2
              dataset.eval_interval=200)
