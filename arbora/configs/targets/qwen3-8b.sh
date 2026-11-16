# Qwen3-8B: target hidden states from SGLang 0.5.12.post1 (stack train-target) on 2 GPUs, 6 training GPUs.
PYTHON=${PYTHON_AURORA:-$ENVS/aurora/bin/python}
ENGINE_ARGS=()
EXPERT_WIDTH=1536                       # one eighth of the drafter MLP (12,288)
PATH_SCORER_ARGS=()                     # qwen3-8b-path-scorer.yaml: 4,000 steps, LR 1e-4 cosine
# Arbora experts: LR 1e-3, warm-up 30 steps, constant to step 1,600, cosine to 0 (schedule of 2,400 steps), stop at 2,000
EXPERTS_ARGS=(training.num_train_steps=2000 training.lr_total_steps=2400 training.lr_decay_style=WSD
              training.wsd_decay_ratio=0.33334 training.wsd_decay_style=cosine
              "training.checkpoint_milestone_steps=[1600,2000]" training.max_checkpoints=2)
