# Trace-driven acceptance-length evaluation

Trace-driven AL (Appendix B.2, Trace-Driven Evaluation) replays speculative decoding on recorded target outputs: the
target's greedy output for every prompt of the evaluation prompt file is fixed, the drafters' candidates are dumped once at
every output position, and any tree rule can then be evaluated on the CPU. A step at anchor position b accepts the deepest kept prefix that equals the target's next
tokens (at most 15, never past the output end) and commits accepted + 1 tokens. N, the number of tokens verified per
step, counts the root, so a tree with N tokens keeps N - 1 draft nodes.

- Qwen3-8B: AL is 1 + accepted / steps per domain, averaged over the domains of the evaluation prompt file.
- Qwen3.8-27B: AL is pooled, i.e. all output tokens / all steps (the serving definition).

Paper items covered here: Table 5 (Appendix A.4, Merging the Arbora Experts' Paths); Table 8 and Table 10 (Appendix C.2,
Path Scorer); Table 11 (Appendix C.3, Arbora Experts): trace-driven AL of the frozen drafter, one wide MLP, 4 or 8 Arbora
experts and 5 separately trained drafters, with 10.2% and 1.7% of Section 4.3, and each Arbora expert alone and a second
random seed (Appendix C.3); Figure 4 (Appendix C.4, Tokens Verified per
Step); the numbers of Appendix B.2 (Trace-Driven Evaluation) listed below; and the recalibration sentence of Appendix A.2
(Training the Path Scorer). Tables 13 and 14 (Appendix C.4, Tokens Verified per Step) are serving measurements and are not
produced here. Tables, figures and appendices are given with their numbers and titles in the paper.

## Files

| File | Runs on | Purpose |
|---|---|---|
| `compare_drafts.py`, `run_compare.sh` | 1 GPU | Qwen3-8B dump: target pass plus one forward per drafter (and per forced Arbora expert) over every anchor. Writes `phase_a.npz` and `meta.json`. Builds the drafters with the Qwen3-8B training framework in `training/aurora/` |
| `merge_extra_mlp.py` | CPU | turns the wide-MLP control into a plain drafter checkpoint that `compare_drafts.py` loads |
| `bestfirst_tree.py` | CPU | Qwen3-8B best-first trees (one drafter, or several merged by the `max` / `mixl` / `mix` rule) and their AL |
| `merge_rules.py` | CPU | Table 5 (Appendix A.4, Merging the Arbora Experts' Paths): sum, maximum and union-rescored merges of the 8 Arbora experts |
| `tree_headroom_8b.py` | CPU | where the Qwen3-8B tree loses the target's path; oracle tree over the same candidates |
| `curve_table.py` | CPU | AL against training steps from several `bestfirst_tree.py` outputs; best step and stopping rule |
| `tree_offline.py` | CPU | Qwen3.8-27B lattice replay helpers: DFlash2 chain and path-scorer tree |
| `tree_compare.py` | CPU | Qwen3.8-27B: DFlash2 chain, DDTree, renormalized marginal and path-scorer trees at N = 8 / 16 / 32 / 64 |
| `selector_headroom.py` | CPU | Qwen3.8-27B: path-scorer tree, DFlash2 chain and oracle tree, and where steps stop |
| `calibrate_selector.py` | CPU | Qwen3.8-27B: three recalibrations of the path scores, cross-fitted on two halves of the prompts |
| `tree_multidraft.py` | CPU | Qwen3.8-27B: path-scorer trees of the 8 Arbora experts merged into one tree |

Environments ([`docs/setup.md`](../../docs/setup.md), "Setup"):

- `cpu` (`envs/cpu/bin/python`, `requirements.txt`: numpy, scikit-learn): the CPU tools of this directory;
  `calibrate_selector.py` needs scikit-learn, which only this environment has. `selector_headroom.py --tokenizer`
  (example stops printed as text) also needs `tokenizers`, which is in `aurora`. `eval/figures/fig_al_budget.py` needs matplotlib
  (`envs/cpu/bin/python -m pip install matplotlib`).
- `aurora` (`envs/aurora/bin/python`): `compare_drafts.py` (through `run_compare.sh`, which uses this environment),
  `merge_extra_mlp.py` and `training/path_scorer/train_cached.py` (torch).
- `sglang-main`: the Qwen3.8-27B lattice dumps and the conversions before them.

Tests: `envs/cpu/bin/python -m pytest -q tests`.

## Inputs

All commands run from the repository root and use these variables:

```bash
export EVAL=eval.jsonl      # the evaluation prompt file (id, domain, conversations), see ../../data/README.md
export CKPT=checkpoints     # local copies of the drafter checkpoints below
export TRACES=traces        # served Qwen3-8B trace (see below)
export DUMPS=dumps          # dump outputs
export RES=results          # offline results
mkdir -p $DUMPS $RES
```

**Reference trace (Qwen3-8B).** `compare_drafts.py` takes the target's greedy outputs from a served run on the evaluation prompt file of
Qwen3-8B with the frozen drafter (one request, thinking enabled, 128 output tokens per prompt, temperature 0, the
drafter's most probable token per position as one chain), recorded by the serving client
`eval/serving/clients/record_chat_serving.py`:

```bash
bash eval/serving/run_bench.sh qwen3-8b dflash2 --plain-chain --eval $EVAL --out $TRACES/qwen3-8b-chain
```

The client writes `requests.jsonl` (one row per prompt: `prompt_id`, `prompt_tokens`, `completion_tokens`,
`response.choices[0]` with `message.content`, `finish_reason`, `matched_stop`) under the pass directory, and the
server writes `acceptance.jsonl` (one row per verification step: `prompt_id`, `block_index`,
`accepted_draft_tokens`) under `server-trace/` (layout in `eval/serving/README.md`); pass them as
`--ref-trace $TRACES/qwen3-8b-chain/pass1 --ref-acceptance $TRACES/qwen3-8b-chain/server-trace/acceptance.jsonl`.
Verification is exact, so the outputs are the target's greedy outputs whatever drafting method served them.
`summary.json` (`reproduction`) also confirms that the offline blocks equal the served ones on at least 97% of the
steps; with a trace served by another chain this check is expected to fail, which does not affect the dumps.

**Checkpoints (Qwen3-8B).** Exported drafter directories (`config.json`, `model.safetensors`). Our trained weights are on
Hugging Face under `arbora-anon/<name>`; every script also takes local directories. The other checkpoints are trained with
the configs named below; the commands are in `../../training/README.md`, "Other rows of Table 11".

| Directory under `$CKPT` | Contents |
|---|---|
| `drafter` | the frozen drafter: the z-lab Qwen3-8B DFlash drafter (block 16) trained 5 more epochs on the target's responses, learning rate 1e-3, step 66,625 (`arbora-anon/arbora-qwen3-8b-drafter`) |
| `experts-e8-s11000` | 8 Arbora experts of width 1/8 (1,536) per draft layer on the frozen drafter, no router, multiple-choice learning; 10,000 steps at constant learning rate 1e-3, then 1,000 steps of a 2,000-step cosine decay to 0 (step 11,000; `arbora-anon/arbora-qwen3-8b-experts`) |
| `experts-e8-s2000` | the same run at step 2,000 (constant learning rate) |
| `experts-e8-s2000-s43` | the same recipe with training seed 43 (same initial weights), step 2,000 |
| `experts-e4-eighth-s2000` | 4 Arbora experts of width 1/8, same recipe, step 2,000 (`qwen3-8b-arbora-experts-e4-eighth.yaml`) |
| `experts-e4-quarter-s2000` | 4 Arbora experts of width 1/4 (3,072), same recipe, step 2,000 (`qwen3-8b-arbora-experts-e4-quarter.yaml`) |
| `experts-e8-random-s2000` | the 8 Arbora experts' recipe, except that each block trains a randomly chosen expert instead of the best one, step 2,000 (`qwen3-8b-arbora-experts-random.yaml`) |
| `drafter-more` | the frozen drafter trained 10,662 more steps, all parameters (`qwen3-8b-drafter-more-stage1.yaml`, then `qwen3-8b-drafter-more-stage2.yaml`) |
| `wide12288-s8000` | one extra always-on MLP of width 12,288 per draft layer (as many parameters as the 8 experts) trained on the frozen drafter with the same data: 6,000 steps at 1e-3, then 2,000 steps of cosine decay to 0 (`qwen3-8b-wide-mlp.yaml`, `qwen3-8b-wide-mlp-decay.yaml`) |
| `drafter-lr6e4`, `drafter-scratch`, `drafter-lr1e4-e2`, `drafter-cont` | the four other separately trained drafters of the ensemble row: 5 epochs at 6e-4 (`qwen3-8b-drafter-lr6e4.yaml`, `arbora-anon/arbora-qwen3-8b-drafter-lr6e-4`); 5 epochs at 1e-3 trained from scratch (`qwen3-8b-drafter-scratch.yaml`); the epoch-2 checkpoint of a run at 1e-4 (`qwen3-8b-drafter-lr1e4.yaml`); the frozen drafter trained one more epoch with the learning rate decayed to 0 (`qwen3-8b-drafter-cont.yaml`) |

**Lattice dumps (Qwen3.8-27B).** Produced by `training/path_scorer/dump_lattice.sh` (SGLang, one request at a time,
the evaluation prompt file, 128 output tokens, every output position of the target's greedy output used as an anchor; see
`training/path_scorer/README.md`). Each dump directory holds one `eval_<request id>.npz` per prompt with `anchor`,
`output_ids`, `cand` [T, 15, 16], `sc` [T, 15, 16, 16] and `chain`; with `SCORER_DUMP_MARGINAL=1` also `cand_logit`
[T, 15, 16] and `lse` [T, 15]; with `SCORER_DUMP_VARIANTS=single:0,...,single:7` also `cand_single<e>` /
`sc_single<e>` for every Arbora expert e. The domain of each
request comes from the prompt file (`$EVAL`). Dumps used (checkpoints under `$CKPT`: `qwen3.8-27b-drafter` and
`qwen3.8-27b-experts` in the speculators layout, `qwen3.8-27b-path-scorer.safetensors`):

| Variable | Drafter and path scorer | Options |
|---|---|---|
| `$L_ORIG` | Qwen3.8-27B drafter (z-lab DFlash2 drafter trained 3 more epochs on the target's responses, `arbora-anon/arbora-qwen3.8-27b-drafter`) with its own path selector, the one the DFlash2 row uses | marginal fields |
| `$L_ARB` | the same drafter with the trained path scorer (18,400 steps, `arbora-anon/arbora-qwen3.8-27b-path-scorer`) | none |
| `$L_EXP` | the same drafter with 8 Arbora experts of width 1/8 (2,176) per layer, step 5,000, and the trained path scorer (`arbora-anon/arbora-qwen3.8-27b-experts`) | one pass per Arbora expert (`single`) |

```bash
P=training/path_scorer; PY=envs/sglang-main/bin/python
# serving-layout drafters (speculators checkpoint -> SGLang layout; path scorer swapped in)
$PY $P/export_d2_for_sglang.py $CKPT/qwen3.8-27b-drafter $CKPT/d27-sglang --target <Qwen3.8-27B dir>
$PY $P/build_scorer_export.py $CKPT/d27-sglang $CKPT/qwen3.8-27b-path-scorer.safetensors $CKPT/d27-arbora
$PY $P/export_d2_for_sglang.py $CKPT/qwen3.8-27b-experts $CKPT/d27-exp-sglang --target <Qwen3.8-27B dir>
$PY $P/build_scorer_export.py $CKPT/d27-exp-sglang $CKPT/qwen3.8-27b-path-scorer.safetensors $CKPT/d27-exp-arbora
# the three dumps (two GPUs each, tensor parallel)
STACK=build/serving/d2-chain SCORER_DUMP_MARGINAL=1 TP=2 GPUS=0,1 \
  $P/dump_lattice.sh Qwen/Qwen3.8-27B $CKPT/d27-sglang $EVAL $DUMPS/l27-orig
STACK=build/serving/d2-chain TP=2 GPUS=0,1 \
  $P/dump_lattice.sh Qwen/Qwen3.8-27B $CKPT/d27-arbora $EVAL $DUMPS/l27-arbora
STACK=build/serving/d2-arbora-experts SCORER_DUMP_VARIANTS=single:0,single:1,single:2,single:3,single:4,single:5,single:6,single:7 \
  TP=2 GPUS=0,1 $P/dump_lattice.sh Qwen/Qwen3.8-27B $CKPT/d27-exp-arbora $EVAL $DUMPS/l27-experts
export L_ORIG=$DUMPS/l27-orig L_ARB=$DUMPS/l27-arbora L_EXP=$DUMPS/l27-experts T27=$EVAL
```

`$T27` is the prompt file of these dumps (it gives each request's domain).

## Qwen3-8B dumps

One dump per checkpoint; each takes 15-20 minutes on one H100. `--topk-k 8` stores the top 8 tokens per position, as many
as the Qwen3-8B serving trees scored by a draft pass's own probabilities use (DFlash2 + DDTree, Arbora w/o path scorer);
the merge-rule dump stores 64.

```bash
X8="--topk q@e0 --topk q@e1 --topk q@e2 --topk q@e3 --topk q@e4 --topk q@e5 --topk q@e6 --topk q@e7"
X4="--topk q@e0 --topk q@e1 --topk q@e2 --topk q@e3"
REF="--ref-trace $TRACES/qwen3-8b-chain/pass1 --ref-acceptance $TRACES/qwen3-8b-chain/server-trace/acceptance.jsonl"
COMMON="--eval $EVAL $REF --draft frozen=$CKPT/drafter --topk frozen"

# 8 Arbora experts, fully trained and at step 2,000
eval/offline/run_compare.sh $DUMPS/e8-s11000 $COMMON --draft q=$CKPT/experts-e8-s11000 --paths q $X8 --topk-k 8
eval/offline/run_compare.sh $DUMPS/e8-s2000  $COMMON --draft q=$CKPT/experts-e8-s2000  --paths q $X8 --topk-k 8
# 4 Arbora experts of width 1/8 and of width 1/4, step 2,000
eval/offline/run_compare.sh $DUMPS/e4-eighth  $COMMON --draft q=$CKPT/experts-e4-eighth-s2000  --paths q $X4 --topk-k 8
eval/offline/run_compare.sh $DUMPS/e4-quarter $COMMON --draft q=$CKPT/experts-e4-quarter-s2000 --paths q $X4 --topk-k 8
# 8 Arbora experts, each block training a randomly chosen expert, step 2,000
eval/offline/run_compare.sh $DUMPS/e8-random $COMMON --draft q=$CKPT/experts-e8-random-s2000 --paths q $X8 --topk-k 8
# the drafter trained 10,662 more steps
eval/offline/run_compare.sh $DUMPS/drafter-more $COMMON --draft more=$CKPT/drafter-more --topk more --topk-k 8
# one wide MLP: merge the extra MLP into the drafter's MLP first
envs/aurora/bin/python eval/offline/merge_extra_mlp.py $CKPT/wide12288-s8000 $CKPT/wide12288-s8000-merged
eval/offline/run_compare.sh $DUMPS/wide $COMMON --draft wide=$CKPT/wide12288-s8000-merged --topk wide --topk-k 8
# five separately trained drafters
eval/offline/run_compare.sh $DUMPS/ens5 $COMMON --draft lr6e4=$CKPT/drafter-lr6e4 --draft scratch=$CKPT/drafter-scratch \
  --draft lr1e4=$CKPT/drafter-lr1e4-e2 --draft cont=$CKPT/drafter-cont \
  --topk lr6e4 --topk scratch --topk lr1e4 --topk cont --topk-k 8
# merge rules: every Arbora expert's top 64 per position
eval/offline/run_compare.sh $DUMPS/e8-s11000-k64 $COMMON --draft q=$CKPT/experts-e8-s11000 --paths q $X8 --topk-k 64
```

## Table 11 (Appendix C.3, Arbora Experts): trace-driven AL (Qwen3-8B)

Each drafter is scored with its own probabilities; several draft passes are merged with the serving rule `mixl` (a
prefix's score is the log of the summed probabilities of the passes whose own N - 1 best list holds it: the sum rule of
Table 5; for the five separately trained drafters the paper calls this merge SpecInfer's merge).

```bash
B=eval/offline/bestfirst_tree.py; C="--caps 16,32,64"
envs/cpu/bin/python $B $DUMPS/e8-s11000/phase_a.npz $DUMPS/e8-s11000/meta.json $RES/e8-s11000.json frozen:max:frozen \
  exp8:mixl:q@e0,q@e1,q@e2,q@e3,q@e4,q@e5,q@e6,q@e7 $C               # frozen drafter only; 8, width 1/8, fully trained
envs/cpu/bin/python $B $DUMPS/wide/phase_a.npz $DUMPS/wide/meta.json $RES/wide.json wide:max:wide $C   # one MLP of width 12,288
envs/cpu/bin/python $B $DUMPS/e4-eighth/phase_a.npz $DUMPS/e4-eighth/meta.json $RES/e4-eighth.json \
  exp4:mixl:q@e0,q@e1,q@e2,q@e3 $C                                                       # 4, width 1/8
envs/cpu/bin/python $B $DUMPS/e4-quarter/phase_a.npz $DUMPS/e4-quarter/meta.json $RES/e4-quarter.json \
  exp4:mixl:q@e0,q@e1,q@e2,q@e3 $C                                                       # 4, width 1/4
envs/cpu/bin/python $B $DUMPS/e8-s2000/phase_a.npz $DUMPS/e8-s2000/meta.json $RES/e8-s2000.json \
  exp8:mixl:q@e0,q@e1,q@e2,q@e3,q@e4,q@e5,q@e6,q@e7 $C                                   # 8, width 1/8
envs/cpu/bin/python $B $DUMPS/e8-random/phase_a.npz $DUMPS/e8-random/meta.json $RES/e8-random.json \
  exp8:mixl:q@e0,q@e1,q@e2,q@e3,q@e4,q@e5,q@e6,q@e7 $C                                   # 8, width 1/8, random
envs/cpu/bin/python $B $DUMPS/drafter-more/phase_a.npz $DUMPS/drafter-more/meta.json $RES/drafter-more.json \
  more:max:more $C                                                                       # Drafter, 10,662 more steps
envs/cpu/bin/python $B $DUMPS/ens5/phase_a.npz $DUMPS/ens5/meta.json $RES/ens5.json \
  ens5:mixl:frozen,lr6e4,scratch,lr1e4,cont $C                                           # 5 separately trained drafters
```

| Row | Spec | N = 16 | N = 32 | N = 64 |
|---|---|---:|---:|---:|
| Frozen drafter only | `frozen` | 5.147 | 5.640 | 5.997 |
| + one MLP of width 12,288 | `wide` | 5.147 | 5.635 | 6.013 |
| + Arbora experts: 4, width 1/8 | `exp4` | 5.512 | 6.111 | 6.581 |
| 4, width 1/4 | `exp4` | 5.505 | 6.117 | 6.569 |
| 8, width 1/8 | `exp8` (step 2,000) | 5.598 | 6.259 | 6.725 |
| 8, width 1/8, random | `exp8` (step 2,000) | 5.148 | 5.632 | 6.008 |
| 8, width 1/8, fully trained | `exp8` (step 11,000) | 5.670 | 6.338 | 6.843 |
| Drafter, 10,662 more steps | `more` | 5.161 | 5.619 | 5.959 |
| 5 separately trained drafters | `ens5` | 5.235 | 5.739 | 6.138 |

At N = 16 the fully trained Arbora experts gain 10.2% over the frozen drafter and the five separately trained drafters
1.7% (Section 4.3, Ablation; Appendix C.3, Arbora Experts); training a randomly chosen expert on each block gains nothing
at step 2,000.

Appendix C.3 also gives each Arbora expert alone and a second random seed of the 8 Arbora experts (seed 43, step 2,000,
trained in `../../training/README.md`):

```bash
# each fully trained Arbora expert alone
envs/cpu/bin/python $B $DUMPS/e8-s11000/phase_a.npz $DUMPS/e8-s11000/meta.json $RES/e8-s11000-single.json \
  e0:mixl:q@e0 e1:mixl:q@e1 e2:mixl:q@e2 e3:mixl:q@e3 e4:mixl:q@e4 e5:mixl:q@e5 e6:mixl:q@e6 e7:mixl:q@e7 --caps 16,64
# the second seed against the first, at step 2,000
eval/offline/run_compare.sh $DUMPS/e8-s2000-s43 $COMMON --draft q=$CKPT/experts-e8-s2000-s43 --paths q $X8 --topk-k 8
for d in e8-s2000 e8-s2000-s43; do
  envs/cpu/bin/python $B $DUMPS/$d/phase_a.npz $DUMPS/$d/meta.json $RES/$d-n128.json \
    exp8:mixl:q@e0,q@e1,q@e2,q@e3,q@e4,q@e5,q@e6,q@e7 --caps 16,32,64,80,128
done
```

Expected: each expert alone 4.07 to 4.50 at N = 16 and 4.71 to 5.16 at N = 64; at N = 16 / 32 / 64 / 80 / 128,
5.598 / 6.259 / 6.725 / 6.852 / 7.106 for the first seed and 5.597 / 6.254 / 6.728 / 6.870 / 7.125 for the second
(-0.07% to +0.26%).

Choosing the checkpoint of an AL-vs-steps curve: evaluate every saved step as above and tabulate, e.g.
`envs/cpu/bin/python eval/offline/curve_table.py --row exp8 --stop-rule 2000=$RES/e8-s2000.json 4000=$RES/e8-s4000.json ...`.
The Arbora experts' run stops when two consecutive checkpoints each gain less than 0.3% at N = 64 (here after step 10,000);
the learning-rate decay segment then starts from step 10,000. Expected at N = 64 (Appendix A.3, Training Details): 6.725,
6.782, 6.805, 6.802 and 6.817 at steps 2,000 to 10,000, and 6.843 at step 11,000.

## Where runs stop on Qwen3-8B (Appendix B.2, Trace-Driven Evaluation)

```bash
envs/cpu/bin/python eval/offline/tree_headroom_8b.py $DUMPS/e8-s11000/phase_a.npz $DUMPS/e8-s11000/meta.json $RES/headroom.json \
  --srcs q@e0,q@e1,q@e2,q@e3,q@e4,q@e5,q@e6,q@e7 --base frozen --caps 16,64
```

Each draft pass is scored by its own probabilities. A step ends on a token inside the candidates (`intree`), on a token
outside them (`nocand`), or with the whole block accepted or the request ended (`full`). Expected at N = 64: 60.5%, 32.2%
and 7.3% for the frozen drafter and its top 8 tokens per position, and 73.1%, 16.5% and 10.4% for the 8 Arbora experts and
the union of their top 8; the trees reach 5.997 and 6.843. At N = 16 the frozen drafter's shares are 73.8%, 21.0% and 5.2%.

## Table 5 (Appendix A.4, Merging the Arbora Experts' Paths): Qwen3-8B

```bash
envs/cpu/bin/python eval/offline/merge_rules.py $DUMPS/e8-s11000-k64/phase_a.npz $DUMPS/e8-s11000-k64/meta.json $RES/merge-rules.json \
  --caps 16,64
```

Expected AL: sum 5.671 / 6.844, maximum 5.559 / 6.789, union rescored 5.659 / 6.838 (N = 16 / 64). The union rows
also report `union_nodes_not_in_sum`: 2.5% and 2.6% of the rescored trees.

## Figure 4 (Appendix C.4, Tokens Verified per Step): trace-driven AL on Qwen3.8-27B

```bash
# DFlash2 chain (the drafter's own path selector), and the oracle tree (`ceiling`), which the figure does not plot
envs/cpu/bin/python eval/offline/selector_headroom.py $L_ORIG $RES/headroom-27b-orig.json
# DFlash2 + DDTree, the marginal renormalized over the 16 candidates, and the tree of the drafter's own path selector
envs/cpu/bin/python eval/offline/tree_compare.py $L_ORIG $T27 $RES/tree-compare-27b.json
# Arbora w/o experts: the tree of the trained path scorer
envs/cpu/bin/python eval/offline/selector_headroom.py $L_ARB $RES/headroom-27b-arbora.json
# the figure
envs/cpu/bin/python eval/figures/fig_al_budget.py --orig $RES/headroom-27b-orig.json --ddtree $RES/tree-compare-27b.json \
  --arbora $RES/headroom-27b-arbora.json --out $RES/al_budget.pdf
```

| N | 8 | 16 | 32 | 64 | Source |
|---|---:|---:|---:|---:|---|
| Arbora w/o experts | 4.86 | 6.21 | 6.90 | 7.39 | `selector` of the third command |
| DFlash2 + DDTree | 4.54 | 5.51 | 5.95 | 6.31 | `ddtree` of the second command |
| DFlash2 | 4.46 | 5.07 | 5.07 | 5.07 | `dflash2` of the first command (`chain` of the second) |

The second command's `marg16` row (5.55 at N = 16, against 5.51 for DFlash2 + DDTree) is the drafter's probability
renormalized over the 16 candidates without the parent (Appendix B.2, Trace-Driven Evaluation; Section 4.3: normalizing
alone changes the AL by less than 1%). `OFFLINE_CAPS=8,16,32,64,128` adds N = 128 to `selector_headroom.py`;
`tree_compare.py` has fixed values of N (8, 16, 32, 64).

## Appendix B.2 (Trace-Driven Evaluation)

Replay against serving (6.21 for Arbora w/o experts and 6.33 for Arbora at N = 16, against 6.21 and 6.31 in serving):

```bash
envs/cpu/bin/python eval/offline/tree_multidraft.py $L_EXP $T27 $RES/multidraft-27b.json single
```

Expected: `mixe` (the 8 Arbora experts merged) 4.86 / 6.33 / 7.15 / 7.72 at N = 8 / 16 / 32 / 64, against 4.86 /
6.21 / 6.90 / 7.39 for Arbora w/o experts. The rows `chain`, `sel` and `mixl` of this output also use the dump's normal
draft pass, which for a checkpoint with Arbora experts mixes the experts by its historical router tensors; no number of
the paper uses them.

Where runs stop at N = 16 (inside the candidates, outside them, whole block accepted or request ended): 68.1%, 20.1% and
11.8% for Arbora w/o experts on Qwen3.8-27B are `rounds.16` (`pruned`, `missing`, `full`) of
`$RES/headroom-27b-arbora.json`; the Qwen3-8B shares are in "Where runs stop on Qwen3-8B" above.

Placing the target's path as deep as the candidates allow gives the upper bound `ceiling` of `selector_headroom.py`: 9.14
on Qwen3.8-27B from N = 16 on, against 5.07, 5.51 and 6.21 for DFlash2, DFlash2 + DDTree and Arbora w/o experts at N = 16.

The renormalized marginal (5.55) is in the section on Figure 4; the trace-driven AL of the path scorers of Table 10 is in
the section on Table 10.

## Recalibration (Appendix A.2, Training the Path Scorer)

```bash
envs/cpu/bin/python eval/offline/calibrate_selector.py $L_ARB $RES/calibrate-27b-arbora.json
```

Expected, relative to the trained path scorer's own tree: logistic per-edge calibration -1.42% / -1.99% / -2.39% /
-2.67%, per-depth temperature -0.23% / -0.11% / -0.21% / -0.31%, temperature and coverage -0.28% / -0.03% /
-0.13% / -0.15% (N = 8 / 16 / 32 / 64): every recalibration lowers the trace-driven AL by 0.03-2.7%.

## Table 8 (Appendix C.2, Path Scorer): the objective, Qwen3.8-27B

The path selector of the Qwen3.8-27B drafter before training, trained with the CE alone, and trained with the tree loss
(the path scorer), with the same data, 18,400 steps and learning rate. The CE run is `train_qwen3.8-27b.sh` with `ce` (data
preparation as in `training/path_scorer/README.md`, section "Qwen3.8-27B"). The three are scored on one dump that holds the
drafter's hidden states, so all three see the same candidates.

```bash
P=training/path_scorer
PREP=prepared/qwen3.8-27b-prep $P/train_qwen3.8-27b.sh $CKPT/qwen3.8-27b-drafter prepared/qwen3.8-27b-traj/traj.jsonl \
  runs/path-scorer-27b-ce ce
SCORER_DUMP_HIDDEN=1 TP=2 GPUS=0,1 $P/dump_lattice.sh Qwen/Qwen3.8-27B $CKPT/d27-sglang $EVAL $DUMPS/l27-hidden
envs/aurora/bin/python $P/train_cached.py --eval $DUMPS/l27-hidden --out $RES/objective-27b \
  --eval-weights before=$CKPT/d27-sglang/model.safetensors \
  ce=runs/path-scorer-27b-ce/checkpoints/0/model.safetensors tree=$CKPT/qwen3.8-27b-path-scorer.safetensors
```

`train_qwen3.8-27b.sh` writes every save of the run to `checkpoints/0`, which holds step 18,400 at the end.

Expected (`eval.selector` of `before.json`, `ce.json` and `tree.json` at N = 8 / 16 / 32 / 64): 4.817 / 6.142 / 6.823 /
7.313 before training, 4.825 / 6.139 / 6.819 / 7.298 with the CE, 4.859 / 6.213 / 6.900 / 7.392 with the tree loss.

## Table 10 (Appendix C.2, Path Scorer): the learning rate

The path scorers of GLM-5.3-Flash, MiniMax-M3.1-Flash and the three more targets of Appendix D.2 (Qwen3.6-35B-A3B,
Muse-Glimmer-30B and Gemma-4-31B-it) are trained at four learning rates on a dump of the released drafter, and each run
evaluates its best held-out step on the dump of the evaluation prompts (`training/path_scorer/README.md`, section
"Targets with a released DFlash2 drafter"). `training/path_scorer/select_lr.py` prints one row of Table 10 per target
from these runs (the released path selector and each learning rate, trace-driven AL at N = 16) and the chosen run:

```bash
envs/aurora/bin/python training/path_scorer/select_lr.py runs/minimax/scorer
```

Expected: the table; the chosen runs are 1e-4 and step 1,000 on GLM-5.3-Flash, 3e-5 and step 1,000 on MiniMax-M3.1-Flash and
Qwen3.6-35B-A3B, 3e-5 and step 900 on Gemma-4-31B-it, and 1e-5 and step 1,100 on Muse-Glimmer-30B (Appendix A.2, Training
the Path Scorer). The trace-driven AL of each chosen path scorer differs from the serving AL of its Arbora w/o experts row
(Table 6, Appendix C.1, and Table 19, Appendix D.2) by at most 0.04 (Appendix B.2).
