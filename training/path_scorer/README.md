# Path-scorer training

The path scorer is the DFlash2 path selector trained for the tree it builds. For every draft block it scores
candidate `c` at position `i` after its parent `p`, a candidate of the previous position, as in Eq. 2 of the paper,
`s_i(p, c) = z_i(c) + sum_j U[p, j] (W h_i)_j U'[c, j]` (`z_i` the draft logit, `h_i` the draft hidden state, `U`, `U'`
the token embeddings of the parent and of the candidate, tensors `predecessor_codebook` and `successor_codebook`, `W` the
hidden projection, `hidden_projection.weight`) and
normalises over the K candidates of the position (K = 16; 32 on MiniMax-M3.1-Flash). The tree is the `N - 1` draft paths with the highest cumulative
log-probability. The drafter is frozen during training, so the candidate sets do not change; only `U`, `U'` and `W`
receive gradients.

Loss (Eq. 5 and Algorithm 1 of the paper, `tree_loss.py`): for the target path `x_1..x_m` of a block, with
`S_k = sum_{i<=k} log pi_i(x_i | x_{i-1})` and `tau_k` the score the prefix `x_{1:k}` has to beat to be in the tree
(the `(N - k)`-th best score among paths that leave the target path at depth `<= k`), the block loss is
`-sum_k log sigmoid((S_k - tau_k) / T)` with `T = 1 / beta = 1`, `N = 16`, averaged over blocks with a supervised position,
plus `lambda = 0.1` times the DFlash2 path selector's cross-entropy (CE).

## Files

| File | Role |
|---|---|
| `tree_loss.py` | tree search, per-prefix thresholds and tree loss; identical in computation to `speculators/models/dflash2/selector_tree.py` installed by `training/speculators/patches/drafter-and-path-scorer.patch` |
| `scorer_common.py` | cached inputs, scores, the path selector's CE, the tree objectives and the offline AL (shared by the three trainers below) |
| `train_qwen3.8-27b.sh` | Qwen3.8-27B: trains the path scorer with the patched speculators trainer (vLLM verifier + FSDP trainer) |
| `train_qwen3_8b.py`, `train_qwen3_8b.sh`, `gen_greedy_qwen3_8b.py`, `runs/qwen3-8b-{tree,ce}.json` | Qwen3-8B: greedy training sequences, then training on the frozen drafter with target and drafter forward passes at every step (no dump) |
| `dump_batched.sh`, `hook/batched_dump.py`, `train_dump.py`, `select_lr.py` | the targets with a released DFlash2 drafter (GLM-5.3-Flash, MiniMax-M3.1-Flash, and Qwen3.6-35B-A3B, Muse-Glimmer-30B, Gemma-4-31B-it of Appendix D.2): dump of the path-scorer inputs from SGLang, training on the dump at each learning rate, choice on the held-out requests |
| `train_cached.py` | trains a path scorer on cached lattice dumps on one GPU, or evaluates path scorers offline (`--eval-weights`) |
| `dump_lattice.sh`, `hook/lattice_dump.py` | lattice dump of a DFlash2 drafter on SGLang (one request at a time): candidates and path-scorer scores per anchor; optional marginal fields, path-scorer inputs and per-expert passes; input of `eval/offline` and of cached training |
| `hook/sitecustomize.py` | installs the dump selected by `SCORER_DUMP_KIND` (`lattice` or `batched`) in the SGLang server processes |
| `dump_client.py` | client of both dump servers |
| `make_train_prompts.py` | draws training prompts from a prompt file, excluding the evaluation prompts |
| `build_scorer_export.py` | puts a trained path scorer into a serving drafter or serving Arbora experts (replaces only the three `candidate_selector` tensors) |
| `export_d2_for_sglang.py` | speculators DFlash2 / Arbora experts checkpoint -> SGLang (z-lab) config layout |

The import of a z-lab DFlash2 drafter into the speculators layout is `training/scripts/import_zlab_dflash2.py`.
Every script prints its usage with `--help`. Paths below are relative to the repository root; `envs/` and `build/`
are created by `setup.sh`.

### Data formats

- Prompt files (evaluation prompts, training prompts): JSONL rows `{"id", "domain", "conversations": [{"role", "content"}, ...]}`.
  Commands below use `$EVAL` for the evaluation prompt file.
- Dump request files (`<prefix><id>.npz`, prefix `eval_` or `train_`). Every file: `output_ids [O]`, `prompt_len`,
  `anchor [T]`, `seq_len [T]`, `cand [T, 15, K]`, `chain [T, 16]`. The lattice scores `sc [T, 15, K, K]`: in the
  single-request dumps of `dump_lattice.sh` and in the `eval_` files of `dump_batched.sh`, not in its `train_` files. The
  path-scorer inputs `unary [T, 15, K]` and the hidden states: `hid [T, 15, H]` (fp16) in the `eval_` files of
  `dump_batched.sh` and in the lattice dumps with `SCORER_DUMP_HIDDEN=1`, `hid_i8` + `hid_scale` (int8, one fp16 scale per
  128 elements) in the `train_` files of `dump_batched.sh`. K = 16 candidates per position (32 on MiniMax-M3.1-Flash). A
  block is the anchor and 15 drafted positions; every output position of the target's greedy output except the last is
  one anchor, and anchor `t` has the target path `output_ids[t + 1 : t + 16]`.
- Trained path scorers: safetensors with `candidate_selector.{predecessor_codebook, successor_codebook,
  hidden_projection.weight}` (bf16).

Our trained weights are on Hugging Face under `arbora-anon/<name>`; every script also takes local
directories. Used here: `arbora-anon/arbora-qwen3-8b-drafter` (Qwen3-8B drafter, Aurora HF
export), `arbora-anon/arbora-qwen3.8-27b-drafter` (Qwen3.8-27B drafter, speculators layout),
`arbora-anon/arbora-qwen3.8-27b-experts`, and the trained scorers `arbora-anon/arbora-qwen3-8b-path-scorer` (tree loss,
step 12,000), `arbora-anon/arbora-qwen3-8b-selector-ce` (CE-trained selector of the Qwen3-8B DFlash2 row) and
`arbora-anon/arbora-qwen3.8-27b-path-scorer`; for MiniMax-M3.1-Flash `arbora-anon/arbora-minimax-m3.1-flash-path-scorer` (the three
`candidate_selector` tensors, as `train_dump.py` writes them) and `arbora-anon/arbora-minimax-m3.1-flash-experts` (its Arbora
experts in the SGLang layout); for the three more targets of Appendix D.2 `arbora-anon/arbora-qwen3.6-35b-a3b-path-scorer`,
`arbora-anon/arbora-muse-glimmer-30b-path-scorer` and `arbora-anon/arbora-gemma-4-31b-it-path-scorer`. The GLM-5.3-Flash path
scorer is not released (see below). Prompt files are supplied by
the user in the format of [`../../data/README.md`](../../data/README.md).

Arbora experts with a path scorer: `export_d2_for_sglang.py` writes the serving layout of the Arbora experts checkpoint and
`build_scorer_export.py` swaps in the three path-scorer tensors, as for a single drafter (Qwen3.8-27B below, GLM-5.3-Flash and
MiniMax-M3.1-Flash in [`../README.md`](../README.md)).

## Qwen3.8-27B

The path scorer starts from the drafter's path selector and is trained with the speculators trainer (patched with
`training/speculators/patches/drafter-and-path-scorer.patch`) for 18,400 steps. speculators names checkpoints by epoch,
so every save of this one-epoch run (every 1/16 epoch and at the end) overwrites `checkpoints/0`; at the end it holds step
18,400, the checkpoint the paper uses. About 5.2 hours on 8 GPUs.

```bash
# speculators checkout at 0a1b3e0a with the patch applied, in build/training/speculators/drafter-and-path-scorer
# (override with SPECULATORS=<dir>); setup.sh has already built it, otherwise:
training/scripts/build_speculators.sh drafter-and-path-scorer
# 8 GPUs: verifier (vLLM, DP3) on 0-2, trainer on 3-7; traj.jsonl and the prepared dataset of data/README.md, section 4
PREP=prepared/qwen3.8-27b-prep training/path_scorer/train_qwen3.8-27b.sh \
    <arbora-qwen3.8-27b-drafter dir> prepared/qwen3.8-27b-traj/traj.jsonl runs/path-scorer-27b tree
```

Arguments passed to `scripts/train.py` (besides data and paths): `--train-selector-only --selector-objective tree
--selector-tree-nodes 16 --selector-tree-temperature 1.0 --selector-tree-ce-weight 0.1 --selector-tree-tau per_prefix
--scheduler-total-steps 18400 --max-steps 18400 --train-data-ratio 0.999 --speculator-type dflash2 --block-size 16
--target-layer-ids 5 19 33 47 61 --max-anchors 512 --dflash-decay-gamma 7.0 --total-seq-len 8192 --optimizer adamw
--lr 1e-4 --weight-decay 0.0 --scheduler-type cosine --scheduler-warmup-ratio 0.005 --epochs 1 --seed 42 --fsdp-shard
--checkpoint-freq 0.0625`. The verifier runs with `--max-model-len 12288 --enforce-eager --gpu-memory-utilization 0.95`
and data is prepared with `--seq-length 8192 --seed 42`. `ce` instead of `tree` trains the selector with the CE alone
(Table 8, Appendix C.2).

The loss settings of Appendix C.2 (Path Scorer) are 3,000-step runs from the same start on the same data: `STEPS=3000`
with the defaults (beta 1, lambda 0.1), with `TREE_BETA=2` or `TREE_BETA=0.5` (`--selector-tree-temperature` is 1 / beta),
with `TREE_LAMBDA=0` or `TREE_LAMBDA=1` (`--selector-tree-ce-weight`), and `ce`; e.g.

```bash
STEPS=3000 TREE_BETA=2 PREP=prepared/qwen3.8-27b-prep training/path_scorer/train_qwen3.8-27b.sh \
    <arbora-qwen3.8-27b-drafter dir> prepared/qwen3.8-27b-traj/traj.jsonl runs/path-scorer-27b-beta2 tree
```

The speculators trainer used here takes a single N (`--selector-tree-nodes`), so this repository does not include the
other setting of that paragraph, the Qwen3.8-27B run trained at N = 8 to 64 together. The tree loss of `scorer_common.py`
does average over a list of N (`"nodes"` in a `--runs` entry), which `train_cached.py` (training on cached lattice dumps,
below) and `train_qwen3_8b.py` accept; neither is the trainer or the data of the paper's run.

Serving drafter with the trained path scorer:

```bash
envs/sglang-main/bin/python training/path_scorer/export_d2_for_sglang.py \
    <arbora-qwen3.8-27b-drafter dir> runs/drafter-27b-sglang --target <local Qwen3.8-27B dir>
envs/sglang-main/bin/python training/path_scorer/build_scorer_export.py \
    runs/drafter-27b-sglang runs/path-scorer-27b/checkpoints/0/model.safetensors runs/drafter-27b-path-scorer
```

### Qwen3.8-27B lattice dumps (inputs of `eval/offline`)

Each dump runs the target with one drafter on the evaluation prompt file (one request at a time, 128 output tokens, thinking on,
greedy, TP2 on two GPUs, the `d2-chain` stack) and writes `eval_<prompt id>.npz` per prompt plus `trace.jsonl`
(`prompt_id`, `domain`). Fields: `output_ids`, `prompt_len`, `anchor`, `seq_len`, `chain` [T, 16], `cand` [T, 15, 16],
`sc` [T, 15, 16, 16]; with `SCORER_DUMP_MARGINAL=1` also `cand_logit` [T, 15, 16] and `lse` [T, 15]; with
`SCORER_DUMP_HIDDEN=1` also `hid` [T, 15, 5120] and `unary` [T, 15, 16]; with `SCORER_DUMP_VARIANTS` also
`cand_single<e>` [T, 15, 16] and `sc_single<e>` [T, 15, 16, 16] for every listed Arbora expert `e`.

```bash
P=training/path_scorer; PY=envs/sglang-main/bin/python; T27=<local Qwen3.8-27B dir>
# serving-layout drafters: the drafter with its original selector, with the trained path scorer, and the Arbora
# experts (8 experts of width 2,176 per layer, step 5,000) with the same trained path scorer
$PY $P/export_d2_for_sglang.py <arbora-qwen3.8-27b-drafter dir> runs/drafter-27b-sglang --target $T27
$PY $P/build_scorer_export.py runs/drafter-27b-sglang \
    runs/path-scorer-27b/checkpoints/0/model.safetensors runs/drafter-27b-path-scorer
$PY $P/export_d2_for_sglang.py <arbora-qwen3.8-27b-experts dir> runs/experts-27b-sglang --target $T27
$PY $P/build_scorer_export.py runs/experts-27b-sglang \
    runs/path-scorer-27b/checkpoints/0/model.safetensors runs/experts-27b-path-scorer

# original selector, with the marginal fields (DDTree scores and the DFlash2 chain of Figure 4 (trace-driven AL on
# Qwen3.8-27B against the tokens verified per step))
SCORER_DUMP_MARGINAL=1 $P/dump_lattice.sh $T27 runs/drafter-27b-sglang $EVAL dumps/27b-orig
# trained path scorer (Arbora curve, recalibration)
$P/dump_lattice.sh $T27 runs/drafter-27b-path-scorer $EVAL dumps/27b-arbora
# Arbora experts with the trained path scorer: one pass per Arbora expert, plus the checkpoint's normal pass
SCORER_DUMP_VARIANTS=single:0,single:1,single:2,single:3,single:4,single:5,single:6,single:7 \
    $P/dump_lattice.sh $T27 runs/experts-27b-path-scorer $EVAL dumps/27b-experts
# merged tree of the 8 Arbora experts (Appendix B.2, Trace-Driven Evaluation)
mkdir -p results
envs/cpu/bin/python eval/offline/tree_multidraft.py dumps/27b-experts dumps/27b-experts/trace.jsonl results/multidraft-27b.json single
```

In an expert pass `single:<e>`, expert `e` alone is added to the frozen MLP in every draft layer with weight 1; the pass
reruns the draft forward on a copy of the step's batch, and the path scorer then scores its candidates. Arbora merges
these 8 passes (row `mixe` of `tree_multidraft.py`). The normal pass of an experts checkpoint is not an Arbora
configuration: in it the frozen historical router mixes the experts, so the rows of `tree_multidraft.py` that use it
(`chain`, `sel`, `mixl`, `best-chain`) are not Arbora either. Sizes: about 6 GB for the expert dump, about 1 GB for the others;
`SCORER_DUMP_HIDDEN=1` adds `hid`, 15 x 5,120 fp16 values (150 KB) per anchor.

Path scorers can also be compared offline on a dump with `SCORER_DUMP_HIDDEN=1`:

```bash
SCORER_DUMP_HIDDEN=1 $P/dump_lattice.sh $T27 runs/drafter-27b-sglang $EVAL dumps/27b-hidden
envs/aurora/bin/python $P/train_cached.py --eval dumps/27b-hidden --out results/scorers-27b \
    --eval-weights released=runs/drafter-27b-sglang/model.safetensors \
                   path_scorer=runs/path-scorer-27b/checkpoints/0/model.safetensors
```

`train_cached.py` can also train a path scorer from such dumps on one GPU (2,000 training prompts drawn with
`make_train_prompts.py --n 2000 --seed 5`, dumped with prefix `train_` and `SCORER_DUMP_HIDDEN=1`; `--train`, `--init`,
`--runs` as in `runs/`, and `--save` to write the trained tensors); the paper's Qwen3.8-27B path scorer is the speculators
run above.

## Qwen3-8B

The Qwen3-8B drafter (DFlash, no path selector) gets a DFlash2 path selector of rank 256 with 16 candidates,
initialised from a normal distribution (std 0.02), trained with the drafter and target frozen, both run at every step
(no dump). Training data:
the target's greedy outputs (thinking on, up to 512 tokens) for 32,000 prompts drawn (seed 5) from the
drafter's training file, excluding the evaluation prompts; 100 sequences are held out. Two scorers are trained side by side on
4 GPUs each, one sequence per GPU per step (about 1,600 anchors per step): the tree loss (`runs/qwen3-8b-tree.json`,
the path scorer of the Arbora rows) and the path selector's CE alone (`runs/qwen3-8b-ce.json`, the path selector of the
DFlash2 row). Both: AdamW, weight decay 0.01, LR 1e-4, 0.5% warm-up then cosine to 0 over 18,400 steps; the held-out AL at
N = 16 every 1,000 steps picks the step (step 12,000 for the tree loss, 16,000 for the CE).

```bash
DRAFT=<arbora-qwen3-8b-drafter dir> CORPUS=prepared/qwen3-8b/train.jsonl EVAL=$EVAL \
    training/path_scorer/train_qwen3_8b.sh runs/path-scorer-8b
```

Outputs: `runs/path-scorer-8b/train/tree-lr1e-4-18400.safetensors` (the scorer of the best held-out step, loaded by the
`qwen3-8b` serving stack through `ARBORA_DFLASH_SELECTOR`), `...-s{6000,12000,18400}.safetensors`, and the curve in
`tree-lr1e-4-18400.json`. The trainer imports `torchspec` from `training/aurora` (override with `AURORA_SRC`).
With `EVAL_TRACE=<requests.jsonl>` (a serving run of the same drafter on the evaluation prompt file) the curve also
reports the offline AL on those prompts; it is not used to pick the step.

## Targets with a released DFlash2 drafter

GLM-5.3-Flash and MiniMax-M3.1-Flash (Table 1), and Qwen3.6-35B-A3B, Muse-Glimmer-30B and Gemma-4-31B-it (Table 19,
Appendix D.2, More Targets). The path scorer starts from the released drafter's path selector and is trained on a dump
of the frozen drafter's lattices. The GLM-5.3-Flash drafter's license (CC BY-NC-ND 4.0) does not allow redistributing
derived weights, so that path scorer is not released: download the released drafter and train it with the commands
below.

Dump (`dump_batched.sh`, `hook/batched_dump.py`): the target with its released drafter on SGLang, eager, overlap
scheduler off, the DFlash2 chain with blocks of 16 (the anchor and 15 drafted positions), with each target's stack and
server flags (`dump_batched.sh --help`). At every decode step the hook records, for every request of the batch, the drafter's
hidden states at the 15 drafted positions and the K candidates per position with their draft logits (K = 16, 32 on
MiniMax-M3.1-Flash), then sends the target an all-mask block, so the target accepts nothing and commits its own greedy
token: every output position is one training block. Data: the target's greedy responses (thinking on, 128 tokens each)
to 20,000 prompts drawn at random from a training prompt file without the evaluation prompts, the same prompts for
every target; the evaluation prompt file is dumped too, for the offline AL.

Training (`train_dump.py`, one GPU, after the dump has finished): only the three `candidate_selector` tensors; the tree
loss (N = 16, beta = 1, per-prefix cut-off) + 0.1 x CE; AdamW, weight decay 0.01, 2,048 blocks per step, 150 linear
warm-up steps, then constant; each training request is used once. 5% of the requests (crc32 of the file name % 20 == 0,
at most 1,000) are held out; every 100 steps the held-out AL at N = 16 is measured, and each run keeps its trained step
with the best held-out AL. One run per learning rate, 1e-5, 3e-5, 1e-4 and 3e-4; `select_lr.py` takes the run with the
best held-out AL and prints the target's row of Table 10 (Appendix C.2, Path Scorer). In the paper: GLM-5.3-Flash 1e-4
(step 1,000), MiniMax-M3.1-Flash 3e-5 (step 1,000), Qwen3.6-35B-A3B 3e-5 (step 1,000), Gemma-4-31B-it 3e-5 (step 900),
Muse-Glimmer-30B 1e-5 (step 1,100). A run takes at most about 30 minutes on one H100.

```bash
P=training/path_scorer; PY=envs/aurora/bin/python; M=${ARBORA_MODELS:-models}
$PY $P/make_train_prompts.py --pool <training prompts.jsonl> --eval-prompts $EVAL \
    --out runs/scorer-prompts-20000.jsonl --n 20000 --seed 6
# dump: 8 GPUs (TP8) for minimax-m3.1-flash and glm-5.3-flash, 2 (TP2) for the three more targets
$P/dump_batched.sh minimax-m3.1-flash $EVAL runs/scorer-prompts-20000.jsonl 20000 runs/minimax/scorer-dump
# one run per learning rate on one GPU each (the four can run side by side on four GPUs); the released drafter's
# model.safetensors holds the initial path selector
for lr in 1e-5 3e-5 1e-4 3e-4; do
  $PY $P/train_dump.py --train runs/minimax/scorer-dump/train --eval runs/minimax/scorer-dump/eval \
      --init <MiniMax-M3.1-Flash-DFlash2 dir>/model.safetensors --out runs/minimax/scorer --name lr$lr --loss tree \
      --lr $lr --held-max 1000 --eval-every 100 --min-files 1 --idle 60
done
$PY $P/select_lr.py runs/minimax/scorer       # paper: lr 3e-5, step 1,000
# the released drafter with the chosen path scorer (the row Arbora w/o experts reads this directory)
$PY $P/build_scorer_export.py <MiniMax-M3.1-Flash-DFlash2 dir> runs/minimax/scorer/lr3e-5.safetensors \
    $M/minimax-m3.1-flash-drafter-path-scorer
```

The Arbora experts of MiniMax-M3.1-Flash and GLM-5.3-Flash take the same path scorer
([`../README.md`](../README.md): `$M/minimax-m3.1-flash-experts-path-scorer`, `$M/glm-5.3-flash-experts-path-scorer`).
`arbora-anon/arbora-minimax-m3.1-flash-path-scorer` is the paper's `lr3e-5.safetensors`: with it in place of
`runs/minimax/scorer/lr3e-5.safetensors`, the last command alone builds the directory. The other targets, the same way
(released drafters downloaded to local directories):

| `<target>` of `dump_batched.sh` | Released drafter (`--init <dir>/model.safetensors`, base of `build_scorer_export.py`) | Learning rate, step in the paper | Directory under `$M` |
|---|---|---|---|
| `glm-5.3-flash` | `incoai/GLM-5.3-Flash-DFlash2` | 1e-4, 1,000 | `glm-5.3-flash-drafter-path-scorer` |
| `qwen3.6-35b-a3b` | `incoai/Qwen3.6-35B-A3B-DFlash2` | 3e-5, 1,000 | `qwen3.6-35b-a3b-drafter-path-scorer` |
| `muse-glimmer-30b` | `z-lab/Muse-Glimmer-30B-DFlash2` | 1e-5, 1,100 | `muse-glimmer-30b-drafter-path-scorer` |
| `gemma-4-31b-it` | `$M/gemma-4-31b-it-drafter` (the RedHatAI drafter converted by `export_d2_for_sglang.py`, `eval/serving/README.md`) | 3e-5, 900 | `gemma-4-31b-it-drafter-path-scorer` |

`--loss ce` trains the CE-only control on the same data.

## Notes

- Offline AL (`scorer_common.evaluate`) = output tokens / decoding steps per request, pooled over requests; the weights
  are rounded to bf16 as served.
- The dumps send the target an all-mask block at every step, so the target accepts no drafted token and commits its
  own greedy token; the outputs are the target's greedy outputs.
- `dump_client.py` appends `trace.jsonl` (prompt id and domain of every prompt) to the dump directory.
- `hook/lattice_dump.py` records batches of one request (`dump_lattice.sh` sends one request at a time);
  `hook/batched_dump.py` records every request of a batch; a request is written when a decode batch no longer holds it,
  and only with one anchor per output token (except the last).
