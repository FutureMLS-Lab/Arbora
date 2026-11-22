# Reproducing the paper

The commands behind the paper's results. The [repository README](../README.md) has the short version, and
[`setup.md`](setup.md) the environments and serving stacks.

The paper's serving numbers were measured with the scripts in `arbora/serving/` (`run_rounds.sh`, `run_bench.sh`,
`summarize_rounds.py`, with the server settings of every target and method, one row of the paper's tables, in `methods.sh`). `serve.sh` and `check_al.py`
in the same directory are a quick check with one server and one request at a time. The drivers in `arbora/measure/`
run the commands below with the paper's rounds, and its collectors compute the reported values from their output
([`arbora/measure/README.md`](../arbora/measure/README.md)). Rows measured on fixed-500 (the paper's held-out set: 500
prompts from code, math, factual questions, creative writing and chat) read a prompt file in the format of
[models and data](models-and-data.md#data) as `F`. AL is the accept length, the tokens each decoding step produces.

## Training

Qwen3-8B, on one node of eight H100 GPUs, with the target's own answers as training data
([data](../arbora/docs/details.md#data)):

| Part of the paper | Commands |
|---|---|
| The DFlash drafter, five epochs (appendix, training details) | [section 1](../arbora/docs/details.md#1-dflash-drafter) of the framework reference |
| The DFlash2 drafter, one more epoch | `DRAFTER=<DFlash drafter> arbora/run.sh qwen3-8b dflash2 runs/qwen3-8b/dflash2` ([section 2](../arbora/docs/details.md#2-dflash2)) |
| The path scorer and the tree loss (method; appendix, training the path scorer) | `arbora/run.sh qwen3-8b path-scorer runs/qwen3-8b/path-scorer` ([section 3](../arbora/docs/details.md#3-path-scorer-and-selector)); the tree loss is the selector objective `tree` in `torchspec/models/ops/selector_tree.py` |
| The Arbora experts (method; appendix, training details) | `arbora/run.sh qwen3-8b experts runs/qwen3-8b/experts` ([section 4b](../arbora/docs/details.md#4b-arbora-experts-on-a-dflash2-drafter)) |
| The files the server loads | `PATH_SCORER_RUN=runs/qwen3-8b/path-scorer EXPERTS_RUN=runs/qwen3-8b/experts arbora/run.sh qwen3-8b serving-files runs/qwen3-8b/serve` |

`DRAFTER` of the last three steps is the `hf/` export of the DFlash2 run (README, [Get started](../README.md#get-started)).
The step counts, learning rates and GPU splits are in `arbora/configs/qwen3-8b-*.yaml` and
`arbora/configs/targets/qwen3-8b.sh`.

The other targets train the path scorer and the Arbora experts with the same steps, `arbora/run.sh <target>
path-scorer|experts|serving-files`, on the settings of `arbora/configs/targets/<target>.sh` (`qwen3.8-27b`,
`minimax-m3.1-flash`, `glm-5.3-flash`, `qwen3.6-35b-a3b`, `gemma-4-31b-it`). Their training files hold the target's
answers as token ids, written to Parquet by `arbora/data/common/tokenized_to_parquet.py`
([data](../arbora/docs/details.md#data)); `arbora/data/regenerate/gen_traj.py` generates the rows from target servers,
and `gen_traj.sh` starts those servers for GLM-5.3-Flash and MiniMax-M3.1-Flash:

```bash
bash arbora/data/regenerate/gen_traj.sh run minimax-m3.1-flash <target dir> prompts.jsonl \
  traj.jsonl
envs/vllm/bin/python arbora/data/common/tokenized_to_parquet.py traj.jsonl \
  train.parquet eval.parquet
export TARGET_MODEL=<target dir> TRAIN_DATA=train.parquet EVAL_DATA=eval.parquet
export DRAFTER=<drafter dir>
arbora/run.sh minimax-m3.1-flash path-scorer runs/minimax-m3.1-flash/path-scorer
```

`DRAFTER` is the released drafter on MiniMax-M3.1-Flash, GLM-5.3-Flash and Qwen3.6-35B-A3B. On Qwen3.8-27B
(`arbora-anon/arbora-qwen3.8-27b-drafter`) and Gemma-4-31B-it (the released drafter), the drafter is in the format of
the speculators library, and `DRAFTER` is the output of `arbora/path_scorer/export_d2_for_sglang.py`:

```bash
envs/aurora/bin/python arbora/path_scorer/export_d2_for_sglang.py <drafter dir> <out dir> --target <target dir>
export DRAFTER=<out dir>
```

GLM-5.3-Flash trains on two nodes; the header of its preset gives the commands
([details](../arbora/docs/details.md#7-other-targets-the-vllm-engine)).

## Setup for the measurements

```bash
envs/sglang-main/bin/python arbora/serving/build_serving.py d2-chain-samp d2-tree-samp \
  d2-arbora-experts-samp d2-arbora-experts-nsweep d2-tree-swa d2-gemma d2-gemma-tree \
  d2-gemma-experts d2-chain-online d2-arbora-experts-online
envs/sglang-glm/bin/python arbora/serving/build_serving.py glm-samp minimax-samp
envs/aurora/bin/hf download arbora-anon/arbora-public-benchmarks --repo-type dataset \
  --local-dir arbora/data/public/built

R=arbora/serving; F=<prompt file in the fixed-500 format>
export TARGET=<target dir> ARBORA_MODELS=models
export CUDA_DRIVER_LIB_DIR=<dir with only the driver libraries>
```

The scripts read the serving files under `ARBORA_MODELS` by the local names listed at the top of
`arbora/serving/methods.sh`. For Qwen3-8B, with the files of the training steps above:

```bash
S=runs/qwen3-8b/serve; mkdir -p models
ln -s "$(realpath "$DRAFTER")" models/qwen3-8b-drafter
ln -s "$(realpath $S/drafter-path-scorer)" models/qwen3-8b-drafter-path-scorer
ln -s "$(realpath $S/experts-path-scorer)" models/qwen3-8b-experts-path-scorer
ln -s "$(realpath $S/experts-path-scorer)" models/qwen3-8b-experts
```

The trained weights of the paper load under the same names ([loading the trained weights](models-and-data.md#loading-the-trained-weights)).
The other targets use the same names with their own prefix (`qwen3.8-27b-`, `glm-5.3-flash-`, `minimax-m3.1-flash-`,
`qwen3.6-35b-a3b-`, `gemma-4-31b-it-`, `muse-glimmer-30b-`). On GLM-5.3-Flash, MiniMax-M3.1-Flash, Qwen3.6-35B-A3B and
Muse-Glimmer-30B, the DFlash2 row serves the released drafter, which `RELEASED_DRAFTER=<dir>` points to; on
Gemma-4-31B-it it serves `gemma-4-31b-it-drafter`, the converted drafter. Model names: `qwen3-8b`, `qwen3.8-27b`,
`glm-5.3-flash`, `minimax-m3.1-flash`, `qwen3.6-35b-a3b`, `gemma-4-31b-it`, `muse-glimmer-30b`.
Rows: `target`, `dflash2`, `arbora-no-experts`, `arbora-no-scorer` (Arbora w/o path scorer), `arbora`.

## Public benchmarks

The main results, the speedups over the target alone and the public-benchmark tables of the appendix. Every set runs on
its own server, DFlash2 and Arbora alternate over three rounds, and every request generates up to 512 tokens.

| Result | Commands |
|---|---|
| T = 0 | `bash $R/run_rounds.sh <model> --methods "dflash2 arbora" --rounds 3 --max-tokens 512 --warmup-passes 0 --eval arbora/data/public/built/<set>.jsonl --out runs/pub/<model>/public-t0/<set>`; summary: `python3 $R/summarize_rounds.py runs/pub/<model>/public-t0/<set> --rule fastest` |
| T = 1 | the same with `--temperature 1.0` (round k uses seed k) and `--out runs/pub/<model>/public-t1/<set>`; summary: `python3 $R/summarize_rounds.py runs/pub/<model>/public-t1/<set> --rule fastest-al-mean` |
| Speedup over the target alone | `bash $R/run_rounds.sh <model> --methods target --rounds 1 --max-tokens 512 --eval arbora/data/public/built/<set>.jsonl --out runs/pub-target/<model>/public-t0/<set>`, on the same GPUs, at T = 0; cells: `python3 arbora/measure/collect_pub.py runs/pub-target/<model> <model> 0 target` |

On Qwen3-8B and Qwen3.8-27B, the sets are `humaneval`, `mbpp_full`, `gsm8k`, `math500`, `mt_bench_turn1` and
`mt_bench_turn2_<model>`, the second turn after the target's own answer to the first. `arbora/measure/pub_qwen.sh` runs
all six sets at both temperatures; `arbora/measure/collect_pub.py` and `merge_pub.py` compute the cells and the gains.

On GLM-5.3-Flash and MiniMax-M3.1-Flash, the six sets are served in order from one file, `pub6_<model>.jsonl`, whose
domain label is the set name. `arbora/measure/pub_big.sh` runs DFlash2 and Arbora over three rounds at T = 0 and
T = 1 on it, and `collect_pub.py` splits the cells by set:

```bash
envs/aurora/bin/hf download arbora-anon/arbora-public-benchmarks pub6_glm-5.3-flash.jsonl \
  --repo-type dataset --local-dir arbora/data/public/built
ARBORA_ROOT=$PWD/arbora OUT=runs RELEASED_DRAFTER=<released drafter dir> \
  bash arbora/measure/pub_big.sh glm-5.3-flash t0 t1
python3 arbora/measure/collect_pub.py runs/pub/glm-5.3-flash glm-5.3-flash 0 > glm-t0.json
python3 arbora/measure/collect_pub.py runs/pub/glm-5.3-flash glm-5.3-flash 1 > glm-t1.json
python3 arbora/measure/merge_pub.py values.json <target-alone cells.json> glm-t0.json glm-t1.json
```

The same runs without the driver: `bash $R/run_rounds.sh <model> --methods "dflash2 arbora" --rounds 3
--max-tokens 512 --warmup-passes 0 --eval arbora/data/public/built/pub6_<model>.jsonl --out runs/pub/<model>/public-t0`
(and `--temperature 1.0` with `public-t1`), summarized per set by
`python3 $R/summarize_rounds.py runs/pub/<model>/public-t0 --by-domain --rule fastest` (T = 1:
`--rule fastest-al-mean`). `merge_pub.py` reads the target-alone cells from the row `target` on the same file, one round
at T = 0: `bash $R/run_rounds.sh <model> --methods target --rounds 1 --max-tokens 512 --eval <the same file> --out
runs/pub-target/<model>/public-t0`, then `python3 arbora/measure/collect_pub.py runs/pub-target/<model> <model> 0 target`.

## Fixed-500, ablation, tokens verified per step, high load

The paper's measurements on fixed-500 (the ablation and fixed-500 results of the appendix), with up to 128 generated
tokens.

| Result | Commands |
|---|---|
| DFlash2, Arbora w/o experts and Arbora at T = 0 (ablation per target; fixed-500 results) | `bash $R/run_rounds.sh <model> --methods "dflash2 arbora-no-experts arbora" --rounds 2 --passes 2 --max-tokens 128 --eval $F --out runs/f500/<model>/t0` |
| Arbora w/o path scorer at T = 0 | `bash $R/run_rounds.sh <model> --methods arbora-no-scorer --rounds 2 --passes 2 --max-tokens 128 --eval $F --out runs/f500/<model>/t0` |
| Summary of the rows at T = 0 | `python3 $R/summarize_rounds.py runs/f500/<model>/t0 --rule passes3` |
| All four rows at T = 1 | `bash $R/run_rounds.sh <model> --methods "dflash2 arbora-no-experts arbora-no-scorer arbora" --rounds 4 --passes 1 --temperature 1.0 --max-tokens 128 --eval $F --out runs/f500/<model>/t1`; summary: `python3 $R/summarize_rounds.py runs/f500/<model>/t1 --rule sampling` |
| AL gain per domain | `python3 $R/summarize_rounds.py runs/f500/<model>/t0 --by-domain` |
| Tokens verified per step N = 32, 64, 128 | `bash $R/run_rounds.sh <model> --methods "arbora-no-experts arbora" --tokens-per-step <N> --rounds 3 --passes 1 --max-tokens 128 --eval $F --out runs/nscan/<model>/n<N>`; at N = 64 also `arbora-no-scorer`. Qwen3.8-27B: `--rounds 1 --max-running 1`. Summary: `python3 $R/summarize_rounds.py runs/nscan/<model>/n<N> --rule fastest` |
| High load | per round and row: `bash $R/run_bench.sh <model> <row> --concurrency "4 8 16 32" --max-running 32 --eval-repeat 3 --passes 1 --max-tokens 128 --eval $F --out runs/load/<model>/<row>/r<k>` with rows `dflash2` and `arbora-no-experts`, five rounds, the order of the rows changing every round; Qwen3.8-27B: `--concurrency "4 8 16"` and no `--max-running`. Summary: `python3 $R/summarize_rounds.py runs/load/<model> --rule fastest --level <C>` |
| Qwen3.6-35B-A3B and Gemma-4-31B-it (more targets) | `bash $R/run_rounds.sh <qwen3.6-35b-a3b\|gemma-4-31b-it> --methods "dflash2 arbora-no-experts arbora" --rounds 2 --passes 2 --max-tokens 128 --eval $F --out runs/f500/<model>/t0`; Muse-Glimmer-30B: `--methods "dflash2 arbora-no-experts"`. Summary: `--rule passes3` |
| Time per step | `bash $R/profile/profile_step.sh <qwen3-8b\|qwen3.8-27b> <row> --eval $F --out runs/profile/<model>/<row>` with rows `dflash2`, `arbora-no-experts` and `arbora` |

The number of Arbora experts is set when the server starts. In the paper's high-load table, Arbora runs no Arbora
experts from four concurrent requests on, so its cells there are the `arbora-no-experts` measurements.

Drivers in `arbora/measure/`: `q8_serving.sh` (Qwen3-8B, all four rows at T = 0 and T = 1), `q27_serving.sh`
(Qwen3.8-27B) and `big_serving.sh` (GLM-5.3-Flash, MiniMax-M3.1-Flash) for the main rows at T = 0, `f500_extra.sh` for
Arbora w/o path scorer and the rows at T = 1 on these three targets, with `collect_rows.py` and `collect_domains.py`;
`nscan.sh` with `nscan_read.py`; `load.sh` with `collect_load.py` and `merge_load.py`.

## Measurement protocol

The paper's parameter settings:

- In a round, the methods that are compared run one after another on the same GPUs. A pass serves every prompt of the
  workload once. Every run starts a new server and sends ten warm-up requests that are not timed.
- The GPUs are in a shared cluster, where jobs of other users can slow a run down but never speed it up. The fastest
  rounds are therefore the least disturbed, and the paper reports throughput from them. Every method is measured with
  the same protocol, and the methods that are compared alternate within each round. A change in the load of the
  cluster therefore affects them alike, and the comparison between them is fair.
- Public benchmarks: DFlash2 and Arbora run one after another in three rounds, and their order changes in every round.
  At T = 0, every cell reports its fastest round, with the AL of that round. At T = 1, round k uses random seed k, and
  every cell reports the throughput of its fastest round and the mean AL of the three rounds. The target alone runs one
  round at T = 0.
- Fixed-500 at T = 0: every method makes four passes, two in each of two rounds. DFlash2, Arbora w/o experts and Arbora
  run one after another in each round, and Arbora w/o path scorer makes its four passes in two rounds of its own. The
  throughput is the mean of the three fastest of the four passes, and the AL is the mean of the four.
- Fixed-500 at T = 1: every method makes four passes, one in each of four rounds, and round k uses random seed k. The
  throughput is the mean of the three fastest of the four passes, and the AL is the mean of the four.
- High load, released drafters and tokens verified per step: the methods alternate in rounds, five rounds under load and
  three otherwise, and every cell reports its fastest round. A cell with concurrent requests serves fixed-500 three
  times, 1,500 requests. On Qwen3.8-27B, the AL at T = 0 is the same in every round, so the scans over tokens verified
  per step run one round.

Over the four passes of a fixed-500 row at T = 0, the standard deviation of the throughput is at most 0.5% of its mean
and that of the AL at most 0.024. Over the four rounds at T = 1, the AL standard deviation is at most 0.05. The mean
throughput gain of Arbora over DFlash2 on fixed-500 hardly changes with how the passes are summarized. At T = 0, the
mean of all four passes gives 22.5% and each method's median throughput gives 22.5%, against the reported 22.5%. At
T = 1, they give 23.5% and 23.6%, against 23.5%.

## Learning a new domain online

The online-learning results of the paper, in the main text and the appendix, on Qwen3-8B
([section 5](../arbora/docs/details.md#5-online-learning)). One GPU serves the request stream, two GPUs train, and the
server loads the new weights every 120 s.

| Run | Commands |
|---|---|
| The new Arbora expert alone | `MODE=arbora`, `TRAIN_ARGS="--train-scorer 0 --lr-draft 1e-3 --seqs 4 --max-uses 3 --score 0"` |
| The new Arbora expert and the path scorer | `MODE=arbora`, `TRAIN_ARGS="--lr-draft 1e-3 --lr-sel 1e-4 --seqs 4 --max-uses 3 --score 0"` |
| The path scorer alone | `MODE=arbora`, `TRAIN_ARGS="--new-experts 0 --lr-sel 1e-4 --seqs 4 --max-uses 3 --score 0"` |
| DFlash2, whole drafter and path selector | `MODE=dflash2`, `TRAIN_ARGS="--lr-draft 1e-5 --lr-sel 1e-4 --seqs 4 --max-uses 3 --score 0"`, and the same with `--lr-draft 3e-5` or `--lr-draft 1e-4` |
| Choosing the learning rates by replaying the stream without a server | `arbora/online/run_sim.sh`, curves with `arbora/online/sim_curves.py` |

Every run uses `arbora/online/run_live.sh` with the files of the README's step 4 (`MODE=arbora`: `EXPERTS`,
`PATH_SCORER`; `MODE=dflash2`: `DRAFTER`). The request stream and the held-out software-engineering turns are built by
`arbora/data/swe/build_swe_train_prompts.py`, `arbora/data/swe/generate_swe_answers.sh`,
`arbora/data/swe/build_swe500.py` and `arbora/data/online/build_stream.py`, whose default seed gives the paper's order.
`arbora/online/online_eval.py --port <server port> --out <stem> <set>.jsonl:<max new tokens> ...` measures the AL and
throughput of the served weights on held-out sets. `arbora/measure/online_run.sh` runs one group with its held-out
measurements (`GROUP=arbora-expert`, `arbora-expert-scorer`, `arbora-scorer`, and `dflash2-lr1e-5`, `dflash2` or
`dflash2-lr1e-4` for DFlash2 at 1e-5, 3e-5 or 1e-4), and
`collect_online.py` and `merge_online.py` compute the rows of the table.
