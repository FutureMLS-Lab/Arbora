<!-- markdownlint-disable MD033 MD041 -->
<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/arbora-logo-dark.png">
  <img width="200" alt="Arbora logo: a chibi mascot touching a glowing tree with a star wand" src="docs/assets/arbora-logo.png">
</picture>
</p>

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/header-dark.svg">
  <img width="80%" alt="Arbora: Candidate-Aware Post-Training of Block Diffusion Drafters with a Mixture of Speculators" src="docs/assets/header-light.svg">
</picture>
</p>

<p align="center">
  <a href="docs/method.md"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/pill-method-dark.svg"><img height="28" alt="Method" src="docs/assets/pill-method-light.svg"></picture></a>&nbsp;
  <a href="#results"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/pill-results-dark.svg"><img height="28" alt="Results" src="docs/assets/pill-results-light.svg"></picture></a>&nbsp;
  <a href="#get-started"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/pill-get-started-dark.svg"><img height="28" alt="Get started" src="docs/assets/pill-get-started-light.svg"></picture></a>&nbsp;
  <a href="docs/models-and-data.md"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/pill-weights-dark.svg"><img height="28" alt="Models and weights" src="docs/assets/pill-weights-light.svg"></picture></a>&nbsp;
  <a href="https://huggingface.co/datasets/arbora-anon/arbora-public-benchmarks"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/pill-benchmarks-dark.svg"><img height="28" alt="Public benchmarks on Hugging Face" src="docs/assets/pill-benchmarks-light.svg"></picture></a>&nbsp;
  <a href="#citation"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/pill-cite-dark.svg"><img height="28" alt="Citation" src="docs/assets/pill-cite-light.svg"></picture></a>&nbsp;
  <a href="#license"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/pill-apache-dark.svg"><img height="28" alt="MIT and Apache-2.0 licenses" src="docs/assets/pill-apache-light.svg"></picture></a>&nbsp;
</p>

<p align="center">Arbora is a candidate-aware post-training method for block diffusion drafters. It makes better use of
the candidate tokens that a trained, frozen drafter proposes, so the target model accepts more draft tokens per step in
speculative decoding, losslessly.</p>

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/glance-dark.svg">
  <img width="88%" alt="At a glance: over DFlash2, averaged over four targets on public benchmarks, Arbora raises accept length by 25.5% and throughput by 21.6% at T=0 and by 27.6% and 23.9% at T=1; on Qwen3-8B it runs 4.6 times as fast as the target alone (public benchmarks, T=0); verification is exact, so it is lossless." src="docs/assets/glance-light.svg">
</picture>
</p>

<br>

## <img src="docs/assets/icon-overview.svg" width="34" height="34" align="absmiddle" alt=""> Overview

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/arbora-dark.svg">
  <img width="92%" alt="One decoding step on a toy example, as an animation in five stages. One draft pass: the frozen block diffusion drafter proposes several candidate tokens at every position of the block. DFlash2: it keeps only the best next token at each position, so the target verifies one path and rejects a token although the correct token is a candidate. Path scorer: it scores each candidate given the token before it ("the" scores .78 after "on" and .30 after "in"), and the highest-scoring paths form a tree. Arbora experts: each Arbora expert gives its own draft in the same batched pass and adds candidates. Verify Arbora's tree: the target verifies the whole tree in one forward pass. Tokens per step in this example: DFlash2 2, Arbora without experts 4, Arbora 5." src="docs/assets/arbora-light.svg">
</picture>
<br><sub><i>One decoding step on a toy example; tokens, scores and counts are illustrative.</i></sub>
</p>

In speculative decoding, a small drafter proposes the next tokens and the target model verifies them in one forward
pass. A block diffusion drafter such as DFlash2 drafts a whole block in one pass, with several candidate tokens at every
position, but the target verifies only one path through them. When the target rejects a draft token, the token it
wanted is usually among the candidates but not on this path: on Qwen3.8-27B, this is the case in 86% of the steps that
stop before the end of the block. Where the drafter is unsure and gives several tokens close scores, the wanted token
can also rank too low or not be a candidate at all. Arbora addresses both by post-training. It starts from a trained
DFlash2 drafter, keeps the drafter frozen, and trains only the two parts below. The post-training is candidate-aware,
because it trains both parts to make better use of the candidates that the frozen drafter already proposes.

<table>
<tr>
<td width="50%" valign="top">
<b>Path scorer</b><br>
It scores each candidate given the token before it, like DFlash2's path selector, but it ranks whole paths by these
scores instead of keeping only the best next token. The target verifies a tree of the highest-scoring paths in one
forward pass. The path scorer starts from the weights of DFlash2's path selector and is trained on the trees it
builds.
</td>
<td width="50%" valign="top">
<b>Arbora experts</b><br>
Small MLPs added beside the frozen MLP in every drafter layer. Each expert gives its own draft of the block, and all
drafts run in one batched forward pass. Together, the Arbora experts on the frozen drafter form a mixture of
speculators. On each training block, only the expert with the most accepted tokens is trained,
so the experts learn to prefer different tokens where the drafter is unsure.
</td>
</tr>
</table>

Adding one Arbora expert also lets Arbora learn a new domain online, while the drafter and the other experts stay
frozen. Verification is exact, so Arbora is lossless. [Method in detail](docs/method.md).

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/method-dark.svg">
  <img width="100%" alt="Overview of Arbora (the method figure of the paper). Center, one decoding step: (1) drafting, the frozen drafter makes E drafts in one pass from the target's hidden states; (2) candidates, the top K per draft, with candidates added by the Arbora experts; (3) scored paths, the best paths of each draft; (4) one tree, the N-1 best paths of all drafts; (5) verified, the accepted path plus the bonus token. Right: the path scorer multiplies pair scores into path scores and is trained with the tree loss, which brings the target's path into the tree; the merge adds the scores of a path that several drafts list; the target verifies the tree with tree attention. Left: in every drafter layer each draft adds its own Arbora expert to the frozen MLP, and only the expert with the most accepted tokens is trained. Bottom: online training on a new domain, where a trainer trains a new Arbora expert and the path scorer on completed requests and updates the server asynchronously." src="docs/assets/method-light.svg">
</picture>
<br><sub><i>Overview of Arbora: one decoding step from drafting to the verified output (center), the path scorer, the
merge of the drafts and tree verification (right), the Arbora experts and their training (left), and online training
on a new domain (bottom). E: number of drafts, one per Arbora expert; K: candidates per position in each draft; N: tokens
verified per step.</i></sub>
</p>

<br>

<a name="results" id="results"></a>

## <img src="docs/assets/icon-results.svg" width="34" height="34" align="absmiddle" alt=""> Results

Public benchmarks: HumanEval, MBPP, GSM8K, MATH-500 and both turns of MT-Bench, at temperature T = 0 and T = 1.
Accept length (AL) is the number of tokens each decoding step produces.

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/results-dark.svg">
  <img width="92%" alt="Mean gain of Arbora over DFlash2 on the public benchmarks (five benchmarks, MT-Bench in two turns), one card per target, for accept length and throughput at T=0 and T=1. Qwen3-8B: AL +22.5% and throughput +17.0% at T=0, +26.1% and +20.7% at T=1. Qwen3.8-27B: +26.2% and +23.5% at T=0, +27.8% and +25.2% at T=1. GLM-5.3-Flash: +24.0% and +22.6% at T=0, +25.7% and +24.7% at T=1. MiniMax-M3.1-Flash: +29.3% and +23.3% at T=0, +30.9% and +25.1% at T=1." src="docs/assets/results-light.svg">
</picture>
<br><sub><i>Served with the SGLang inference engine, with the targets' thinking (reasoning) mode enabled.</i></sub>
</p>

**Per benchmark**<br><sub>AL and throughput (tok/s) of each benchmark ([as a table](docs/public-benchmarks.md))</sub>

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/table-dark.svg">
  <img width="92%" alt="Public benchmarks (HumanEval, MBPP, MT-Bench turns 1 and 2, GSM8K, MATH-500): Arbora's throughput and AL gain over DFlash2 in each benchmark at T=0 and T=1, and the measured AL and tok/s of DFlash2 and Arbora at T=0 and T=1, for Qwen3-8B, Qwen3.8-27B, GLM-5.3-Flash and MiniMax-M3.1-Flash. The same numbers are in docs/public-benchmarks.md." src="docs/assets/table-light.svg">
</picture>
</p>

**Speedup over the target alone**<br><sub>throughput relative to the target model decoding without a drafter; public benchmarks,
T = 0, mean over the five benchmarks above with MT-Bench in two turns</sub>

<div align="center">

| | Qwen3-8B | Qwen3.8-27B | GLM-5.3-Flash | MiniMax-M3.1-Flash |
|:---|:---:|:---:|:---:|:---:|
| DFlash2 | 4.0× | 3.4× | 2.7× | 2.3× |
| **Arbora** | **4.6×** | **4.2×** | **3.2×** | **2.8×** |

</div>

**The gain grows with the number N of tokens verified per step**<br><sub>held-out set (500 prompts from code, math, factual questions, creative writing and chat), T = 0; DFlash2 verifies one path, so its AL does not change with N</sub>

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/nscan-dark.svg">
  <img width="92%" alt="AL against the number N of tokens verified per step (16, 32, 64, 128), on the held-out set, T=0. Qwen3-8B: at N=128, Arbora 8.11, Arbora without experts 7.73, DFlash2 4.76 at every N; Arbora's AL gain over DFlash2 rises from +26% at N=16 to +70% at N=128. Qwen3.8-27B: at N=128, Arbora 8.36, Arbora without experts 7.82, DFlash2 5.03 at every N; Arbora's AL gain over DFlash2 rises from +27% at N=16 to +66% at N=128." src="docs/assets/nscan-light.svg">
</picture>
</p>

**High load**<br><sub>throughput (tok/s) on the held-out set, T = 0; under high load, the number of Arbora experts (in
parentheses) can be reduced according to the hardware and the system load</sub>

<div align="center">

| Concurrent requests | DFlash2 | Arbora |
|:---|---:|---:|
| *Qwen3-8B* | | |
| 1 | 514.2 | **609.2** (8) |
| 4 | 1,740.7 | **2,004.5** (0) |
| 8 | 2,974.8 | **3,387.3** (0) |
| 16 | 4,443.9 | **5,062.3** (0) |
| 32 | 6,074.7 | **6,970.4** (0) |
| *Qwen3.8-27B* | | |
| 1 | 269.0 | **329.3** (8) |
| 4 | 804.8 | **938.6** (0) |
| 8 | 1,224.5 | **1,391.2** (0) |
| 16 | 1,863.2 | **2,131.4** (0) |

</div>

**Learning a new domain online**<br><sub>Qwen3-8B, a stream of 20,000 software-engineering requests; Arbora keeps its drafter and its eight
Arbora experts frozen, and DFlash2 updates its whole drafter</sub>

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/online-dark.svg">
  <img width="92%" alt="Learning a new domain online on Qwen3-8B over a stream of 20,000 software-engineering requests. DFlash2, whole drafter trained online: AL on the stream from 5.19 to 6.41; AL change on the five domains of the held-out set after the stream -4.4%, code -6.1%; AL on 500 held-out SWE-bench Verified turns 4.50 before and 5.99 after the stream. Arbora, new Arbora expert trained: AL on the stream from 6.31 to 6.76; AL change on the five domains of the held-out set after the stream +0.1%, math -1.1%; AL on 500 held-out SWE-bench Verified turns 5.83 before and 6.54 after the stream. Arbora, new expert and path scorer trained: AL on the stream from 6.37 to 7.11; AL change on the five domains of the held-out set after the stream -1.6%, math -2.8%; AL on 500 held-out SWE-bench Verified turns 5.82 before and 6.84 after the stream." src="docs/assets/online-light.svg">
</picture>
</p>

<sub>The paper also reports each part on its own and the time of each step.</sub>

<br>

<a name="get-started" id="get-started"></a>

## <img src="docs/assets/icon-get-started.svg" width="34" height="34" align="absmiddle" alt=""> Get started

The code is the current Aurora training framework: it combines the training code of the open-source
[TorchSpec](https://github.com/lightseekorg/TorchSpec) with Arbora, which is in [`arbora/`](arbora/README.md). One
framework trains the DFlash2 drafter, the path scorer and the Arbora experts, and serves them on SGLang. Every command
runs from the repository root, on one node of eight H100 80GB GPUs.

**1. Install**<br><sub>Python environments with exact versions (`arbora/requirements-*.txt`) and the patched SGLang
serving stacks; a driver for CUDA 13 and a CUDA toolkit on the host ([details](docs/setup.md))</sub>

```bash
arbora/setup.sh                 # envs/{aurora,vllm,sglang-main,sglang-glm}, build/serving/*
```

**2. Train the DFlash2 drafter, the path scorer and the Arbora experts**<br><sub>Qwen3-8B; the training data
are the target's own answers ([data](arbora/docs/details.md#data)); `arbora/configs/targets/qwen3-8b.sh` holds the
settings</sub>

```bash
# training files from the data step
export TARGET_MODEL=<Qwen3-8B dir> TRAIN_DATA=prepared/train.jsonl EVAL_DATA=eval.jsonl
T=qwen3-8b; R=runs/$T

# DFlash2 drafter, from a DFlash drafter such as z-lab/Qwen3-8B-DFlash-b16 (downloaded)
DRAFTER=<DFlash drafter dir> arbora/run.sh $T dflash2 $R/dflash2
export DRAFTER=$R/dflash2/checkpoints/iter_$(printf %07d \
  "$(cat $R/dflash2/checkpoints/latest_checkpointed_iteration.txt)")/hf

arbora/run.sh $T path-scorer $R/path-scorer   # the drafter frozen, its selector trained
arbora/run.sh $T experts $R/experts           # eight Arbora experts on the frozen drafter
PATH_SCORER_RUN=$R/path-scorer EXPERTS_RUN=$R/experts \
  arbora/run.sh $T serving-files $R/serve     # drafter-path-scorer/, experts-path-scorer/
```

The paper first trains the DFlash drafter, the earlier block diffusion drafter that DFlash2 improves on, for five epochs ([details](arbora/docs/details.md#1-dflash-drafter)).

Or download the trained files of the paper instead of running step 2 ([all trained weights](docs/models-and-data.md#trained-weights)):

```bash
T=qwen3-8b; R=runs/$T; S=$R/serve; H=envs/aurora/bin/hf
$H download arbora-anon/arbora-qwen3-8b-dflash2-drafter --local-dir $R/dflash2-drafter
$H download arbora-anon/arbora-qwen3-8b-path-scorer-v2 --local-dir $S
$H download arbora-anon/arbora-qwen3-8b-experts-v2 --local-dir $S/experts-path-scorer
mv $S/qwen3-8b-path-scorer.safetensors $S/path-scorer.safetensors
export DRAFTER=$R/dflash2-drafter TARGET_MODEL=<Qwen3-8B dir>
envs/aurora/bin/python arbora/path_scorer/build_scorer_export.py $DRAFTER \
  $S/path-scorer.safetensors $S/drafter-path-scorer
```

**3. Serve and measure**<br><sub>one server per method; AL and tok/s with one request at a time, here on
HumanEval</sub>

```bash
P=arbora/data/public/built; S=$R/serve
envs/aurora/bin/hf download arbora-anon/arbora-public-benchmarks humaneval.jsonl \
  --repo-type dataset --local-dir $P
for row in target dflash2 arbora-no-experts arbora; do
  case $row in
    dflash2) D=$DRAFTER ;;
    arbora-no-experts) D=$S/drafter-path-scorer ;;
    arbora) D=$S/experts-path-scorer ;;
    *) D= ;;
  esac
  DRAFT=$D arbora/serving/serve.sh $T $row & pid=$!
  until curl -sf localhost:31000/health >/dev/null; do sleep 10; done
  envs/aurora/bin/python arbora/serving/check_al.py $P/humaneval.jsonl \
    --tokenizer $TARGET_MODEL --max-new-tokens 512 --passes 2 --out $S/$row.jsonl
  kill $pid; wait $pid
done
```

**4. Learn a new domain online**<br><sub>with the files of step 2: one GPU serves, two GPUs train a new Arbora
expert and the path scorer, and the server loads the new weights every 120 s
([details](arbora/docs/details.md#5-online-learning))</sub>

```bash
envs/aurora/bin/python arbora/path_scorer/extract_selector.py $DRAFTER $S/selector.safetensors
GPU=0 TRAIN_GPUS=1,2 MODE=arbora OUT=$R/online STREAM=<stream.jsonl> TARGET=$TARGET_MODEL \
  SELECTOR=$S/selector.safetensors EXPERTS=$S/experts-path-scorer \
  PATH_SCORER=$S/path-scorer.safetensors \
  TRAIN_ARGS="--lr-draft 1e-3 --lr-sel 1e-4 --seqs 4 --max-uses 3 --score 0" \
  arbora/online/run_live.sh
```

<sub>CPU unit tests of the Arbora parts: `envs/aurora/bin/python -m unittest tests.test_arbora_experts
tests.test_arbora_dflash2 tests.test_arbora_dflash2_experts tests.test_dflash_arbora`. Arbora is research code, and its
options may change; throughput depends on the GPU, driver and host.</sub>

<details>
<summary><b>Reproducing the paper</b></summary>
<br>

| Part of the paper | Instructions |
|:---|:---|
| Public benchmarks at T = 0 and T = 1, speedups over the target alone | [measurements](docs/reproducing.md#public-benchmarks) |
| Ablation, tokens verified per step, high load, time per step | [measurements](docs/reproducing.md#fixed-500-ablation-tokens-verified-per-step-high-load) |
| Training the DFlash2 drafter, the path scorer and the Arbora experts | [training](docs/reproducing.md#training) |
| Learning a new domain online | [online learning](docs/reproducing.md#learning-a-new-domain-online) |
| Data: the target's answers, training files, public benchmarks | [data](arbora/docs/details.md#data), [public benchmarks](docs/models-and-data.md#data) |

[`docs/reproducing.md`](docs/reproducing.md) gives the commands of the paper's measurement scripts in
`arbora/serving/` and the [measurement protocol](docs/reproducing.md#measurement-protocol).

</details>

<details>
<summary><b>Repository layout</b></summary>
<br>

| Directory | What it contains |
|:---|:---|
| [`torchspec/`](torchspec) | The training code from the open-source TorchSpec, with our changes for the DFlash2 drafter, the path scorer's tree loss and the Arbora experts ([changes](arbora/CHANGES.md)) |
| [`arbora/`](arbora/README.md) | Launchers, per-target settings, serving, online learning |
| [`arbora/data/`](arbora/data) | Scripts that generate the target's answers, the training files, the public benchmark sets and the online-learning stream |
| [`arbora/serving/`](arbora/serving) | Patches to SGLang, the script that builds the patched serving stacks, a server launcher and a quick measurement client, and the paper's measurement scripts |
| [`arbora/online/`](arbora/online) | Online trainer, request-stream driver, replay without a server |
| [`tests/`](tests) | Unit tests |
| [`docs/`](docs) | [Method](docs/method.md), [setup](docs/setup.md), [models and data](docs/models-and-data.md), [reproduction map](docs/reproducing.md), [public benchmarks](docs/public-benchmarks.md) |

</details>

<br>

## <img src="docs/assets/icon-weights.svg" width="34" height="34" align="absmiddle" alt=""> Weights and data

- **Code:** the code and configurations to train, serve and evaluate DFlash2 and Arbora as in the paper.
- **Trained weights:** the path scorers and Arbora experts of Qwen3-8B, Qwen3.8-27B, MiniMax-M3.1-Flash and
  Qwen3.6-35B-A3B, the Qwen3-8B DFlash2 drafter and the online-learning runs, on Hugging Face under `arbora-anon/`
  ([list](docs/models-and-data.md#trained-weights)). Weights derived from the GLM-5.3-Flash DFlash2 drafter (CC
  BY-NC-ND 4.0) are not distributed.
- **Models:** the targets and the released drafters, with the revisions the paper used
  ([list](docs/models-and-data.md#models)).
- **Evaluation data:** the public-benchmark files the paper used, on
  [Hugging Face](https://huggingface.co/datasets/arbora-anon/arbora-public-benchmarks).

<br>

<a name="citation" id="citation"></a>

## <img src="docs/assets/icon-citation.svg" width="34" height="34" align="absmiddle" alt=""> Citation

<p align="center">Yongzhe Wang<sup>1,2,†</sup>, Fengxiang Bie<sup>1,2,†</sup>, Yiyang Guo<sup>2,3</sup>, Cheng Luo, Zunhai Su<sup>4</sup>,<br>
Xiaoxia Wu<sup>5</sup>, Tianyi Zhang<sup>5</sup>, Shuaiwen Leon Song<sup>1</sup>, Zhongzhu Zhou<sup>2,†</sup><br>
<sub><sup>1</sup>University of Sydney · <sup>2</sup>FutureMLS (Future Machine Learning &amp; Systems Lab) · <sup>3</sup>University of California, Santa Cruz<br>
<sup>4</sup>Tsinghua University · <sup>5</sup>Together AI<br>
<sup>†</sup>Core contributors. Correspondence to zhongzhu.zhou@sydney.edu.au</sub></p>

```bibtex
@misc{arbora2026,
  title  = {Arbora: Candidate-Aware Post-Training of Block Diffusion Drafters
            with a Mixture of Speculators},
  author = {Wang, Yongzhe and Bie, Fengxiang and Guo, Yiyang and Luo, Cheng and Su, Zunhai and
            Wu, Xiaoxia and Zhang, Tianyi and Song, Shuaiwen Leon and Zhou, Zhongzhu},
  year   = {2026}
}
```

<br>

<a name="license" id="license"></a>

## <img src="docs/assets/icon-license.svg" width="34" height="34" align="absmiddle" alt=""> License

`arbora/` is under the Apache License 2.0 ([`arbora/LICENSE`](arbora/LICENSE)), except for the third-party components
listed in [`arbora/NOTICE`](arbora/NOTICE):

- `arbora/serving/patches/` modifies [SGLang](https://github.com/sgl-project/sglang) (Apache-2.0).
- The code outside `arbora/` is derived from [TorchSpec](https://github.com/lightseekorg/TorchSpec), with our changes,
  and is under the MIT License ([`LICENSE`](LICENSE), [`THIRDPARTYNOTICES`](THIRDPARTYNOTICES)).

Parts of the code of both also contain changes from the Aurora framework (MIT License);
[`arbora/LICENSE-aurora`](arbora/LICENSE-aurora) holds the license texts of TorchSpec and Aurora. Target models and drafters keep their own licenses.
