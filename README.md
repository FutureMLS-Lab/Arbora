<!-- markdownlint-disable MD033 MD041 -->
<h1 align="center">Arbora</h1>

<h3 align="center">
Unleashing the Parallelism of Block Diffusion Drafters in Speculative Decoding
</h3>

<p align="center">
  <a href="https://huggingface.co/datasets/arbora-anon/arbora-public-benchmarks"><img src="https://img.shields.io/badge/Data-public_benchmarks-FFB000.svg" alt="Public benchmarks on Hugging Face"></a>
  <a href="#citation"><img src="https://img.shields.io/badge/Cite-BibTeX-2A78D6.svg" alt="BibTeX"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-green.svg" alt="License"></a>
</p>

<p align="center">Arbora lets the target accept more of a block diffusion drafter's tokens per step in speculative
decoding, losslessly.
Over DFlash2 on four targets, it raises acceptance length (tokens per step) and throughput by <b>27.5%</b> and
<b>22.3%</b> on average with greedy decoding.</p>

## About

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/arbora-dark.svg">
  <img width="100%" alt="One Arbora decoding step, as an animation. In one draft pass, the block diffusion drafter proposes several candidate tokens at every position of the block. DFlash2 follows one path and DDTree builds a tree from each candidate's own probability. Arbora's path scorer scores each pair of adjacent candidates, and the highest-scoring paths form the tree. Each Arbora expert makes its own draft pass with the frozen drafter, all in one batch, adding candidates that one draft pass misses or ranks too low. The target verifies the whole tree in one forward pass; in this example the four methods give 2, 3, 4 and 5 tokens per step." src="docs/assets/arbora-light.svg">
</picture>

<p align="center"><em>One decoding step of four methods on a toy example; tokens, scores and counts are illustrative.</em></p>

Speculative decoding lets a small drafter propose tokens that the large target model then verifies in one forward pass.
Block diffusion drafters such as DFlash2 draft a whole block at once, with several candidate tokens at every position:
a lattice. Acceptance often stops although the target's token is among the candidates, because
no verified path reaches it from the accepted tokens: DFlash2 verifies a single chain, and DDTree ranks each token
without looking at the token before it. And where the drafter is unsure, the right token can rank too low or be missing.

Arbora keeps the drafter frozen and changes this with:

- **A dependency-aware path scorer**, which scores adjacent candidates in pairs so that the target verifies the
  lattice's highest-scoring paths.
- **Arbora experts**, narrow MLPs on the frozen drafter that add new candidates, each in its own draft pass, all in one
  batch.
- **Online learning**: with the drafter and the other experts frozen, an added expert learns a new domain from live
  requests; the AL on the other domains drops far less than with DFlash2 trained online.

## Results

Among the compared methods, Arbora has the highest AL and throughput on every target at both temperatures; with
sampling its mean gains over DFlash2 are **29.2%** and **24.2%**. With greedy decoding its AL gain is more than twice
DFlash2 + DDTree's (11.2%) and its throughput gain nearly twice (11.8%).

<table>
<thead>
<tr><th rowspan="2" align="left">Target</th><th colspan="2">DFlash2</th><th colspan="2">DFlash2<br>+ DDTree</th><th colspan="2">Arbora</th></tr>
<tr><th align="right">AL</th><th align="right">tok/s</th><th align="right">AL</th><th align="right">tok/s</th><th align="right">AL</th><th align="right">tok/s</th></tr>
</thead>
<tbody>
<tr><td colspan="7"><b>Greedy decoding (T = 0)</b></td></tr>
<tr><td valign="top">Qwen3-8B</td><td align="right" valign="top">4.51<br><sub>&nbsp;</sub></td><td align="right" valign="top">422.1<br><sub>&nbsp;</sub></td><td align="right" valign="top">5.08<br><sub>+12.5%</sub></td><td align="right" valign="top">475.7<br><sub>+12.7%</sub></td><td align="right" valign="top"><b>5.72</b><br><sub>+26.7%</sub></td><td align="right" valign="top"><b>510.9</b><br><sub>+21.0%</sub></td></tr>
<tr><td valign="top">Qwen3.8-27B</td><td align="right" valign="top">5.03<br><sub>&nbsp;</sub></td><td align="right" valign="top">271.7<br><sub>&nbsp;</sub></td><td align="right" valign="top">5.52<br><sub>+9.6%</sub></td><td align="right" valign="top">298.2<br><sub>+9.8%</sub></td><td align="right" valign="top"><b>6.31</b><br><sub>+25.3%</sub></td><td align="right" valign="top"><b>327.8</b><br><sub>+20.7%</sub></td></tr>
<tr><td valign="top">GLM-5.3-Flash</td><td align="right" valign="top">4.43<br><sub>&nbsp;</sub></td><td align="right" valign="top">370.0<br><sub>&nbsp;</sub></td><td align="right" valign="top">4.85<br><sub>+9.5%</sub></td><td align="right" valign="top">413.2<br><sub>+11.7%</sub></td><td align="right" valign="top"><b>5.61</b><br><sub>+26.5%</sub></td><td align="right" valign="top"><b>458.9</b><br><sub>+24.0%</sub></td></tr>
<tr><td valign="top">MiniMax-M3.1-Flash</td><td align="right" valign="top">3.61<br><sub>&nbsp;</sub></td><td align="right" valign="top">340.4<br><sub>&nbsp;</sub></td><td align="right" valign="top">4.10<br><sub>+13.4%</sub></td><td align="right" valign="top">385.2<br><sub>+13.2%</sub></td><td align="right" valign="top"><b>4.75</b><br><sub>+31.5%</sub></td><td align="right" valign="top"><b>420.4</b><br><sub>+23.5%</sub></td></tr>
<tr><td>Mean gain</td><td colspan="2" align="center">—</td><td align="right">+11.2%</td><td align="right">+11.8%</td><td align="right"><b>+27.5%</b></td><td align="right"><b>+22.3%</b></td></tr>
<tr><td colspan="7"><b>Sampling (T = 1)</b></td></tr>
<tr><td valign="top">Qwen3-8B</td><td align="right" valign="top">4.07<br><sub>&nbsp;</sub></td><td align="right" valign="top">379.3<br><sub>&nbsp;</sub></td><td align="right" valign="top">4.70<br><sub>+15.4%</sub></td><td align="right" valign="top">436.0<br><sub>+15.0%</sub></td><td align="right" valign="top"><b>5.28</b><br><sub>+29.6%</sub></td><td align="right" valign="top"><b>468.8</b><br><sub>+23.6%</sub></td></tr>
<tr><td valign="top">Qwen3.8-27B</td><td align="right" valign="top">3.79<br><sub>&nbsp;</sub></td><td align="right" valign="top">209.6<br><sub>&nbsp;</sub></td><td align="right" valign="top">4.42<br><sub>+16.8%</sub></td><td align="right" valign="top">244.7<br><sub>+16.8%</sub></td><td align="right" valign="top"><b>4.81</b><br><sub>+27.1%</sub></td><td align="right" valign="top"><b>258.6</b><br><sub>+23.4%</sub></td></tr>
<tr><td valign="top">GLM-5.3-Flash</td><td align="right" valign="top">3.98<br><sub>&nbsp;</sub></td><td align="right" valign="top">335.2<br><sub>&nbsp;</sub></td><td align="right" valign="top">4.41<br><sub>+10.9%</sub></td><td align="right" valign="top">378.4<br><sub>+12.9%</sub></td><td align="right" valign="top"><b>5.07</b><br><sub>+27.4%</sub></td><td align="right" valign="top"><b>416.7</b><br><sub>+24.3%</sub></td></tr>
<tr><td valign="top">MiniMax-M3.1-Flash</td><td align="right" valign="top">3.14<br><sub>&nbsp;</sub></td><td align="right" valign="top">298.0<br><sub>&nbsp;</sub></td><td align="right" valign="top">3.65<br><sub>+16.2%</sub></td><td align="right" valign="top">345.8<br><sub>+16.0%</sub></td><td align="right" valign="top"><b>4.17</b><br><sub>+32.7%</sub></td><td align="right" valign="top"><b>373.9</b><br><sub>+25.5%</sub></td></tr>
<tr><td>Mean gain</td><td colspan="2" align="center">—</td><td align="right">+14.8%</td><td align="right">+15.2%</td><td align="right"><b>+29.2%</b></td><td align="right"><b>+24.2%</b></td></tr>
</tbody>
</table>

<sub>AL (acceptance length): tokens produced per decoding step. tok/s: output throughput. Second line: gain over
DFlash2, from the unrounded measurements. Ten rounds per method: tok/s is the mean of the three fastest; AL is the mean
of the same three at T = 0 and of all ten at T = 1.<br>
Setting: one request at a time, H100 GPUs, SGLang, 16 draft tokens verified per step, thinking mode enabled, up to 128
output tokens; all methods use the same drafter. Prompts: 500 held-out evaluation prompts (100 each of code, math,
factual questions, creative writing and chat), which are not released; the public benchmarks below are.</sub>

At T = 0, Arbora runs 3.3× as fast as the target decoding alone on Qwen3-8B and 3.7× on Qwen3.8-27B (the target alone:
155.3 and 87.5 tok/s); DFlash2 runs 2.7× and 3.1× as fast. 

On public code and chat benchmarks, Arbora raises throughput over DFlash2 by **18.6–28.6%** on Qwen3-8B and
**21.5–27.7%** on Qwen3.8-27B, with the largest gains on MT-Bench; on the math benchmarks GSM8K and MATH-500 the
gains are 14.9–17.9% (Appendix D.1 of the paper).

<table>
<thead>
<tr><th rowspan="2" align="left">Benchmark</th><th colspan="2">DFlash2</th><th colspan="2">DFlash2<br>+ DDTree</th><th colspan="2">Arbora</th></tr>
<tr><th align="right">AL</th><th align="right">tok/s</th><th align="right">AL</th><th align="right">tok/s</th><th align="right">AL</th><th align="right">tok/s</th></tr>
</thead>
<tbody>
<tr><td colspan="7"><b>Qwen3-8B</b></td></tr>
<tr><td valign="top">HumanEval</td><td align="right" valign="top">5.21<br><sub>&nbsp;</sub></td><td align="right" valign="top">513.7<br><sub>&nbsp;</sub></td><td align="right" valign="top">5.75<br><sub>+10.4%</sub></td><td align="right" valign="top">558.5<br><sub>+8.7%</sub></td><td align="right" valign="top"><b>6.51</b><br><sub>+24.9%</sub></td><td align="right" valign="top"><b>612.7</b><br><sub>+19.3%</sub></td></tr>
<tr><td valign="top">MBPP</td><td align="right" valign="top">5.17<br><sub>&nbsp;</sub></td><td align="right" valign="top">511.3<br><sub>&nbsp;</sub></td><td align="right" valign="top">5.67<br><sub>+9.7%</sub></td><td align="right" valign="top">564.2<br><sub>+10.4%</sub></td><td align="right" valign="top"><b>6.45</b><br><sub>+24.7%</sub></td><td align="right" valign="top"><b>606.2</b><br><sub>+18.6%</sub></td></tr>
<tr><td valign="top">MT-Bench turn 1</td><td align="right" valign="top">3.93<br><sub>&nbsp;</sub></td><td align="right" valign="top">383.7<br><sub>&nbsp;</sub></td><td align="right" valign="top">4.63<br><sub>+17.8%</sub></td><td align="right" valign="top">454.9<br><sub>+18.6%</sub></td><td align="right" valign="top"><b>5.19</b><br><sub>+32.1%</sub></td><td align="right" valign="top"><b>493.4</b><br><sub>+28.6%</sub></td></tr>
<tr><td valign="top">MT-Bench turn 2</td><td align="right" valign="top">3.89<br><sub>&nbsp;</sub></td><td align="right" valign="top">363.4<br><sub>&nbsp;</sub></td><td align="right" valign="top">4.59<br><sub>+18.1%</sub></td><td align="right" valign="top">432.5<br><sub>+19.0%</sub></td><td align="right" valign="top"><b>5.12</b><br><sub>+31.7%</sub></td><td align="right" valign="top"><b>467.4</b><br><sub>+28.6%</sub></td></tr>
<tr><td colspan="7"><b>Qwen3.8-27B</b></td></tr>
<tr><td valign="top">HumanEval</td><td align="right" valign="top">5.07<br><sub>&nbsp;</sub></td><td align="right" valign="top">300.6<br><sub>&nbsp;</sub></td><td align="right" valign="top">5.50<br><sub>+8.5%</sub></td><td align="right" valign="top">328.1<br><sub>+9.2%</sub></td><td align="right" valign="top"><b>6.39</b><br><sub>+26.1%</sub></td><td align="right" valign="top"><b>372.0</b><br><sub>+23.8%</sub></td></tr>
<tr><td valign="top">MBPP</td><td align="right" valign="top">5.66<br><sub>&nbsp;</sub></td><td align="right" valign="top">333.0<br><sub>&nbsp;</sub></td><td align="right" valign="top">6.16<br><sub>+8.9%</sub></td><td align="right" valign="top">365.2<br><sub>+9.6%</sub></td><td align="right" valign="top"><b>7.02</b><br><sub>+24.1%</sub></td><td align="right" valign="top"><b>404.6</b><br><sub>+21.5%</sub></td></tr>
<tr><td valign="top">MT-Bench turn 1</td><td align="right" valign="top">4.04<br><sub>&nbsp;</sub></td><td align="right" valign="top">240.2<br><sub>&nbsp;</sub></td><td align="right" valign="top">4.60<br><sub>+14.0%</sub></td><td align="right" valign="top">275.3<br><sub>+14.6%</sub></td><td align="right" valign="top"><b>5.18</b><br><sub>+28.2%</sub></td><td align="right" valign="top"><b>301.9</b><br><sub>+25.7%</sub></td></tr>
<tr><td valign="top">MT-Bench turn 2</td><td align="right" valign="top">3.72<br><sub>&nbsp;</sub></td><td align="right" valign="top">221.6<br><sub>&nbsp;</sub></td><td align="right" valign="top">4.34<br><sub>+16.8%</sub></td><td align="right" valign="top">260.4<br><sub>+17.5%</sub></td><td align="right" valign="top"><b>4.85</b><br><sub>+30.4%</sub></td><td align="right" valign="top"><b>282.9</b><br><sub>+27.7%</sub></td></tr>
</tbody>
</table>

<sub>Greedy decoding, up to 512 output tokens, the fastest of three rounds, otherwise as above. MT-Bench turn 2 uses the
target's own turn-1 answer.</sub>

The paper also reports high load (4 to 32 concurrent requests on Qwen3-8B, 4 to 16 on Qwen3.8-27B), more tokens verified
per step, and three more targets.

## Method

At inference, Arbora adds two parts to the frozen drafter:

- **Path scorer.** In the same draft pass, it scores each pair of adjacent candidates: the probability of a candidate
  given the candidate before it. A path's score is the product along the path. The highest-scoring paths of the whole
  lattice form the tree the target verifies. The path scorer is trained on the trees it builds, so that the target's
  path enters the tree.
- **Arbora experts.** In every drafter layer, each expert is a narrow MLP beside the frozen MLP, and its output is added
  to that MLP's output, with no router. Each expert makes its own draft pass with the frozen drafter (no pass uses the
  frozen drafter alone); all passes run in one batched forward pass, and their best paths
  merge into the same tree. Trained so that each block updates only the expert whose draft matches the target longest,
  the experts come to differ and add candidates that one draft pass misses or ranks too low.

The target verifies the whole tree in one forward pass. Verification is exact, so Arbora is lossless: with
greedy decoding a draft token is accepted only if it is the target's own next token, and with sampling every output
token is drawn from the target's distribution.
[`docs/method.md`](docs/method.md) gives a longer description; the paper has the full method.

## Getting started

No trained weights are released: the commands below read a trained drafter, path scorer and experts from
`${ARBORA_MODELS:-models}/`, which [`training/README.md`](training/README.md) trains. The evaluation prompts can be the
public benchmarks built by [`data/`](data/README.md).

### 1. Install

```bash
./setup.sh            # all Python environments (exact versions in requirements/) and all serving stacks
./setup.sh cpu        # only the CPU environment for eval/offline and tests
```

The serving stacks need NVIDIA H100 80GB GPUs with a driver for CUDA 13 and a CUDA toolkit on the host;
[`docs/setup.md`](docs/setup.md) lists the environments, stacks and GPUs per target.

### 2. Compare the methods on one target

Qwen3-8B on one H100, greedy decoding, on the HumanEval prompts:

```bash
S=eval/serving
EVAL=data/public/built/humaneval.jsonl     # any prompt file; the public benchmarks: see data/README.md
export CUDA_VISIBLE_DEVICES=0 BENCH_CPUS=0-23   # the CPUs of the GPU's NUMA node
ALL="dflash2 ddtree arbora-no-experts arbora-no-scorer arbora"
bash $S/run_reference.sh qwen3-8b --eval $EVAL --out runs/qwen3-8b/reference.jsonl
bash $S/run_rounds.sh qwen3-8b --methods "$ALL" --rounds 10 --eval $EVAL --out runs/qwen3-8b/main
```

### 3. Summarize as in the paper

```bash
envs/aurora/bin/python $S/summarize_rounds.py runs/qwen3-8b/main --rule top3 \
    --reference runs/qwen3-8b/reference.jsonl --tokenizer Qwen/Qwen3-8B
```

This reports each method's AL and tok/s as in the paper's tables and checks every output against the target
alone. CPU unit tests: `envs/cpu/bin/python -m pytest -q tests`.

## Reproducing the paper

| Part of the paper | Instructions |
|:---|:---|
| Main results, public benchmarks, high load | [eval/serving](eval/serving/README.md) |
| Training the DFlash2 drafters and the Arbora experts | [training](training/README.md) |
| Training the path scorer | [training/path_scorer](training/path_scorer/README.md) |
| Trace-driven evaluation | [eval/offline](eval/offline/README.md) |
| Learning a new domain online | [training/online](training/online/README.md) · [eval/online](eval/online/README.md) |
| Data: prompts, target responses, public benchmarks | [data](data/README.md) |

[`docs/reproducing.md`](docs/reproducing.md) maps every table and figure of the paper to its commands and expected numbers, and lists
the analyses this repository does not include. Over the paper's ten rounds, the throughput standard deviation is at
most 2.0% of the mean at T = 0, and the AL standard deviation at most 0.02 at T = 0 and 0.05 at T = 1.

## Repository layout

| Directory | What it contains |
|:---|:---|
| [`serving/`](serving) | Patches to SGLang and the script that builds the patched serving stacks |
| [`training/`](training/README.md) | Drafter, Arbora-expert, path-scorer and online training |
| [`eval/`](eval) | Serving measurements, trace-driven and online-learning evaluation, paper figures |
| [`data/`](data/README.md) | Prompt format, target-response generation, training files, public benchmarks |
| [`tests/`](tests) | CPU unit tests |
| [`requirements/`](requirements) | Pinned versions of every Python environment |
| [`docs/`](docs) | [Method](docs/method.md), [setup](docs/setup.md), [models and data](docs/models-and-data.md), [full reproduction map](docs/reproducing.md) |

## What is released

- **Code:** the code and configurations to train, serve and evaluate every method in the paper.
- **Evaluation data:** the public-benchmark files the paper used (HumanEval, MT-Bench, GSM8K, MATH-500, MBPP), at
  [Hugging Face](https://huggingface.co/datasets/arbora-anon/arbora-public-benchmarks). The training prompts and the 500
  held-out evaluation prompts are not released, so the main table cannot be rerun on the same prompts.
- **No trained weights are released.** The scripts and docs refer to our trained weights as `ANON_HF/<name>`; these are
  placeholder names, not downloadable models. Every script takes local directories, so weights trained with
  `training/` can be used directly. Weights derived from the GLM-5.3-Flash DFlash2 drafter (CC BY-NC-ND 4.0) cannot be
  distributed in any case. The placeholder list, and the Hugging Face ids and revisions of the target models and
  released drafters the paper used, are in [`docs/models-and-data.md`](docs/models-and-data.md).

## Status

Arbora is research code, and its options may change. All results were measured on NVIDIA H100 80GB GPUs; throughput
depends on the GPU, driver and host.

## Citation

Yongzhe Wang<sup>1,2</sup>, Fengxiang Bie<sup>1,2</sup>, Yiyang Guo<sup>3</sup>, Shuaiwen Leon Song<sup>1</sup>,
Zhongzhu Zhou<sup>2,4,*</sup>

<sup>1</sup>University of Sydney · <sup>2</sup>FutureMLS (Future Machine Learning & Systems Lab) ·
<sup>3</sup>University of California, Santa Cruz · <sup>4</sup>Together AI

<sup>*</sup>Corresponding author: zhongzhu.zhou@sydney.edu.au

```bibtex
@misc{arbora2026,
  title  = {Arbora: Unleashing the Parallelism of Block Diffusion Drafters in Speculative Decoding},
  author = {Wang, Yongzhe and Bie, Fengxiang and Guo, Yiyang and Song, Shuaiwen Leon and Zhou, Zhongzhu},
  year   = {2026}
}
```

## License

Apache License 2.0 ([`LICENSE`](LICENSE)), except for the third-party components listed in [`NOTICE`](NOTICE):

- `serving/patches/` modifies [SGLang](https://github.com/sgl-project/sglang) (Apache-2.0); two of the patches also carry
  changes from the Aurora framework (MIT).
- `training/speculators/patches/` modifies [speculators](https://github.com/vllm-project/speculators) (Apache-2.0).
- `training/aurora/` is derived from [TorchSpec](https://github.com/lightseekorg/TorchSpec) and the Aurora framework, both
  MIT, and stays under the MIT License (`training/aurora/LICENSE`).

Target models and drafters keep their own licenses.
