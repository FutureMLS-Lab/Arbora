<!-- markdownlint-disable MD033 MD041 -->
<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/header-dark.svg">
  <img width="80%" alt="Arbora: Unleashing the Parallelism of Block Diffusion Drafters in Speculative Decoding" src="docs/assets/header-light.svg">
</picture>
</p>

<p align="center">
  <a href="docs/method.md"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/pill-method-dark.svg"><img height="28" alt="Method" src="docs/assets/pill-method-light.svg"></picture></a>&nbsp;
  <a href="#results"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/pill-results-dark.svg"><img height="28" alt="Results" src="docs/assets/pill-results-light.svg"></picture></a>&nbsp;
  <a href="#get-started"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/pill-get-started-dark.svg"><img height="28" alt="Get started" src="docs/assets/pill-get-started-light.svg"></picture></a>&nbsp;
  <a href="docs/models-and-data.md"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/pill-weights-dark.svg"><img height="28" alt="Trained weights" src="docs/assets/pill-weights-light.svg"></picture></a>&nbsp;
  <a href="https://huggingface.co/datasets/arbora-anon/arbora-public-benchmarks"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/pill-benchmarks-dark.svg"><img height="28" alt="Public benchmarks on Hugging Face" src="docs/assets/pill-benchmarks-light.svg"></picture></a>&nbsp;
  <a href="#citation"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/pill-cite-dark.svg"><img height="28" alt="Citation" src="docs/assets/pill-cite-light.svg"></picture></a>&nbsp;
  <a href="LICENSE"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/pill-apache-dark.svg"><img height="28" alt="Apache-2.0 license" src="docs/assets/pill-apache-light.svg"></picture></a>&nbsp;
</p>

<p align="center">Arbora lets the target accept more of a block diffusion drafter's tokens per step in speculative
decoding, losslessly.</p>

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/glance-dark.svg">
  <img width="88%" alt="At a glance: over DFlash2, averaged over four targets with greedy decoding, Arbora raises acceptance length by 27.5% and throughput by 22.3%; on Qwen3.8-27B it runs 3.7 times as fast as the target alone; verification is exact, so it is lossless." src="docs/assets/glance-light.svg">
</picture>
</p>

<br>

## <img src="docs/assets/icon-overview.svg" width="34" height="34" align="absmiddle" alt=""> Overview

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/arbora-dark.svg">
  <img width="92%" alt="One Arbora decoding step, as an animation. In one draft pass, the block diffusion drafter proposes several candidate tokens at every position of the block. DFlash2 follows one path and DDTree builds a tree from each candidate's own probability. Arbora's path scorer scores each pair of adjacent candidates, and the highest-scoring paths form the tree. Each Arbora expert makes its own draft pass with the frozen drafter, all in one batch, adding candidates that one draft pass misses or ranks too low. The target verifies the whole tree in one forward pass; in this example the four methods give 2, 3, 4 and 5 tokens per step." src="docs/assets/arbora-light.svg">
</picture>
<br><sub><i>One decoding step of four methods on a toy example; tokens, scores and counts are illustrative.</i></sub>
</p>

A block diffusion drafter such as DFlash2 drafts a whole block at once, with several candidate tokens at every position.
Acceptance often stops although the target's token is among the candidates: DFlash2 verifies a single chain, and DDTree
ranks each token without looking at the token before it. Where the drafter is unsure, the right token can also rank too
low or be missing. Arbora keeps the drafter frozen and adds two parts:

<table>
<tr>
<td width="50%" valign="top">
<b>Path scorer</b><br>
In the same draft pass, it scores each pair of adjacent candidates: the probability of a candidate given the one
before it. The highest-scoring paths of the whole lattice form the tree the target verifies.
</td>
<td width="50%" valign="top">
<b>Arbora experts</b><br>
Narrow MLPs beside the frozen MLP in every drafter layer, with no router. Each makes its own draft pass, all in one
batch, and adds candidates that one draft pass misses or ranks too low.
</td>
</tr>
</table>

With the drafter and the other experts frozen, an added expert can also learn a new domain online from live requests;
the AL on the other domains drops far less than with DFlash2 trained online. Verification is exact, so Arbora is lossless.
[Method in detail](docs/method.md).

<br>

<a name="results" id="results"></a>

## <img src="docs/assets/icon-results.svg" width="34" height="34" align="absmiddle" alt=""> Results

Among the compared methods, Arbora has the highest AL and throughput on every target. With sampling its mean gains over
DFlash2 are 29.2% and 24.2%; DFlash2 + DDTree gains 11.2% and 11.8% with greedy decoding and 14.8% and 15.2% with
sampling.

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/results-dark.svg">
  <img width="92%" alt="Gain over DFlash2 in acceptance length and throughput on Qwen3-8B, Qwen3.8-27B, GLM-5.3-Flash and MiniMax-M3.1-Flash, with greedy decoding and with sampling. Arbora: +26.7%, +25.3%, +26.5% and +31.5% in AL and +21.0%, +20.7%, +24.0% and +23.5% in throughput at T = 0, mean +27.5% and +22.3%; DFlash2 + DDTree: mean +11.2% and +11.8%. At T = 1 the means are +29.2% and +24.2% for Arbora and +14.8% and +15.2% for DFlash2 + DDTree." src="docs/assets/results-light.svg">
</picture>
<br><sub><i>SGLang, thinking mode enabled. Prompts: 500 held-out evaluation prompts.</i></sub>
</p>

With greedy decoding, Arbora runs 3.3×, 3.7×, 2.5× and 2.2× as fast as the target decoding alone on Qwen3-8B,
Qwen3.8-27B, GLM-5.3-Flash and MiniMax-M3.1-Flash (DFlash2: 2.7×, 3.1×, 2.0× and 1.7×).

### Public benchmarks

On public code, chat and math benchmarks, Arbora is the fastest method for all four targets on every benchmark, with
greedy decoding and with sampling ([as a table](docs/public-benchmarks.md)).

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/table-dark.svg">
  <img width="92%" alt="Public benchmarks, greedy decoding and sampling: Arbora's gain over DFlash2 in throughput and acceptance length, and the measured AL and tokens per second of DFlash2, DFlash2 + DDTree and Arbora on HumanEval, MBPP, MT-Bench turns 1 and 2, GSM8K and MATH-500, for Qwen3-8B, Qwen3.8-27B, GLM-5.3-Flash and MiniMax-M3.1-Flash. The same numbers are in docs/public-benchmarks.md." src="docs/assets/table-light.svg">
</picture>
</p>


The paper also reports high load (4 to 32 concurrent requests on Qwen3-8B, 4 to 16 on Qwen3.8-27B), more tokens verified
per step, and three more targets.

<br>

<a name="get-started" id="get-started"></a>

## <img src="docs/assets/icon-get-started.svg" width="34" height="34" align="absmiddle" alt=""> Get started

Download the released weights from Hugging Face (`arbora-anon/<name>`, listed in
[`docs/models-and-data.md`](docs/models-and-data.md)) into `${ARBORA_MODELS:-models}/` and the commands below run as
they are (GLM-5.3-Flash's path scorer and experts are trained with [`training/`](training/README.md)).

**1. Install**<br><sub>NVIDIA H100 80GB, a driver for CUDA 13 and a CUDA toolkit on the host ([details](docs/setup.md))</sub>

```bash
./setup.sh            # all Python environments (exact versions in requirements/) and all serving stacks
./setup.sh cpu        # only the CPU environment for eval/offline and tests
```

**2. Compare the methods on one target**<br><sub>Qwen3-8B on one H100, greedy decoding, HumanEval prompts</sub>

```bash
S=eval/serving
EVAL=data/public/built/humaneval.jsonl     # any prompt file; the public benchmarks: see data/README.md
export CUDA_VISIBLE_DEVICES=0 BENCH_CPUS=0-23   # the CPUs of the GPU's NUMA node
ALL="dflash2 ddtree arbora-no-experts arbora-no-scorer arbora"
bash $S/run_reference.sh qwen3-8b --eval $EVAL --out runs/qwen3-8b/reference.jsonl
bash $S/run_rounds.sh qwen3-8b --methods "$ALL" --rounds 10 --eval $EVAL --out runs/qwen3-8b/main
```

**3. Summarize as in the paper**<br><sub>AL and tok/s as in the paper's tables, every output checked against the target alone</sub>

```bash
envs/aurora/bin/python $S/summarize_rounds.py runs/qwen3-8b/main --rule top3 \
    --reference runs/qwen3-8b/reference.jsonl --tokenizer Qwen/Qwen3-8B
```

<sub>CPU unit tests: `envs/cpu/bin/python -m pytest -q tests`. Arbora is research code, and its options may change;
throughput depends on the GPU, driver and host.</sub>

<details>
<summary><b>Reproducing the paper</b></summary>
<br>

| Part of the paper | Instructions |
|:---|:---|
| Main results, public benchmarks, high load | [eval/serving](eval/serving/README.md) |
| Training the DFlash2 drafters and the Arbora experts | [training](training/README.md) |
| Training the path scorer | [training/path_scorer](training/path_scorer/README.md) |
| Trace-driven evaluation | [eval/offline](eval/offline/README.md) |
| Learning a new domain online | [training/online](training/online/README.md) · [eval/online](eval/online/README.md) |
| Data: prompts, target responses, public benchmarks | [data](data/README.md) |

[`docs/reproducing.md`](docs/reproducing.md) maps every table and figure of the paper to its commands and expected
numbers, and lists the analyses this repository does not include. Over the paper's ten rounds, the throughput standard
deviation is at most 2.0% of the mean at T = 0, and the AL standard deviation at most 0.02 at T = 0 and 0.05 at T = 1.

</details>

<details>
<summary><b>Repository layout</b></summary>
<br>

| Directory | What it contains |
|:---|:---|
| [`serving/`](serving) | Patches to SGLang and the script that builds the patched serving stacks |
| [`training/`](training/README.md) | Drafter, Arbora-expert, path-scorer and online training |
| [`eval/`](eval) | Serving measurements, trace-driven and online-learning evaluation, paper figures |
| [`data/`](data/README.md) | Prompt format, target-response generation, training files, public benchmarks |
| [`tests/`](tests) | CPU unit tests |
| [`requirements/`](requirements) | Pinned versions of every Python environment |
| [`docs/`](docs) | [Method](docs/method.md), [setup](docs/setup.md), [models and data](docs/models-and-data.md), [full reproduction map](docs/reproducing.md) |

</details>

<br>

## <img src="docs/assets/icon-weights.svg" width="34" height="34" align="absmiddle" alt=""> Weights and data

- **Code:** the code and configurations to train, serve and evaluate every method in the paper.
- **Trained weights:** on Hugging Face under `arbora-anon/<name>` ([list](docs/models-and-data.md)). Weights derived
  from the GLM-5.3-Flash DFlash2 drafter (CC BY-NC-ND 4.0) cannot be distributed, so its path scorer and Arbora experts
  are not released.
- **Evaluation data:** the public-benchmark files the paper used, on
  [Hugging Face](https://huggingface.co/datasets/arbora-anon/arbora-public-benchmarks). The training prompts and the 500
  held-out evaluation prompts are not released.

<br>

<a name="citation" id="citation"></a>

## <img src="docs/assets/icon-citation.svg" width="34" height="34" align="absmiddle" alt=""> Citation

<p align="center">Yongzhe Wang<sup>1,2</sup>, Fengxiang Bie<sup>1,2</sup>, Yiyang Guo<sup>2,3</sup>, Chen Luo<sup>4</sup>, Zunhai Su<sup>5</sup>,<br>
Xiaoxia Wu<sup>6</sup>, Tianyi Zhang<sup>6</sup>, Shuaiwen Leon Song<sup>1</sup>, Zhongzhu Zhou<sup>2,*</sup><br>
<sub><sup>1</sup>University of Sydney · <sup>2</sup>FutureMLS (Future Machine Learning &amp; Systems Lab) · <sup>3</sup>University of California, Santa Cruz<br>
<sup>4</sup>Amazon · <sup>5</sup>Tsinghua University · <sup>6</sup>Together AI<br>
<sup>*</sup>Corresponding author: zhongzhu.zhou@sydney.edu.au</sub></p>

```bibtex
@misc{arbora2026,
  title  = {Arbora: Unleashing the Parallelism of Block Diffusion Drafters in Speculative Decoding},
  author = {Wang, Yongzhe and Bie, Fengxiang and Guo, Yiyang and Luo, Chen and Su, Zunhai and Wu, Xiaoxia and Zhang, Tianyi and Song, Shuaiwen Leon and Zhou, Zhongzhu},
  year   = {2026}
}
```

<br>

## <img src="docs/assets/icon-license.svg" width="34" height="34" align="absmiddle" alt=""> License

Apache License 2.0 ([`LICENSE`](LICENSE)), except for the third-party components listed in [`NOTICE`](NOTICE):

- `serving/patches/` modifies [SGLang](https://github.com/sgl-project/sglang) (Apache-2.0); two of the patches also carry
  changes from the Aurora framework (MIT).
- `training/speculators/patches/` modifies [speculators](https://github.com/vllm-project/speculators) (Apache-2.0).
- `training/aurora/` is derived from [TorchSpec](https://github.com/lightseekorg/TorchSpec) and the Aurora framework, both
  MIT, and stays under the MIT License (`training/aurora/LICENSE`).

Target models and drafters keep their own licenses.
