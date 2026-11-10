# Data

Scripts that turn a user-supplied prompt file into training data (target responses, cleaning, tokenization), and that
build the public evaluation sets. The prompts are not released; this file gives the format, and every script takes the file
as a path.
Commands are run from the repository root. Python environments are the ones `setup.sh` creates under `envs/`;
every script takes its interpreter from an environment variable (`PYTHON_VLLM`, `PYTHON_AURORA`,
`PYTHON_SPECULATORS`, `PYTHON_SGLANG_MAIN`, `PYTHON_SGLANG_GLM`) whose default is `envs/<name>/bin/python`. GPU steps were run on
H100 80GB GPUs.

| Directory | Contents |
|---|---|
| `regenerate/` | target-response generation (`gen_self_distill.py`; `generate.sh` with vLLM, `generate_sglang.sh` with SGLang; `merge_shards.py`), and token-id trainer rows for GLM-5.3-Flash and MiniMax-M3.1-Flash (`gen_traj.py`, `gen_traj.sh`) |
| `common/` | `scan_public_overlap.py`: training prompts that contain a public evaluation question |
| `qwen3-8b/` | cleaning of Qwen3-8B responses into the Aurora/TorchSpec training file |
| `qwen3.8-27b/` | cleaning of Qwen3.8-27B responses into the prepared dataset of the speculators trainer |
| `public/` | HumanEval, MT-Bench turn 1 and turn 2, GSM8K, MATH-500, MBPP |
| `swe/` | SWE-bench data of Appendix E.1 (An Arbora Expert for a New Domain), see [`swe/README.md`](swe/README.md) |
| `online/` | the request stream and held-out sets of Appendix E.2 (Learning a New Domain Online), see [`online/README.md`](online/README.md) |

## Input prompt file

The training and evaluation prompts are supplied by the user as JSONL; every script takes the file as a path. One
row per prompt:

```json
{"id": "<unique string>", "domain": "<code|math|factual_qa|creative_writing|general>",
 "conversations": [{"role": "user", "content": "<prompt>"}]}
```

- `id`: unique string. It names the generated row, the dump request files and the per-request results.
- `domain`: use the five labels code, math, factual_qa, creative_writing, general (the paper's chat domain): Qwen3-8B
  training (`domain_map`) and the tools depend on them. The serving scripts report acceptance length pooled over all
  requests and per domain; the Qwen3-8B trace-driven tools of `eval/offline` average the per-domain values over the
  domains.
- `conversations`: the first `user` turn is the prompt; any further turns are ignored by the generator.

`regenerate/gen_self_distill.py` sends the first user turn and copies every other key (`id`, `domain`) to its
output; a row after generation has `conversations = [user, assistant]`, the assistant turn being the target's answer.

**Evaluation prompt file.** The evaluation prompts are a separate JSONL file (`$EVAL` in the commands); the
cleaning steps below remove every training row whose prompt equals an evaluation prompt. It has the same schema
plus a trailing assistant turn, which the serving clients never send (it may be an empty string):

```json
{"id": "...", "domain": "...", "conversations": [{"role": "user", "content": "<prompt>"},
                                                  {"role": "assistant", "content": "<reference answer or empty>"}]}
```

Every evaluation script takes this file as a JSONL path. The Qwen3-8B training run also reads it as
`dataset.eval_data_path` for its training-time monitor; there the assistant turn is the target's answer, which
`regenerate/gen_self_distill.py` produces when run on the evaluation prompt file. An optional contract that the Qwen3-8B
serving client checks before sending (`--contract`):
`python3 data/public/make_public_contract.py $EVAL eval.contract.json`.

## 1. Public evaluation sets

```bash
bash data/public/build_public_sets.sh base                # CPU + network
bash data/public/build_public_sets.sh turn2 qwen3-8b      # 1 x H100 80GB
bash data/public/build_public_sets.sh turn2 qwen3.8-27b   # 2 x H100 80GB
```

`base` downloads `openai/gsm8k` (config `main`, split `test`, 1,319), `HuggingFaceH4/MATH-500` (`test`, 500),
`openai/openai_humaneval` (`test`, 164), `google-research-datasets/mbpp` (config `full`, split `test`, 500) and
`HuggingFaceH4/mt_bench_prompts` (`train`, 80) to `data/public/source/` and writes
`data/public/built/{gsm8k,math500,humaneval,mbpp_full,mt_bench_turn1}.jsonl`, each with a `.contract.json`.
MBPP prompts are the task text followed by `Your code should pass these tests:` and the test asserts.
All sets are used in full.

MT-Bench turn 2 uses the target's own first-turn answer: `turn2 <target>` serves the target alone (greedy,
thinking on, up to 512 tokens), stores the 80 answers with a manifest in `data/public/frozen/`, and builds
`data/public/built/mt_bench_turn2_<target>.jsonl` with conversations `[turn 1, answer, turn 2, placeholder]`.
The builder refuses a frozen file whose manifest names another target or thinking setting.

The Qwen3-8B public-set runs use the six files `gsm8k`, `math500`, `humaneval`, `mbpp_full`, `mt_bench_turn1`,
`mt_bench_turn2_qwen3-8b` one at a time. The Qwen3.8-27B runs use one combined file, `data/public/built/pub6.jsonl`
(2,643 rows, the sets in the order of their file names, `id` = `<set>:<id>`, `domain` = set name), written by
`turn2 qwen3.8-27b` with `build_pub6.py`.

The files the paper used (the five sets, both second-turn files and `pub6.jsonl`) are also at
https://huggingface.co/datasets/arbora-anon/arbora-public-benchmarks; put them in `data/public/built/` to skip the build.

Build the public sets before cleaning the training responses: the overlap scan reads them.

## 2. Target responses

Each drafter is trained on its target's own greedy responses with thinking enabled.
`regenerate/generate.sh` (vLLM, one 8-GPU node) and `regenerate/generate_sglang.sh` (one SGLang server per GPU) run `gen_self_distill.py`
(temperature 0, `skip_special_tokens` false, the stored answer starts with `<think>\n`; resumable).

**Qwen3.8-27B** (vLLM 0.25.1, tensor parallel 2 x data parallel 4, `--max-model-len 12288`,
`--gpu-memory-utilization 0.9`, `--max-num-seqs 128`, prefix caching; 256 requests in flight; up to 4,096 new
tokens). One node of 8 x H100 80GB per shard; the prompt file can be split across nodes:

```bash
# on node K = 0, 1, 2, 3 (one shard per node)
bash data/regenerate/generate.sh Qwen/Qwen3.8-27B prompts.jsonl gen27b/shard$K.jsonl --shard $K --num-shards 4
# when all four shards are written
envs/vllm/bin/python data/regenerate/merge_shards.py --prompts prompts.jsonl --out gen27b/responses.jsonl \
  gen27b/shard*.jsonl
```

`merge_shards.py` deduplicates by id and writes the rows in prompt-file order. A prompt longer than the server's
context gets no response.

**Qwen3-8B** (suggested settings: one target-only SGLang server per GPU, `--attention-backend fa4 --mem-fraction-static 0.85
--cuda-graph-max-bs 256`; 256 requests in flight per server; greedy, thinking on, up to 4,096 new tokens). The generation
settings of the paper's corpus are not recorded; some of its answers are longer than 4,096 tokens, and training reads the first
3,072 tokens:

```bash
envs/aurora/bin/python serving/build_serving.py qwen3-8b     # setup.sh (aurora) builds it too
bash data/regenerate/generate_sglang.sh Qwen/Qwen3-8B prompts.jsonl gen8b
envs/aurora/bin/python data/regenerate/merge_shards.py --prompts prompts.jsonl --out gen8b/responses.jsonl \
  gen8b/shard*.jsonl
```

## 3. Qwen3-8B training file

```bash
bash data/qwen3-8b/prepare.sh gen8b/responses.jsonl $EVAL prepared/qwen3-8b
```

CPU only (32 cores; RAM grows with the size of the response file). Steps:

1. `common/scan_public_overlap.py`: prompts that contain a whole public question (whitespace-normalized exact
   substring; for MBPP also the task text without tests) -> `public-overlap.json`.
2. `qwen3-8b/filter_rows.py`: drops those rows, rows whose prompt is an evaluation prompt, duplicate ids, duplicate
   whitespace-normalized prompts, empty and invalid rows; kept rows are byte-identical to the input and in order
   -> `train.jsonl`, `manifest.json`, `removed-rows.jsonl`.
3. `qwen3-8b/check_loader.py`: on 64 sampled rows, checks that the training sequence is the serving prefix
   `apply_chat_template([user], add_generation_prompt=True, enable_thinking=True)` followed by the stored answer,
   with the loss on the answer only -> `loader-check.json`.
4. Optional, `PRETOKENIZE_CACHE=<dir>`: `qwen3-8b/pretokenize.py` runs the training loader once and records the
   rows it keeps (rows with fewer than 32 supervised tokens are dropped) and the
   steps per epoch at global batch 60 -> `effective_counts.json`.

`prepared/qwen3-8b/train.jsonl` is the training file: the Qwen3-8B training config reads it as
`dataset.train_data_path` (the training launcher takes it as `TRAIN_DATA`) with `chat_template:
qwen3-8b-target-trajectory-v1`, `prompt_key: conversations`, `max_seq_length: 3072`, `min_loss_tokens: 32`.
Training tokenizes it itself (template `qwen3-8b-target-trajectory-v1` of the Qwen3-8B training framework, see `training/aurora/README.md`) and caches
the result under the config's `cache_dir`; step 4 only pre-fills that cache when given the same `cache_dir`.

## 4. Qwen3.8-27B prepared dataset

```bash
bash data/qwen3.8-27b/prepare.sh gen27b/responses.jsonl $EVAL prepared/qwen3.8-27b-traj \
  prepared/qwen3.8-27b-prep
```

CPU only (32 cores, 64 GiB RAM is enough). Steps:

1. `common/scan_public_overlap.py` on the response file -> `public-overlap.json`.
2. `qwen3.8-27b/clean_trajectory.py`: the same row filter as for Qwen3-8B, then one
   speculators-format row `{"id", "input_ids", "loss_mask"}` per prompt: the exact prompt the target saw
   (`apply_chat_template([user], add_generation_prompt=True, enable_thinking=True)`, ending in `<think>\n`)
   followed by the stored answer without its leading `<think>\n`, loss on the answer only, truncated to 8,192
   tokens; no system turn, empty think block, `</think>` or end-of-turn token is added -> `traj.jsonl`; and a
   sampled check -> `loader-check.json`.
3. `qwen3.8-27b/write_prepared_from_traj.py`: the prepared dataset (columns `input_ids`, `loss_mask`, `seq_len`;
   rows without a supervised token dropped; shuffled with seed 42; 80 shards), the same layout as speculators'
   `scripts/prepare_data.py`.
4. `qwen3.8-27b/token_freq_from_traj.py`: `token_freq.pt` in the prepared directory.

The trajectory file (`prepared/qwen3.8-27b-traj/traj.jsonl`) and the prepared dataset directory
(`prepared/qwen3.8-27b-prep`, any path you choose) are what `training/scripts/train_speculators.sh` takes
as `DATA` and `PREP`; the prepared directory is passed to speculators' `train.py` as `--data-path`. Its
validation numbers come from a held-out part of the training data, not from the evaluation prompt file.

## 5. GLM-5.3-Flash and MiniMax-M3.1-Flash responses

The Arbora experts of these two targets train on the target's own greedy answers, kept as the token ids the target produced.
`regenerate/gen_traj.py` shuffles the prompt file once (seed 42), takes the first 60,000 prompts, renders each with the
target's chat template (thinking on; MiniMax's template fixes its own thinking mode), sends the token ids to target-only SGLang
servers (greedy, up to 4,096 new tokens), and writes one row per prompt: `{"id", "input_ids", "loss_mask"}`, the loss on the
output only, cut at 8,192 tokens, nothing re-rendered or added. `<out>.meta.jsonl` keeps the prompt and output lengths, the
finish reason and whether the last token is EOS. Rerunning resumes. The paper's prompts come from the Qwen3.8-27B training
prompts, without the evaluation prompts and the rows `common/scan_public_overlap.py` flags.

```bash
envs/sglang-glm/bin/python serving/build_serving.py glm minimax     # setup.sh (sglang-glm) builds them too
# MiniMax-M3.1-Flash: two target servers on one 8-GPU node (TP4 each)
data/regenerate/gen_traj.sh run minimax-m3.1-flash <MiniMax-M3.1-Flash dir> prompts.jsonl runs/minimax/traj.jsonl
# GLM-5.3-Flash: one target server per 8-GPU node (TP8), the client spreads the requests over both
data/regenerate/gen_traj.sh serve glm-5.3-flash <GLM-5.3-Flash dir>                                # second node
EXTRA_URLS=http://<second node>:31000 \
  data/regenerate/gen_traj.sh run glm-5.3-flash <GLM-5.3-Flash dir> prompts.jsonl runs/glm/traj.jsonl   # first node
```

The paper's runs: MiniMax-M3.1-Flash about 5.4 hours (mean output 2,398 tokens, 37% of the answers reach the cap), GLM-5.3-Flash
about 4 hours on two nodes (mean output 2,471 tokens, 36% at the cap), about 2 GB of rows. All servers use context 12,288 and up
to 128 running requests; the client keeps 256 requests in flight. `training/scripts/prepare_experts_inputs.sh` turns the rows
into the prepared dataset of the speculators trainer ([`../training/README.md`](../training/README.md)).

The path scorers of these two targets use other responses: the target's greedy answers, 128 tokens each, to 20,000 prompts
drawn from a training prompt file without the evaluation prompts (a pool of 99,855 prompts in the paper), dumped from the
SGLang server with the released drafter ([`../training/path_scorer/README.md`](../training/path_scorer/README.md)).

## 6. Online-learning stream

[`online/README.md`](online/README.md): the SWE files of [`swe/README.md`](swe/README.md) in one shuffled order, and two
held-out sets.
