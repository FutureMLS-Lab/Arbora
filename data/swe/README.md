# SWE data (Appendix E.1, An Arbora Expert for a New Domain)

Two files: the SWE training file (Qwen3-8B answers on SWE-agent contexts) and SWE-500, the evaluation set. Both use
the same context rule (`swe_context.py`): system and task messages, then the most recent (assistant, observation)
pairs that fit into 2,560 prompt tokens (Qwen3 chat template, thinking off); if even the most recent pair does not
fit, its observation keeps only its end after `[earlier output omitted]`.

| File | Purpose |
|---|---|
| `swe_context.py` | context selection and truncation (shared) |
| `build_swe_train_prompts.py` | training prompts from SWE-bench/SWE-smith-trajectories (xml split) |
| `gen_swe_answers.py` | sends the prompts to local SGLang servers and writes the training JSONL |
| `generate_swe_answers.sh` | starts one Qwen3-8B server per GPU and runs `gen_swe_answers.py` |
| `build_swe500.py` | SWE-500 from the public SWE-bench Verified trajectories of SWE-agent-LM-32B |

## Training file

1. Download the dataset snapshot (`hf download SWE-bench/SWE-smith-trajectories --repo-type dataset
   --local-dir <dir>`; the script reads `<dir>/data/xml-*.parquet`), then build the prompts (CPU):

   ```bash
   envs/aurora/bin/python data/swe/build_swe_train_prompts.py --shards <dir> --tokenizer <Qwen3-8B dir> \
     --output <swe dir>/train-prompts.jsonl
   ```

   Trajectories of the 12 SWE-bench repositories are dropped; each remaining trajectory gives 4 rows, the assistant
   turns at relative positions 0.2, 0.4, 0.6 and 0.8. Paper corpus: 26,022 trajectories, 104,087 rows.

2. Generate the answers with Qwen3-8B (one 8-GPU H100 node, about 15 minutes; thinking off, greedy, at most 512
   tokens; rows whose system + task alone exceed 2,560 tokens are left out):

   ```bash
   TARGET_MODEL=<Qwen3-8B dir> data/swe/generate_swe_answers.sh <swe dir>/train-prompts.jsonl <swe dir>
   ```

   `<swe dir>/train.jsonl` (paper corpus: 101,123 rows) is `TRAIN_DATA` of `training/configs/qwen3-8b-swe-retrain.yaml`
   and `qwen3-8b-swe-expert.yaml`. The training loader keeps 82,819 rows (answers with at least 32 tokens), which
   gives 1,380 steps per epoch at 60 sequences per step; the configs train 2 epochs (2,760 steps).

Rows: `{"id": "<traj_id>#<turn>", "domain": "code", "conversations": [system, user, (assistant, user)*, assistant]}`;
the last assistant turn is the generated answer and the only turn with loss.

## SWE-500

```bash
envs/aurora/bin/python data/swe/build_swe500.py --cache <download dir> --output <swe dir>/swe500.jsonl \
  --tokenizer <Qwen3-8B dir>
```

Downloads the 500 trajectories over public HTTPS and picks one assistant turn per instance (positions 0.1, 0.3,
0.5, 0.7, 0.9 by instance index mod 5). Each row holds the context and the reference assistant turn; a server
receives the context only and generates up to 512 tokens with thinking off, as in Table 22. The "code"
and "other" columns use the evaluation prompt file with the same settings.
