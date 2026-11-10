# Online-learning data

The request stream and the held-out sets of the paper's Appendix E.2 (Learning a New Domain Online). They start from the SWE files of
[`../swe/README.md`](../swe/README.md): `<swe dir>/train.jsonl` (agent turns with the target-alone answers) and
`<swe dir>/swe500.jsonl`.

| File | Purpose |
|---|---|
| `build_stream.py` | `stream.jsonl` (every turn in one shuffled order) and the SWE-500 prompt ids |
| `gen_test_answers.py`, `gen_test_answers.sh` | the target's own answers to SWE-500 from a target-only server, then the held-out sets |
| `make_eval_sets.py` | `other.jsonl` (the evaluation prompt file) and `swe500.jsonl` with `prompt_ids`, `output_ids`, `domain` |

```bash
envs/aurora/bin/python data/online/build_stream.py --src <swe dir> --target <Qwen3-8B dir> --out <online dir>/stream
# <run>/pass1: the directory with requests.jsonl of a Qwen3-8B DFlash2 serving run on $EVAL at 128 tokens (eval/serving/README.md)
GPU=0 data/online/gen_test_answers.sh <Qwen3-8B dir> <online dir>/stream $EVAL <run>/pass1 <online dir>/eval
```

The stream's order is set by `build_stream.py --seed`. The online runs serve its first 20,000 lines, so the seed decides which
requests they see as well as the order. Its default, 20261102, is the seed of the paper's stream: keep it to serve the same
requests. Another seed gives a different sample of the same pool.

Rows of the stream: `i`, `id`, `prompt_ids`, `ref_text`, `ref_ids`. The driver of the online runs ([`../../eval/online/`](../../eval/online/))
sends `prompt_ids` to the server; `ref_text` is the lossless reference and `ref_ids` the trainer's input in the simulations
([`../../training/online/README.md`](../../training/online/README.md)).
