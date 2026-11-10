# Online learning (Qwen3-8B, SWE request stream)

Training on a stream of requests while the server serves them: the paper's Appendix E.2 (Learning a New Domain Online): Table 23
(the stream), Table 24 (held-out sets) and Figure 6. The stream and the held-out sets are built in
[`../../data/online/`](../../data/online/README.md); the server, the stream driver and the summaries are in
[`../../eval/online/`](../../eval/online/).

| File | Role |
|---|---|
| `online_trainer.py`, `online_lib.py` | the trainer: `--mode arbora` or `--mode dflash2`, live or replayed without a server (`--sim-chunk`) |
| `run_online.sh` | one group of the live run: trainer, server and stream driver |
| `launch_online.sh` | the groups of the paper on one 8-GPU node |
| `run_sim.sh`, `sim_curves.py` | the replay without a server and its curves, used to pick the learning rates |

The trainer imports `torchspec` from `training/aurora` and the path-scorer loss from `training/path_scorer/scorer_common.py`.

## What is trained

- `--mode arbora`: the drafter and the 8 Arbora experts stay frozen. Trained online: the path scorer, with the tree loss + 0.1
  CE on the frozen drafter's candidates, starting from the trained path scorer; and one new Arbora expert of width 1,536 in
  all 5 layers, randomly initialized like the trained experts (gate and up N(0, 0.02), down N(0, 0.001)) and trained with
  the multiple-choice loss. With one new expert the loss trains it on every block (decay-weighted CE, gamma 7). The server
  runs 9 Arbora experts.
- `--mode dflash2`: DFlash2's own online learning as in Aurora: the whole drafter (the DFlash loss, gamma 7; embeddings and
  `lm_head` are the target's) and its path selector (the path selector's cross-entropy).
- `--new-experts 0` trains only the path scorer, `--train-scorer 0` only the new Arbora expert, and `--train-drafter 1` also
  the drafter, with its own learning rate `--lr-drafter`. `--lr-draft` is the learning rate of the new Arbora expert in
  `--mode arbora` and of the whole drafter in `--mode dflash2`; `--lr-sel` that of the path scorer or path selector.

## The live run

Every finished request (prompt ids, output ids) is appended to `served.jsonl`. The trainer reads the file, recomputes the
target's features on its own GPUs (HF Qwen3-8B with forward hooks on the drafter's target layers), and trains asynchronously;
the serving GPU only serves. Each step every training GPU takes 4 requests: unseen ones first, then requests drawn among those
used fewer than 3 times. Every 120 s the trainer writes the trainable weights to a RAM-disk directory and asks the server to
load them in place (`/update_weights_from_disk` with `load_format: arbora_online`; the `qwen3-8b-online` serving stack); the
load falls between two requests.

```bash
export ONLINE_DIR=runs/online STREAM=<online dir>/stream/stream.jsonl TARGET=<Qwen3-8B dir>
export DRAFTER=<arbora-qwen3-8b-drafter dir> EXPERTS=<arbora-qwen3-8b-experts dir>
export PATH_SCORER=<arbora-qwen3-8b-path-scorer .safetensors> SELECTOR=<arbora-qwen3-8b-selector-ce .safetensors>
# the first round of the paper's groups, 20,000 requests each
TAG=live LIMIT=20000 training/online/launch_online.sh
# then the other groups, a round at a time as their GPUs become free
TAG=live LIMIT=20000 GROUPS_TO_RUN="arbora-scorer-online arbora-expert-online" training/online/launch_online.sh
TAG=live LIMIT=20000 GROUPS_TO_RUN="dflash2-lr1e-5-online arbora-drafter-lr3e-5-online" training/online/launch_online.sh
TAG=live LIMIT=20000 GROUPS_TO_RUN="dflash2-lr1e-4-online arbora-drafter-online" training/online/launch_online.sh
TAG=live LIMIT=20000 GROUPS_TO_RUN="arbora2-online arbora-drafter-lr3e-4-online" training/online/launch_online.sh
TAG=live LIMIT=20000 GROUPS_TO_RUN="arbora-drafter-lr2e-4-online" training/online/launch_online.sh
```

Each online group serves on one GPU and trains on two others, each fixed group serves on one GPU; the groups of a round use
different GPUs (`launch_online.sh --help` lists them).

| Row of Table 23 (the stream) | Group | Trainer arguments |
|---|---|---|
| DFlash2, fixed | `dflash2-frozen` | none |
| DFlash2 online, 3e-5 | `dflash2-online` | `--lr-draft 3e-5 --lr-sel 1e-4` |
| 1e-5 | `dflash2-lr1e-5-online` | `--lr-draft 1e-5 --lr-sel 1e-4` |
| 1e-4 | `dflash2-lr1e-4-online` | `--lr-draft 1e-4 --lr-sel 1e-4` |
| Arbora, fixed | `arbora-frozen` | none |
| Arbora online: path scorer | `arbora-scorer-online` | `--new-experts 0`, 8 Arbora experts served |
| new Arbora expert | `arbora-expert-online` | `--train-scorer 0` |
| both | `arbora-online` | `--lr-draft 1e-3 --lr-sel 1e-4` |
| both, drafter + new expert | `arbora2-online` | as `both`, the server runs the frozen drafter and the new Arbora expert only |
| both + drafter, 3e-5 | `arbora-drafter-lr3e-5-online` | `--train-drafter 1 --lr-drafter 3e-5` |
| both + drafter, 1e-4 | `arbora-drafter-online` | `--train-drafter 1 --lr-drafter 1e-4` |
| Table 24 (held-out sets) only | `arbora-drafter-lr2e-4-online`, `arbora-drafter-lr3e-4-online` | `--train-drafter 1 --lr-drafter 2e-4`, `3e-4` |

All online groups also use `--seqs 4 --max-uses 3 --save-every 5`. Each writes `<ONLINE_DIR>/<TAG>-<group>/`: `served.jsonl`
(the requests and the server's counters), `versions.jsonl` (one line per weight version) and `snap/v<k>` (every fifth version).
The rows of Table 24 (held-out sets) load these versions into a server: see [`../../eval/online/`](../../eval/online/).

A saved version is about 350 MB for Arbora (new expert and path scorer) and about 2.3 GB for DFlash2 (whole drafter and path
selector).

## Learning rates: replay without a server

The paper picks Arbora's learning rates (new Arbora expert and path scorer) with a replay of the stream, with the same
arrival order and training load: the first 8,000 requests, 400 per snapshot, each request used at most 3 times, the held-out
sets (every second row) every 5 snapshots. DFlash2's drafter rate is chosen from the live runs at 1e-5, 3e-5 and 1e-4 (end
of this section); for DFlash2 the replay only shows that rates above 1e-4 do worse. One GPU per run. Before its first
training use, a request is scored with the current weights (`prequential.r*.jsonl`). Scoring runs all 8 frozen Arbora
experts, so the Arbora runs score only every fourth request.

```bash
export STREAM=<online dir>/stream/stream.jsonl TARGET=<Qwen3-8B dir> SELECTOR=<arbora-qwen3-8b-selector-ce .safetensors>
export DRAFTER=<arbora-qwen3-8b-drafter dir> EXPERTS=<arbora-qwen3-8b-experts dir> PATH_SCORER=<arbora-qwen3-8b-path-scorer .safetensors>
export LIMIT=8000 CHUNK=400; E=<online dir>/eval
X="--seqs 4 --max-uses 3 --eval-every 5 --eval-stride 2 --test $E/swe500.jsonl --other $E/other.jsonl --save-every 5"
sim() { GPUS=$1 MODE=$2 OUT=runs/sim/$3 EXTRA="$X $4" training/online/run_sim.sh & }

sim 0 dflash2 d2-1e-4 "--lr-draft 1e-4 --lr-sel 1e-4"
sim 1 dflash2 d2-3e-4 "--lr-draft 3e-4 --lr-sel 1e-4"
sim 2 dflash2 d2-1e-3 "--lr-draft 1e-3 --lr-sel 1e-4"
sim 3 arbora arbora-1e-3 "--score-every 4 --lr-draft 1e-3 --lr-sel 1e-4"
sim 4 arbora arbora-3e-3 "--score-every 4 --lr-draft 3e-3 --lr-sel 3e-4"
wait
envs/aurora/bin/python training/online/sim_curves.py runs/sim/* --window 1000 --json runs/sim/curves.json
```

The new Arbora expert and the path scorer use the best rates of this replay, 1e-3 and 1e-4. For DFlash2 the replay shows that
drafter rates above 1e-4 do worse; the live runs then cover 1e-5, 3e-5 and 1e-4 over the whole stream with the path selector
at 1e-4, and 3e-5 is best on both held-out sets (Table 24), so `dflash2-online` uses 3e-5.
