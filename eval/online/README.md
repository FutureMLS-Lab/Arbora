# Evaluating online learning

Serving side of the paper's Section 4.5 and Appendix E.2 (Learning a New Domain Online): Table 23 (the stream), Table 24
(held-out sets) and Figure 6, on Qwen3-8B. The trainer and the group launcher are in
[`../../training/online/`](../../training/online/); the request stream and the held-out sets are built in
[`../../data/online/`](../../data/online/README.md). The server runs on the stack `qwen3-8b-online`. To see the last
version of the paper's online learning directly, load the files of `arbora-anon/arbora-qwen3-8b-online-expert` on top of
the drafter and the Arbora experts on the `qwen3-8b-online` stack.

Each online group serves on one GPU and trains on two; after every request the driver records the prompt and answer tokens,
the trainer trains on them asynchronously and writes new weights that the server loads in place every 120 s, without a
restart. Every group is a separate run over the same 20,000 requests, one at a time.

## Files

| File | Purpose |
|---|---|
| `serve_online.sh` | one server (rows `dflash2`, `arbora8`, `arbora9`, `arbora2`); `training/online/run_online.sh` starts it |
| `stream_driver.py` | sends the stream in order and appends every finished request to `served.jsonl`, which the trainer reads |
| `online_curves.py` | server-side AL and tok/s per window of the stream, from `served.jsonl` |
| `eval_serving.py`, `eval_serving.sh` | serve saved weight versions on the held-out sets |
| `eval_groups.sh` | `eval_serving.sh` for the groups of Table 24 (held-out sets), each at its start and its last version |
| `ablation_table.py` | Table 24 (held-out sets) from those results |
| `lossless_online.sh`, `lossless_client_ids.py` | lossless check of a served version against the target alone |
| `plot_online.py` | AL and tok/s curves for inspection; the paper's figure is `../figures/fig_online.py` |

## Groups

| Group (`training/online/launch_online.sh`) | Table row (learning rates are the drafter's) | Server row |
|---|---|---|
| `dflash2-frozen` | DFlash2, fixed | `dflash2` |
| `dflash2-online` | DFlash2 online, 3e-5 (Figure 6); DFlash2: drafter, 3e-5 | `dflash2` |
| `dflash2-lr1e-5-online` | DFlash2 online, 1e-5; drafter, 1e-5 | `dflash2` |
| `dflash2-lr1e-4-online` | DFlash2 online, 1e-4; drafter, 1e-4 | `dflash2` |
| `arbora-frozen` | Arbora, fixed | `arbora8` |
| `arbora-scorer-online` | Arbora online: path scorer | `arbora8` |
| `arbora-expert-online` | Arbora online: new Arbora expert | `arbora9` |
| `arbora-online` | Arbora online: both (Figure 6) | `arbora9` |
| `arbora2-online` | both, drafter + new expert | `arbora2` |
| `arbora-drafter-lr3e-5-online` | both + drafter, 3e-5 | `arbora9` |
| `arbora-drafter-online` | both + drafter, 1e-4 (Figure 6, drafter too) | `arbora9` |
| `arbora-drafter-lr2e-4-online` | + drafter, 2e-4 (Table 24 only) | `arbora9` |
| `arbora-drafter-lr3e-4-online` | + drafter, 3e-4 (Table 24 only) | `arbora9` |

The DFlash2 groups train the whole drafter at the learning rate shown and the path selector at 1e-4; 3e-5 is the best of
the three drafter rates. The other DFlash2 groups start from the same weights as `dflash2-online`, and
`arbora-expert-online` and the `arbora-drafter-*` groups from the same weights as `arbora-online`, so `eval_groups.sh`
serves only the last version of these groups and `ablation_table.py` compares it with the start of `dflash2-online` or
`arbora-online`.

Expert kernels: on the request stream `arbora8` runs the fused expert kernel, `arbora9` and `arbora2` the unfused path
(the defaults of `serve_online.sh`). On the held-out sets `eval_groups.sh` passes `EXTRA_ENV=ARBORA_DFLASH_EXD_FUSED_MLP=1`
for `arbora8` and `arbora9`, which selects the fused kernel of eight and nine experts; `arbora2` stays on the unfused path.
The fused kernel's output is bit-identical to the unfused path's, so it changes the time per step and not the AL.

## Commands

Build the stream and the held-out sets, then run the groups with `training/online/launch_online.sh`; each writes
`$ONLINE_DIR/$TAG-<group>/` (`served.jsonl`, `versions.jsonl`, `snap/`). Each group's start weights `v0` and its newest
versions stay under `SYNC_ROOT` (default `/dev/shm/online-sync`, a RAM disk that a restart clears): `eval_groups.sh`
serves `v0` from there and copies the last version to `snap/`, and the lossless check also reads `v0` there, so run them
before the machine restarts. `online_curves.py` and `ablation_table.py` need only the standard library; `fig_online.py`
needs matplotlib ([`docs/reproducing.md`](../../docs/reproducing.md)).

```bash
export ONLINE_DIR=runs/online TAG=live HELD=<online dir>/eval EVAL=<evaluation prompt file>
G="dflash2-frozen dflash2-online dflash2-lr1e-5-online dflash2-lr1e-4-online arbora-frozen arbora-scorer-online"
G="$G arbora-expert-online arbora-online arbora2-online arbora-drafter-lr3e-5-online arbora-drafter-online"
RUNS=$(for g in $G; do echo $ONLINE_DIR/$TAG-$g; done)

# Table 23 (the stream), Figure 6 and the throughputs of Appendix E.2: server-side AL and tok/s on the stream
python3 eval/online/online_curves.py $RUNS --window 4000
python3 eval/online/online_curves.py $RUNS --window 2000 --json runs/online-curves-2k.json
envs/cpu/bin/python eval/figures/fig_online.py runs/online-curves-2k.json --out runs/online.pdf

# Table 24 (held-out sets): the start and last versions on the held-out sets, one request at a time
GPU=0 SETS="$HELD/swe500.jsonl:512 $HELD/other.jsonl:128" bash eval/online/eval_groups.sh \
  dflash2-online dflash2-lr1e-5-online dflash2-lr1e-4-online arbora-scorer-online arbora-online arbora-expert-online \
  arbora2-online arbora-drafter-lr3e-5-online arbora-drafter-online arbora-drafter-lr2e-4-online arbora-drafter-lr3e-4-online
python3 eval/online/ablation_table.py --runs $ONLINE_DIR --tag $TAG

# Lossless check of a group's last version against the target alone (one label per configuration), after
# eval_groups.sh, which writes snap/LAST; add EXTRA_ENV=ARBORA_DFLASH_EXD_FUSED_MLP=1 to check it on the fused kernel
# used on the held-out sets
R=$ONLINE_DIR/$TAG-arbora-online; D=${SYNC_ROOT:-/dev/shm/online-sync}/$TAG-arbora-online/v0
GPU=0 ROW=arbora9 DRAFT=$D SELECTOR=$D/selector.safetensors NAME=arbora-online-last OUT=runs/online-lossless \
  SWE=$HELD/swe500.jsonl EVAL=$EVAL PUBLIC=data/public/built/gsm8k.jsonl \
  RELOAD=$R/snap/v$(cat $R/snap/LAST) bash eval/online/lossless_online.sh
```

Expected numbers: the tables of Appendix E.2; `ablation_table.py` prints the rows of Table 24 (held-out sets), and the five
columns of `online_curves.py --window 4000` the rows of Table 23 (the stream). Section 4.5 repeats rows of Table 24: the new
Arbora expert alone raises the AL on SWE from 5.65 to 6.31 and keeps each other domain within 1.1%, with the path scorer it
reaches 6.59 and loses 2.3%, and DFlash2 online at 3e-5 goes from 4.35 to 5.96 and loses 8.3%. The throughputs over the last
4,000 requests in Appendix E.2 (446, 469 and 484 tok/s against 432) are the last window of `online_curves.py --window 4000`
for `arbora-online`, `arbora-drafter-lr3e-5-online`, `arbora-drafter-online` and `dflash2-online`; the same script prints
the number of weight reloads and their mean time. Differences in the lossless check lie at near ties, as on the main rows
(gap between the target's two best log-probabilities at most 0.5).

The server's reload request is

```json
{"model_path": "<snapshot dir>", "update_draft_model": true, "load_format": "arbora_online", "flush_cache": false, "weight_version": "v<k>"}
```

posted to `/update_weights_from_disk`. A snapshot holds only the trained weights, so a server starts from the group's `v0`, which
its trainer writes.
