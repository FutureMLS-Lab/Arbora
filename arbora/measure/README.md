# Measurement drivers and collectors

These scripts run the paper's serving measurements and compute the reported values. The drivers call the tools in
`arbora/serving/` (`run_rounds.sh`, `run_bench.sh`) and `arbora/online/` (`run_live.sh`, `online_eval.py`). The
collectors read the drivers' output directories and print or write JSON with unrounded values.

Every run starts a new server and sends 10 warm-up requests that are not timed. Requests are served one at a time,
except in `load.sh`. 16 tokens are verified per step, except in `nscan.sh`. AL is the number of generated tokens
divided by the number of verification steps, summed over a pass. tok/s is the number of generated tokens divided by the
sum of the request times. The rows of one comparison run on the same GPUs. As the paper explains, on a shared
cluster other users' jobs can slow a run down but never speed it up, so the fastest rounds are the least disturbed;
every method is measured with the same rules, and the rows of a comparison alternate within each round.

Variables that every driver reads:

- `ARBORA_ROOT` (required): the `arbora/` directory of this checkout.
- `OUT` (required): the output root. Every driver writes below its own subdirectory.
- `FIXED500` (required by the fixed-500, tokens-per-step and high-load drivers): the 500-prompt evaluation file.
- `GPUS`, `CPUS`, `PORT` (optional): `CUDA_VISIBLE_DEVICES`, the CPU list for pinning, and the server port. The
  defaults are in each script's header.
- `ARBORA_MODELS`, `ARBORA_BUILD`, `ARBORA_ENVS`, `CUDA_DRIVER_LIB_DIR`, `TARGET`, `RELEASED_DRAFTER` (optional): as in
  `arbora/serving/common.sh` and `arbora/serving/methods.sh`. The serving files under `ARBORA_MODELS` use the local
  names listed at the top of `methods.sh`.

| Script | What it measures | Reporting rule | Inputs | Outputs |
|:---|:---|:---|:---|:---|
| `pub_qwen.sh "<8b 27b>" [t0 t1]` | Public benchmarks on Qwen3-8B and Qwen3.8-27B. Rows `dflash2` and `arbora` alternate over 3 rounds per set, 512 tokens, greedy (`t0`) and T=1 (`t1`, round k uses seed k). Each set has its own servers. Sets run side by side on different GPUs: two streams of 1 GPU for Qwen3-8B, three streams of 2 GPUs for Qwen3.8-27B. | See `collect_pub.py`. | `ARBORA_ROOT`, `OUT`, `PUBLIC_BUILT`, `TARGET_8B`, `TARGET_27B`, `GPUS_8B`, `CPUS_8B`, `GPUS_27B`, `CPUS_27B` | `$OUT/pub/<target>/public-<t0\|t1>/<set>/<method>/r<k>/` |
| `pub_big.sh <target> [t0 t1]` | Public benchmarks on GLM-5.3-Flash or MiniMax-M3.1-Flash. Rows `dflash2` and `arbora` alternate over 3 rounds, 512 tokens, greedy and T=1. The six sets are in one file and are served in order. | See `collect_pub.py`. | `ARBORA_ROOT`, `OUT`, `EVAL` (or `PUBLIC_BUILT`), `GPUS` | `$OUT/pub/<target>/public-<t0\|t1>/<method>/r<k>/` |
| `collect_pub.py <run dir> <target> <0\|1> [methods]` | Cells of one target and temperature. | T=0: every cell is its fastest round, with the tok/s and the AL of that round. T=1: the tok/s of the fastest round and the mean AL of the 3 rounds. | `<run dir>` = `$OUT/pub/<target>` | JSON on stdout: `"target\|T\|set\|method"` → `[tok/s, AL, rounds]` |
| `merge_pub.py <values.json> <target cells.json> <cells.json> ...` | Merges collected cells into one values file and prints the gains. | Gain per cell = Arbora / DFlash2 − 1; per target, the mean over the six sets. The target-alone cell is a greedy value and serves both temperatures. | Files written by `collect_pub.py`; the target-alone cells in the same key format | `<values.json>`; one line per target and temperature on stdout |
| `q27_serving.sh` | fixed-500 greedy main rows on Qwen3.8-27B, 128 tokens. Rows `dflash2`, `arbora-no-experts` and `arbora` alternate over 2 rounds of 2 passes. Row `target` runs 1 round of 2 passes. | See `collect_rows.py`. | `ARBORA_ROOT`, `FIXED500`, `OUT`, `GPUS`, `CPUS`, `PORT` | `$OUT/q27-serving/<method>/r<k>/` |
| `big_serving.sh <glm-5.3-flash\|minimax-m3.1-flash>` | fixed-500 greedy main rows on GLM-5.3-Flash or MiniMax-M3.1-Flash, 128 tokens. Rows `dflash2`, `arbora-no-experts` and `arbora` alternate over 2 rounds of 2 passes, every run on a new server. Row `target` runs 1 round of 2 passes. | See `collect_rows.py`. | `ARBORA_ROOT`, `FIXED500`, `OUT`, `GPUS`, `CPUS`, `PORT` | `$OUT/<target>-serving/<method>/r<k>/` |
| `q8_serving.sh` | fixed-500 rows on Qwen3-8B, 128 tokens. T=0: rows `dflash2`, `arbora-no-experts`, `arbora-no-scorer` and `arbora` alternate over 2 rounds of 2 passes; row `target` runs 1 round of 2 passes. T=1: the four rows alternate over 4 rounds of 1 pass, round k uses seed k. | See `collect_rows.py`. | `ARBORA_ROOT`, `FIXED500`, `OUT`, `GPUS`, `CPUS`, `PORT` | `$OUT/q8-serving/<t0\|t1>/<method>/r<k>/` |
| `f500_extra.sh <target>` | fixed-500 rows besides the greedy main rows, 128 tokens. T=0: row `arbora-no-scorer`, 2 rounds of 2 passes. T=1: rows `dflash2`, `arbora-no-experts`, `arbora-no-scorer` and `arbora` alternate over 4 rounds of 1 pass, round k uses seed k. | See `collect_rows.py`. | `ARBORA_ROOT`, `FIXED500`, `OUT`, `GPUS`, `CPUS`, `PORT` | `$OUT/f500/<target>/<t0\|t1>/<method>/r<k>/` |
| `collect_rows.py <run dir> ...` | fixed-500 rows of one or more run directories. | T=0 (2 rounds of 2 passes): tok/s = mean of the fastest 3 of the 4 passes, AL = mean of the 4 passes. The target alone has 2 passes and reports their mean. T=1 (4 rounds of 1 pass): tok/s = mean of the fastest 3 rounds, AL = mean of the 4 rounds. | Run directories that hold `<method>/r<k>/pass<p>/` | JSON on stdout, keyed by the run directories' base names; every pass is listed |
| `collect_domains.py <run dir> ...` | Per-domain AL and tok/s of fixed-500 rows, split from the same outputs. | Per domain and round: AL = tokens / verify steps, tok/s = tokens / summed request time. Both are averaged over the rounds. | Run directories that hold `<method>/r<k>/result.json` | JSON on stdout |
| `nscan.sh <qwen3-8b\|qwen3.8-27b>` | 32, 64 and 128 tokens verified per step on fixed-500, greedy. Rows `arbora-no-experts` and `arbora` at every N, row `arbora-no-scorer` at N = 64. Qwen3-8B: the rows alternate over 3 rounds of 1 pass. Qwen3.8-27B: 1 round, server started for one running request. | See `nscan_read.py`. | `ARBORA_ROOT`, `FIXED500`, `OUT`, `GPUS`, `CPUS`, `PORT` | `$OUT/nscan/<target>[-mr1]/N<N>/<method>/r<k>/` |
| `nscan_read.py <run dir> ...` | Cells of the tokens-per-step scan. | Every cell is the round with the highest tok/s, with the tok/s and the AL of that round. For Qwen3.8-27B only the AL is reported. | `<run dir>` = `$OUT/nscan/<target>[-mr1]` | JSON on stdout: `"N<N>\|<method>"` → AL, tok/s, all rounds |
| `load.sh <qwen3-8b\|qwen3.8-27b>` | High load on fixed-500, greedy: 4, 8 and 16 concurrent requests (Qwen3-8B also 32). Rows `dflash2`, `arbora-no-experts`, and `arbora` with 8, 4 and 2 Arbora experts. Each cell serves the file three times (1,500 requests). One server per method and round serves the levels in order. 5 rounds; the order of the methods rotates every round. | See `merge_load.py`. | `ARBORA_ROOT`, `FIXED500`, `OUT`, `GPUS`, `CPUS` | `$OUT/load/<target>/<name>/r<k>/c<level>/` |
| `collect_load.py <run dir>` | tok/s and AL of every round, per method and number of concurrent requests. | None; it lists the rounds. | `<run dir>` = `$OUT/load/<target>` | JSON on stdout |
| `merge_load.py <target> <cells.json> <values.json>` | High-load cells of one target. | Every cell is the round with the highest tok/s among the 5 rounds, with the tok/s and the AL of that round. The file also holds every round's tok/s and the mean AL. | File written by `collect_load.py` | `<values.json>`; one line per level on stdout |
| `online_env.sh` | Variables shared by the two online drivers. The two drivers source it. | — | `ARBORA_ROOT`, `OUT`, `TARGET`, `STREAM`, `ONLINE_EVAL`, `PYTHON_AURORA` | — |
| `online_run.sh` | One group of live online learning on Qwen3-8B. The stream of 20,000 SWE-smith requests is served one at a time; the trainer uses 2 GPUs and the server 1; the server loads a new version every 120 s. Afterwards the start weights and the last version serve SWE-bench Verified (500 turns, 512 tokens) and fixed-500 (128 tokens). The groups are listed in the script's header. | See `collect_online.py`. | `online_env.sh`, `GROUP`, `GPU`, `TRAIN_GPUS`, `SELECTOR`, `DRAFTER` or `EXPERTS` and `PATH_SCORER`, `LIMIT`, `SYNC_SEC`, `TAG`, `SYNC_ROOT` | `$OUT/online/<TAG>-<GROUP>/` |
| `online_fixed.sh` | The same stream and held-out sets served by weights that do not learn (`GROUP=dflash2-fixed` or `arbora-fixed`). | See `collect_online.py`. | `online_env.sh`, `GROUP`, `GPU`, `DRAFTER` or `EXPERTS`, `LIMIT` | `$OUT/online/live-<GROUP>/` |
| `collect_online.py <online dir> <group> ...` | Per group: the held-out results of the start weights and of the last version, the stream per 2,000 and per 4,000 requests, the versions, the reload times and the size of one update. | AL = output tokens / verify steps, on each held-out set and on each window of the stream. Each group runs once. | `<online dir>` = `$OUT/online` | JSON on stdout |
| `merge_online.py <values.json> <collected.json> ...` | Rows of the online-learning table. | SWE-bench Verified AL from the start weights to the last version; the change of AL on fixed-500, overall and on the domain that changes most for the worse. | Files written by `collect_online.py` | `<values.json>`; one line per group on stdout |

The public-benchmark drivers serve the rows `dflash2` and `arbora`. `merge_pub.py` takes the target-alone cells from a
separate file with the same keys. To make it, serve each set once with the target alone, greedy
(`arbora/serving/run_rounds.sh <target> --methods target --rounds 1 --eval <set file> --out <run dir>/public-t0/<set>
--max-tokens 512`; for GLM-5.3-Flash and MiniMax-M3.1-Flash the six-set file with `--out <run dir>/public-t0`), then
`collect_pub.py <run dir> <target> 0 target > target-cells.json`.

`arbora/online/online_eval.py` serves the held-out sets of the online drivers, and `arbora/online/merge_snapshot.py`
builds a full serving directory from a start checkpoint and a later version. `ONLINE_EVAL` holds the two held-out sets
as `swe500.jsonl` and `fixed500.jsonl`; the collectors read the results by these names.
`arbora/data/online/make_eval_sets.py` writes the second file as `other.jsonl`; link or copy it to `fixed500.jsonl`.
The paper's online-learning runs are the groups `dflash2-lr1e-5`, `dflash2` (drafter learning rate 3e-5),
`dflash2-lr1e-4`, `arbora-scorer`, `arbora-expert` and `arbora-expert-scorer`; the DFlash2 run of its main comparison
is `dflash2-lr1e-5`.

`pub_big.sh` reads the six sets of its target from one file (`EVAL`, default `pub6_<target>.jsonl`): the five sets that
do not depend on the target plus the second turn of MT-Bench built from that target's first-turn answers.

On Qwen3-8B and Qwen3.8-27B, `run_bench.sh` serves the file once, uncounted, before the measured passes of every
row with a drafter (its default). `q8_serving.sh`, `f500_extra.sh`, `nscan.sh` and `load.sh` also pass
`--warmup-passes 1` for Qwen3-8B. The public-benchmark drivers pass `--warmup-passes 0`.
