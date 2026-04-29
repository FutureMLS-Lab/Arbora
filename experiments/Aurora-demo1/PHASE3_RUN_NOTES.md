# Phase 3 Sequential Full Run — 2026-04-28

## Run Info

- **JOBID**: 81622
- **Node**: gpuh2001
- **Started**: 2026-04-28 22:58:21
- **Expected completion**: 2026-04-29 ~15:00–16:00
- **Slurm hard cap**: 2026-05-01 22:58:21 (72h)
- **Mode**: full (240K requests, 10 segments × 24K each)
- **Init**: RANDOM scratch (Aurora draft, AL starts ~1.0)

## Configuration

| Param | Value |
|---|---|
| sglang | TP=1, 2 GPUs |
| trainer | DP=2, 2 GPUs |
| Reserved GPUs | 8 (4 idle — accepted cost vs untested 8-GPU config) |
| save_interval | 500 (~50 ckpts expected) |
| seed | 42 |
| Traffic | round1/math → code → commonsense → finance → chat → round2/math → ... → round2/chat |
| Per-segment timeout | 14400s (4h) |
| Time limit | 72h |
| Ports | sglang=36220, callback=24220, mooncake=56220, ray=31220, ray_workers=60000-63999 |

## Key Files

```
experiments/Aurora-demo1/
├── logs/
│   ├── aurora_sequential_81622.log              # outer (slurm stdout)
│   ├── aurora_sequential_seed42_81622.log       # inner (aurora trainer)
│   └── send_requests_sequential_seed42_81622/   # per-segment send_requests logs
├── results/sequential_seed42/
│   ├── traffic_timeline_live.csv
│   ├── traffic_timeline.csv                     # finalized after run
│   ├── run_meta.json
│   └── sglang_log_path.txt
└── checkpoints/sequential_seed42/
    ├── scratch_draft_model/                     # initial random init
    └── checkpoints/iter_NNNNNNN/                 # DCP checkpoints, ~50 expected
        ├── model/__*.distcp
        ├── optimizer/
        └── lr_scheduler/
```

## Bugs Fixed Tonight

| # | Bug | Symptom | Fix |
|---|-----|---------|-----|
| 1 | Stale artifacts protection | "FATAL: rerun would mix old+new artifacts" | `--export=...,FORCE=1,...` (auto-archives old to `.bak.<ts>/`) |
| 2 | 8h time limit | Job killed at 8h, run needs ~16h | `--time=72:00:00` (cluster cap is 3 days) |
| 3 | SGLANG_GPUS=4 misuse | `CUDA error: invalid device ordinal` | `SGLANG_GPUS` is `CUDA_VISIBLE_DEVICES` value, not count. Reverted to working `SGLANG_GPUS=2 SGLANG_TP_SIZE=1` |
| 4 | Per-segment 30min timeout | exit=124 after 1800s on full segment | `AURORA_SEGMENT_TIMEOUT_SEC=14400` (4h) |
| 5 | Ray dashboard_agent_http port 52365 collision | "worker_ports trying to use port 52365" | Patched `_run_aurora_core.sh` to skip ranges containing 52365 |
| 6 | Mooncake port already in use | "bind port 56210 error: Address already in use" → mooncake self-shutdown | Resubmit with new jobid (different port_seed → different ports) |

## Hypotheses Tested & Rejected

- **lr=3e-5 ablation (B 81565, smoke)**: lower lr → slower learning, NOT better stability. The "震荡" observed in smoke is normal stochastic noise, not catastrophic forgetting. Conclusion: stick with lr=1e-4.
- **trainer DP=4 (8-GPU full)**: untested override `training.training_num_gpus_per_node=4` not attempted; risk too high during debugging. May explore later if more compute needed.

## Tomorrow Morning Check

```bash
SLOG=experiments/Aurora-demo1/logs/aurora_sequential_81622.log
TLOG=experiments/Aurora-demo1/logs/aurora_sequential_seed42_81622.log
CDIR=experiments/Aurora-demo1/checkpoints/sequential_seed42

# 1) Still running?
squeue -j 81622 -o "%.10i %.2t %.12M"

# 2) Latest segment
grep -E '\[traffic\] segment' "$SLOG" | tail -3

# 3) Ckpt count
find "$CDIR/checkpoints" -mindepth 1 -maxdepth 1 -type d -name 'iter_*' | wc -l

# 4) acc_len trend
grep -oE 'acc_len=[0-9.]+' "$TLOG" | awk 'NR%200==0' | tail -10
```

### Backup snapshot (after job finishes)

Generates a per-run backup directory with timeline + per-step trainer
metrics. Note that the per-step TSV must KEEP each line's timestamp prefix —
analysis scripts read those timestamps to map trainer steps onto traffic
segments exactly. The trainer's per-step rate is non-uniform across domains
(different sequence length and SGLang serving rate change buffer-fill speed),
so a global-average rate misassigns steps near boundaries and pushes the
end-of-segment AL measurement into the next domain's window.

```bash
for RUN in sequential_seed42 shuffled_seed42 sequential_seed43; do
  TS=$(date +%Y%m%d_%H%M%S)
  BD=experiments/Aurora-demo1/results/${RUN}_FINAL_$TS
  # Match the run's actual log (aurora_<run_tag>_*.log) — NOT a hardcoded
  # "sequential" prefix; a shuffled run lives at aurora_shuffled_seed42_*.log.
  TLOG=$(ls experiments/Aurora-demo1/logs/aurora_${RUN}_*.log 2>/dev/null | head -1)
  [[ -z "$TLOG" ]] && { echo "skip $RUN: no log"; continue; }
  mkdir -p "$BD"
  cp experiments/Aurora-demo1/results/$RUN/traffic_timeline.csv "$BD/"
  cp experiments/Aurora-demo1/results/$RUN/run_meta.json "$BD/" 2>/dev/null
  # Keep the FULL matching line (timestamp prefix + acc=…/acc_len=…); drop
  # the legacy `-o` flag that stripped timestamps and forced analysis to
  # fall back to a global-rate (approximate) step→segment mapping.
  grep -E 'acc=[0-9.]+, acc_len=[0-9.]+' "$TLOG" | nl > "$BD/acc_len_per_step.tsv"
done
```

### Reference Targets
| Time | Segments done | Ckpts | acc_len target |
|------|---------------|-------|----------------|
| +8h (07:00) | ~5 | ~25 | rising past 1.2 |
| +16h (15:00) | 10 | ~50 | end-of-run 1.3–1.8 (depending on data scale ceiling) |

## Post-Run Tasks

When job finishes (around 16:00):

1. Verify exit code (should be 143 = SIGTERM from drain, treated as success):
   ```bash
   sacct -j 81622 --format=JobID,State,ExitCode,Elapsed -X
   ```

2. Pass criteria for Phase 3:
   - [ ] Ckpt count ≥ 30 (target ~50)
   - [ ] acc_len末段稳定 > 1.3
   - [ ] traffic_timeline.csv 11 行（10 段 + header）
   - [ ] 所有段 exit=0

3. Generate analysis figures (separate task, tools in `experiments/Aurora-demo1/analysis/`):
   ```bash
   ls experiments/Aurora-demo1/analysis/
   ```

## Cluster Maintenance Notes

- `monitor_aurora_run.py` has stdout buffering bug → use `python -u` when redirecting
- `monitor_aurora_run.py` defaults to `--mode smoke`, must pass `--mode full` for full runs
- Port allocation has TOCTOU race; if mooncake "Address already in use", just resubmit (new jobid → new port_seed)
- h2002 was a successful smoke testbed (B 81565, 30+ min stable)
- h2001 was occasionally polluted by stale ports from previous failed attempts
