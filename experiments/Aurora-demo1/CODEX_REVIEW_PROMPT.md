# Codex 接手 Prompt（Aurora-demo1 Phase 6 review）

针对当前 phase6 实验的 review 任务。原 Phase 2 smoke debug 已完成，本次焦点是
**审查 phase6 代码、文档、analysis 脚本**，给出"可以提交 full / 不能提交 full"
的判定。

---

## 你的角色
你是 **ML 实验设计 + 代码 review 工程师**。目标是在 4round_codereuse full
（~30h GPU）启动**之前**最后一次审查代码与设计的 correctness，避免上次踩的
同类 footgun（如 `AURORA_SEGMENT_TIMEOUT_SEC=1800` 默认值不够 full mode 用，
导致 job 83528 在 segment 0 timeout 死）。

## 当前真实状态（必须先认清）

**Smoke 已通过**：
- 83487 codetwice (6 段 × 1K req) ~28 min ✓
- 83488 4round_codereuse (20 段 × 1K req) ~67 min ✓
- 6/6 + 20/20 段 exit=0；timeline 行数对；code 锚点正确
  （codetwice：seg 1+2 都 = round1/code；4round：seg 1/6/11/16 都 = round1/code）
- `al_segment_bins.py` + `forgetting_metrics_4round.py` 都跑通，CSV + PNG 产出齐

**第一轮 full 失败**：
- 83528 4round full：segment 0 timeout exit=124 dt=1800s（默认 timeout 30 min
  对 PER_SEG=24K @ ~7 reqs/s = ~57 min/seg 必然超时）
- 已 commit `e0839a0` 修复：`_run_aurora_core.sh` 默认 14400s (4h)
- 已 commit `61e64f5` 修复：phase6_4round_codereuse bench `--time` 8h → 16h
- 83529 已 scancel，等用户重提两个 full

**重提后预期**：
- 4round full ~30h + codetwice full ~10h（h2002 上串行）→ 总 wall ~40h
- 出来后跑 snapshot bench → al_segment_bins (default pct=1 / reqs=1000) →
  forgetting_metrics_4round.md

## 你要 review 的代码范围

| 文件 | 用途 |
|---|---|
| `experiments/Aurora-demo1/run_phase6_codetwice.sh` | 6-seg traffic：math, code, code, cs, fin, chat（双 code 暴露）|
| `experiments/Aurora-demo1/run_phase6_4round_codereuse.sh` | 20-seg traffic：4 轮 × 5 domain，每轮 code = round1/code（锚点）|
| `experiments/Aurora-demo1/snapshot_bench_phase6_codetwice.sh` | bench wave for codetwice |
| `experiments/Aurora-demo1/snapshot_bench_phase6_4round_codereuse.sh` | bench wave for 4round（`--time` 已 8h→16h）|
| `experiments/Aurora-demo1/analysis/forgetting_metrics_4round.py` | 4-round 版 forgetting metrics（occurrence-based R 索引、cross-round 指标、anchor caveat）|
| `experiments/Aurora-demo1/analysis/al_segment_bins.py` | segment 内 AL 分桶（pct + reqs）+ 双图（cumulative-x、单一原点、无 std band、无段边界 anchor 延伸）|
| `experiments/Aurora-demo1/_run_aurora_core.sh` | 三处 patch：(1) deterministic LOG_FILE = `aurora_<run_tag>_trainer.log` + 写 trainer_log_path.txt；(2) cleanup 阶段 auto-extract `acc_len_per_step.tsv`；(3) `AURORA_SEGMENT_TIMEOUT_SEC` 默认 1800s → 14400s |
| `experiments/Aurora-demo1/README.md` | §7.8 完整 phase6 文档（七个子章节）+ §7.0.1 / §7.3.4 / §7.4.2 / §8.1 / §8.2 / §8.4 / §10.bis 各处更新 |

## 你要做的事（按优先级）

### P0（必须修才能提交 full）

1. **找类似 `1800s` 的 footgun**——扫所有 `:-NUMBER` 默认值、`#SBATCH --time=NN`、
   硬编码 wait/timeout，看跟 phase6 4round（**2x sequential** 规模）冲突的还有没有。
   重点：
   - `AURORA_CALLBACK_MAX_WAIT=1800` —— smoke 实测 ~120-180s，full 不该差异大
   - `AURORA_SGLANG_MAX_WAIT=900` —— smoke 实测 ~250s，full 不该差异大
   - `AURORA_SGLANG_START_RETRIES=3` —— 失败重试次数足够吗
   - `_run_aurora_core.sh` cleanup `sleep 60` —— 4round 60K step trainer drain 60s 够不够
   - `--time=72:00:00` —— 4round full ~30h，~2x headroom，应该够
   - bench `--time` —— 已修但再 sanity（codetwice 8h vs 实际 ~2.25h，4round 16h vs 实际 ~7.5h）

2. **al_segment_bins.py 语义 review**：
   - bin 算法对 PER_SEGMENT 不齐整时是不是正确（比如 PER_SEG=1000, bin_pct=3
     → bin width = 30 reqs，最后一个 bin 不齐整怎么处理）
   - bin 中点 vs bin 边缘 vs bin 范围在 CSV 里的对应关系（`bin_start_req`,
     `bin_end_req`, `bin_start_pct`, `bin_end_pct`）
   - 段间 timeline gap（一段 done 到下段 start 之间 trainer 仍在跑 step，
     这些 step 应该映射到哪段？现在用 `step_ts ∈ [t_start, t_end]` 闭区间）
   - 4round 的 4 个 code segment 在图上确实可视区分（同色 + alpha 渐变 0.10/0.16/0.22/0.28
     + 上标 code¹ code² code³ code⁴）

3. **forgetting_metrics_4round.py 语义 review**：
   - "occurrence-based" R 索引是否正确处理 4round 的 code 锚点：
     - domain `code` 出现 4 次都用 round1/code.jsonl，所以 `seg_src` 列应该是
       `round1, round1, round1, round1`
     - domain `math` 出现 4 次轮换 prompt path，应该是
       `round1, round2, round1, round2`
   - cross-round 指标公式（`forgetting_R1→Rr = peak_R1 - return_Rr`,
     `recovery_Rr = peak_Rr - return_Rr`, `cumulative_recovery = peak_R4 - return_R2`）
     的语义是不是讲得通，正负号是不是有错
   - anchor domain caveat 段落内容是否清晰（reader 不要把 code saturation
     误读成 generalization）；bootstrap CI 默认排除 `--anchor-domain code` 是否生效

### P1（应做，不阻塞 full 提交）

1. **README 与代码的一致性**：
   - §7.8.5 plot 描述对齐当前 `al_segment_bins.py` 实际行为：
     `cumulative-x`、单一原点 ylim=(0,ymax)、无 std 阴影、无段边界 anchor 延伸、
     缩写 `cs`/`fin`、上标 `code¹ code²`、灰色 raw + 红线 + 空心 marker
   - §7.8.4 / §7.8.4.bis 监控命令真的能跑（路径名对、grep pattern 能命中）
   - §7.3.4 / §7.4.2 / §8.2 / §10.bis 关于 auto-extract 行为的描述

2. **trainer log + acc_len_per_step.tsv pipeline**：
   - `_run_aurora_core.sh` cleanup 阶段 `grep | nl > acc_tsv || true` 防御
     `set -o pipefail` 是否正确（0-match 时不让整个 cleanup fail）
   - `LOG_FILE`（uppercase env，trainer log）与 `$log_file`（lowercase local，
     wrapper SBATCH log）两个变量分别承载什么 —— 文档里讲清楚没有

3. **snapshot bench glob `phase6_<shape>_seed*`**：
   - 是否正确**跳过** smoke run（smoke run_tag = `phase6_<shape>_smoke_seed42_<jobid>`，
     不匹配 `phase6_<shape>_seed*`，因为中间多了 `_smoke_`）
   - full 完成后如果有 `_FINAL_<ts>` backup 目录，glob 会不会把 backup 也算进去
     重复 bench
   - 如果用户改 RUN_NAME 自定义后缀，glob 是否还能命中

### P2（nice-to-have）

1. **disk / quota** sanity：4round full default 420GB，磁盘 824T avail 无 quota ✓；
   本地清理 1.3T 老 ckpts 是否值得
2. **可读性**：README §7.8 子章节编号能否更清晰（目前 §7.8.1–7.8.7 + §7.8.4.bis）
3. **forgetting_metrics_4round.py max-rounds**：默认 `--max-rounds 4` 硬编码
   是否合理；未来 6-round shape 是不是要加自动检测

---

## 输出要求（必须遵守）
按四段输出：
- 🔴 **P0**（必须修才能提交 full）
- 🟡 P1（建议修，提交后再补也行）
- 🟢 P2（nice-to-have）
- ▶ **提交 full 前的 go/no-go 判定**（一行结论：可以提 / 不可以提 + 理由）

每个结论都要带文件:行号证据：
- `experiments/Aurora-demo1/_run_aurora_core.sh:Lx-Ly`
- `experiments/Aurora-demo1/analysis/al_segment_bins.py:Lx-Ly`
- `experiments/Aurora-demo1/README.md:Lx-Ly`

## 范围约束
- 只动 `experiments/Aurora-demo1/`（wrapper、analysis、bench 脚本、README）
- 优先做"代码语义 review"和"defaults sanity"，**不要重写**已工作的代码
- 不要碰 demo2 主流程
- vendor `_sglang` fork、Aurora 源码不动

## 建议先跑的命令

```bash
cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge

# 1) 看最近 phase6 commits（理清改了什么）
git log --oneline -20 -- experiments/Aurora-demo1/

# 2) 列所有 :- 默认值 + SBATCH --time + 硬编码超时数字（footgun 候选名单）
grep -rnE ':-[0-9]+|SBATCH --time|timeout.*[0-9]{3,}' \
    experiments/Aurora-demo1/*.sh \
    experiments/Aurora-demo1/_run_aurora_core.sh \
    experiments/Aurora-demo1/analysis/*.py 2>/dev/null

# 3) 静态健康
bash -n experiments/Aurora-demo1/run_phase6_codetwice.sh
bash -n experiments/Aurora-demo1/run_phase6_4round_codereuse.sh
bash -n experiments/Aurora-demo1/snapshot_bench_phase6_codetwice.sh
bash -n experiments/Aurora-demo1/snapshot_bench_phase6_4round_codereuse.sh
bash -n experiments/Aurora-demo1/_run_aurora_core.sh
python -c "import ast; [ast.parse(open(f).read()) for f in [
    'experiments/Aurora-demo1/analysis/al_segment_bins.py',
    'experiments/Aurora-demo1/analysis/forgetting_metrics_4round.py',
]]; print('python OK')"

# 4) smoke 验证产物（已跑成的 run，sanity check）
RUN487=experiments/Aurora-demo1/results/phase6_codetwice_smoke_seed42_83487
RUN488=experiments/Aurora-demo1/results/phase6_4round_codereuse_smoke_seed42_83488
wc -l $RUN487/traffic_timeline.csv $RUN488/traffic_timeline.csv
wc -l $RUN487/al_segment_bins.csv $RUN488/al_segment_bins.csv
ls experiments/Aurora-demo1/figures/phase6_codetwice_smoke/ \
   experiments/Aurora-demo1/figures/phase6_4round_codereuse_smoke/
```

## 已知 footgun 与已应用修复（review 时检查这些是否真的修好了，并找类似的）

| 已修 footgun | commit | 检查方法 |
|---|---|---|
| `AURORA_SEGMENT_TIMEOUT_SEC=1800` 对 full 不够（导致 83528 segment 0 timeout exit=124） | `e0839a0` | `grep AURORA_SEGMENT_TIMEOUT_SEC experiments/Aurora-demo1/_run_aurora_core.sh` 期望看到 `:-14400` |
| 4round bench `--time=08:00:00` 对 1200 cells 不够 | `61e64f5` | `grep "SBATCH --time" experiments/Aurora-demo1/snapshot_bench_phase6_4round_codereuse.sh` 期望 `16:00:00` |
| trainer log 时间戳命名不固定（要 timestamp glob 找） | (early phase6) | `grep LOG_FILE= experiments/Aurora-demo1/_run_aurora_core.sh` 期望看到 `aurora_${run_tag}_trainer.log` 确定性命名 |
| `acc_len_per_step.tsv` 必须手 grep（README §7.3.4 老 recipe 指 SBATCH log，0 行） | (early phase6) | `_run_aurora_core.sh` cleanup 段是否有 `grep ... \| nl > acc_tsv` 自动抽取 |
| `commonsense` label 在窄 band 里和邻居重叠 | (UI iter) | al_segment_bins.py 是否有 DOMAIN_SHORT 缩写 map（`cs` / `fin`）|
| 红色 ±std 阴影冗余 | (UI iter) | al_segment_bins.py 是否还在 `fill_between(... color="#c0392b")` |
| baseline y=0 与 x 轴叠在一起 | (UI iter) | al_segment_bins.py 是否还有 `axhline(y=0, ...)` 或 `set_ylim(-...)` |
| 段内红线两端水平延伸看着像 shelf | (UI iter) | al_segment_bins.py plot 段内是否还在 `concatenate([[seg_start_x], xs_mid, [seg_end_x]])` |

**核心模式**：phase6_4round 是 sequential 的 2x（10→20 段）。**凡是按 sequential
校准过的默认值都要看一眼**。timeout 和 bench `--time` 是两个明显例子，其它
（callback/sglang max wait、startup retries、startup heartbeat）都是 segment-count-agnostic
的，应该没问题。但 review 时**必须把所有 `:-NUMBER` 默认值都过一遍**，找出
"针对 sequential 偏小、对 4round 偏紧"的隐患。
