# Codex 接手 Prompt — review my fixes for Copilot's PR comments

GitHub Copilot 在 PR `claude/phase6-experiment-handoff-vhQTe → main` 上 review 了
28/63 文件，开了 **10 条 comment**。我（Claude）逐条核实并落了修复，commit 到
3 个 fix commit（`6ca086c` / `81980f3` / `8b31932`）。**你（Codex）的任务是
独立 review 我的 fix 是否到位**——既要 verify Copilot 的诊断对不对，也要看我的
fix 有没有过度 / 不够 / 引入新问题。

---

## 你的角色

你是 **代码 review 工程师 + reproducibility auditor**。仓库正在收尾投 EMNLP
（2026-05-25 deadline）。冻结线：`specforge/core/`、`scripts/train_eagle3.py`、
`_run_aurora_core.sh`、`vendor/aurora/` 不动。其它都可以审 + 提建议。

判定输出按 4 段：
- 🔴 **P0**：fix 不到位 / 引入新 bug，**必须**再改
- 🟡 P1：fix 思路对但实现可改进 / 还有遗漏 case
- 🟢 P2：style / 代码质量建议
- ▶ **总判定**：10 条 comment 是否都已合理处理（每条 PASS / PARTIAL / FAIL + 一句话理由）

---

## Context — 这次改动的所有相关 commit

| commit | scope | 改了什么 |
|---|---|---|
| `6ca086c` | `fix(docs)` | README clone URL / AGENTS index row / Aurora-demo1 README + Outline 里 compare_codetwice + frozen_eval_trajectory CLI 例子 |
| `81980f3` | `fix(analysis)` | start_al_round_progression_4round.py plot_starts/plot_deltas single-window crash + frozen_eval_trajectory.py ckpt→seg fragility warning |
| `8b31932` | `fix(snapshot_bench)` | 两个 phase6 bench 脚本加 fail-fast：未转 hf/ ckpt 直接报 fatal 不 silent skip |

```bash
# 看完整 diff
git log --oneline 729ffab..8b31932
git diff 729ffab..8b31932
```

---

## Copilot 的 10 条 comment（与我的 fix）

每条格式：**[Copilot 诊断] → [我的核实] → [fix 落点]**。
你的工作：核实 [我的核实] 是否站得住，[fix 落点] 是否真解决问题且没引入回归。

### 1. README clone URL `SpecForge-1` ≠ origin

- Copilot：clone URL 写 `ryanw0608/SpecForge-1.git`，但 origin 是
  `ryanw0608/domain-shift-forgetting.git`，外部 clone 会失败
- 我：`git remote -v` 验证 origin 确实是后者。Fix：URL 改对
- 落点：`README.md:62`
- 你检查：URL 改对了？quickstart 里其它命令（`cd`、`git checkout`）有没有连带需要改的引用？

### 2. AGENTS.md key-docs 索引行描述过时

- Copilot：索引行说 root README 是 "phase 1-3 历史 ... 仅作 reference"，但 root
  README 已重写为 paper / repro overview，索引把 reader 引偏
- 我：核对索引 vs 当前 root README 内容，描述确实过时
- 落点：`AGENTS.md:36`（`README.md`（仓库根）那一行）
- 你检查：新描述（"仓库级 paper / reproduction 总览：thesis、headline figures、quickstart、SpecForge prereq 背景"）跟 root README §1-§9 实际章节匹配吗

### 3. Aurora-demo1 README §3.6 compare_codetwice CLI 错

- Copilot：例子用 `--codetwice <run_dir> --4round <run_dir> --out`，脚本实际
  `--codetwice-csv <al_segment_bins.csv> --fourround-csv ... --out`
- 我：`grep add_argument experiments/Aurora-demo1/analysis/compare_codetwice_vs_4round_anchor.py`
  验证 line 93-95 确实是 `--codetwice-csv` / `--fourround-csv` / `--out`
- 落点：`experiments/Aurora-demo1/README.md:289-292`
- 你检查：改后的命令 user 直接 copy-paste 能跑吗（注意 csv 路径在
  `results/<run>/al_segment_bins.csv` 而不是 `figures/<run>/al_segment_bins.csv`）

### 4. README §3.6 frozen_eval_trajectory `--out` 错

- Copilot：例子用 `--out <png>`，脚本实际 `--out-prefix`（写出 `<prefix>.png` + `<prefix>.csv`）
- 我：`grep add_argument experiments/Aurora-demo1/analysis/frozen_eval_trajectory.py`
  line 93 确认 `--out-prefix`
- 落点：`experiments/Aurora-demo1/README.md:298`
- 你检查：改后的命令省去了 `.png` 扩展名（变成 prefix），符合脚本 line 159
  `out_csv = args.out_prefix.with_suffix(".csv")` 的预期？

### 5. Outline.md §5.5 Source 同 #3 错

- 同 #3，CLI 错
- 落点：`experiments/Aurora-demo1/Outline.md`（§5.5 Fig 15 那一段 Source line）
- 你检查：和 README §3.6 的命令保持一致？两边都对？

### 6. ⚠️ frozen_eval_trajectory.py ckpt→seg 假设脆弱

- Copilot：line 140-156 的 ckpt→seg 用"按 ckpt 索引等分"假设 ckpts 在 segments
  上均匀分布，但 trainer step rate 跨 domain 非均匀，可能误标。
- 我：核实是真 fragile（math 长 reasoning 多 trainer step；chat 短 token 少
  trainer step），但当前 paper 数据 empirically 36/6 = 6, 120/20 = 6 都对，
  数据 verified
- 我**没**做的：refactor 成 step→time→segment 正解（需要 parse `iter_<N>` step
  number + `acc_len_per_step.tsv` timestamps + `traffic_timeline.csv` 窗口）
  ——估算 1 天工作量
- 我做的：加 runtime warning + TODO 注释说明正解
- 落点：`experiments/Aurora-demo1/analysis/frozen_eval_trajectory.py:133-159`
- **你重点 review 这一条**：
  - (a) 我的 fragile 判断对吗？trainer step rate 真的非均匀到能影响 ckpt→seg 标签？
  - (b) 当前 paper 数据 36/6 + 120/20 真的没 mis-label？建议你用
    `acc_len_per_step.tsv` + `traffic_timeline.csv` 做一次 spot-check，看
    iter_<N> step 落在哪个 segment 的时间窗里 vs 我的 even-split 标签是否一致
  - (c) 如果 spot-check 显示当前 paper 数据有 mis-label：**P0 必修**
    （deadline 紧也要修，因为 paper 数字会错）。spot-check 显示一致：warning
    版方案 OK，refactor 留 TODO
  - (d) 如果你判 P0，给出最小工作量的 step-based 重写——尽量不要重写整个
    `assign_seg_to_ckpt` 逻辑，只在 `seg_of_iter` 那段改

### 7. start_al_round_progression_4round.py plot_starts 单 window crash

- Copilot：`plt.subplots(1, len(windows), ...)` 当 `len(windows)==1` 返回单
  Axes 不是 array，后面 `for ax, W in zip(axes, windows)` crash
- 我：核实 matplotlib 行为如此。Fix：紧跟 `plt.subplots` 加
  `axes = np.atleast_1d(axes)` 把单 Axes wrap 成 1D array
- 落点：`experiments/Aurora-demo1/analysis/start_al_round_progression_4round.py:172`
- 你检查：
  - `np.atleast_1d` 用法对吗（matplotlib 文档 standard pattern？）
  - `numpy as np` 已经 import 了吗（line 49 - 是）
  - 复盘默认 windows = `240, 1000, 2400`（3 个，不触发 bug），单 window 是
    `--windows 240` 之类的 ad-hoc 调用——fix 没有 regression？

### 8. plot_deltas 同 #7

- 完全同 #7，同样是 `plt.subplots` + `for ax, W in zip(axes, windows)` 模式
- 落点：`experiments/Aurora-demo1/analysis/start_al_round_progression_4round.py:201`
- 你检查：fix 跟 plot_starts 完全对称？

### 9. snapshot_bench_codetwice 默默跳过未转 ckpt

- Copilot：脚本要求 `iter_dir/hf/config.json` 存在才生成 cell（因为 bench 装载
  HF 转换后的 draft），但通过 `[[ ... ]] || continue` 默默跳过未转 ckpt——
  partial DCP→HF conversion 会产 truncated `frozen_eval_trajectory.csv`
  且不报错
- 我：核实是真 silent skip。Fix：在主循环 **之前**加 pre-loop validation——
  enumerate 所有 `iter_*`，列出缺 `hf/config.json` 的，FAIL 并提示
  `python tools/patch_eagle3_hf.py --run-dir <run_dir>`
- 落点：`experiments/Aurora-demo1/snapshot_bench_phase6_codetwice.sh:72-83`
- 你检查：
  - validation 真在主循环之前？bash 顺序对吗
  - 如果 `aurora_ckpt_root/iter_*` 整个不存在（glob 不展开），bash 默认行为是
    把 `iter_*` 当字符串保留，`[[ -d "$iter_dir" ]] || continue` 跳过——验证
    在 0 ckpt 情况下不会假阳性 FAIL
  - "FATAL ... missing hf/ conversion" 错误信息是否清楚足以让 user 知道下一步
  - 多个 run_dir（如同时有 seed42 + seed43）的 unconverted 都列出还是只列第一个
    遇到的？我的实现是 per run_dir，每次进入 run_dir loop body 重置 unconverted
    数组——这个粒度对吗

### 10. snapshot_bench_4round_codereuse 同 #9

- 完全同 #9 模式
- 落点：`experiments/Aurora-demo1/snapshot_bench_phase6_4round_codereuse.sh:71-83`
- 你检查：fix 跟 codetwice 脚本完全对称？

---

## 我没碰但你应该顺便看的（可能被 Copilot 遗漏）

PR 改了 28/63 文件。Copilot 只 review 了 28 个，**剩下 35 个文件没 review**。
你要不要在以下范围扫一眼有没有类似 `--out` vs `--out-prefix` / 默默 skip /
单 window crash 的同类 bug：

- `experiments/Aurora-demo1/analysis/al_segment_bins.py`（`fix(analysis)` 没动它）
- `experiments/Aurora-demo1/analysis/anchor_start_al_at_multiple_windows.py`
  （也是 `plt.subplots(1, len(...))` 模式？同样可能有单 window bug）
- `experiments/Aurora-demo1/analysis/live_al_round_drops_4round.py`
- `experiments/Aurora-demo1/analysis/live_al_round_progression_4round.py`
- `experiments/Aurora-demo1/analysis/forgetting_metrics_4round.py`
- `experiments/Aurora-demo1/analysis/plot_phase3_results.py`
- `experiments/Aurora-demo1/analysis/sequential_trajectory.py`
- `experiments/Aurora-demo1/analysis/compare_runs.py`
- `experiments/Aurora-demo1/tools/patch_eagle3_hf.py`
- `experiments/Aurora-demo1/tools/ingest_event_log.py`
- `experiments/Aurora-demo1/snapshot_bench_wave.sh`（generic 版本，不是 phase6 专用）
- `experiments/Aurora-demo1/static_refs_bench.sh`
- `experiments/Aurora-demo1/_run_aurora_core.sh`（**冻结线，只能审不能改**）

特别关注：
- **CLI 文档不一致**：是否还有别的脚本 README 例子 vs `argparse` 名字对不上
- **`plt.subplots(1, N, ...)` + `for ax in axes` 模式**：所有 analysis 脚本扫一遍
- **silent skip + 后续 truncated output**：snapshot_bench_wave.sh / 任何
  `for ... do; ... || continue; ... done` + 仅靠"产出了≥1 个 cell"判定健康

---

## 范围约束（必须遵守）

- **不要改代码**——你只产出 review 报告。任何 P0/P1 修复留给我执行
- 不要碰 `vendor/aurora/`（vendor，pin 在固定 commit，不改）
- 不要碰 `_run_aurora_core.sh` / `specforge/core/` / `scripts/train_eagle3.py`
  （冻结线，paper 复现性靠它们没改）
- 不要碰 demo2 主流程
- 评论里给 file:Lx-Ly 行号证据，不要含糊

## 建议先跑的命令

```bash
cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge

# 0) 确认在正确 commit
git log --oneline -5    # 应看到 8b31932 / 81980f3 / 6ca086c 在顶

# 1) 看 fix commit 的完整 diff
git show 6ca086c
git show 81980f3
git show 8b31932

# 2) 静态 syntax check（我已跑过，重复一遍 sanity）
bash -n experiments/Aurora-demo1/snapshot_bench_phase6_codetwice.sh
bash -n experiments/Aurora-demo1/snapshot_bench_phase6_4round_codereuse.sh
python -m py_compile experiments/Aurora-demo1/analysis/start_al_round_progression_4round.py
python -m py_compile experiments/Aurora-demo1/analysis/frozen_eval_trajectory.py

# 3) #6 spot-check（重要！判 P0/P1 看这个）
RUN=experiments/Aurora-demo1/results/phase6_codetwice_seed42
TSV=$RUN/acc_len_per_step.tsv
TIMELINE=$RUN/traffic_timeline.csv
# 取 ckpt iter_<N> 的 N（trainer step），从 TSV 找 step N 的 timestamp，
# 跟 TIMELINE 的 segment window 对照，验证 36/6 = 6 ckpts/seg 是否成立
ls experiments/Aurora-demo1/checkpoints/phase6_codetwice_seed42/checkpoints/iter_* | head -10
head -5 $TSV
cat $TIMELINE

# 4) 反向找类似 CLI 不一致的同类 bug
grep -rE 'add_argument\(\s*"--out"' experiments/Aurora-demo1/analysis/
grep -rE 'add_argument\(\s*"--out-prefix"' experiments/Aurora-demo1/analysis/
# 然后在 README / Outline 里看引用是否对齐

# 5) 反向找 plt.subplots(1, len(...)) 模式
grep -rnE 'plt\.subplots\(1,\s*len\(' experiments/Aurora-demo1/analysis/
# 每一处都看后面是否 atleast_1d
```

---

## 输出格式

```
# Codex Review of fix commits 6ca086c → 8b31932

## 🔴 P0（必须再改）
- (空 / 列条目，每条带 file:Lx-Ly + 一段证据 + 建议改法)

## 🟡 P1（建议再改）
- ...

## 🟢 P2（nice-to-have）
- ...

## ▶ Per-comment verdict
| # | Copilot comment | Claude fix | Verdict | 一句话 |
|---|---|---|---|---|
| 1 | clone URL | URL change | PASS | url 与 origin 对齐 |
| 2 | AGENTS row | desc rewrite | PASS / PARTIAL / FAIL | ... |
| ... | | | | |
| 10 | snapshot_bench 4round fail-fast | pre-loop validation | PASS / PARTIAL / FAIL | ... |

## ▶ 漏网之鱼（Copilot 没看的 35 文件里发现的同类问题）
- ...

## ▶ 总判定
- 10 条 PR comment 处理状态：N PASS / M PARTIAL / K FAIL
- 是否可以 merge：YES / NO + 一句话理由
```

**核心原则**：你的 review 服务于 paper deadline（5/25），所以只升级到 P0 真正
影响 paper 数字 / 复现性的问题。code style / nice-to-have / 未来可改
都归 P2，**不阻塞 merge**。
