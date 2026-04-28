# Codex review prompt — `experiments/Aurora-demo1/`

把整段贴给 codex（或任何会读仓库 + 跑命令的 review agent）。

---

## 角色与目标

你是资深 ML 工程师 + HPC 运维。我刚做完七轮迭代修复，下面是最新代码。Phase 0 + 0.5a
（数据切片）已完成；Phase 0.5b（baseline 训练）正在 H200 上跑。Phase 1 / 2 / 3 / 6 / 7
还没启动。

请你在 sbatch Phase 2 smoke 之前，找出还没解决的 P0 / P1。最近 7 轮 review 已经修过的
不必再报（详见下面 "已修过的列表"）。

## 仓库 & 范围

- 仓库：`ryanw0608/SpecForge-1`，分支 `claude/aurora-domain-shift-test-JjgrA`
- review 范围：`experiments/Aurora-demo1/` 全部，**不动其它路径**
- **不要**修改 SpecForge 主仓 `scripts/train_eagle3.py` / `benchmarks/bench_eagle3.py`
  等（它们 demo2 已验证）

## 实验设计（必须先读懂再 review）

复现 Aurora（`togethercomputer/aurora`，arXiv:2602.06932）的 online speculator
training-serving 闭环，量化两个问题：

1. **Catastrophic forgetting**：sequential domain shift 下，trainer 在某 domain 学
   到的能力，切走再切回时 AL 能恢复多少？
2. **Online vs offline shuffle pretrain**：同数据量下，online sequential 训出来的
   draft 能否打过 offline shuffle pretrain 的 static draft？

### 设计要点

1. **Init draft = random**：`unset DRAFT_MODEL` 触发 Aurora scratch 模式，trainer
   按 `draft_config.json` 架构现造 random-init draft 写到
   `$OUTPUT_DIR/scratch_draft_model/`。验证标准：live AL 起点 ≈ 1.0。

2. **Bootstrap seed = 1K**：Aurora trainer 的 `dataset.train_data_path` 必须非空，
   我们用 `aurora_bootstrap_seed_1k.jsonl`（5 domain × 200 = 1K，shuffled）。1K 几
   分钟跑完，之后 trainer 完全靠 SGLang callback 驱动。

3. **Sequential traffic**：math → code → commonsense → finance → chat × 2 轮 =
   10 段，每段 24K serving requests（总 240K）。每段一次独立的 `send_requests.sh`
   调用，结束起下一段；trainer 全程不重启。

4. **Round1/round2 不重样**：build_traffic_segments.py 把每个 50K pool（实际
   ~49991-50000）做 deterministic shuffle 后切成 round1=[0:24K]，round2=[24K:48K]。

5. **两条 baseline**（**核心控制变量**）：用 online 看过的同一批样本，shuffle 后
   offline pretrain：
   - `baseline_round1` = 5×24K = 120K shuffled，对应 online 走完 round 1 时的曝光
   - `baseline_round1_2` = 5×48K = 240K shuffled，对应 online 走完 round 2 时的曝光

6. **Live AL trace** 来自 SGLang `--log-requests-level 2` 的 per-request 输出。
   通过 sed-patch 把 Aurora `run.sh` 的 hardcoded log-level 0 改成 2，并通过
   `export SGLANG_LOG=$results_dir/sglang.log` 让 SGLang 写到我们指定的位置。

7. **架构 = Aurora 默认 20/4 heads**（与 demo2 32/8 头不兼容，故 Phase 0.5 用
   Aurora 的 `draft_config.json` 重训）。

8. **Spec config = (1, 5, 1, 6)**（Aurora `run.sh` 默认；与 demo2 (1,3,1,4) 不可比）。

## 当前担心点（请重点验证）

### A. Phase 2 smoke 启动后的行为（无法离线 verify，只能 dry-run + 推理）

1. **Aurora trainer 是否真的从 1K bootstrap 启动而不报错**：1K 样本太少，trainer 可
   能 dataset epoch 一上来就用完，进入 idle 等 callback。trainer code 是否 graceful
   handle（比如 num_epochs > 1 会循环复用）？
2. **Aurora 真实 dump 子目录命名**：我们假设是 `<output_dir>/checkpoints/<sub>/`
   且 `<sub>` 含一段连续数字（iter_N / step_N / ckpt_N 都兼容）。请去
   `vendor/aurora/aurora/training/checkpoint.py` 实测验证。
3. **段切换 (`send_requests.sh` exit + 下一段 export DATASET + 启动) 之间是否有
   trainer dataset cursor reset / flush** 的需求？我们的 wrapper 没有显式触发，
   假设 trainer 是纯 callback-driven。

### B. 时间预算合理性

- Phase 0.5b: round1_2 训练 240K × 5 epoch = 1.2M sample-passes，预算 ~6h（H200×8）。
  demo2 50K × 5 epoch = 250K sample-passes 用了 1.5h，所以我们的 ~6h 估算来自
  `1.5 × (1.2M / 0.25M) ≈ 7.2h`。是否偏紧？time-limit `--time=12:00:00`。
- Phase 3 full: 240K serving requests / ~25 RPS（SGLang Qwen3-4B TP=4 EAGLE3 估算）
  ≈ 2.7h + warmup ≈ 3.5h。`--time=08:00:00` 应该足够。
- Phase 6 wave: 50 snapshot × 5 eval × 2 rep = 500 cells，每 cell ~3 min，500/8 ≈
  63 wave × 3 min = ~3.2h。`--time=08:00:00`。

### C. 主图分析的边界 case

1. **`parse_sglang_log.py` 时间戳跨午夜对齐**：4-8h job 不太会跨天，但跨午夜的话
   timestamp 只有 HH:MM:SS 时会用 today() 拼日期。请验证 sglang fork 日志格式有没有
   完整日期（`YYYY-MM-DD HH:MM:SS`）。
2. **`sequential_trajectory.py` 的 segment 标签 y 位置**：使用 `ax.get_ylim()`
   时机偏早，标签可能位置不理想（视觉问题，不影响数据）。
3. **bench wave 失败 cell 处理**：`failures.log` 非空就 `exit 1`，避免 silent
   missing trajectory points。请验证 if 任何 cell fail 是否真的会 propagate exit。

### D. Idempotence

- `_run_aurora_core.sh` rerun 同 run_tag 时，guard 检查
  `out_dir/checkpoints/`、`out_dir/scratch_draft_model/`、`results_dir/run_meta.json`
  / `traffic_timeline.csv` / `sglang_log_path.txt` / `log_file`。任意非空就 abort，
  除非 `FORCE=1` 才归档到 `<dir>.bak.<ts>/`。
- `build_traffic_segments.py` 输出已存在时 fail-fast，需 `--force`。
- `train_baseline.sh` rerun 同 variant 时**没有**显式 guard——会直接覆盖
  `baseline_train_<variant>/` 下的内容。是否要加 guard？

## 已修过的列表（不要重复报）

| 修过 | 状态 |
|---|---|
| `--benchmark-list` 传 jsonl 路径 → 改成 `onlinesd:N:domain` | ✅ |
| `_run_aurora_core.sh` `wait $pid \|\| true; return 0` 吞掉 trainer exit code | ✅ if/then/else 包裹 |
| `dataset.train_data_path = round1/math` 偏置 → 改成 1K bootstrap seed | ✅ |
| `parse_sglang_log.py` regex 匹配 `avg_spec_accept_length` 等 scheduler aggregate | ✅ 行级过滤 |
| Aurora `run.sh` hardcoded `OUTPUT_DIR` / `SGLANG_LOG` → run.sh 等 scratch draft 超时 | ✅ sed-patch 5 处 + export 环境变量 |
| `idempotence guard` 漏检 `scratch_draft_model/` | ✅ 加入 guard |
| `sglang_log_path.txt` 缺失 → Phase 7 不知道用哪个 log | ✅ 写入 + run_meta.json[sglang_log_path] |
| Pool 实际 49991 样本（不是 50K）→ per-segment 25K 不够 | ✅ 降到 24K |
| `merged/` 子目录不存在 → pool 路径错 | ✅ 改成 flat `cache/dataset/onlinesd_<d>_50k_with_resp.jsonl` |
| `_pick_free_port` 退路返回 base port | ✅ fail-fast；加 `command -v ss` 检查 |
| `pkill -f send_user_requests.py` 全局误杀 | ⚠️ Aurora 上游行为，文档化为操作约束 |

## 输出格式

按严重性分组，引用文件:行号。已修过的不再报。

### 🔴 P0 — Will break the run / corrupt results
### 🟡 P1 — Wastes time / leaves silent fallbacks
### 🟢 P2 — Improvements / nice-to-have
### 🤔 Questions back to me

## 一些可能用得上的命令

```bash
git fetch origin && git checkout claude/aurora-domain-shift-test-JjgrA && git pull --ff-only

# Aurora 上游（在线读，避免依赖本地 vendor 是否同步）
curl -fsSL https://raw.githubusercontent.com/togethercomputer/aurora/main/examples/qwen3-4b-external-with-draft/{run.sh,send_requests.sh,config.yaml,draft_config.json}
curl -fsSL https://raw.githubusercontent.com/togethercomputer/aurora/main/aurora/config/train_config.py
curl -fsSL https://raw.githubusercontent.com/togethercomputer/aurora/main/aurora/training/checkpoint.py

# sglang fork @ 0f2df937（log 格式 + accept_length 字段)
curl -fsSL https://raw.githubusercontent.com/sgl-project/sglang/0f2df937/python/sglang/srt/managers/scheduler.py | head -200
curl -fsSL https://raw.githubusercontent.com/sgl-project/sglang/0f2df937/python/sglang/srt/utils/request_logger.py 2>/dev/null

# 我们的脚本（按重要性）
nl -ba experiments/Aurora-demo1/_run_aurora_core.sh
nl -ba experiments/Aurora-demo1/run_aurora_sequential.sh
nl -ba experiments/Aurora-demo1/snapshot_bench_wave.sh
nl -ba experiments/Aurora-demo1/static_refs_bench.sh
nl -ba experiments/Aurora-demo1/train_baseline.sh
nl -ba experiments/Aurora-demo1/preflight.sh
nl -ba experiments/Aurora-demo1/tools/{parse_sglang_log,build_traffic_segments,dump_run_meta,ingest_event_log,aggregate_static_refs,stable_id}.py
nl -ba experiments/Aurora-demo1/analysis/{sequential_trajectory,forgetting_metrics,alpha_k_per_snapshot}.py

# Dry-run sed patch（验证 5 个 sed 在最新 Aurora run.sh 上落盘）
curl -fsSL https://raw.githubusercontent.com/togethercomputer/aurora/main/examples/qwen3-4b-external-with-draft/run.sh > /tmp/runsh_orig.sh
bash -c 'source experiments/Aurora-demo1/_run_aurora_core.sh; _patch_aurora_runsh /tmp/runsh_orig.sh /tmp/runsh_patched.sh && grep -nE "OUTPUT_DIR=|LOG_DIR=|LOG_FILE=|SGLANG_LOG=|--log-requests-level" /tmp/runsh_patched.sh'

# Dry-run dump_run_meta（验证 sglang_log_path 字段写入）
python experiments/Aurora-demo1/tools/dump_run_meta.py \
    --run-name test --seed 42 --init-draft scratch_random_init \
    --traffic-jsonl /tmp/x --eval-jsonl /tmp/y \
    --aurora-vendor /tmp/aurora_up --specforge-root . \
    --spec-config 1 5 1 6 --sglang-log /tmp/sglang.log \
    --out /tmp/run_meta.json && grep sglang_log_path /tmp/run_meta.json
```

## 完成后

- 不要直接 push fix。给我可粘贴的 patch 描述（文件 + 行号 + diff）。
- 已修过的清单里如果某项你 review 后认为没修干净，请指出**具体哪个 case** 还会触发。
- 如果发现新的 P0 / P1，按上面格式输出。
- 没有新发现也明确说 "无新 P0 / P1，建议 sbatch Phase 2 smoke"。
