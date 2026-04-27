# Codex review prompt — `experiments/Aurora-demo1/` (sequential redesign)

把整段贴给 codex（或任何会读仓库 + 跑命令的 review agent）。

---

## 角色与目标

你是资深 ML 工程师 + HPC 运维。我刚做完一次大改造：把 Aurora-demo1 的实验设计从
"3 个独立 Aurora run / 单 math traffic" 彻底改成 "ONE Aurora run / sequential 2 轮
domain shift / random init / 全程实时 + 离线 bench AL"，对应 commit 在分支
`claude/aurora-domain-shift-test-JjgrA` 上（最新一次 commit 是这次重写）。

我马上要烧 ~17h GPU 时间跑这个。Phase 0 setup 已成功，Phase 0.5+ 都还没启动。请你
在 sbatch 之前找出会让实验失败、数据失真、或浪费 wall-clock 的 bug。

## 实验上下文（一句话）

复现 Aurora（`togethercomputer/aurora`，arXiv:2602.06932）的 online speculator
training-serving 闭环，研究两件事：(1) sequential domain shift 下的 catastrophic
forgetting；(2) online RL ceiling 是否低于 randomly shuffled multi-domain offline
pretrained draft。Aurora 论文一作是用户师兄。

## 仓库 & 范围

- 仓库：`ryanw0608/SpecForge-1`，分支 `claude/aurora-domain-shift-test-JjgrA`。
- **review 范围**：`experiments/Aurora-demo1/` 全部，**不要**改动其它路径。
  - 设计文档：`README.md`、`EXPERIMENT_PLAN.md`
  - sbatch 脚本：`setup_aurora.sh`、`preflight.sh`、`train_baseline.sh`、
    `static_refs_bench.sh`、`_run_aurora_core.sh`、`run_aurora_sequential.sh`、
    `snapshot_bench_wave.sh`
  - python 工具：`tools/{build_traffic_segments,parse_sglang_log,stable_id,
    dump_run_meta,ingest_event_log,aggregate_static_refs}.py`
  - 分析：`analysis/{sequential_trajectory,forgetting_metrics,
    alpha_k_per_snapshot}.py`
- **不要**修改 SpecForge 主仓的其它代码（`scripts/train_eagle3.py` /
  `benchmarks/bench_eagle3.py` 等）；它们 demo2 已验证。

## 关键设计点（请务必理解后再 review）

1. **Init draft = random**。Aurora 的 `examples/qwen3-4b-external-with-draft/run.sh`
   不设 `DRAFT_MODEL` 环境变量时，trainer 自己用 `draft_config.json` 架构现造一个
   random-init draft 写到 `$OUTPUT_DIR/scratch_draft_model/`。我们 `_run_aurora_core.sh`
   显式 `unset DRAFT_MODEL` 触发这个分支。验证：live AL 应从 ~1.0 起步。
2. **Traffic = 10 段 sequential**。math → code → commonsense → finance → chat 重复 2 轮。
   每段一次独立 `send_requests.sh` 调用（30K samples），结束自动起下一段；Aurora
   trainer 全程不重启。两轮的同 domain 段使用 pool 不同位置（round1=[0:30K], round2=
   [30K:60K]），保证不重样。
3. **Live AL trace** 通过把 SGLang 默认 `--log-requests-level 0` sed-patch 成 `level 2`
   实现（patch 复制到 `cache/aurora_runsh_patched_<jobid>.sh`，跑完删除）。
4. **Frozen eval bench** 在 Phase 6 由 `snapshot_bench_wave.sh` 跑，所有 snapshot ×
   5 eval domain × 2 reps = ~500 cells。
5. **Baseline = ONE offline draft**，不是 3 个。5 domain × 50K = 250K shuffled，5 epoch。
   用 SpecForge 的 `train_eagle3.py`（demo2 验证过）+ Aurora 的 `draft_config.json`。
6. **架构必须 20/4 heads**（Aurora 默认）。SpecForge demo2 的 32/8 头 ckpt 不能用。
7. **Spec config (1, 5, 1, 6)**，bench 全部用这个。

## 我特别担心的（请重点查）

### 数据流 / 一致性

1. **Traffic dataset 是否真的 pin 到我们的 jsonl**：`_run_aurora_core.sh` 内
   `export DATASET=$segments_dir/${seg}.jsonl` 后调用 `bash $example/send_requests.sh`
   不带 `--dataset` 参数。Aurora 上游的 `send_requests.sh` 默认 `DATASET=$ROOT_DIR/
   datasets/onlinesd/merged/merged_train_data.jsonl`，会优先读环境变量吗？请去
   `vendor/aurora/examples/qwen3-4b-external-with-draft/send_requests.sh` 看具体的
   `DATASET="${DATASET:-...}"` 写法验证。如果他用的是 `${DATASET:-default}` 我们的
   export 会赢；如果是直接赋值 `DATASET=default` 那就被覆盖。
2. **build_traffic_segments.py 的 sliced 不重样保证**：round1 = pool[0:30K]，round2 =
   pool[30K:60K]。请验证我对 finance（68K pool）的边界处理：round1 拿 [0:30K]，
   round2 拿 [30K:60K]，剩 [60K:68K] 浪费。这是 OK 的（user 已确认 60K 不到 68K 没用完）。
3. **Aurora `dataset.train_data_path` override** 我设成 `${seg_paths[0]}` （first
   segment 的 jsonl）作为 trainer seed bootstrap data。但实际训练信号是 SGLang
   callback 来的 accept/reject。这个 seed jsonl 必须存在但内容只是占位。verify 这个
   理解对：去看 `vendor/aurora/aurora/train_entry.py` 找 `train_data_path` 的用法，
   确认 trainer 实际是否从这里读。
4. **每个 segment 后 trainer 是否会重置 dataset cursor**：`send_requests.sh` 退出时是
   否 trigger trainer flush？trainer 是 callback-driven 还是 streaming-from-dataset？
   核对 Aurora 的实际行为，避免段切换时丢样本。

### 路径 / scan 假设

5. **iter_* 子目录命名**：Aurora 实际写到 `output_dir/checkpoints/<sub>/`，但 `<sub>`
   的命名（iter_500 / step_500 / ckpt_500）我们没确认。`snapshot_bench_wave.sh` 用
   `for iter_dir in $aurora_ckpt_root/*; do [[ -f $iter_dir/config.json ]]; done`
   兼容任意命名。请验证这个 fallback 在 Aurora 的实际命名下还能 sort_by_step 正确
   （`analysis/forgetting_metrics.py` 用 `re.search(r"(\d+)(?!.*\d)", name)` 抽尾部
   连续数字段当 step 排序键）。

### 端口 / 资源 race

6. **sed-patch run.sh 的 race condition**：我们用 `cache/aurora_runsh_patched_${SLURM_JOB_ID}.sh`
   per-job 路径，多并发作业不会撞。但如果同一 jobid 重跑会覆盖（idempotent，不算 bug）。
   verify。
7. **port 分配**：`SLURM_JOB_ID % 1000 * 10 + base` 然后 `_pick_free_port` 探测 100 槽。
   并发时 collision 概率极低。verify。
8. **每段 send_requests.sh 之间是否有 idle gap**：foreground 调用，前一个退出后立刻
   起下一个。但 send_requests.sh 头部有 `pkill -f send_user_requests.py` —— 第二段会
   把第一段的残留进程杀掉，哪怕已退出。OK。但 SGLang 服务端是否会 idle 太久导致
   inactive timeout 而崩？trainer 是否会 idle 等待时崩？这是不可知的，建议 smoke 看。

### 观测 / 数据完整性

9. **parse_sglang_log.py 的 regex 鲁棒性**：SGLang 不同版本的 log 格式不同。我们 pin
   到 commit `0f2df937`（v0.5.8.post1 + Aurora patch）。请去 `vendor/aurora/_sglang/`
   找实际的 log line 长啥样（`grep -r "accept_length" python/sglang/srt/...` 能定位）。
   确认我们的 regex 抓得到 `accept_length=N`，且能区分 prefill / decode 阶段。
10. **timeline 与 live trace 的 t_unix 对齐**：`_run_aurora_core.sh` 用 `date +%s`
    作 segment 边界；`parse_sglang_log.py` 从 log 行内 timestamp 抽。两个 t_unix
    源是否在同一时区 / 同一时钟？SLURM 节点时间是 UTC 还是本地？verify。
11. **traffic_timeline.csv 的列**：`seg_idx,segment,jsonl,start_unix,end_unix,exit_code,n_samples`。
    `analysis/sequential_trajectory.py` 期望这些列名。verify analysis/forgetting_metrics.py
    也用一致的 column names。

### 训练 / SLURM

12. **train_baseline.sh time 限**：`#SBATCH --time=10:00:00`，预算 7.5h，余量 2.5h。
    建议 2x 预算（15h）保险？还是 OK？对照 demo2 是怎么设的（应该也是 ~10h）。
13. **save_interval=500 vs 数据吞吐**：300K serving requests / batch_size 2 / 12 workers
    → 大约多少 trainer steps？save_interval=500 是不是产出 ~50 snapshots 这个目标
    达成？verify by reading Aurora trainer's step counting logic.
14. **snapshot_bench_wave.sh time**：`#SBATCH --time=06:00:00`，预算 3.3h。如果 wave
    数变多（>40）会超时。建议加 buffer 到 8h？

### Idempotence / 失败 recovery

15. **rerun 同 run_tag 的 fail-fast**：`_run_aurora_core.sh` 检测
    `$out_dir/checkpoints/` 非空就 abort，除非 `FORCE=1`。verify 这个检测对部分跑成
    的状态（trainer 启了 SGLang 但还没 dump 任何 snapshot）也工作正常。
16. **build_traffic_segments.py 重跑**：会覆盖现有 segment jsonl 还是 fail-fast？
    verify。

### 行为预期

17. **AL 起点 ≈ 1.0 验证**：参考图显示 random init 训练初期 AL 在 1.0 平台一段时间然后
    爬升。验证 Aurora 的 scratch 模式真的产出 random-init draft（不是从 HF cache 加载
    一个被忽略的随机 ckpt）。这关系到论文复现核心。

## 不要浪费时间检查

- 代码风格 / 命名习惯。
- 类型注解完备性。
- demo2 已验证过的 SpecForge 主仓代码。
- `setup_aurora.sh` / `preflight.sh` 中已经在 cluster 上跑通的部分（HF cache 预热、
  conda env 创建等）。

## 输出格式

按严重性分组：

### 🔴 P0 — Will break the run / corrupt results
对每条：文件:行号、问题描述（≤2 句）、建议修复（diff 或 ≤5 行 patch 描述）、严重性原因。

### 🟡 P1 — Wastes time / leaves silent fallbacks
同上格式 + "wall-clock 浪费量级" 或 "失真表现形式"。

### 🟢 P2 — Improvements / nice-to-have
简短描述。

### 🤔 Questions back to me
你需要我澄清的设计问题。

## 一些可能用得上的命令

```bash
git fetch origin
git checkout claude/aurora-domain-shift-test-JjgrA

# Aurora 上游文件（已 clone 到本地，但 review 环境若没有可在 GitHub 上读）
cat experiments/Aurora-demo1/vendor/aurora/examples/qwen3-4b-external-with-draft/{run.sh,send_requests.sh,config.yaml,draft_config.json}
ls experiments/Aurora-demo1/vendor/aurora/aurora/training/
grep -rn 'save_interval\|train_data_path\|callback' experiments/Aurora-demo1/vendor/aurora/aurora/

# SGLang fork
grep -rn 'accept_length\|--log-requests' experiments/Aurora-demo1/vendor/aurora/_sglang/python/sglang/srt/

# demo2 ground truth
cat experiments/draft-demo2/{train.sh,bench_all_ckpts.sh}
cat scripts/train_eagle3.py | head -100
cat benchmarks/bench_eagle3.py | head -100

# 我们的脚本结构
nl -ba experiments/Aurora-demo1/_run_aurora_core.sh
nl -ba experiments/Aurora-demo1/run_aurora_sequential.sh
nl -ba experiments/Aurora-demo1/train_baseline.sh
nl -ba experiments/Aurora-demo1/snapshot_bench_wave.sh
nl -ba experiments/Aurora-demo1/static_refs_bench.sh
nl -ba experiments/Aurora-demo1/preflight.sh

# Python 工具
nl -ba experiments/Aurora-demo1/tools/{build_traffic_segments,parse_sglang_log,stable_id,dump_run_meta,ingest_event_log,aggregate_static_refs}.py
nl -ba experiments/Aurora-demo1/analysis/{sequential_trajectory,forgetting_metrics,alpha_k_per_snapshot}.py
```

如果 `vendor/aurora/` 在 review 环境里没 clone，所有 Aurora 上游文件可以从
`https://github.com/togethercomputer/aurora` 在线读。

## 完成后

- 不要直接 push fix —— 我会 review 你的发现后由我手动 patch。
- 如果发现要先看 Aurora 自己的源码才能确认，告诉我**你看了哪个文件的哪一段**，我去验证。
- 如果一个发现看起来很严重但其实是误报（demo2 已处理 / Aurora 上游已处理），明确说"看
  起来像 P0 但其实 demo2 / Aurora 上游已处理"，附证据。

谢谢。
