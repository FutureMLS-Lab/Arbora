# Codex review prompt — `experiments/Aurora-demo1/`

把整段贴给 codex（或任何会跑代码 + 浏览仓库的 review agent）。

---

## 角色与目标

你是一位资深 ML 工程师 + HPC 运维，正在 review 一个**尚未真正在 8×H200 上跑通**
的小型实验脚手架（仅完成 Phase 0 setup + preflight，Phase 0.5 起的所有作业都还
没启动）。我需要你在我们把 ~20h GPU 时间烧出去**之前**，找出会让实验失败、结果
失真、或浪费 wall-clock 的 bug。

**实验背景一句话**：复现 `togethercomputer/aurora`（arXiv:2602.06932，online
speculator training-serving 闭环）在 Qwen3-4B + EAGLE3 上的两个已知弱点
——cold-start AL 上升慢、online ceiling 是否低于 shuffle-pretrain。三个 4h 的
Aurora online run × 3 个 init draft × math traffic，trainer 通过 mooncake 把
draft 权重 hot-swap 给 sglang serving；snapshot bench wave 离线测每个 iter 的
AL，画 AL vs wall-clock 轨迹。

## 仓库 & 范围

- 仓库：`ryanw0608/SpecForge-1`，分支 `claude/aurora-domain-shift-test-JjgrA`。
- **review 范围**：`experiments/Aurora-demo1/` 全部，**不要**改动其它路径。
  - 设计文档：`README.md`、`EXPERIMENT_PLAN.md`
  - sbatch 脚本：`setup_aurora.sh`、`preflight.sh`、`train_init_drafts.sh`、
    `prepare_initial_drafts.sh`、`static_refs_bench.sh`、`_run_aurora_core.sh`、
    `run_aurora_{unseen,included,oracle}.sh`、`snapshot_bench_wave.sh`
  - python 工具：`tools/{stable_id,dump_run_meta,ingest_event_log,
    aggregate_static_refs}.py`
  - 分析：`analysis/{al_trajectory,al_vs_exposure,cold_start_metrics,
    alpha_k_per_snapshot}.py`
- **不要**修改 SpecForge 主仓的其它代码（`scripts/train_eagle3.py` /
  `benchmarks/bench_eagle3.py` 等）；你可以 *引用* 它们的接口约束，但前提是它们
  已经 demo2 验证过、**默认正确**。

## 上下文常识（避免无的放矢）

- 集群：HMT03，8×H200 单节点（gpuh2001 / gpuh2002，NFS 共享文件系统），SLURM
  调度，account=hmt03，partition=h200。
- conda env：
  - `specforge` —— SpecForge 主仓的训练 / bench env（demo2 已验证可用）
  - `aurora` —— Aurora vendor 自带的 env（Python 3.12 + uv，via
    `tools/build_conda.sh` 流程；setup_aurora.sh 模仿了它）
  - **关键**：`run_aurora_*.sh` 用 aurora env，`train_init_drafts.sh` 与
    `static_refs_bench.sh` 与 `snapshot_bench_wave.sh` 用 specforge env。
- gpuh2002 没有出网 DNS，HF / pip 必须走 OFFLINE；gpuh2001 + login 节点能走
  hf-mirror.com。
- demo2 的 ckpt 因 head count 不兼容（32/8 vs Aurora 20/4）**不能**直接给 Aurora
  当 init draft；必须 Phase 0.5 用 SpecForge 的 `train_eagle3.py` 配 Aurora 的
  `draft_config.json` 重训。
- Aurora 默认 spec config (steps=5, topk=1, draft_tokens=6)，与 demo2 的
  (3,1,4) **完全不可比**；所有静态参考线在 Phase 1 同环境重测。
- 主终点 = AL on `cache/dataset/onlinesd_eval_math.jsonl` @ `(1,5,1,6)`。

## 我特别担心的（请重点查）

1. **端口分配 race**：`_run_aurora_core.sh` 用 `SLURM_JOB_ID % 100 * 10` 偏移
   sglang/callback/mooncake/ray 端口。如果两个并发作业的 JOBID 相差恰好是 100
   的倍数，端口会撞。请评估冲突概率 + 建议更稳的方案（hash？随机？JOBID %
   prime？）。
2. **TORCHINDUCTOR_CACHE_DIR 共享**：多个并发训练作业写同一个
   `./cache/compiled_kernels`，可能互相覆盖编译产物或锁文件冲突。
3. **set -euo pipefail 与 `||` fallback 的相互作用**：
   `static_refs_bench.sh` / `snapshot_bench_wave.sh` 内 `bench_one ... || echo
   FAIL >> failures.log` 形式是否真能容忍单 cell 失败？
4. **`prepare_initial_drafts.sh` 内嵌 python heredoc 的环境变量传递** —— `LINK_ROOT`
   是否真的传进 python 子进程？
5. **`_run_aurora_core.sh` 的 watchdog 子进程是否被 trap 正确清理**？训练正常
   退出后 watchdog 还会不会 leak？
6. **OmegaConf 字段名**：所有 `dataset.train_data_path=...` /
   `decode.speculative_num_steps=5` 等覆盖与 `vendor/aurora/examples/qwen3-4b-
   external-with-draft/config.yaml` 的实际字段是否一致？字段拼错 OmegaConf 是
   silent ignore（不报错），训练会用默认值跑、出错且不知道原因。**请逐字段核对
   `config.yaml`**。
7. **`send_requests.sh` 真实接受的 CLI 参数**：我假设它接受
   `--server-url / --num-workers / --max-tokens / --temperature / --no-shuffle`，
   请去 `vendor/aurora/examples/qwen3-4b-external-with-draft/send_requests.sh`
   核对一下，错了就告诉我正确名字（不要直接改 wrapper —— 我要先看 cat 输出再
   决定）。
8. **bench 输出 schema**：`tools/aggregate_static_refs.py` 与
   `tools/ingest_event_log.py` 都假设 `bench_eagle3.py` 输出形如
   `{"<bench_name>": [{"metrics": [{"accept_length": ...}, ...]}]}`。请去
   `benchmarks/bench_eagle3.py` 找实际写出格式（demo2 跑通的那种），如不同请指
   出怎么改 parser。
9. **Bootstrap CI 的随机数种子**：`cold_start_metrics.py` 里 `default_rng(42)`
   被多次调用且每次重新创建——这意味着 bootstrap 可重复，但所有判据用同一种子
   也会引入相关性。是不是 problem？
10. **`alpha_k_per_snapshot.py` 调 demo2 的 `eval_per_token_accept.py`**：请
    确认 demo2 该脚本接受我用的所有 CLI flag（`--target / --draft / --eval-jsonl
    / --train-domain / --eval-domain / --num-prompts / --max-new-tokens /
    --ttt-length / --seed / --out`），尤其 `--ttt-length 5` 是不是有效。
11. **Aurora 的磁盘 dump 频率**：`config.yaml` 有 `decode.weight_sync_interval=
    50`（mooncake RAM 同步）。我们想要的是磁盘上 `outputs/<run>/iter_*/` 的写
    出频率——这个字段并未明确暴露。请翻一遍 `vendor/aurora/aurora/` 找出真正
    的字段名（可能在 `train_entry.py` 或 `aurora/training/*.py` 里 hardcoded
    或来自另一个 OmegaConf key）。如找到，告诉我字段名 + 推荐值（每 5 min 一个
    snapshot 折算成 step 应该是多少）。
12. **数据 leakage 检查的 robust 性**：`tools/stable_id.py` 用
    `sha1(first_user_turn).hexdigest()[:16]`。多 turn 对话只取第一条 user 是不
    是太弱（可能两条不同样本第一句相同）？是否应改用整段 `conversations`
    json.dumps(sort_keys) 哈希？
13. **`train_init_drafts.sh` 的 SLURM `--time=03:00:00`** 对比预算 1.5h 是不是
    太紧（如果集群 IO 慢、HF 解码慢，可能超时被砍）？
14. **HF_HUB_OFFLINE conditional on gpuh2002**：在
    `_run_aurora_core.sh` / `train_init_drafts.sh` / `static_refs_bench.sh` 各处
    用了 `[[ "$host" == gpuh2002* ]]` 判断；hostname 可能是 `gpuh2002.hmt03` 或
    `gpuh2002` 或别的形式。请验证模式匹配是否覆盖所有 case；如有疑问建议 fallback
    到 `nslookup` 失败检测。
15. **idempotence**：跑到一半失败重跑，是否会破坏已有产物？尤其
    `prepare_initial_drafts.sh` 的 `ln -sfn`，`setup_aurora.sh` 的 git checkout
    detached head，`run_aurora_*.sh` 的 output_dir 已存在情况。

## 请勿浪费时间检查

- 代码风格 / 命名习惯（accept whatever the existing code uses）。
- 类型注解完备性。
- doc string 长度。
- demo2 已经验证过的 SpecForge 主仓代码。

## 输出格式

按严重性分组：

### 🔴 P0 — Will break the run / corrupt results
对每条：文件:行号、问题描述（≤2 句）、建议修复（diff 或 ≤5 行 patch
描述）、为什么严重。

### 🟡 P1 — Wastes time or leaves silent fallbacks
对每条：同上格式，但额外注明 "wall-clock 浪费量级" 或 "失真表现形式"。

### 🟢 P2 — Improvements / nice-to-have
简短描述即可。

### 🤔 Questions back to me
你需要我澄清的设计问题（例如 "Phase 5 oracle 跑 2h 是不是太短" 之类）。

## 一些你可能用得上的命令

```bash
# 拉分支
git fetch origin
git checkout claude/aurora-domain-shift-test-JjgrA

# 看 Aurora vendor（Phase 0 后已 clone 到本地，但 review 时如果 vendor/ 是空的
# 可以直接读 GitHub）
ls experiments/Aurora-demo1/vendor/aurora/examples/qwen3-4b-external-with-draft/
cat experiments/Aurora-demo1/vendor/aurora/examples/qwen3-4b-external-with-draft/config.yaml
cat experiments/Aurora-demo1/vendor/aurora/examples/qwen3-4b-external-with-draft/run.sh

# 看 demo2 的对应脚本（作为 SpecForge 主仓的 ground truth）
cat experiments/draft-demo2/bench_all_ckpts.sh
cat scripts/train_eagle3.py     # 训练入口的 CLI 接口
cat benchmarks/bench_eagle3.py  # bench 输出 schema
```

如果 `vendor/aurora/` 在 review 环境里没 clone，所有 Aurora 文件可以从
`https://github.com/togethercomputer/aurora` 在线读。

## 完成后

- 不要直接 push fix —— 我会 review 你的发现后由我手动 patch。
- 如果某个发现需要去看 Aurora 自己的源码才能确认，告诉我**你看了哪个文件的哪一
  段**，我去验证。
- 如果你发现一个看起来很严重但其实是误报的（例如 demo2 已经处理过的边界
  case），也请明确说"看起来像 P0 但其实 demo2 已处理"，附证据。

谢谢。
