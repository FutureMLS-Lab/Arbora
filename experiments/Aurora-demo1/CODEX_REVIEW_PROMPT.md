# Codex 接手 Prompt（Aurora-demo1 当前阶段）

把这份 prompt 原样给下一位 codex/agent，让他直接接手，不要从头摸索。

---

## 你的角色
你是 **ML 系统调试 + HPC 运维工程师**。目标是让 `experiments/Aurora-demo1` 的
**Phase 2 smoke** 稳定跑通，并给出可复现的失败判据与修复。

## 当前真实状态（必须先认清）

最近一次失败 job：**81434**（callback `/health` 在 600s 内没起来）。
当前已完成的修复 + 工具：

- ✅ `AURORA_CALLBACK_MAX_WAIT` / `AURORA_SGLANG_MAX_WAIT` 可配置
  （默认 1800s/900s；推荐提交时显式 `2400/2400`）。
- ✅ `_run_aurora_core.sh::run_aurora_core` 在函数第一步就建立
  `traffic_timeline_live.csv`，并在每个里程碑写一行
  （`startup_begin → sanity_done → ports_allocated → patch_done →
  trainer_launched → callback_ready → scratch_draft_ready → sglang_ready →
  traffic_loop_begin → segment_X_start/done → draining → run_done/fatal`）。
- ✅ Sglang wait loop 内每 60s 写一行 `heartbeat`（含 `training_alive` /
  `callback` 两个 health 探测最新值），stderr 也同步打印一行。
- ✅ `TORCHINDUCTOR_CACHE_DIR` 改成 per-`(mode,host)` 共享缓存
  （路径：`cache/compiled_kernels/aurora_<mode>_<host>`），不再每次 smoke 都
  冷编译 Qwen3-4B 图，预期 startup 时间显著下降。
- ✅ Retry 同时轮换 `SGLANG_PORT` 与 `SGLANG_DIST_INIT_ADDR`，避免
  `torch.distributed ... EADDRINUSE`。
- ✅ `tools/monitor_aurora_run.py`：一行式状态读取
  `traffic_timeline_live.csv`，含"≥10min 无事件 = 疑似挂起"判定。

## 你要做的事（按优先级）

### P0（必须）

1. **复核 startup 链路在新观测性下还有没有死角**：
   `run_aurora_sequential.sh -> _run_aurora_core.sh -> patched vendor run.sh
   -> ray start -> aurora.train_entry -> sglang.launch_server -> send_requests.sh`
   - 关键：每段路径里**至少**应出现一行 `traffic_timeline_live.csv` 行；
     如果某条路径无对应 phase row 而又会卡住，就是新死角，需要补一行 `_emit_live_phase`。
2. 对以下故障给出"可执行修复 + 可执行验证命令"：
   - Ray worker 端口参数空值/越界（已在 `_run_aurora_core.sh` 做 fail-fast，
     仍要复核 `RAY_WORKER_PORT_SPAN` 边界 case）
   - SGLang bind 冲突（已在 startup loop 探测 `address already in use` 然后
     轮换端口重试，复核 retry 上限语义）
   - dist-init 端口 EADDRINUSE（已轮换）
   - send_requests 段级卡住（已加 `AURORA_SEGMENT_TIMEOUT_SEC` 超时保护）
3. 监控路径在"文件尚未生成"时不再误导用户：现在 `traffic_timeline_live.csv`
   一进函数体就建立。如果还是不存在，**真正的根因**是 wrapper 还没进入
   `run_aurora_core`（例如 conda activate / sanity check 失败）。这种情况下
   `monitor_aurora_run.py` 会明确报"文件不存在 — 看 SLURM stdout"。

### P1（应做）

1. 检查并确认以下 env 是否真正生效：
   - `LOCAL_IP`（应通过 `_pick_node_ip` 选 `172.16.*` / `192.168.*`，避免 docker bridge）
   - `SGLANG_DIST_INIT_ADDR`（独立端口，不复用 `SGLANG_PORT`）
   - `AURORA_CALLBACK_MAX_WAIT` / `AURORA_SGLANG_MAX_WAIT`（patched run.sh
     里 `MAX_WAIT="${AURORA_*_MAX_WAIT:-...}"` 必须命中）
   - `RAY_WORKER_PORT_SPAN`（worker port range 必须 `<=65535` 且与
     SGLang/callback/Ray head 不冲突）
   - `AURORA_SEGMENT_TIMEOUT_SEC`（默认 1800s）
2. 确认默认 GPU 布局：`SGLANG_GPUS=2,SGLANG_TP_SIZE=1`，trainer 用 GPU 0,1，
   sglang 用 GPU 2（对齐 Aurora 官方 with-draft example）。
3. 跨 job inductor 共享缓存（`cache/compiled_kernels/aurora_<mode>_<host>`）
   是否在重提时真正命中？验证方法：第二次 smoke 的 `trainer_launched →
   callback_ready` 时间应 <50% 第一次。

### P2（可选）

1. 给出"OK/HANG"一行判定：用户已可直接 `python tools/monitor_aurora_run.py
   --mode smoke`；可以给 watchdog 加一个 `--alert-after 600s` 让它在持续无
   事件 10 分钟时自动 stderr 打印失败模板。
2. 优化日志可读性（只在关键节点打印，减少噪音）。

---

## 输出要求（必须遵守）
按这四段输出：
- 🔴 P0
- 🟡 P1
- 🟢 P2
- ▶ 下一步命令（可直接复制）

每个结论都要带文件:行号证据，格式：
- `experiments/Aurora-demo1/_run_aurora_core.sh:Lx-Ly`
- `experiments/Aurora-demo1/README.md:Lx-Ly`

## 范围约束
- 只动 `experiments/Aurora-demo1/`（wrapper、README、tools、analysis）
- 优先修 wrapper，不直接改 vendor 源码
- 不要改 demo2 主流程

## 建议先跑的命令
```bash
cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge

# 1) 静态健康
python experiments/Aurora-demo1/tools/verify_runsh_patch.py \
    --repo-root "$(git rev-parse --show-toplevel)"
python experiments/Aurora-demo1/tools/doctor_aurora_demo1.py \
    --repo-root "$(git rev-parse --show-toplevel)" --skip-runsh-verify

# 2) 提交 smoke（用新观测性 + 拉长 wait + 共享 inductor cache）
sbatch --export=ALL,AURORA_CALLBACK_MAX_WAIT=2400,AURORA_SGLANG_MAX_WAIT=2400,RAY_WORKER_PORT_SPAN=4000,AURORA_SGLANG_START_RETRIES=3,SGLANG_GPUS=2,SGLANG_TP_SIZE=1 \
    --cpus-per-task=72 --mem=1200G \
    experiments/Aurora-demo1/run_aurora_sequential.sh smoke 42

# 3) 启动后立刻打开阶段监控
python experiments/Aurora-demo1/tools/monitor_aurora_run.py --mode smoke --watch 30
```

## 交接时的三个核心问题（已在当前 commit 给出答案）

1. **为什么某些 run 会出现 `traffic_timeline_live.csv` 不存在？**
   - 旧版：该文件在 sglang ready **之后**才建立 → 任何 startup 阶段失败都
     看不到。
   - 当前：`_run_aurora_core.sh::run_aurora_core` 在创建 `out_dir/results_dir`
     的下一步立刻建立此文件并写 `startup_begin` 行；只要 wrapper 进入函数
     体，监控就有内容。如果它真的不存在，说明 wrapper 卡在 conda activate
     或前置 sanity，看 SLURM stdout。

2. **当前 retry 是否同时轮换 `SGLANG_PORT` 与 `SGLANG_DIST_INIT_ADDR`？**
   - 是。见 `_run_aurora_core.sh` startup loop 里 bind_conflict 分支：先
     `_pick_free_port` 一个新 SGLang 端口，再 `_pick_free_port` 一个新
     dist-init 端口（host 部分保留 `SGLANG_DIST_INIT_HOST`）。retry 上限由
     `AURORA_SGLANG_START_RETRIES`（默认 3）控制。

3. **如果 10 分钟内没有 segment 进展，立即执行哪三条命令来定位？**
   ```bash
   # 1) 一行式 phase + HANG? 判定
   python experiments/Aurora-demo1/tools/monitor_aurora_run.py --mode smoke

   # 2) 主日志末尾（trainer/Ray/mooncake 报错）
   tail -n 200 experiments/Aurora-demo1/logs/aurora_sequential_<jid>.log

   # 3) SGLang 日志末尾（bind/cuda/weight load）
   tail -n 200 "$(cat experiments/Aurora-demo1/results/sequential_smoke_seed42_*/sglang_log_path.txt | tail -1)"
   ```
