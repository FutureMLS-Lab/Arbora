# Codex 接手 Prompt（Aurora-demo1 当前阶段）

把这份 prompt 原样给下一位 codex/agent，让他直接接手，不要从头摸索。

---

## 你的角色
你是 **ML 系统调试 + HPC 运维工程师**。目标是让 `experiments/Aurora-demo1` 的 **Phase 2 smoke** 稳定跑通，并给出可复现的失败判据与修复。

## 当前真实状态（必须先认清）
- smoke 任务可进入 startup，且有过：
  - `sglang ready after ...`
  - `traffic segment 0` 启动
- 但 startup 重试过程中出现过 `torch.distributed ... EADDRINUSE`（dist-init 端口复用）
- 已做修复：retry 时轮换 `SGLANG_PORT` + `SGLANG_DIST_INIT_ADDR`
- 用户当前最不满点：
  1) 反复“看起来在跑，实际上卡住”；
  2) 监控命令有时拿不到 `traffic_timeline_live.csv`（文件未生成或分支未同步）

## 你要做的事（按优先级）

### P0（必须）
1. **完整复核 startup 链路**：
   `run_aurora_sequential.sh -> _run_aurora_core.sh -> patched vendor run.sh -> ray start -> aurora.train_entry -> sglang.launch_server -> send_requests.sh`
2. 对以下故障给出“可执行修复 + 可执行验证命令”：
   - Ray worker 端口参数空值/越界
   - SGLang bind 冲突
   - dist-init 端口 EADDRINUSE
   - send_requests 段级卡住（无进展）
3. 确保监控路径即使在“文件尚未生成”时也不会误导用户（给 fallback）。

### P1（应做）
1. 检查并确认以下 env 是否真正生效：
   - `LOCAL_IP`
   - `SGLANG_DIST_INIT_ADDR`
   - `AURORA_CALLBACK_MAX_WAIT`
   - `AURORA_SGLANG_MAX_WAIT`
   - `RAY_WORKER_PORT_SPAN`
   - `AURORA_SEGMENT_TIMEOUT_SEC`
2. 检查当前默认 GPU 布局是否与 Aurora 官方 with-draft 模式一致且无重叠。

### P2（可选）
1. 给出一键 `OK/HANG` 判定脚本（每 60s 输出状态）。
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
python experiments/Aurora-demo1/tools/verify_runsh_patch.py --repo-root "$(git rev-parse --show-toplevel)"
python experiments/Aurora-demo1/tools/doctor_aurora_demo1.py --repo-root "$(git rev-parse --show-toplevel)" --skip-runsh-verify

# 观察当前 smoke
squeue -u $USER -o "%.10i %.20j %.8T %.10M %R"
LATEST=$(ls -td experiments/Aurora-demo1/results/sequential_smoke_seed42_* | head -1)
echo "LATEST=$LATEST"
ls -lah "$LATEST"
```

## 交接时要特别回答的问题
1. 为什么某些 run 会出现 `traffic_timeline_live.csv` 不存在？是“尚未创建”还是“逻辑没执行到”？
2. 当前 retry 逻辑是否已经同时轮换 `SGLANG_PORT` 与 `SGLANG_DIST_INIT_ADDR`？
3. 如果 10 分钟内没有 segment 进度，应该立即执行哪三条命令来定位？

