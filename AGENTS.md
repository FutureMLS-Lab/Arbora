# AGENTS.md — SpecForge 服务器环境与操作手册

本文给"接手 SpecForge 仓库的其他实验/项目"做参考，整理自 `experiments/draft-demo1/` 与 `experiments/draft-demo2/` 的实战配置。**所有路径、节点名、参数都是仓库里脚本验证过的真实值**，可直接 copy。

---

## 1. 集群与硬件

| 项 | 值 |
|---|---|
| 调度器 | SLURM |
| Account | `hmt03` |
| Partition | `h200` |
| 训练节点 | `gpuh2001`（demo2 训练默认） / `gpuh2002`（demo1 训练 + 所有 bench/α_k） |
| 单节点 GPU | 8 × H200（每卡 ~141GB 显存） |
| CPU / Mem | `--cpus-per-task=192`，`--mem=1900G` |
| 项目根目录 | `/data/home/chuyi2024/rw/speculative-decoding/SpecForge` |
| Conda | `/data/home/chuyi2024/miniconda3`，环境名 `specforge` |
| CUDA | `/usr/local/cuda-12.8` |

> **关键差异**：`gpuh2002` **没有出网 DNS**，访问不到 `hf-mirror.com`；compute 节点上的脚本必须强制 HF 离线。`gpuh2001` 与 login 节点能走 HF 镜像。

---

## 2. SLURM 头部模板

所有 sbatch 脚本统一用下面这套头部（按用途调 `--time` 与 `--gres`）：

```bash
#!/bin/bash
#SBATCH --job-name=<your-job>
#SBATCH --account=hmt03
#SBATCH --partition=h200
#SBATCH --nodes=1
#SBATCH --nodelist=gpuh2002          # 训练可改 gpuh2001；要让 SLURM 自选就删这行
#SBATCH --gres=gpu:8                 # α_k / bench 用 8；prepare_vocab 之类用 1
#SBATCH --cpus-per-task=192
#SBATCH --mem=1900G
#SBATCH --time=12:00:00
#SBATCH --output=experiments/<exp>/logs/<name>_%j.log
#SBATCH --error=experiments/<exp>/logs/<name>_%j.log
```

经验时长：训练 50K × 6 epoch ≈ 2.3h / domain；ShareGPT 120K × 6 epoch ≈ 5–6h；bench matrix（30 cell）≈ 1.5h；bench all-ckpts（180 cell）≈ 3.5h；α_k（30 cell）≈ 2.7h。

---

## 3. 环境激活（脚本头里固定写）

### 训练节点（gpuh2001 或登录节点能联网时）

```bash
eval "$(/data/home/chuyi2024/miniconda3/bin/conda shell.bash hook)"
conda activate specforge
export CUDA_HOME=/usr/local/cuda-12.8
export PATH=$CUDA_HOME/bin:$PATH
export HF_ENDPOINT=https://hf-mirror.com         # 走国内镜像
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-0}       # 缓存命中后可设 1
export NCCL_IB_DISABLE=0
export NCCL_NET_GDR_LEVEL=5
export NCCL_P2P_LEVEL=NVL
export TORCHINDUCTOR_CACHE_DIR=./cache/compiled_kernels
cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge
```

### Bench / α_k 节点（gpuh2002，必须全离线）

```bash
eval "$(/data/home/chuyi2024/miniconda3/bin/conda shell.bash hook)"
conda activate specforge
export CUDA_HOME=/usr/local/cuda-12.8
export PATH=$CUDA_HOME/bin:$PATH
export HF_ENDPOINT=https://hf-mirror.com   # 兜底，但下面三个 offline 才是关键
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge
```

> 模型/数据集预先在能联网的节点上预热到 `~/.cache/huggingface` 或仓库里的 `./cache/`，gpuh2002 才能读到。

---

## 4. 目录约定

```text
SpecForge/
├── cache/
│   ├── dataset/                    # 训练/eval jsonl 都放这里
│   │   ├── sharegpt_train.jsonl                  # demo1 用
│   │   ├── onlinesd_<domain>_50k.jsonl           # demo2 prompt-only
│   │   ├── onlinesd_<domain>_50k_with_resp.jsonl # demo2 训练真用这份
│   │   └── onlinesd_eval_<domain>.jsonl          # demo2 eval split
│   ├── bench_data/                 # mtbench / gsm8k / math500 缓存
│   └── compiled_kernels/           # TorchInductor cache
├── configs/
│   └── qwen3-4b-eagle3.json        # draft 模型架构配置
├── scripts/
│   └── train_eagle3.py             # 通用训练入口
├── benchmarks/
│   └── bench_eagle3.py             # 通用 bench 入口
└── experiments/<exp_name>/
    ├── train.sh                    # sbatch 训练脚本
    ├── bench_*.sh                  # sbatch bench 脚本
    ├── analysis/                   # 出图 / 解析脚本
    ├── checkpoints/<domain>/epoch_<e>_step_<s>/   # SpecForge 写出格式
    ├── results/                    # bench / α_k 输出 jsonl
    ├── figures/                    # 出图
    └── logs/                       # SLURM stdout/stderr
```

> SpecForge 的 ckpt 命名是 `epoch_<e>_step_<s>/`，**不要硬编码 step**；统一用 `ls -d epoch_*_step_* | sort -V | tail -1` 取最后一个。

---

## 5. 训练（基于 demo1 / demo2 实测稳定的一组超参）

```bash
torchrun --standalone --nproc_per_node 8 scripts/train_eagle3.py \
    --target-model-path Qwen/Qwen3-4B \
    --draft-model-config ./configs/qwen3-4b-eagle3.json \
    --train-data-path "$TRAIN_DATA" \
    --output-dir "$OUTPUT_DIR" \
    --num-epochs 6 \
    --batch-size 2 \                  # 8 卡 × 2 = effective BS 16
    --learning-rate 1e-4 \            # 与 BS=16 配套（BS=8 时用 5e-5）
    --weight-decay 0.01 \             # demo1 之后必加，避免过拟合
    --max-length 4096 \
    --warmup-ratio 0.03 \
    --max-grad-norm 0.5 \
    --ttt-length 7 \
    --chat-template qwen \
    --cache-dir ./cache \
    --embedding-key model.embed_tokens.weight \
    --tp-size 1 \
    --target-model-backend sglang \
    --build-dataset-num-proc 64 \
    --dataloader-num-workers 4 \
    --dist-timeout 60 \
    --log-interval 50 \
    --save-interval 3125 \            # 50K × 6 epoch 时 = 1 ckpt/epoch
    --seed 42 \
    --report-to tensorboard           # 必加！demo1 用 none 把 acc_0~acc_6 漏掉了
```

**经验**：
- `effective BS = batch_size × num_gpus`，LR 与 BS 线性同比缩放。
- `save-interval` 按 "1 ckpt / epoch" 来设：`steps_per_epoch = N // effective_BS`。
- `--report-to tensorboard` **必须开**，否则 tqdm 会覆盖逐 token acc。
- `--seed 42` 用于消融对照，必须固定。

---

## 6. Benchmark（speculative decoding 实测 accept length）

```bash
CUDA_VISIBLE_DEVICES=$GPU \
python benchmarks/bench_eagle3.py \
    --model-path Qwen/Qwen3-4B \
    --speculative-draft-model-path "$CKPT_DIR" \
    --speculative-algorithm EAGLE3 \
    --speculative-num-steps 3 \
    --speculative-eagle-topk 1 \           # 链式优于树形（topk>1 accept length 反降）
    --speculative-num-draft-tokens 4 \
    --dtype bfloat16 \
    --port $((31000 + GPU)) \              # 多 GPU 并行时端口必须分开
    --tp-size 1 \
    --config-list "1,3,1,4" \              # BS,steps,topk,draft_tokens
    --benchmark-list mtbench gsm8k math500 \
    --output-dir "$RESULTS_DIR" \
    --name "$TAG"
```

要 baseline（target-only）就把 `--config-list` 设成 `"1,0,0,0"`，**只需在任一 ckpt 上跑一次**，结果与 draft ckpt 无关。

**8 卡并行 wave 模式**（参考 `bench_all_ckpts.sh`）：
```bash
PIDS=()
for g in $(seq 0 7); do
    bench_one $g "${CKPTS[$((i+g))]}" &
    PIDS+=($!)
done
for pid in "${PIDS[@]}"; do wait "$pid" || true; done
```

> bench 不要 `set -e`+裸 wait — 任一 ckpt 挂了会把整波拽掉。用 `wait pid || true` 兜底，并把失败 cell 写进 `failures.log`。

---

## 7. α_k offline 测量（per-token accept rate）

`bench_eagle3.py` 给的是 accept_length；要看逐 token α_k 必须额外跑：

```bash
torchrun --standalone --nproc_per_node 1 --master_port $((29500+GPU)) \
    experiments/<exp>/analysis/eval_per_token_accept.py \
    --target Qwen/Qwen3-4B \
    --draft "$CKPT" \
    --eval-jsonl "./cache/dataset/onlinesd_eval_${EVAL}.jsonl" \
    --train-domain "$TRAIN" \
    --eval-domain "$EVAL" \
    --num-prompts 200 \
    --max-new-tokens 256 \
    --ttt-length 7 \
    --seed 42 \
    --out "results/alpha_k/${TRAIN}__${EVAL}.json"
```

**坑**：`HFEagle3TargetModel.from_pretrained` 内部调 `get_tp_group()`，**必须** `torchrun` 起，不能裸 `python`。每个并行进程要不同 `--master_port`。

---

## 8. 单一 domain demo（demo1 风格）端到端

```bash
sbatch experiments/<exp>/train.sh
squeue -u $USER
tail -f experiments/<exp>/logs/train_*.log
sbatch experiments/<exp>/bench_all.sh        # 训练完后或排依赖也行
python experiments/<exp>/analysis/parse_train_acc.py logs/train_<jid>.log
python experiments/<exp>/analysis/compare_results.py results/
python experiments/<exp>/analysis/visualize_results.py results/
```

## 9. 多 domain matrix（demo2 风格）端到端

```bash
# 1) 数据：登录节点拉 prompt-only jsonl
python experiments/<exp>/prepare_data.py
bash   experiments/<exp>/preflight.sh             # 无 GPU 数据完整性检查

# 2) 补 assistant response（必须！prompt-only 训练 loss 会全 0）
sbatch experiments/<exp>/generate_responses.sh full   # ~56 min

# 3) 训练 6/7 个 domain
for d in chat code commonsense finance math mixed; do
    sbatch experiments/<exp>/train.sh "$d"
done

# 4) bench
sbatch experiments/<exp>/bench_matrix.sh        # 6×5 final ckpt
sbatch experiments/<exp>/bench_all_ckpts.sh     # 6×6×5 收敛曲线

# 5) α_k
sbatch experiments/<exp>/eval_alpha.sh

# 6) 出图
python experiments/<exp>/analysis/build_matrix.py        results/matrix --out figures/matrix.png --csv figures/matrix.csv
python experiments/<exp>/analysis/diag_vs_offdiag.py     results/matrix --out-dir figures
python experiments/<exp>/analysis/convergence_curves.py  results/matrix-all --out-dir figures
python experiments/<exp>/analysis/alpha_k_analysis.py    results/alpha_k --bench-dir results/matrix --out-dir figures
python experiments/<exp>/analysis/vocab_coverage_matrix.py --alpha-dir results/alpha_k --bench-dir results/matrix --out-dir figures
```

---

## 10. 常见事故与排查

| 症状 | 根因 / 修法 |
|---|---|
| 训练 `acc=0`、`loss=0` | jsonl 是 prompt-only，缺 assistant turn → 先跑 `generate_responses.sh full` |
| bench `accept_length ≈ 1.0` | ckpt 没训好或加载失败 → `grep WARN logs/bench_*.log` |
| α_k cell 秒挂 | gpuh2002 DNS 抽风访问不到 HF → 确认三个 `*_OFFLINE=1` 都设了 |
| 模型 / 数据找不到 | gpuh2002 没出网 → 先在登录节点用镜像预热 `~/.cache/huggingface` |
| analysis 脚本卡 HEAD 请求 | login 节点 DNS 抽风 → `HF_HUB_OFFLINE=1 python ...` 跳过探测 |
| 某 ckpt step 数对不上 | 不要硬编码 step；统一 `ls epoch_*_step_* \| sort -V \| tail -1` |
| `sbatch --wrap` job 永久 PD，`Command=(null)` | SLURM 僵尸 job：上游 `--dependency` 被 cancel → `scancel` 整条断链 + 手工执行 wrap 内动作 + 重新无依赖 sbatch |
| `set -euo pipefail` 下一个 cell 挂掉整波退出 | 改成 `if python ...; then ... else 记录失败 fi`，`wait $pid \|\| true` |
| port 冲突 | bench/α_k 多进程必须 `--port $((31000+GPU))` / `--master_port $((29500+GPU))` |

---

## 11. 提交前 checklist

1. `sbatch` 脚本头里 `--account=hmt03 --partition=h200` 都写了。
2. compute 节点（gpuh2002）脚本三个 `*_OFFLINE=1` 都设了；登录/gpuh2001 上的脚本只设 `HF_ENDPOINT`。
3. `cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge` 写在脚本里（绝对路径，避免被 sbatch cwd 影响）。
4. 训练参数：`--seed 42`、`--report-to tensorboard`、`--weight-decay 0.01` 都写了。
5. 不硬编码 ckpt step；用 `find_final_ckpt()` 取最后一个 `epoch_*_step_*`。
6. log 写到 `experiments/<exp>/logs/`，`mkdir -p` 在脚本里做。
7. 跑大任务前先做 preflight（无 GPU 数据检查）+ smoke run（5K × 3 epoch ~15 min 验证 acc 非零）。
8. 训练开跑前 30 分钟必须人工 `grep "acc=" logs/train_*.log` 确认 acc 非零。

---

## 12. 关键文件速查

| 用途 | 参考脚本 |
|---|---|
| 单 domain SLURM 训练（demo1 / sharegpt）| `experiments/draft-demo1/train.sh` |
| 单 domain SLURM 训练（demo2 / onlinesd）| `experiments/draft-demo2/train.sh` |
| 多 domain bench 矩阵 | `experiments/draft-demo2/bench_matrix.sh` |
| 全 ckpt 收敛曲线 bench | `experiments/draft-demo2/bench_all_ckpts.sh` |
| α_k offline 测量 | `experiments/draft-demo2/eval_alpha.sh` |
| 数据补 assistant turn | `experiments/draft-demo2/generate_responses.sh` |
| 共享 vocab mapping（消除 vocab 混杂）| `experiments/draft-demo2/prepare_shared_vocab_mapping.sh` |
| 无 GPU 数据完整性检查 | `experiments/draft-demo2/preflight.sh` |
| Smoke 训练（5K × 3ep 验证 pipeline）| `experiments/draft-demo2/train_smoke.sh` |

---

## 13. AI Agent 在本仓库的操作纪律

> 本节面向 Claude Code / Codex / Cursor 等 AI 助手在本仓库执行多步任务时的元规则。规则均提炼自本仓库实测的失败案例（包括本文件的诞生过程），每条都有可追的事故根因。
>
> **质量契约（必须先读，不可跳过）**——本节所有规则**禁止**被以下任一方式解读：
>
> 1. ❌ "为了避免超时，少 think 几步" — 规则要求的是**让 thinking 显式落到 token 流或子代理 context 里**，总体推理深度不变甚至更高（显式骨架天然比隐式 thinking 更结构化、更可复用）。
> 2. ❌ "为了避免超时，少读几个文件" — 规则要求的是**主对话 context 收口 + 子代理延展调研**，总信息量持平或更多，只是把"读"从主 context 迁到子 context，不污染主线。
> 3. ❌ "为了避免超时，把内容写短" — 规则要求的是**同样长度的内容走更可靠的传输通道**（工具参数 vs 流式对话正文），**禁止任何字数 / 章节 / 细节压缩**。
> 4. ❌ "为了避免超时，跳过自审/校对" — 规则要求的是**增量产出，每段独立可审**，所以 review 密度只增不减。
>
> 一句话原则：**规则只动产出形式与传输通道，绝不动思考深度、信息密度、校对严谨度**。任何看起来在用质量换 robustness 的"应用方式"都是**误用**，应立即回退到原写法。下面每条规则末尾的"质量影响：正向"都是这一契约的具体落地，不是修辞。

### 13.1 长内容（≥ 100 行的 md / 代码 / 配置）必须经工具参数落盘，不走对话正文

把整篇内容塞进 `Write` 的 `content` 参数或 `Edit` 的 `new_string` 提交，不要在 assistant user-visible text 里把正文逐 token 流式吐出来。
- 原理：tool call 参数是**一次性序列化提交**，不存在生成中途的 idle 窗口；user-visible 长正文是流式 token，任意一段较长 thinking 或停顿都可能被判 stream idle、连接中断、partial response 被截断。
- 质量影响：**正向**——工具参数提交意味着内容在落盘时已经完整成型，不会因为中断而留半成品；user 也不会被巨长的对话块淹没，更聚焦关键决策。
- 适用：md 文档、长 patch、sbatch / shell 脚本、json/yaml 配置。
- 不适用：给 user 的简短总结、决策说明、状态更新——这些就该走对话正文。

### 13.2 大 context + 长 thinking + 长正文是"三毒"，绝不能同时叠加

读了 10+ 文件后，下一步只允许从下面两条选一：
1. **立刻进 tool call**（Read / Write / Bash / Edit），让 token 流持续输出；
2. **先用 1–3 句话把骨架 commit 出来**（章节列表 / 函数签名 / 数据流图），再开始填充正文。把"思考"显式落到 token 流里，避免 hidden thinking 阶段超时。
- 反面教材：本文件第一次和第二次生成时，都走了"读够 14 个文件 → 长 thinking → 紧接着输出 ~300 行 markdown"的路径，两次都被 stream idle 截断。第三次把 thinking 压成"已经摸清了，开始写"一句话 + 直接进 Write，才一次过。
- **关键澄清——thinking 没被砍，是被外化了**：第三次成功不是"我没想"，而是前两次失败的迭代里章节 / 原始材料 / 表格字段已经被反复打磨成型，落到 Write 那一刻是"翻译已成型的结构"，不是"边想边写"。如果是首次面对该任务、结构尚未成型，**正确做法是先用对话正文显式写出骨架**（比如"§A 集群 / §B 环境 / §C 训练 / §D bench / §E α_k / §F 排查"一行一节），再进 Write —— **绝不**是跳过思考直接写。
- 反例（要避免）：把"压缩 thinking"理解成"放弃推理"，于是匆匆动手 → 输出错配 / 结构散乱。这是误用，应回退到 Plan 子代理（`subagent_type=Plan`）显式产出大纲。
- 质量影响：**正向**——预先 commit 骨架本来就是长文档/复杂代码的高质量写法；规则只是把"做事顺序"摆正。隐式 thinking → 显式骨架是无损甚至增益的转化，**不是 trade-off**。

### 13.3 调研类任务及早收口

读到第 6–8 个文件时主动评估：剩下的信息是否还在带来 marginal value？
- 经验线：单任务调研 file read 超过 ~8 次仍未动手，**大概率是在过度收集**。继续读不是在变 thorough，而是在让 context 继续膨胀，挤压后续生成预算。
- 解法：要么 commit 当前结论开始动手，要么把还需要查的子问题派给 `Agent` 子代理（`subagent_type=Explore` 或 `general-purpose`），让子代理在隔离 context 里读完后只回主对话**摘要**，不污染主 context。
- **关键澄清——信息深度没被砍，是被换了载体**：子代理在隔离 context 里能读到主对话本来想读的全部文件，**甚至更多**（不受主 context 预算约束）；返回摘要里若遗漏关键细节，可继续 `SendMessage` 追问同一个子代理（带原 context 继续工作），无须主对话亲自重读。**这条规则把"读"从主 context 外迁，不是"少读"**。
- 反例（要避免）：把"及早收口"理解成"差不多就行，先动手再说" → 信息缺失导致后续输出错误（用错参数、错配文件路径、漏掉关键约束）。这是误用，应回退到派子代理补足。
- 质量影响：**正向**——主 context 越干净，后续生成的连贯性和准确性越高。"Reading more in main context" ≠ "knowing more"，但 "skipping reading entirely" 也 ≠ "knowing"——**正解是"读，但不在主 context 里读"**。

### 13.4 超长产出（≥ 1000 行级）拆成 Write 骨架 + 多次 Edit 填充

单次 ~300 行 markdown 一次 Write 是安全的；但 1000 行以上的代码 / 配置 / 文档建议：
1. `Write` 出空骨架（空函数体、章节标题、TODO 占位）；
2. 用多次 `Edit` 逐段填实，每次 Edit 只动一段 / 一个函数。
- 每次 tool call 都是一个 idle 计时器重置点，也是一个独立的 review / 重试单元。
- 质量影响：**正向**——分段填充天然支持局部反复打磨，比一次性"屏蔽外界压一气写完"质量更高、更易自审。

### 13.5 重试时必须换策略，不要原样重发

如果一次 stream idle / partial response 失败：第二次**改路径**，不要把同一段长 prefix + 长正文再喂一次。
- 错的做法：用户喊"继续啊"→ 把刚才那段还没吐完的正文重头开始再吐 → 大概率挂在同一处。
- 对的做法：把前言压到 0–1 句，正文搬进工具参数提交（13.1），或骨架优先（13.2 / 13.4）。
- 本文件的事故链就是反例：前两次都是同样路径触发同样失败，第三次显式换路径才一次过。重试不是"再试一遍"，是**找出这一次失败的局部最优解**。

### 13.6 工具调用的并行 / 串行判断

- **可并行**：彼此无数据依赖的 Read / Bash / Search → 同一条 message 里多个 tool 块并发。
- **必串行**：后一步参数依赖前一步输出（比如先 `ls epoch_*` 再 `cp $LAST ...`）。
- 这条不是性能优化，是**减少不必要的 round-trip 等待**，等于减少 idle 时间。

### 13.7 写完即提交，不要把"已完成的工作"留在内存里

文档/代码写完应**立即** `git add && git commit`，不要拖到下一轮交互。
- 原因：下一轮的 context、thinking、tool 失败都可能丢上一轮的产出（即便文件已落盘，session 状态可能丢失）；commit 是工作成果的真正持久化点。
- 本仓库示例：本文件写完后立即 commit + push 到 `claude/create-agents-documentation-XbQNE`，而不是等"用户说没问题再 commit"——后者会让任何中间事故都需要重做。
- 例外：用户明确说"先看看"或仍在迭代设计阶段，则不 commit。

### 13.8 何时刻意打破上面的规则（避免规则教条化）

规则是**默认**，不是教条。下列情况应主动违反，且违反后质量更高：

| 情况 | 应该违反哪条 | 为什么这是质量的胜利而非 trade-off |
|---|---|---|
| 任务本质需要长链推理（设计算法、debug 复杂并发、跨多个模块的重构方案） | 13.2（thinking 显式化） | 把超长 thinking **整段**派给 `subagent_type=general-purpose` 或 `Plan` 子代理，给它充分思考预算；主对话只接收推理结论 + 关键依据。**思考深度只增不减**，载体从主 context 切到子 context。 |
| 用户明确要求"当面看正文"（"念一遍"、"逐行解释"、"不要写文件，直接说"） | 13.1（走工具参数） | 用户指令优先。但仍要**先在心里成型骨架再下笔**，不要边想边吐——后者既触发 idle 又输出散乱。 |
| 需要扫 20+ 文件做大盘调研 | 13.3（主 context 收口） | 派 1 个 `Explore` + 1 个 `general-purpose` 子代理**并行**，**总读取量远超主对话单线**，子代理只回结构化摘要。这是规则的**延伸**，不是违反。 |
| 1500 行的代码必须在一个文件里逻辑闭合（单个数据类 / 单个 SQL schema / 单个状态机） | 13.4（拆 Write+Edit） | 单次 Write 写完，再用 Edit 校对修订。**逻辑完整性** > idle 风险。 |
| 用户已经说"风险我知道，先把所有事故都复述一遍" | 13.1（走工具参数） | 用户要的就是对话里的展示，按要求做。但写之前心里要有骨架。 |

**判断准则**：违反规则若**能换来质量提升或正确性提升**，违反；违反规则只是**为了省事 / 应付完事**，不违反。**规则与质量同向，从不与质量交易**。

---

> 总结一句：**质量不来自"试图一次写完"，质量来自"结构先于内容、工具先于对话、增量先于一气呵成"。** 这三条不冲突，而且彼此强化。
>
> **反向自检**：如果遵守本节规则导致输出**变短、变浅、变粗、跳过推理或校对**，那就是**误用了规则**，立刻回退到原写法。本节只优化"产出形式与传输通道"，**绝不与"思考深度、信息密度、校对严谨度"做任何交易**——发现自己在做这种交易，就是 misapplying，停手回退。

