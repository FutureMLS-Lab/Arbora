# demo2 组会汇报完整稿（扩充版，含师兄问题先答）

> 适用场景：你在组会上需要“先给结论，再能扛住追问”。这份稿子按“结论→证据→机制→工程细节→风险边界”组织。

---

## 0) 先回答师兄问题（开场先说）

### 0.1 标准回答（20 秒）
- 非 math 四个评估域整体基本不变（`|Δ| < 0.07`，可视为波动范围）。
- 真正下降发生在 **math**：`mixed(math)=3.10 -> mix_no_math(math)=2.56`，下降 **0.54**（相对下降约 **17.4%**，计算：`0.54 / 3.10`）。

### 0.2 你可以这样口播
> 师兄这个问题核心是：非 math 域整体稳定，但 math 明显从 3.10 掉到 2.56（-0.54，约 -17.4%）。这说明 mixed 在 math 上的优势主要来自“训练确实见过 math 数据”，而不是“多域混合自然泛化”。

---

## 1) 整体研究问题与结论地图

### 1.1 本次要回答的核心问题
1. 跨域掉分是 **vocab 问题**，还是 **capability 问题**？
2. mixed 在 math 的优势，是“混合训练带来的泛化”，还是“包含 math 数据本身”带来的？

### 1.2 本次最重要结论（先报答案）
1. `mix_no_math` 在非 math 域整体稳定，但在 math 显著下降（-0.54，约 -17.4%）。
2. v2 shared-vocab 对照显示：跨域 AL 几乎不变，vocab 贡献接近 0，瓶颈主要是 capability。
3. 部署建议：目标域必须进训练集；不能指望多域混合自动补齐未见域能力。

---

## 2) 术语与概念（必须讲清楚）

## 2.1 什么是 vocab？在框架里起什么作用？

**直观定义**
- vocab（词表）就是 tokenizer 能识别的 token 集合及其 token id 映射。
- 在 SpecForge 的 EAGLE3 训练里，存在两个 vocab 相关规模：
  - **target_vocab_size**：目标模型原始词表大小（例：Qwen3-4B 是 151,936）。
  - **draft_vocab_size**：draft 侧用于蒸馏映射的 top-K 子词表大小（默认 32,000）。

**在本框架中的作用（关键）**
- 训练前会根据训练语料 token 频率选 top-`draft_vocab_size`，构建 `d2t/t2d` 映射。
- 这个映射决定 draft 能直接覆盖的 token 集合；但 demo2 结果表明它不是跨域瓶颈主因。

---

### 2.2 “默认 sharegpt / Aurora / 抽样数据 vocab size 分别是多少？”

> 这里要分清“模型词表大小”和“数据统计的唯一 token 数”。你组会上要先把口径说清楚，避免被抓漏洞。

#### 口径 A：**框架训练口径（用于 d2t/t2d）**
- 对同一个 target（Qwen3-4B）：
  - `target_vocab_size = 151936`
  - `draft_vocab_size = 32000`（默认，且不足会补齐到 32000）
- 因此在该口径下，**sharegpt / Aurora / 你的抽样数据用于映射的 draft vocab size 都是 32000**（不是各不相同）。

#### 口径 B：**数据统计口径（语料中出现过的 unique token 数）**
- 这个值会随数据分布变化（sharegpt、Aurora、抽样集不一定相同）。
- 当前仓库没有内置 Aurora 数据文件，不能在仓库内直接给出你那份 Aurora 的唯一 token 数。
- 你可以现场给出“可复现实验命令”（见附录 A）快速算出三者 unique token，并填入汇报表。

#### 组会建议话术（防追问）
> 在我们框架里，影响训练映射的是 top-32k 的 draft vocab（固定口径）；sharegpt/Aurora/抽样数据的区别主要体现为 top-32k 覆盖率与 token 频率分布差异，而不是“draft vocab size 数字本身不同”。

---

### 2.3 什么是 chat template？为什么重要？

**定义**
- chat template 是把多轮 message（system/user/assistant）拼接成模型输入文本的格式规则。
- 它规定了 header、回合结束符、系统提示等，比如 qwen 模板使用：
  - user header: `<|im_start|>user\n`
  - assistant header: `<|im_start|>assistant\n`
  - turn end token: `<|im_end|>\n`

**为什么重要**
1. **训练时**：要根据 template 精准构造 loss mask（只让 assistant span 参与损失）。
2. **推理时**：输入格式必须与训练/目标模型格式一致，否则分布错位、AL/质量都会掉。

**本项目 demo2 使用**
- 训练脚本明确使用 `--chat-template qwen`，target 为 `Qwen/Qwen3-4B`。

---

### 2.4 什么是 distillation loss？

**本项目里的 distillation 本质**
- 不是只做硬标签 CE（one-hot next token），而是让 draft 拟合 target 的概率分布 `target_p`。
- 损失形式可写为：
  \[
  \mathcal{L} = -\sum_t m_t \sum_v p_{target}(v|t)\log p_{draft}(v|t)
  \]
  其中 `m_t` 是位置 mask（只在有效 assistant token 上算）。

**直观解释**
- 可以把 CE 理解成“老师只给标准答案 A”；而 distillation 是“老师把 A/B/C 各自概率都告诉你”。
- draft 学到的不只是“哪个词对”，还学到“第二可能、第三可能分别有多可能”，所以验证阶段更容易和 target 的判断对齐，acceptance 往往更高。

---

### 2.5 什么是位置编码？什么是 RoPE？

**位置编码（Position Encoding）**
- LLM 需要位置信息来区分同样 token 在不同位置的语义角色。

**RoPE（Rotary Position Embedding）**
- RoPE 通过旋转变换把位置信息注入 Q/K，使注意力天然编码相对位置信号。
- 在本配置里可见 `rope_theta=1000000`，且模型走 rotary 逻辑。

**你可这样解释给师兄**
> 位置编码是“告诉模型第几个 token”；RoPE 是其中一种实现，优点是更适合长上下文和相对位置建模。

---

## 3) 实验设置（详细可复现）

### 3.1 训练与评估集合
- 训练域（7）：`chat / code / commonsense / finance / math / mixed / mix_no_math`
- 评估域（5）：`chat / code / commonsense / finance / math`

### 3.2 统一训练超参
- 每个 run：`N=50K`
- epoch：`6`
- effective batch size：`16`（2/GPU × 8 GPU）
- seed：`42`
- target：`Qwen/Qwen3-4B`
- chat template：`qwen`
- ttt length：`7`

### 3.3 评估设置（Inference 尝试必须说）
- bench 主配置：`spec config = 1,3,1,4`
  - 对应脚本里：`num_steps=3`, `topk=1`, `num_draft_tokens=4`
- 评估集样本数：chat=200, code=364, commonsense=400, finance=200, math=400
- 额外离线分析：`alpha_k`（每个 eval 域固定 200 prompts）

### 3.4 v1 / v2 / ablation 设计
- v1：per-run vocab mapping（真实训练口径）
- v2：shared vocab mapping（controlled）
- `mix_no_math`：从 mixed 中仅移除 math，其他保持对齐

---

## 4) 全流程本质（从训练到推理）

### 4.1 训练流程本质
1. 用 chat template 把多轮对话拼成 token 序列。
2. 构造 loss mask，只在 assistant 回复跨度上训练。
3. target 产生 hidden states / 目标分布。
4. draft 用这些信号做 TTT 训练，最小化 distillation loss。
5. 得到可用于 speculative decoding 的 draft。

### 4.2 推理流程本质（speculative decoding）
1. **prefill**：target 处理 prompt，建立初始 KV cache。
2. **drafting**：draft 一次提议多 token 候选。
3. **verification**：target 并行验证候选，接受前缀，拒绝后回退采样。
4. 循环至完成。

### 4.3 为什么 LLM 推理“不需要重新加载之前的 KV”？

**关键点**
- 每层 attention 的 K/V 来自历史 token，一旦算好就可缓存。
- 下一步只需为“新增 token”计算 K/V 并 append 到 cache；历史部分直接复用。
- 这就是 `past_key_values / cache_position / use_cache` 机制的本质。

**你可在组会这样说**
> 不是“不需要历史信息”，而是“不需要重复计算历史 K/V”。历史上下文通过 KV cache 持久保留，新增 token 只做增量计算。

---

## 5) 结果与解释（你要重点讲的证据链）

### 5.1 师兄问题对应数字（先放）
- 非 math 四列：总体 `|Δ| < 0.07`（可视为无显著变化）
- math：`3.10 -> 2.56`（下降 `0.54`，相对下降约 `17.4%`）

### 5.2 v2 控制实验解释
- 把 vocab 从 per-run 改成 shared 后，跨域 AL 变化接近 0（尤其 math 行）。
- 结论：vocab 在该实验中的实际贡献接近 0；核心是 capability gap。

### 5.3 机制层解释
- “认得 token（vocab）”不等于“会预测序列模式（capability）”。
- 即便 shared vocab 让 token 可映射，没见过该域序列结构仍会导致低 AL。

### 5.4 统计口径与风险边界
- 非 math 列的小幅波动可视为噪声量级变化，不解读为实质提升。
- math 的 -0.54（约 -17.4%）属于显著效应。
- 理论 AL 仅作上界参考，部署决策以 bench AL 为准。

---

## 6) “师兄高压追问”准备清单（建议直接做成备份页）

1. **你说 vocab 不重要，证据在哪？**
   - 回答：v2 shared-vocab 控制后，math 行跨域 AL 近乎不变。
2. **那为什么还要做 vocab mapping？**
   - 回答：它是训练与映射必要组件，但不是本实验跨域掉分主因。
3. **chat template 影响有多大？**
   - 回答：它直接决定输入格式与 loss mask，错模板会引入分布错位。
4. **为什么不用重算历史 KV？**
   - 回答：自回归是增量计算，历史 K/V 已在 cache 中，按位置继续 append。
5. **distillation loss 比 CE 多了什么？**
   - 回答（通俗版）：CE 像“只告诉你标准答案”，distillation 像“把整道题的评分标准都给你（每个选项概率）”。所以 draft 不只学会“选 A”，还知道 B/C 离 A 有多近，和 target 更同频，验收率更容易上去。
6. **RoPE / 位置编码不讲行不行？**
   - 回答：不行。它决定长上下文和相对位置信息表达，属于机制基础。

---

## 7) 你可以直接照读的结论页

1. 本次 `mix_no_math` 消融清楚表明：
   - 非 math 域整体稳定（波动小）
   - math 显著下降（-0.54，约 -17.4%）
2. v2 控制实验支持：
   - vocab 不是跨域瓶颈主因，capability 才是。
3. 工程决策：
   - 目标域能力要靠目标域训练数据注入；仅靠“多域混合”不足以替代。

---

## 8) 下一步计划（行动项）

1. 多 seed 复现，给 `Δ_math=-0.54` 补置信区间。
2. 做对称消融：`mix_no_code / mix_no_finance / mix_no_chat`。
3. 增加 error bucket：长度、题型、token 类型。
4. 固化一页机制图：template → tokenize/mask → distillation → speculative verify。

---

## 9) 30 秒口播版本（备用）

> 先回答师兄：去掉 math 后，非 math 域总体变化很小；真正下降的是 math，从 3.10 到 2.56，掉了 0.54（约 17.4%）。我们用 v2 shared-vocab 做了控制实验，发现跨域 AL 几乎不变，所以瓶颈不是 vocab，而是 capability，也就是没见过该域序列模式。结论就是：想要某个域的加速收益，训练集里必须有这个域的数据，不能只靠多域混合去“自动泛化”。

---


## 10) 给 ChatGPT Pro 的高质量 brainstorming prompt（可直接复制）

> 你可以把下面整段直接丢给 ChatGPT Pro，让它帮你发散论文方向。

```text
你是我的研究合作者，请基于以下实验事实做“可投稿论文方向”的系统化 brainstorming。

【背景】
- 任务：Speculative decoding（EAGLE3 draft for Qwen3-4B target）
- 数据域：chat/code/commonsense/finance/math/mixed/mix_no_math
- 关键实验：v1(per-run vocab) / v2(shared vocab) / mix_no_math ablation
- 关键结果：
  1) 去掉 math 后，非 math 域整体稳定；math 从 3.10 -> 2.56，下降 0.54（约17.4%）
  2) v2 shared-vocab 后跨域 AL 几乎不变 => vocab 贡献接近0，瓶颈主要是 capability

【你的任务】
请输出至少 12 个可发表方向，每个方向必须包含：
1. 题目候选（中英各1个）
2. 核心 scientific question（1-2句）
3. 可检验假设（H1/H2）
4. 最小可行实验设计（数据、对照组、指标、统计检验）
5. 可能的负结果及其价值（为什么 negative result 也值得发）
6. 预期图表清单（至少3个图）
7. 与已有工作的区别点（novelty claim）
8. 主要风险与规避策略
9. 对应投稿 venue（按优先级列3个）
10. 8周执行计划（逐周里程碑）

【额外要求】
- 先给“最可能中稿的3个方向”并排序，说明排序理由。
- 明确哪些方向更偏工程系统，哪些更偏学习理论。
- 不能只给泛泛建议，必须给出可直接运行的实验矩阵。
- 语言尽量具体，避免空话。
```

## 附录 A：组会可贴的“vocab size 统计命令”

> 说明：按 demo2 代码口径统计，不要临时猜字段。  
> `onlinesd_*_with_resp.jsonl` 直接跑现成分析脚本。

```bash
# A) onlinesd 主实验（复用 demo2 分析脚本）
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_TELEMETRY=1
python experiments/draft-demo2/analysis/vocab_coverage_matrix.py \
  --dataset-dir ./cache/dataset \
  --dataset-suffix _50k_with_resp.jsonl \
  --tokenizer Qwen/Qwen3-4B \
  --out-dir ./experiments/draft-demo2/figures_v1

# B) 额外数据（sharegpt/aurora/抽样）按 conversations+assistant 口径
python - <<'PY'
import json
from collections import Counter
from pathlib import Path
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B", use_fast=True)
files = [
    Path("./cache/dataset/sharegpt_train.jsonl"),
    Path("./cache/dataset/aurora_train.jsonl"),         # 按你本地路径改
    Path("./cache/dataset/your_sampled_train.jsonl"),   # 按你本地路径改
]

for fp in files:
    if not fp.exists():
        print(f"{fp.name}\tSKIP (missing)")
        continue
    cnt = Counter()
    n_rows = 0
    n_assistant_turns = 0
    with fp.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            for turn in row.get("conversations", []):
                if turn.get("role") == "assistant":
                    text = turn.get("content", "")
                    if isinstance(text, str) and text:
                        cnt.update(tok(text, add_special_tokens=False)["input_ids"])
                        n_assistant_turns += 1
            n_rows += 1
    total = sum(cnt.values())
    top32 = sum(v for _, v in cnt.most_common(32000))
    cov = top32 / total if total else 0.0
    print(
        f"{fp.name}\trows={n_rows}\tassistant_turns={n_assistant_turns}"
        f"\tunique={len(cnt)}\ttokens={total}\ttop32k_cov={cov:.4%}"
    )
PY
```

---

## 附录 B：你汇报时可直接给的“配置口径”一句话

> 在 demo2（Qwen3-4B target）中，框架口径固定是 `target_vocab_size=151936`、`draft_vocab_size=32000`；sharegpt / Aurora / 抽样数据的差异主要反映在 token 频率分布与 top-32k 覆盖率，而不是 draft vocab size 数值本身。
