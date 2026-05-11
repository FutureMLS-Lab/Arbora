# Codex Review — Outline / Summary / README 改写建议

## Mission

EMNLP 2026 paper "Domain-Shift Forgetting in Online Speculative Decoding"，deadline
2026-05-26。三个核心文档要 review，请给 **具体、可执行、行号定位**的修改建议。**Review-only，不要改文件**——我看到建议再自己改。

---

## 三个文档的角色和当前问题

### 1. `experiments/Aurora-demo1/Outline.md`（~1150 行）

**角色**：paper truth source。所有数字 / 表 / 图 路径都以它为准；paper 写作时直接从这里复制 prose / 数据。

**当前状态**：内容完整准确，但 prose 风格偏 AI 味重。要 review：

- **「AI 味」表述**：过度使用 "**首次**" "**真正**" "**真实存在**" "**绝对**" "**核心**" "**根本**"
  这类 hedging-overcompensation 词；模板化的 transition phrases；不必要的 emoji；
  "**XX 实验，揭示了 YY，从而证明 ZZ**" 这种三段式 corporate-speak。**列具体哪些段落最像 AI 写的，给出"人类研究者"会怎么改的样本**。
- **冗余 / 重复说明**：例如 "drop = next − prev (drop < 0 = forgot)" 在 §4.2 / §4.5 /
  §4.6 / §5.1 / §5.4 反复定义。建议第一处定义清楚，后续 cross-ref 即可。**列重复 ≥ 2
  次的句式**。
- **表达不够 surgical**：有些 finding 应该一句话讲清，但写了 2-3 段。**列哪些段
  可以压缩到一句**。
- **数字 / 图 / table 描述与实际不符**：example：caption 说"5-domain × 4 round
  bar"但图实际只有 4 column。**找出所有 figure caption / 表标题 与实际不符的**。
- **§6 是 in-flight 部分**（B2 重训中）——表述要 academic 中性（"interim result"
  / "B2 baseline experiment ongoing"），**不要**"实验进行中" "等回填" 这种工程
  status 语言。**找出还在用 status-tracker 语言的地方**。
- **重点保留**：所有数字 / 表 / 图 路径 / 实验设计 rationale **不能动**；只动 prose 风格 + redundancy。

### 2. `experiments/Aurora-demo1/Summary.md`（~700 行）

**角色**：导师 / 合作者 review 用的精简版，包含 design + 全部 figure + 实测结果。Drop 了 background prose / related work / project tracking。

**当前状态**：基本是 Outline 的删减版，问题大致同 Outline——AI 风格 + 冗余 + 部分模板化。

要 review：
- 同上 4 点（AI 味、冗余、压缩、caption mismatch）
- **额外**：Summary 应该比 Outline 更紧。建议它的密度更高、结论更直接。**找出可以"再砍一半字"还保留信息量的段落**。
- **不要建议加内容到 Summary**——它要保持精简。建议方向是"砍 + 改 prose"，不是"加 + 改结构"。

### 3. `experiments/Aurora-demo1/README.md`（~1050 行）

**角色**：experiment 全流程的工程记录——phase 跟踪、SLURM job log、命令速查、bug
catalog、目录结构、约定。是 paper 不用但 reproducibility 必需的。

**当前问题（用户说"组织得不太好，有些冗余，顺序混乱"）**：

- **章节顺序混乱**：现在的 §1-§12 顺序是按 paper-phase 历史增长的（先 phase 3 然后
  6 然后 7 然后 8），看的人需要跨章节才能找到一个东西。**建议一个更直观的章节
  顺序**（比如：状态 → 实验设计 → 命令速查 → 目录结构 → 约定 → bug catalog →
  per-phase 详细 log → final inventory）。
- **冗余信息**：例如 status 进度表（§0）跟 §12 final inventory 表内容部分重叠；
  bug 表 §5.1 startup bug / §5.2 phase 6 bug / §10.5 phase 7 bug / 各 phase
  job log 分散；命令速查 §3.x 跟各 phase 实际执行步骤散在 §6 / §10 / §11。**列
  具体哪些信息存在 ≥ 2 处的**。
- **历史 vs 当前 state 不分**：例如 §11 Phase 8 Replay（已 archive 不进 paper）
  跟 §12 final inventory 都在主线里，读者难以判断当前是什么状态。**建议把
  archived/superseded 内容用 collapsible / 单独分区**。
- **§10.3 / §10.5 / §11.6 / §12.1 多个 SLURM job log 表**：能不能合并到一个统一
  的"job log appendix"？
- **某些章节正文中夹杂了 paper-level 表述**（"§4.2 sequential 240K"）——这些
  应该指向 Outline 而不是在 README 里复述。**指出哪些段落属于 paper material
  误植到 README**。

要 review：
- **顺序重组建议**：给一个新的 §1-§N 章节排序方案 + 每节内容 outline，让读者
  从入口到尾**线性**就能理解
- **去重清单**：列出在 ≥ 2 处出现的同一信息，给出"保留在哪里、其它处只 cross-ref"
  的建议
- **现状 vs 历史分离**：哪些章节应该折叠 / 移到 appendix / 移到 archived/ 目录
- **简化建议**：每个章节是否还有自身冗余可以压缩
- **重要**：README 的所有 SLURM job 数字 / bug fix 描述 / 命令 / 路径 **不能丢**——
  这是 reproducibility 的命根。只调整组织和减少重复。

---

## 输出格式（≤ 1200 字 markdown）

```
# Codex Review — 2026-05-12

## Verdict
[OUTLINE: NEEDS_PROSE_CLEANUP / SUMMARY: NEEDS_TIGHTEN / README: NEEDS_REORG]

## Part 1 — Outline.md（prose 风格 + 冗余）

### 1a. AI-flavored prose 样本（建议 5-10 处）
- L<line>: "<current text>" → 建议改成 "<human version>"
- ...

### 1b. 重复定义 / 冗余说明
- 第一处 L<line>，后续重复在 L<line> / L<line> / ...
- 建议：只保留 L<line>，其它改 cross-ref
- ...

### 1c. 可压缩到一句的多段
- L<line>-<line>: <topic> 现在 N 行，可改 "<one-sentence>"
- ...

### 1d. Caption / 表标题 mismatch
- L<line>: caption "<x>" 但 figure 实际是 "<y>"
- ...

### 1e. Status-tracker 残留（应去工程化）
- L<line>: "<工程语言>" → "<academic 中性>"
- ...

## Part 2 — Summary.md（同方向，更紧）

### 2a. 可再砍一半字的段落（建议 5-8 处）
- L<line>: 现在 <N> 行 → 建议 <M> 行 "<sketch>"
- ...

### 2b. Outline 已有但 Summary 重复的内容
- ...

## Part 3 — README.md（重组 + 去重）

### 3a. 建议新章节顺序（完整 §1-§N outline）
```
§1. 当前状态（精简版）
§2. 实验设计原则（指向 Outline）
§3. 目录结构
§4. 命令速查
§5. 通用约定（命名 / log / DCP→HF / env）
§6. Bug catalog（合并所有 phase 的）
§7. Per-phase 历史 log（折叠详细）
§8. Job log appendix（所有 SLURM jobs 表）
§9. Phase 8 Replay (archived, supersede notice + link)
```

### 3b. 去重清单
- <info A> 现在出现在 §<x> / §<y>，建议保留 §<x>，§<y> cross-ref
- ...

### 3c. 历史 vs 当前 state 分离
- §11 Phase 8 Replay：建议移到 appendix 或 archived/ 目录
- ...

### 3d. paper material 误植到 README
- L<line>: <paper-level 段落>，应只在 Outline.md
- ...

## Top 5 highest-impact changes（按 effort × 收益排序）
1. ...
2. ...
3. ...
4. ...
5. ...

## 风险 / 不建议改的
- ...
```

---

## Rules

- **不修改任何文件** —— review-only，给行号 + 当前文本 + 建议替换文本
- 数字 / 表数据 / 图路径 / 实验 setup rationale **不能改**——只动 prose 风格 + 组织
- 优先 **行号引用 + 短 quote + 替换 sketch**，避免泛泛 "建议改进"
- 用 markdown 表格 / bullet，避免长 prose
- 如果发现某条 finding 不确定（不确定是 AI 味 vs 学术风格），列出来让用户判断，**不要替用户决定**
- AI-flavored prose 的判断标准：参考 "Anthropic / OpenAI 内部 paper 写作 guideline" 的反例集——overuse 形容词 / 模板 transition / hedging / 三段式 / corporate active-voice 等
