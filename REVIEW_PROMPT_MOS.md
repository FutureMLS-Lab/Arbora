# MoS Pipeline 独立 Audit — 是否有 code/logic bug 导致 MoS-Oracle 异常低？

## Context（必读）

EMNLP paper §6 提出 Mix of Speculators (MoS) 作为 inference-time forgetting
mitigation。设计：5 个 frozen specialist drafts（每个只在一个 domain 上训）+
Oracle label routing。94640 mos_oracle bench 2026-05-11 19:47 跑完，**preliminary
结果**：

| Domain | B1 §4.2 R2 live-AL (steady-state) | MoS-Oracle (frozen bench) | gap |
|---|---:|---:|---:|
| math | 3.481 | 3.039 | −0.442 |
| code | 2.228 | 1.711 | −0.517 |
| commonsense | 2.370 | 1.814 | −0.557 |
| finance | 1.924 | 1.288 | −0.636 |
| chat | 1.877 | 1.273 | −0.604 |
| **OVERALL** | **2.376** | **1.825** | **−0.551** |

**Trigger for this audit**: MoS-Oracle 在 5/5 domain 都比 B1 低 0.44-0.64，且
gap 数字异常 uniform（−0.5±0.1）。**uniform gap 通常暗示 systematic bug，不只是
underfit**。如果是 underfit 应该是 domain-dependent（math 容易学会，chat 难
学，gap 应该不均匀）。

但也可能是：(a) §4.2 R2 live-AL（trainer 持续训练中）vs MoS frozen 不可比；(b)
MoS specialist 训练 compute 仅 ~10% of B1（4500 steps vs 48K steps per domain）。

## 你的任务

作为外部 reviewer，verify MoS pipeline **每一步**是否存在 code/logic bug，回答
"−0.5 AL gap 是不是 bug 引起的"。如果是 bug 请定位具体 file:line 并给 fix
recommendation。如果不是 bug，请给出 underfit / 数据 OOD / 测量 setup 哪个最
可能解释 gap 的判断。

工作风格：不要客气，直接列出每一步的检查结果。每条 finding 配 file:line + 实际
数据证据。区分 BLOCKER (一定是 bug 必须修) / MAJOR (高度可疑) / MINOR /
NOT_A_BUG (排除)。最终输出 `REVIEW_REPORT_MOS.md` 到仓库根。

## Audit Checklist（按顺序）

### 1. Specialist 数据切片是否真的没跟 §4.2 bench prompts 重叠？

涉及代码:
- `experiments/Aurora-demo1/tools/build_specialist_data.py`
- 跟 `experiments/draft-demo2/prepare_data.py:88-102` 对照

声明: HF source seed=42 shuffle 后取行 [50000:74000] 为 specialist 数据；§4.2
sequential 用行 [0:48000]。Disjoint by construction。

需要 verify:
- [ ] `build_specialist_data.py:65-79` 用的 shuffle key 跟 `prepare_data.py:99`
  完全相同（都是 `seed=42`，相同的 `HF_ENDPOINT`、相同的 `data_files`、
  相同的 `split`）？
- [ ] HF datasets 的 `.shuffle(seed=42).select(range(N_SKIP, N_SKIP+N))` 是否
  跟 `prepare_data.py` 的 `.shuffle(seed=42).select(range(N_TRAIN))` 完全
  disjoint？datasets library 的 shuffle 实现是 deterministic 的吗？
- [ ] 实际验证：cluster 上读 `onlinesd_math_50k.jsonl` 的所有 `id` 字段，跟
  `onlinesd_math_specialist_24k.jsonl` 的所有 `id` 字段做交集；交集应该是空。
  如果非空说明有 overlap，那 specialist 在 bench prompts 上已经训过 → 不该
  underperform。

```bash
ssh gpupcy2 'cd /data/home/chuyi2024/rw/speculative-decoding/SpecForge && conda run -n specforge python -c "
import json
b = set(json.loads(l)[\"id\"] for l in open(\"cache/dataset/onlinesd_math_50k.jsonl\"))
s = set(json.loads(l)[\"id\"] for l in open(\"cache/dataset/specialist_data/onlinesd_math_specialist_24k.jsonl\"))
print(f\"B={len(b)} S={len(s)} overlap={len(b&s)}\")
"'
```

### 2. SpecForge train_eagle3.py 是否真的训练在对的 specialist 数据上？

涉及代码:
- `experiments/Aurora-demo1/train_specialist.sh:69-72`
- `scripts/train_eagle3.py` 接受 `--train-data-path`

需要 verify:
- [ ] train_specialist.sh 的 `INPUT_DATA="$REPO_ROOT/cache/dataset/specialist_data/onlinesd_${VARIANT}_specialist_24k_with_resp.jsonl"`
  确实指向对的 domain。math variant → math_specialist.jsonl ✓ 还是 误指 b2_mix？
- [ ] 看每个 specialist 训练 log（`experiments/Aurora-demo1/logs/mos_train_*94130-94134.log`），
  确认 "train-data-path" 行打印的是正确路径
- [ ] 看 final ckpt 的 config.json — 是否包含 vocab_mapping 跟 §4.2 sequential
  ckpt 一致？hidden_size / num_layers / draft_vocab_size 是否对？

### 3. bench_mos.sh 路由对的 specialist 到对的 domain cell 吗？

涉及代码:
- `experiments/Aurora-demo1/bench_mos.sh:48-85`

声明: `if [[ "$VARIANT" == "mos_oracle" ]]; then for d in domains; do
DRAFT_DIR[$d]=specialist_train_$d/epoch_*/...; done; fi`

需要 verify:
- [ ] bench_mos.sh CELLS 数组构建 (line 86-93)：每个 cell 是
  `${d}|${round}|${rep}|${prompt_file}|${DRAFT_DIR[$d]}` — 对的 prompt 配对的
  draft？验证 math__round1__rep1 cell 实际用的 draft 是 specialist_train_math
- [ ] 看 bench 日志（`logs/mos_bench_mos_oracle_math_round1_rep1_gpu0.log`）
  开头 `--speculative-draft-model-path ` 那一行，是否指向
  `specialist_train_math/epoch_2_step_4500`？
- [ ] 5 个 specialist 的 ckpt path 是否都 resolve 到正确 dir（不要 math 误指
  code）？

### 4. aggregate_mos_bench.py 是否正确处理 SGLang accept_length → trainer floor=0？

涉及代码:
- `experiments/Aurora-demo1/tools/aggregate_mos_bench.py:55-72`

声明: SGLang `accept_length` 含 bonus token（floor=1）；script 做 `mean - 1.0`
得 trainer floor=0。

需要 verify:
- [ ] sample 一个 result JSON（如 `mos_bench_mos_oracle/math__round1__rep1/
  mos_oracle__math__round1__rep1_results_*.jsonl`），把 raw `accept_length` 数字
  打印，跟 aggregate.csv 的 math row 比 (后者应等于前者 −1.0)
- [ ] 跟 §4.2 sequential 的 al_segment_bins.csv 比，那个 csv 是 trainer floor=0
  还是 SGLang floor=1？两个数字之间的相对关系是否一致

### 5. customjsonl benchmarker 是否正确加载 prompts？

涉及代码:
- `benchmarks/benchmarker/customjsonl.py`

需要 verify:
- [ ] `_extract_first_user` 从 conversations 列表里取 first user-turn content
  时是否会因 system prompt 等元素被误识别
- [ ] num_samples 截断是否生效（`onlinesd:24000:<path>` 应限定为 24000）；
  如果 N > 实际行数会怎样
- [ ] 跟 `onlinesd` benchmarker (`onlinesd.py`) 比，是否有任何 prompt 提取
  逻辑的差异（如果有差异会导致 MoS 在跟 §4.2 比较时 OOD）

### 6. Specialist 训练是否实质上 underfit？

需要 verify:
- [ ] 看每个 specialist 训练 log 末尾的 train_loss（应当 < 1.0 if converged）
- [ ] 跟 §0.5b baseline draft 训练 (job 81190, round1 mix) 的 final loss 比较
- [ ] 比较 specialist 最终 step 数（4500 = 24K/16 × 3 epoch）跟 baseline draft
  (37500 = 5 × 7500 steps) 的 weight update 数量
- [ ] 如果 underfit 是主因，加 epoch 应该单调改善 → recommendation: 跑 6-10
  epoch instead of 3 重新训

### 7. SGLang spec-decode setup（draft + target 协同）是否正确？

需要 verify:
- [ ] specialist EAGLE3 draft 用的 chat_template 跟 target Qwen 4B 一致吗
  （cache/vocab_mapping/*.pt 验证）
- [ ] specialist trained on `with_resp` data（response 是 Qwen 4B greedy 生成）
  vs bench 实际跑的 prompt 风格是否一致？
- [ ] `--speculative-num-steps 5 --speculative-eagle-topk 1
  --speculative-num-draft-tokens 6` 跟 §4.2 sequential 训练时 SGLang 用的
  是否一致

### 8. 是否潜在数据 OOD 严重到主导 −0.5 gap？

需要 verify:
- [ ] specialist 训练数据 prompt 分布跟 bench prompt 分布的 KL/JSD 估计
  （取每域随机 1000 sample，统计 length / first-token / 等浅特征对比）
- [ ] 如果分布 mismatch 严重 → recommendation: 用 §4.2 round1/round2 prompts
  跑一个 ablation specialist（重叠 bench data，纯检查 ceiling）

## 工作约束

- ~2-3h，只读，不改代码 / Outline
- cluster: `gpupcy2`，repo `/data/home/chuyi2024/rw/speculative-decoding/SpecForge`，
  branch `claude/phase8-replay-mitigation`
- 报告引 commit hash + 实测数据
- 写到 `REVIEW_REPORT_MOS.md`

## 最终交付

```markdown
# MoS Pipeline Audit Report

## 总体判断
一句话 verdict：MoS-Oracle −0.5 AL gap 是 (BUG / UNDERFIT / DESIGN-OOD / 测量不可比) 主导？

## BLOCKER（一定是 bug，必须修）
...

## MAJOR（高度可疑，建议复测）
...

## MINOR
...

## NOT_A_BUG（已排除）
...

## Recommended next experiment
（如果 not a bug，给一个最 cheap 的 follow-up 实验，比如 6-epoch 重训 specialist /
 或者 §4.2 prompts overlap specialist 训练）
```
