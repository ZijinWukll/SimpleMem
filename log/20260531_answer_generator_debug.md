# SimpleMem 调试日记 — AnswerGenerator 模块拆解

**日期**: 2025-05-31

**目标**: 深入阅读 AnswerGenerator 源码 + 独立/全链路调试，记录答案生成流程和中间输出

---

## 1 模块定位

AnswerGenerator = **Stage 3 的后半段（答案合成）**，负责将检索到的记忆整理成最终答案：

```
用户问题 → HybridRetriever → MemoryEntry list → AnswerGenerator → 最终答案
                                                      ↑
                                                 LLM (gpt-4o-mini-ca)
```

职责：接收问题 + 一组相关的 MemoryEntry，用 LLM 综合上下文生成简洁准确的答案。

---

## 2 源码结构总览

`simplemem/core/answer_generator.py` 共 154 行，是三个核心模块中最小的：

| 方法 | 行数 | 职责 |
|------|------|------|
| `generate_answer(query, contexts)` | 22-83 | 入口：格式化上下文 → 构建 prompt → 调用 LLM → 解析 JSON → 返回 answer |
| `_format_contexts(contexts)` | 85-111 | 将 MemoryEntry list 格式化为带编号的可读文本 |
| `_build_answer_prompt(query, context_str)` | 113-153 | 构建 LLM prompt（含格式要求 + example） |

整个模块只有一个 LLM 调用点，走 `gpt-4o-mini-ca`，重试机制最多 3 次。

---

## 3 答案生成全流程（结合实例）

以 Q1 *"When and where will Alice and Bob meet?"* 为例，走一遍完整流程。

### 3.1 格式化上下文

输入 2 条 MemoryEntry，`_format_contexts` 将其拼接为：

```
[Context 1]
Content: Alice suggested at 2025-11-15T14:30:00 to meet with Bob at Starbucks
         on 2025-11-16T14:00:00 to discuss the new product.
Time: 2025-11-16T14:00:00
Location: Starbucks
Persons: Alice, Bob
Related Entities: new product
Topic: Product discussion meeting arrangement

[Context 2]
Content: Bob confirmed at 2025-11-15T14:31:00 that he will prepare the materials
         and bring the market research report for the meeting.
Persons: Bob
Related Entities: market research report, materials
Topic: Meeting preparation commitment
```

每条 entry 按 `Content → Time → Location → Persons → Entities → Topic` 顺序排列，有则显示，无则跳过。

### 3.2 Prompt 结构

`_build_answer_prompt` 生成的 prompt 包含四个部分：

1. **问题**: `User Question: When and where will Alice and Bob meet?`
2. **上下文**: 上面的格式化文本
3. **要求**: 先推理 → 极简答案 → 仅基于上下文 → 日期格式 DD Month YYYY → 输出 JSON
4. **Example**: 展示了一个"当 meeting time 问题"的输入输出范本

**关键观察**: Example 只示范了"时间"类问题的格式，没有覆盖"地点"或"复合查询"的示例。Q1 同时问时间和地点，LLM 需要自己推理如何组合。

### 3.3 LLM 调用与 JSON 解析——修复前后对比

调试过程中发现 `config.py` 中 `USE_JSON_FORMAT = False`，导致 API 层面没有强制 JSON 输出。LLM 虽然看到 prompt 要求"输出 JSON"，但纯文本也能通过，`extract_json` 解析失败后降级为 `response.strip()`。

**修复**: `config.py` 中改为 `USE_JSON_FORMAT = True`。

修复后三次调用全部返回有效 JSON：

```
Q1 raw: {"reasoning": "The context specifies that...",
         "answer": "16 November 2025 at Starbucks"}
Q2 raw: {"reasoning": "...", "answer": "Market research report"}
Q3 raw: {"reasoning": "...", "answer": "Discussion about the new product and market research"}
```

三方都被正确解析为 dict，answer 字段干净提取。**修复前三次全部走降级路径，修复后三次全部走 JSON 解析路径。**

### 3.4 全链路结果对比

| 问题 | 独立测试答案 | 全链路答案 | JSON 模式答案 | 是否正确 |
|------|-------------|-----------|--------------|---------|
| When and where will Alice and Bob meet? | 16 November 2025 at Starbucks | 16 November 2025 at Starbucks | 16 November 2025 at Starbucks | ✅ 含时间+地点 |
| What will Bob bring? | market research report and materials | Market research report | Market research report | ✅ 核心信息正确 |
| What will they discuss? | Discussion about the new product | Discussion about the new product | **Discussion about the new product and market research** | ✅ **更好** |

**注意 Q3 的变化**: 开启 JSON 模式后，LLM 更完整地综合了两条记忆，同时提到了 *new product* 和 *market research*，比之前的回答更准确。

---

## 4 两个关键观察

### 4.1 ~~JSON 格式要求的"半失效"~~ → 已修复

~~Prompt 明确要求 `Return ONLY the JSON, no other text` 并给出了 JSON 格式示例，但三次 LLM 调用返回的都是纯文本。调试发现 `USE_JSON_FORMAT = False`，所以没有强制约束。~~

~~不过即使没有 JSON 约束，答案质量依然正确——说明在当前场景下 JSON 格式的强制要求不是必要的，降级 fallback 机制工作正常。~~

**已修复**: `config.py` 中 `USE_JSON_FORMAT = False` → `True`。修复后三次调用均返回标准 `{"reasoning": "...", "answer": "..."}` JSON，`extract_json` 全部正确解析。

回答质量也略有提升——Q3 *"What will they discuss?"* 从 "Discussion about the new product" 变为 "Discussion about the new product and market research"，说明 JSON 约束下的 LLM 更倾向于完整综合上下文。

**根因**: `config.py` 第 34 行硬编码为 `False`，而 settings.py 的解析顺序是 `config.py > 环境变量 > 默认值`，所以环境变量无法覆盖。

### 4.2 上下文冗余不影响答案精度

全链路调试中，Retriever 召回了 3 条记忆（比独立测试多了 1 条 *"Alice reminded Bob..."*）。这条额外记忆并不直接回答问题，但 AnswerGenerator 仍然能正确提取关键信息，没有被冗余上下文干扰。说明 LLM 在 3 条以内的上下文量下，信息筛选能力是可靠的。

---

## 5 Token 开销统计

### 独立测试（仅 AnswerGenerator，3 次调用）

| | Input tokens | Output tokens |
|---|------------|-------------|
| Q1: When and where | 388 | ~43 |
| Q2: What will Bob bring | 296 | ~43 |
| Q3: What will they discuss | 384 | ~43 |
| **合计** | **1128** | **129** |

平均每次调用 ~376 in / ~43 out tokens，输出极短（LLM 只回答短语）。

### 全链路（含 Builder + Retriever + Generator）

| 阶段 | Input tokens | Output tokens | 占比 |
|------|-------------|--------------|------|
| **总计** | **9026** | **2351** | 100% |

AnswerGenerator 本身的 token 开销约为全链路的 10-15%（估算：1128 / 9026 ≈ 12.5%），大头在 MemoryBuilder 和 HybridRetriever。

---

## 6 发现的要点

### 6.1 JSON 降级路径 → 已不再需要

~~当 JSON 解析失败时，`generate_answer` 的 `try/except` 在 3 次重试内捕获异常，最终返回原始响应的 `strip()` 版本。三次测试中全部触发降级但没有一次丢答案——这说明当前 LLM 的输出格式足够稳定，即使不强制 JSON 也能返回可读答案。如果需要结构化输出，应启用 `USE_JSON_FORMAT = True`。~~

**已修复**: 启用 `USE_JSON_FORMAT = True` 后，三次调用全部通过 JSON 解析路径，降级代码已不再被触发。降级路径作为安全兜底保留，但正常情况不会走到。

### 6.2 Prompt 中的 Example 覆盖不完全

当前 example 只演示了"时间"类问题的输出格式，对于复合查询（同时问时间和地点）、负面查询（没有相关信息时）没有示例。如果未来遇到更复杂的问题类型，可以考虑提供更多样化的 example。

### 6.3 上下文数量对 Token 的影响

独立测试（2 条上下文）平均每次调用 376 input tokens，全链路（3 条上下文）略有增加。每条额外 MemoryEntry 增加约 80-120 tokens（Content + 元数据字段）。如果未来有多条记忆命中的场景，这部分 token 会线性增长。

---

## 7 总结

AnswerGenerator 是三个核心模块中最简单的一个，154 行代码，核心逻辑清晰：**格式化上下文 → 调 LLM → 解析 JSON → 返回答案**。

在本次调试中：
- ✅ 三个问题的答案全部正确，简洁且基于上下文
- ✅ `USE_JSON_FORMAT` 已修复（`False` → `True`），三次调用全部成功解析 JSON
- ✅ JSON 模式下 Q3 答案质量略有提升（更完整地综合了多条记忆）
- ✅ 冗余上下文没有干扰答案精度
- ⚠️ Prompt example 覆盖不完全，仅包含时间类查询示例

**下一步方向**: LoCoMo 单样本调试测试（`test_locomo10.py --num-samples 1`），验证 AnswerGenerator 在更复杂对话场景下的答案质量。
