# SimpleMem 调试日记 — MemoryBuilder 模块拆解

**日期**: 2025-05-27
**目标**: 深入阅读 MemoryBuilder 源码 + 独立调试，记录模块输入/输出、LLM 调用、潜在问题

---

## 1 模块定位

MemoryBuilder = **Stage 1（语义结构化压缩）+ Stage 2（在线语义合成）**，是流水线的第一环：

```
原始对话 → MemoryBuilder → MemoryEntry → VectorStore
                     ↑
                LLM (gpt-4o-mini-ca)
```

职责：将非结构化的原始对话文本，通过 LLM 提取为结构化的 `MemoryEntry`（含无损陈述、时间、地点、人物、实体、主题、关键词），存入 LanceDB 向量库。

---

## 2 源码结构总览

`simplemem/core/memory_builder.py` 共 434 行，关键组成：

| 层级 | 方法 | 行数 | 职责 |
|------|------|------|------|
| **对外接口** | `__init__` | 31-57 | 初始化窗口参数、buffer、上下文 |
| | `add_dialogue` | 58-66 | 单条加入，达窗口阈值自动触发 |
| | `add_dialogues` | 68-83 | 批量加入，按量级分流串行/并行 |
| | `add_dialogues_parallel` | 85-130 | 并行版：分组 → 线程池 → 合并入库 |
| **核心逻辑** | `process_window` | 132-156 | 窗口提取 → 调 LLM → 存库 → 滑动 |
| | `process_remaining` | 157-168 | 处理末尾不足一个窗口的残余 |
| **LLM 交互** | `_generate_memory_entries` | 170-227 | 构建 prompt → LLM 调用 → 重试 3 次 |
| | `_build_extraction_prompt` | 229-306 | 构造 extraction prompt（~70 行） |
| | `_parse_llm_response` | 308-336 | JSON 解析 → MemoryEntry 映射 |
| **并行 Worker** | `_process_windows_parallel` | 338-373 | 线程池调度 + 结果收集 |
| | `_generate_memory_entries_worker` | 375-433 | worker 逻辑（与串行版基本相同） |

---

## 3 关键机制详解

### 3.1 滑动窗口

```
Buffer: [d0 d1 d2 ... d38 d39 | d40 d41 ...]
         ├─── window_size=40 ──┤
         └─── 送 LLM 提取 ────┘
Buffer 向前滑动: 丢弃前 step_size=38 条
                 保留尾部 overlap=2 条作为下一个窗口的上下文衔接
```

- `window_size=40`: 一次性喂给 LLM 的对话条数
- `overlap_size=2`: 相邻窗口之间重叠 2 条对话，保证话题连续性
- `step_size=38`: 每次前进的步长

**关键观察**: 当输入仅有 2 条对话时（如当前调试用例），远未达到窗口阈值，buffer 不会自动触发 `process_window()`。必须调用 `finalize()` 或 `process_remaining()` 显式触发处理。

### 3.2 隐式语义密度门控 (Φ_gate)

代码中没有显式的密度计算逻辑。所谓的"门控"就是通过 **LLM prompt** 隐式实现：

> _"Generate enough memory entries to ensure ALL information in the dialogues is captured"_

LLM 自行判断窗口中有多少"值得提取的信息单元"，输出对应数量的 JSON 对象。当前调试场景下 2 条对话 → LLM 自主决定拆成 2 条 memory entry（一条 Alice 的提议，一条 Bob 的确认）。

这意味着：**密度门控完全依赖 LLM 的理解能力，没有规则层面的过滤或聚合逻辑。**

### 3.3 上下文传递机制

`self.previous_entries` 保存上一个窗口生成的 memory entries（最多 3 条），拼入下一个窗口的 prompt：

```
[Previous Window Memory Entries (for reference to avoid duplication)]
- Alice suggested at ... to meet with Bob at Starbucks ...
- Bob agreed to attend ...
```

作用是防止跨窗口的重复提取。但在当前仅 2 条对话的场景下不会触发。

### 3.4 并行处理流程

```python
add_dialogues_parallel(dialogues):
  1. 所有对话追加到 buffer
  2. 按 step_size 分组为多个窗口
  3. ThreadPoolExecutor(max_workers=3) 并行提交
  4. as_completed 收集结果 → 合并 → vector_store.add_entries()
  5. 异常时回退到串行 process_window()
```

`config.py` 中 `ENABLE_PARALLEL_PROCESSING=False`，当前调试关闭。

---

## 4 实验结果

### 4.1 输入

与 Day 1 完全相同的 2 条对话：

| # | Speaker | Message | Timestamp |
|---|---------|---------|-----------|
| 1 | Alice | Bob, let's meet at Starbucks tomorrow at 2pm to discuss the new product | 2025-11-15T14:30:00 |
| 2 | Bob | Okay, I'll prepare the materials and bring the market research report | 2025-11-15T14:31:00 |

### 4.2 输出

2 条 MemoryEntry：

**Entry 1** — Alice 发起会议提议

| 字段 | 值 |
|------|-----|
| lossless_restatement | Alice suggested at 2025-11-15T14:30:00 to meet with Bob at Starbucks on 2025-11-16T14:00:00 to discuss the new product |
| timestamp | 2025-11-16T14:00:00 |
| location | Starbucks |
| persons | Alice, Bob |
| entities | new product |
| topic | Product discussion meeting arrangement |
| keywords | Alice, Bob, Starbucks, new product, meeting |

**Entry 2** — Bob 确认参会并准备材料

| 字段 | 值 |
|------|-----|
| lossless_restatement | Bob confirmed at 2025-11-15T14:31:00 that he will prepare the materials and bring the market research report for the meeting |
| persons | Bob |
| entities | market research report |
| topic | Meeting preparation confirmation |
| keywords | Bob, prepare materials, market research report, meeting |

### 4.3 LLM 开销

| 指标 | 值 |
|------|-----|
| Input tokens | 720 |
| Output tokens | 235 |
| LLM 调用次数 | 1（2 条对话一次性处理） |
| 重试次数 | 0 |

与 Day 1 的完整流水线相比，**LLM 调用完全相同**（因为 MemoryBuilder 本身只有一轮 LLM 调用，不受 Planning/Reflection 影响）。

### 4.4 正确性验证

| 检查项 | 结果 | 说明 |
|--------|------|------|
| 相对时间解析 | ✅ | `tomorrow` → `2025-11-16`，`2pm` → `14:00:00` |
| 代词消解 | ✅ | 无 he/she/it 等代词 |
| 实体提取 | ✅ | persons、location、entities 均正确 |
| 主题归纳 | ✅ | "Product discussion meeting arrangement" 准确概括 |
| 完整性 | ✅ | 2 条对话 → 2 条 memory entry，信息无遗漏 |

---

## 5 发现的要点与潜在问题

### 5.1 窗口阈值与冷启动

当输入对话数 `< window_size` 时，`add_dialogue` 不会触发处理。**必须显式调用 `finalize()`**。这对调试是自然的（小数据量），但如果用户在使用中忘记 `finalize()`，buffer 中的数据会丢失。当前 `main.py` 的 `SimpleMemSystem.finalize()` 内部调用 `memory_builder.process_remaining()` 兜底。

### 5.2 LLM 响应解析的健壮性

`_parse_llm_response` 要求 LLM 返回严格的 JSON 数组：

```python
data = self.llm_client.extract_json(response)
if not isinstance(data, list):
    raise ValueError(...)
```

失败后最多重试 3 次。若 3 次均失败 → **静默返回空列表 `[]`**，该窗口的数据全部丢失（仅打印 warning）。这在生产环境中可能需要更健壮的 fallback（如将原始对话原文作为 memory entry 存入）。

### 5.3 上下文窗口 & Token 消耗

- prompt 模板约 500 tokens
- 每个窗口的对话文本随 `window_size=40` 线性增长
- 加上 `previous_entries[:3]` 上下文

一次 LLM 调用的总 token 消耗 ≈ `500 + 40条对话 + 3条前窗口记忆`。对于长对话链，40 条对话的 token 数可能相当可观。

### 5.4 并行模式的缺陷

`add_dialogues_parallel` 中，`_generate_memory_entries_worker` 被设计为 **独立调用 LLM**，每个 worker 看不到其他 worker 生成的 memory entry。但在同一批中，多个窗口可能包含重叠信息（因 `overlap_size=2`），导致 **跨窗口的重复提取** — 同一段信息可能被多个 worker 独立提取、分别入库。目前没有去重机制。

---

## 6 总结

MemoryBuilder 的设计思路清晰：**用滑动窗口 + LLM 提取替代传统的规则式信息抽取**。隐式语义密度门控让 LLM 自己决定"提取多少条"，灵活但完全依赖 LLM 质量。

模块本身逻辑简单 — 本质上就是一个 LLM prompt 模板 + 一个 JSON 解析器 + 一个向量库写入器，外加一套窗口管理。真正的复杂度在 prompt 设计（如何让 LLM 输出符合结构的 JSON，如何要求全覆盖、无代词、绝对时间等）。

当前调试验证：**在 2 条对话的最小输入下，MemoryBuilder 工作正常**，输出的两条 memory entry 与 Day 1 完整流水线的输出完全一致。
