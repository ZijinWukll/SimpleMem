# SimpleMem 调试日记 — HybridRetriever 模块拆解

**日期**: 2025-05-29

**目标**: 深入阅读 HybridRetriever 源码 + 独立调试，记录检索全链路流程和中间输出

---

## 1 模块定位

HybridRetriever = **Stage 3 的前半段（意图感知检索规划）**，负责从向量库中召回相关记忆：

```
用户问题 → Planning → 三重搜索 → Reflection(可选) → 合并结果 → AnswerGenerator
                                       ↑
                                  LLM (gpt-4o-mini-ca)
```

职责：理解用户问题意图，拆解为多个子查询，从三个索引层（语义/关键词/结构化）分别检索，合并去重后交给 AnswerGenerator 生成答案。

---

## 2 源码结构总览

`simplemem/core/hybrid_retriever.py` 共 970 行，是三个核心模块中最大的：

| 层级     | 方法                                    | 行数    | 职责                                   |
| -------- | --------------------------------------- | ------- | -------------------------------------- |
| **入口** | `retrieve(query)`                       | 58-73   | 判断是否启用 Planning，分流            |
| **规划** | `_retrieve_with_planning`               | 75-127  | 编排整个检索流程                       |
|          | `_analyze_information_requirements`     | 650-717 | **LLM** 分析问题需要哪些信息           |
|          | `_generate_targeted_queries`            | 719-792 | **LLM** 生成最少必要子查询             |
|          | `_analyze_query`                        | 176-239 | **LLM** 提取问题的关键词、人物、时间等 |
| **检索** | `_semantic_search`                      | 241-246 | 语义层：向量相似度搜索                 |
|          | `_keyword_search`                       | 248-262 | 词汇层：BM25 关键词匹配                |
|          | `_structured_search`                    | 264-290 | 符号层：按元数据过滤（人物/地点/时间） |
| **反思** | `_retrieve_with_intelligent_reflection` | 794-839 | 多轮反思循环                           |
|          | `_analyze_information_completeness`     | 841-905 | **LLM** 评估信息是否足够回答问题       |
|          | `_generate_missing_info_queries`        | 907-969 | **LLM** 针对缺失信息生成补查查询       |
| **合并** | `_merge_and_deduplicate_entries`        | 409-421 | 按 entry_id 去重                       |

其中标 **LLM** 的每次调用都经过 `gpt-4o-mini-ca`，是主要的 token 开销来源。

---

## 3 检索全链路流程（结合实例）

以 Q1 *"When and where will Alice and Bob meet?"* 为例，走一遍完整流程。

### 3.1 Planning 阶段（2 次 LLM 调用）

```
[Planning] Analyzing information requirements for: When and where will Alice and Bob meet?
[Planning] Identified 2 information requirements
[Planning] Strategy: 将问题拆解为时间和地点两个独立信息需求
[Planning] Generated 3 targeted queries
  → Search 1: When and where will Alice and Bob meet?    (原问题)
  → Search 2: What time is Alice's next meeting with Bob? (时间子查询)
  → Search 3: Where is Alice scheduled to meet Bob?        (地点子查询)
```

**关键观察**: LLM 会自动分析问题类型（factual/temporal/relational），识别出 2 个信息需求：*meeting time* 和 *meeting location*，然后生成 3 个子查询（原问题 + 2 个针对性查询）。这比起 Day 1 的版本（生成 3 个查询"何时/何地/何时何地"）更合理。

### 3.2 三重搜索（零 LLM 调用，纯向量库查询）

三个子查询依次执行 `_semantic_search()` → 结果合并。然后：

```
[Keyword Search] Found 2 results      ← entry 中的关键词命中
[Structured Search] Found 2 results   ← entry 中的 person/location 元数据命中
[Planning] Found 2 unique results     ← 去重后 2 条
```

三重搜索是无 LLM 调用的，仅依赖 LanceDB 的向量检索、FTS 关键词和结构化过滤。

### 3.3 反思阶段（每轮 2 次 LLM 调用）

**Round 1:**
```
[Intelligent Reflection] Coverage: 50%
  → 评估为 incomplete，LLM 认为"时间有歧义，地点不明确"
  → 生成 3 个补充查询（确认时间、确认地点、查变更）
[Additional Search 1] confirmation of meeting time between Alice and Bob for 2025-11-16
[Additional Search 2] exact location for the meeting between Alice and Bob on 2025-11-16
[Additional Search 3] any updates or changes to Alice and Bob's meeting plans
  → 补充搜索后 Total results: 2（仍然是原来的 2 条）
```

**Round 2:**
```
[Intelligent Reflection] Coverage: 50%
  → 仍然 incomplete，LLM 继续认为"时间有歧义"
  → 又生成 3 个补充查询
  → Total results: 2（库中只有 2 条，没法更多了）
```

**最终命中 2 条:**
```
Hit 1: Alice suggested at 2025-11-15T14:30:00 to meet with Bob at Starbucks on 2025-11-16T14:00:00...
        时间=2025-11-16T14:00:00 | 地点=Starbucks | 人物=Alice, Bob
Hit 2: Bob confirmed at 2025-11-15T14:31:00 that he will prepare the materials and bring the market research report...
        人物=Bob
```

---

## 4 两个关键观察

### 4.1 反思阶段的"幻觉式不满足"

Q1 在两个独立的调试运行中都表现出相同行为：**即使答案已在第一条 entry 中明确给出，反思 LLM 仍然认为"信息不充分"**，坚持需要更多确认。

两个运行中 Round 2 的输出分别是：
- 运行1: `Coverage: 70% - ...the exact confirmation of the meeting date and time is ambiguous`
- 运行2: `Coverage: 50% - ...there is ambiguity about which date is correct`

系统只有 2 条记忆，全部已命中，额外的搜索不可能找到新信息。但反思 LLM 无法理解"这就是全部"——它总是假设还有更多可查。这是反思机制**在数据量小的场景下的固有局限**。

### 4.2 反思结果的随机性

对比 Q2 在两个运行中的表现：

|               | 运行 1（含 AnswerGenerator）          | 运行 2（仅检索）                         |
| ------------- | ------------------------------------- | ---------------------------------------- |
| Reflection R1 | Coverage 50% → incomplete             | Coverage 50% → incomplete                |
| Reflection R2 | Coverage 50% → incomplete（仍然 50%） | Coverage 100% → **complete**（提前结束） |

同样的模型、同样的问题、同样的记忆库，R2 的 coverage 评分却完全不同。这说明 **LLM 对信息充分性的判断存在随机性**，取决于 prompt 中的细微差异和 LLM 自身的生成概率。

---

## 5 Token 开销统计

| 阶段                                | LLM 调用 | Input tokens | Output tokens | 占总开销 |
| ----------------------------------- | -------- | ------------ | ------------- | -------- |
| Planning（3 个问题 × 2 次）         | 6        | ~1800        | ~600          | 33%      |
| Query Analysis（3 个问题 × 1 次）   | 3        | ~900         | ~300          | 17%      |
| Reflection（每轮 2 次 × 最多 6 轮） | 12       | ~2735        | ~863          | **50%**  |

**结论**: 反思阶段 Token 占总开销一半。对当前仅 2 条记忆的简单场景，反思的收益为 0（因为三重搜索已经把全部数据召回了）。这也是 Day 1 报告中提到的"反思轮次存在过度检索倾向"的量化佐证。

验证方式：直接对比两轮日志总 token 即可发现——第一轮含 AnswerGenerator 总计 10570 token，第二轮仅检索含反思总计 **7198 token**，规划+反思阶段约 7k token。

---

## 6 发现的要点

### 6.1 三重搜索的召回优势

即使语义搜索没命中（比如 Q3 的"what will they discuss"关键词和向量匹配度不高），结构化搜索和关键词搜索仍然能通过人物名（Bob）/实体（market research report）召回相关记忆。在实际场景中，三重搜索互为兜底是重要的设计。

### 6.2 Coverage 评分不可靠

`_analyze_information_completeness` 的评分（50%、67%、70%、100%）看起来是定量的，但实际上是 LLM 的主观判断，波动大。**不应该把它当作"还有 N% 信息没找到"的可信指标**，而只应作为"是否继续搜索"的粗略信号。

### 6.3 有必要加一个"已无新增结果"的终止条件

当前反思循环的终止条件只有：
1. Coverage = complete → 停止
2. 达到 max_rounds（2） → 停止

缺少：**本轮补充搜索与上轮结果完全一致 → 停止**。如果加了这条件，Q1 在 Round 1 结束后就可以停（因为补充查询没有带回任何新 entry），省掉 Round 2 的 2 次 LLM 调用（约 900 tokens）。

---

## 7 总结

HybridRetriever 的设计思路清晰：**用 LLM 拆解问题意图 → 从三个索引层分别检索 → 用 LLM 判断是否补查**。这和传统的"一条 query 打天下"的 RAG 相比，多了 Planning 和 Reflection 两层智能。

但在小数据量场景下效果有限：
- 三重搜索已经能召回全部记忆，反思变得多余
- LLM 对"信息充分"的判断存在幻觉和随机性
- 反思的 token 开销占总量一半，收益趋于 0

**下一步调试方向**: AnswerGenerator 的答案生成质量——在检索已经命中正确记忆的前提下，LLM 能否正确理解并给出简洁答案。
