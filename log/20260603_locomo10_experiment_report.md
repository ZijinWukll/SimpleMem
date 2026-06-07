# SimpleMem 实验报告 — LoCoMo 单样本论文参数测试

**日期**: 2026-06-03

**目标**: 对 LoCoMo-10 数据集运行单样本（Sample 0, 199 QA pairs），使用与论文完全对齐的配置参数，验证改进效果并对比 baseline。

---

## 1 测试配置

| 参数 | 值 | 备注 |
|------|----|------|
| LLM | gpt-4o-mini-ca | chatanywhere 中转站 |
| Embedding | Qwen/Qwen3-Embedding-0.6B (1024d) | 本地 HuggingFace, 32768 ctx |
| WINDOW_SIZE | 20 | Paper: W=20 |
| OVERLAP_SIZE | 10 | Paper: 50% overlap (stride=10) |
| SEMANTIC_TOP_K | dynamic k ∈ [3, 20] | 根据查询复杂度自适应 |
| KEYWORD_TOP_K | dynamic (同 semantic) | |
| STRUCTURED_TOP_K | dynamic (同 semantic) | |
| Temperature | 0.0 | Paper: 0.0 确定性输出 |
| Reflection | Off (max_rounds=0) | Paper: 无反思 |
| ENABLE_PLANNING | True | Paper: 查询规划 |
| USE_STREAMING | False | 代理兼容 |
| USE_JSON_FORMAT | False | 避免 json_object 冲突 |

**数据集**: LoCoMo-10, Sample 0 (Caroline / Melanie) — 419 轮对话, 199 个 QA

---

## 2 执行概要

| 阶段 | 耗时 | 产出 |
|------|------|------|
| Memory Building | 681 s (11.4 min) | 488 memory entries from 419 轮对话 (14 个高密度窗口通过门控) |
| QA Phase (199 问) | 2,168 s (36.1 min) | 平均 10.9s/问 (检索 8.4s + 生成 2.5s) |
| **总计** | **~47.5 min** | 199/199 完成, CSV + JSON 已保存 |

---

## 3 评测指标说明

论文实验表格（Table 1）使用以下指标衡量答案质量：

| 指标 | 全称 | 衡量什么 | 说明 |
|------|------|---------|------|
| **F1** | Token-level F1 | 预测与参考答案的 token 集合重叠度 | 主指标，精确率与召回率的调和平均 |
| **ROUGE-1** | Recall-Oriented Understudy for Gisting Evaluation (unigram) | 单字词召回 | 答案覆盖了多少参考中的关键词 |
| **ROUGE-2** | ROUGE (bigram) | 连续双字词召回 | 词序流畅度，比 ROUGE-1 更严格 |
| **ROUGE-L** | ROUGE (Longest Common Subsequence) | 最长公共子序列 | 兼顾召回与词序 |
| **BLEU-1/2/3/4** | Bilingual Evaluation Understudy (1-4 gram) | n-gram 精确率 | 侧重预测的精度，越高越"押韵"参考 |
| **METEOR** | Metric for Evaluation of Translation with Explicit ORdering | 对齐召回+词形还原 | 比 BLEU 更关注语义而非字面匹配 |
| **BERTScore** | BERT-based Score | 语义相似度（向量空间） | 本次全部为 0（TeeTimestamped 缺少 isatty 属性） |
| **SBERT** | Sentence-BERT Similarity | 句级语义相似度 | 用 all-MiniLM-L6-v2 计算余弦相似度 |
| **ASR** | Adversarial Success Rate | C5 不可答问题正确识别率 | 新增：衡量对对抗性陷阱的抵抗力 |
| **Token Cost** | 检索上下文 token 数 | 检索效率 | 新增：Paper 要求的效率指标 |

**简单的理解**: F1 是"说对了多少词"，ROUGE 是"有没有漏掉关键词"，BLEU 是"用词和参考有多像"，METEOR 是"更聪明的词匹配"，ASR 是"能不能识破陷阱"。

---

## 4 总体结果

### 4.1 Overall Metrics

| 指标 | Mean | Std | 对比 Jun 1 | 简评 |
|------|------|-----|-----------|------|
| **F1** | **0.5372** | 0.3847 | **+8.3%** ↑ | 提升明显，主指标改善 |
| ROUGE-1 | 0.5608 | 0.3790 | +7.3% | 关键词召回改善 |
| ROUGE-2 | 0.4218 | 0.4284 | +6.0% | 连续词序匹配改善 |
| ROUGE-L | 0.5422 | 0.3795 | +7.4% | |
| BLEU-1 | 0.4839 | 0.3958 | +8.7% | |
| BLEU-4 | 0.3203 | 0.3905 | +5.3% | 精确 n-gram 匹配小幅提升 |
| METEOR | 0.4844 | 0.4022 | **+12.0%** | 语义级匹配大幅改善 |
| BERTScore | 0.0000 | 0.0000 | 不变 | ❌ isatty 问题未修复 |
| SBERT Sim. | 0.7087 | 0.3002 | +5.0% | 语义方向一致度提升 |

### 4.2 Per-Category Metrics

| Category | n | F1 | R-1 | R-2 | R-L | B-4 | METEOR | SBERT |
|----------|---|----|-----|-----|-----|-----|--------|-------|
| **1. Factual** 事实查询 | 32 | **0.3363** | 0.3674 | 0.0951 | 0.3062 | 0.0631 | 0.2391 | 0.5814 |
| **2. Temporal** 时间查询 | 37 | **0.5374** | 0.5349 | 0.4069 | 0.5349 | 0.1794 | 0.4750 | 0.7611 |
| **3. Reasoning** 推理查询 | 13 | **0.1242** | 0.1917 | 0.0256 | 0.1917 | 0.0279 | 0.0613 | 0.4246 |
| **4. Introspective** 内省查询 | 70 | **0.4644** | 0.5060 | 0.3358 | 0.4814 | 0.1814 | 0.4065 | 0.6606 |
| **5. Unanswerable** 不可回答 | 47 | **0.8963** | 0.8963 | 0.8936 | 0.8963 | 0.8940 | 0.8919 | 0.9044 |
| **Overall** | **199** | **0.5372** | **0.5608** | **0.4218** | **0.5422** | **0.3203** | **0.4844** | **0.7087** |

### 4.3 与旧配置的分项对比

| 类别 | 旧配置 F1 (Jun 1) | **论文参数 F1 (Jun 3)** | 变化 | 解读 |
|------|:----------------:|:---------------------:|:----:|------|
| **C1 Factual** | 0.2984 | **0.3363** | **+12.7%** | W=20 窗口更细，细粒度事实不易被稀释 |
| **C2 Temporal** | 0.5091 | **0.5374** | **+5.6%** | 时间戳检索稳定提升 |
| **C3 Reasoning** | 0.1138 | **0.1242** | **+9.1%** | 仍为最大短板，仅微弱改善 |
| **C4 Introspective** | 0.3684 | **0.4644** | **+26.1%** 🎯 | Qwen3 1024d 嵌入大幅改善心理/态度类语义匹配 |
| **C5 Unanswerable** | 0.9149 | **0.8963** | **-2.0%** ⚠️ | 轻微下降，5 个被对抗陷阱骗过 |

### 4.4 新增指标

| 指标 | 值 | 说明 |
|------|:---:|------|
| **Adversarial Success Rate (ASR)** | 0.8936 | 42/47 正确识别不可答问题，5 个掉入对抗陷阱 |
| **Token Cost (avg per Q)** | 911 tokens | 平均每次检索的上下文 + 提问 token 总数 |
| **Token Cost (total)** | 181,234 tokens | 全量 199 问的总检索 token 消耗 |

### 4.5 类别简评

- **Temporal (C2) F1=0.54**: 最强类别。时间戳信息在记忆中有明确锚点，检索准确率高。
- **Introspective (C4) F1=0.46**: **本次最大赢家** (+26%)。Qwen3 的 1024d 嵌入相比旧配置的 384d 大幅提升了语义细粒度匹配，人物心理/态度类的抽象查询受益最大。
- **Factual (C1) F1=0.34**: 中等，+12.7% 提升。W=20 窗口比 W=40 更聚焦，细粒度事实文档的重复/覆盖更充分。
- **Unanswerable (C5) F1=0.90 / ASR=0.89**: 良好但有退步。5 个对抗性样本被陷阱答案迷惑。ASR 作为直接衡量对抗鲁棒性的指标更有意义，89% 是一个合理基线。
- **Reasoning (C3) F1=0.12**: 仍然最弱。多步跨会话推理需要综合多个窗口的信息，当前检索策略对此类复杂查询支持不足。动态 k∈[3,20] 虽然拉到最高 20，但对分布式推理需要的"同时命中 A 和 B"的场景帮助有限。

---

## 5 已知问题

| 问题 | 影响 | 状态 |
|------|------|------|
| **BERTScore isatty 崩溃**：bert_score 库调用 `sys.stdout.isatty()`，但 `TeeTimestamped` 未实现该属性 | BERTScore 全部为 0，语义相似度指标不可用 | ❌ 新问题，待修复 |
| **C5 ASR 不完美 (89.4%)**：5/47 个 C5 问题被对抗性陷阱误导 | 对抗鲁棒性可进一步提升 | ⚠️ 待分析 |
| **C3 Reasoning 持续低迷 (0.12)**：多步跨会话推理仍是最大短板 | 整体 F1 被拉低约 0.02 | ⚠️ 需要检索策略改进 |
| **代理连接池泄漏**：httpx 残存 CLOSE-WAIT socket | 短程无影响，~2000+ 次调用可能耗尽 fd | ⚠️ 待修复 |
| **nohup 输出缓冲**：Python 管道重定向时默认为全缓冲 | 日志实时性差，需 `PYTHONUNBUFFERED=1` 运行 | ✅ 已绕开 (`-u` 标志) |

---

## 6 与旧配置的关键差异

| 参数 | 旧配置 (Jun 1) | 论文参数 (Jun 3) | 预期影响 |
|------|:--------------:|:----------------:|---------|
| WINDOW_SIZE | 40 | **20** | 更细粒度记忆，C1/C4 提升 |
| OVERLAP_SIZE | 2 (5%) | **10 (50%)** | 窗口间连续性增强 |
| SEMANTIC_TOP_K | 25 (固定) | **dynamic k ∈ [3, 20]** | 简单查询减少噪声，复杂查询保证召回 |
| Temperature | 0.1 | **0.0** | 输出完全确定 |
| Reflection | 2 rounds | **Off** | 减少 API 调用，消除冗余信息 |
| Embedding dim | 384 (all-MiniLM-L6-v2) | **1024 (Qwen3-0.6B)** | 语义检索质量大幅提升 |

---

## 7 总结

| 维度 | 结果 |
|------|------|
| Pipeline 完整性 | ✅ 199/199 全部完成，无崩溃 |
| **F1 主指标** | **0.5372 — 较旧配置 +8.3%** |
| 最大赢家类别 | Introspective (C4) +26.1% 🎯 |
| 最强类别 | Temporal (C2) 0.5374 |
| 最弱类别 | Reasoning (C3) 0.1242 |
| 新指标: ASR | 0.8936 (42/47 correct) |
| 新指标: Token Cost | 911 tokens/Q avg |
| 新故障 | BERTScore isatty 崩溃 |
| 下一步 | 修复 BERTScore → 分析 5 个 C5 失败 case → 全量 10 样本复现 |
