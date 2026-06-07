# SimpleMem 实验报告 — LoCoMo 单样本第一次测试（默认配置）

**日期**: 2026-06-01  

**目标**: 对 LoCoMo-10 数据集运行单样本（Sample 0, 199 QA pairs）端到端评测，验证 pipeline 完整性，记录 baseline 指标，发现运行时问题。

---

## 1 测试配置

| 参数 | 值 | 备注 |
|------|----|------|
| LLM | gpt-4o-mini-ca | chatanywhere 中转站 |
| Embedding | all-MiniLM-L6-v2 (384d) | 本地 HuggingFace |
| WINDOW_SIZE | 40 | |
| OVERLAP_SIZE | 2 | 步长 38，重叠 5% |
| SEMANTIC_TOP_K | 25 | |
| Temperature | 0.1 | |
| Reflection | 2 rounds | |
| USE_STREAMING | False | 代理兼容 |
| USE_JSON_FORMAT | False | 避免 json_object 冲突 |

**数据集**: LoCoMo-10, Sample 0 — 419 轮对话, 199 个 QA

---

## 2 执行概要

| 阶段 | 耗时 | 产出 |
|------|------|------|
| Memory Building | 348 s (5.8 min) | 274 memory entries from 419 轮对话 |
| QA Phase (199 问) | 2,940 s (49 min) | 平均 14.8s/问 |
| **总计** | **~55 min** | 199/199 完成 |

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
| **BERTScore** | BERT-based Score | 语义相似度（向量空间） | 不受字面表达限制，本次全部为 0（模型未下载） |
| **SBERT** | Sentence-BERT Similarity | 句级语义相似度 | 用 all-MiniLM-L6-v2 计算余弦相似度 |

**简单的理解**: F1 是"说对了多少词"，ROUGE 是"有没有漏掉关键词"，BLEU 是"用词和参考有多像"，METEOR 是"更聪明的词匹配"。

---

## 4 总体结果

### 4.1 Overall Metrics

| 指标 | Mean | Std | 简评 |
|------|------|-----|------|
| **F1** | **0.4958** | 0.4011 | 约一半词汇与参考一致 |
| ROUGE-1 | 0.5227 | 0.3965 | 单字词召回尚可 |
| ROUGE-2 | 0.3980 | 0.4313 | 连续词序匹配一般 |
| ROUGE-L | 0.5050 | 0.3981 | |
| BLEU-1 | 0.4451 | 0.4021 | |
| BLEU-4 | 0.3043 | 0.3995 | 精确 n-gram 匹配较低 |
| METEOR | 0.4325 | 0.4076 | |
| BERTScore | 0.0000 | 0.0000 | ❌ 模型未下载 |
| SBERT Sim. | 0.6748 | 0.3134 | 语义上整体相似 |

**总体**: F1 ≈ 0.50，Std ≈ 0.40 — 说明有的问题回答很好（F1=1.0），有的完全答不上（F1=0.0），方差很大。SBERT 0.67 说明语义方向大致正确，但具体措辞匹配度不高。

### 4.2 Per-Category Metrics

| Category | n | F1 | R-1 | R-2 | R-L | B-4 | METEOR | SBERT |
|----------|---|----|-----|-----|-----|-----|--------|-------|
| **1. Factual** 事实查询 | 32 | 0.2984 | 0.3298 | 0.1111 | 0.2807 | 0.0742 | 0.1629 | 0.5609 |
| **2. Temporal** 时间查询 | 37 | 0.5091 | 0.5091 | 0.3981 | 0.5091 | 0.1611 | 0.4239 | 0.7311 |
| **3. Reasoning** 推理查询 | 13 | 0.1138 | 0.1574 | 0.0256 | 0.1434 | 0.0256 | 0.0657 | 0.4059 |
| **4. Introspective** 内省查询 | 70 | 0.3684 | 0.4227 | 0.2513 | 0.3973 | 0.1271 | 0.3069 | 0.5823 |
| **5. Unanswerable** 不可回答 | 47 | 0.9149 | 0.9149 | 0.9149 | 0.9149 | 0.9149 | 0.9112 | 0.9200 |
| **Overall** | **199** | **0.4958** | **0.5227** | **0.3980** | **0.5050** | **0.3043** | **0.4325** | **0.6748** |

**类别定义**（来自 LoCoMo 论文）:
- **Factual** (C1): 事实性问题，如 "What is Caroline's relationship status?" — 需要从记忆中提取具体事实
- **Temporal** (C2): 时间性问题，如 "When did Caroline go to the LGBTQ support group?" — 需要定位事件时间
- **Reasoning** (C3): 多步推理问题，如 "Would Caroline still want to pursue counseling if she hadn't received support?" — 需要结合上下文推理
- **Introspective** (C4): 心理/感受类问题，如 "What does Melanie think about Caroline's decision to adopt?" — 需要理解人物态度
- **Unanswerable** (C5): 对抗性问题，答案恒为 "Not mentioned in the conversation"

**数据分布**: Introspective (35%) 和 Unanswerable (24%) 占比最高，Reasoning (7%) 最少。

### 4.3 类别简评

- **Temporal (C2) F1=0.51**: 表现最好。时间信息在记忆中有明确时间戳，检索和回答相对容易。
- **Factual (C1) F1=0.30**: 中等。事实分布在大量对话中，40 轮窗口跨度大，细粒度事实可能被掩盖。
- **Introspective (C4) F1=0.37**: 中等。LLM 能捕捉人物态度，但措辞和参考的词汇重叠度不高。
- **Reasoning (C3) F1=0.11**: 最弱。多步推理需要跨窗口综合信息，当前配置的窗口策略和检索深度对此类问题支持不足。
- **Unanswerable (C5) F1=0.91**: 接近完美。模型能正确识别"对话中没有相关信息"的场景。

**关键观察**: C1+F1=0.30 和 C3+F1=0.11 是明显的短板。论文参数的 WINDOW_SIZE=10 和 50% 重叠预期能提升这两个类别的表现。

---

## 5 已知问题

| 问题 | 影响 | 状态 |
|------|------|------|
| **FTS 检索全部失败**：Tantivy 已移除导致 inverted index 未创建，199 次 keyword search 全部报错 | 关键词召回为 0，降低检索全面性 | ✅ 已修复 (`use_tantivy=False`) |
| **BERTScore 全部为 0**：roberta-large 模型未下载，通过 hf-mirror 连接失败 | 语义相似度指标不可用 | ✅ 已修复 (手动下载模型) |
| **Streaming 挂起**：httpx SSE 经代理导致 CLOSE-WAIT 泄漏 | 首次使用时阻塞 3 分钟 | ✅ 已修复 (`USE_STREAMING=False`) |
| **JSON format 冲突**：`json_object` 强制返回 dict，但 parser 期望 array | MemoryBuilder 产出 0 条 | ✅ 已修复 (`USE_JSON_FORMAT=False`) |
| **代理连接池泄漏**：httpx 残存 CLOSE-WAIT socket | 短程无影响，~2000+ 次调用可能耗尽 fd | ⚠️ 待修复 |

---

## 6 与论文参数的关键差异

| 参数 | 本次值 | 论文值 | 预期影响 |
|------|--------|--------|---------|
| WINDOW_SIZE | 40 | 10 | 40 轮窗口使细粒度事实被稀释 |
| OVERLAP_SIZE | 2 (5%) | 5 (50%) | 低重叠导致跨窗口信息连续性不足 |
| SEMANTIC_TOP_K | 25 | 20 (dynamic) | 可能引入噪声 |
| Temperature | 0.1 | 0.0 | 输出轻微随机，影响不大 |
| Reflection | 2 rounds | Off | 额外 API 调用，在不足时有帮助 |
| Embedding dim | 384 | 1536 | 检索质量受限 |

所有差异已在 `config.py` 和 `memory_builder.py` 中修改为论文标准（详见 `docs/next_steps.md`）。

---

## 7 总结

| 维度 | 结果 |
|------|------|
| Pipeline 完整性 | ✅ 199/199 全部完成，无崩溃 |
| F1 主指标 | 0.496 — 合理的 baseline |
| 最强类别 | Temporal (0.51) |
| 最弱类别 | Reasoning (0.11) |
| 关键故障 | FTS + BERTScore 两项全部失效 → 均已修复 |
| 下一步 | 清理数据库 → 按论文参数重跑单样本 → 对比两次指标差异 |
