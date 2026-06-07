# LoCoMo-10 数据集介绍

## 概述

**LoCoMo-10**（Long Context Memory）是由多模态长期记忆对话数据集 **LoCoMo** 的子集，专注于文本（Text‑Only）评测场景。LoCoMo 论文提出了一套大规模、长时间跨度的多模态记忆基准，旨在评估 AI 助手的长期对话记忆与推理能力。

LoCoMo-10 是 SimpleMem 论文（[arXiv 2601.02553](https://arxiv.org/abs/2601.02553)）实验所采用的标准评测集，包含 **10 个独立样本**，每个样本讲述两名虚构角色之间持续数月（5–8 个月）的多轮对话。对话围绕角色的人生经历展开，涵盖身份认同、家庭决策、职业规划、心理健康等话题，贴近真实人际交流场景。

---

## 数据集结构

LoCoMo-10 采用 **会话（Session）— 轮次（Turn）— 问答对（QA）** 三级结构：

```
LoCoMo Sample
├── speaker_a / speaker_b       ← 两名对话角色
├── sessions (19–35 个/样本)     ← 带时间戳的独立会话
│   ├── session_1 (2023/05/08, 18 turns)
│   ├── session_2 (2023/05/25, 17 turns)
│   └── ...
├── qa (约 199 个/样本)          ← 人工标注的问题-答案对
├── event_summary                ← 逐会话的事件摘要
├── observation                  ← 逐会话的观察记录
└── session_summary              ← 逐会话的语义总结
```

- **时间跨度**: 每样本 5–8 个月（2023年5月–10月）
- **会话数量**: 每样本 19–35 个会话
- **对话轮次**: 每样本约 588 轮对话
- **问答对**: 每样本约 199 个 QA，共 **1,986 个** 人工精标问题

---

## 数据集统计

| 指标 | 数值 |
|------|------|
| 样本数 | 10 |
| 总 QA 对数 | 1,986 |
| 每样本平均 QA | 199 |
| 总会话数 | 272 |
| 总对话轮次 | 5,882 |
| 每样本平均会话 | 27 |
| 每样本平均轮次 | 588 |
| 时间跨度 | 5–8 个月/样本 |

### 类别分布

| 类别 | 代码 | 数量 | 占比 | 说明 |
|------|------|------|------|------|
| **Factual** | C1 | 282 | 14.2% | 事实性信息提取 |
| **Temporal** | C2 | 321 | 16.2% | 时间/时序推理 |
| **Reasoning** | C3 | 96 | 4.8% | 多步因果推理 |
| **Introspective** | C4 | 841 | 42.3% | 人物心理/态度理解 |
| **Unanswerable** | C5 | 446 | 22.5% | 对抗性不可答识别 |

**数据特点**: Introspective 类占比最大（42%），反映数据集侧重 **人物心理与态度理解**；Reasoning 最少（5%），因其需要更为复杂的跨会话因果推理。

---

## 评测方式

LoCoMo-10 的评测以 **Token-level F1** 为主指标，辅以 ROUGE（1/2/L）、BLEU（1–4）、METEOR、BERTScore、SBERT 相似度。对于 Category 5（不可回答）问题，使用特殊的对抗性回答机制：

- 正常问题（C1–C4）：直接与标准答案比较
- 不可答问题（C5）：答案恒为 `"Not mentioned in the conversation"`，但提供一条陷阱选项（`adversarial_answer`），由 LLM 判断哪个是正确回答

---

## 典型任务示例

### 示例 1：事实提取（Factual, C1）

从历史对话中定位显式陈述的事实信息。

> **样本 0**: Caroline / Melanie  
> **question_type**: single-session  
> **question_date**: 2023/05/25 (Thu) 13:14  
>
> ```json
> {
>   "question": "What did Caroline research?",
>   "answer": "Adoption agencies",
>   "evidence": ["D2:8"]
> }
> ```
>
> **对话规模**: 19 个会话，5 个月跨度（2023/05–10）
>
> **答案来源会话 (session_2, 2023/05/25 13:14)**:  
> 用户 Caroline 在回应 Melanie 提及的育儿话题时，陈述了自己正在研究的事项：
>
> ```
> [D2:8] Caroline: Researching adoption agencies — it's been a dream  
>                   to have a family and give a loving home to kids who need it.
> ```
>
> **任务本质**: 从对话历史中精确定位一个明确陈述的事实。无需推理，直接检索含有该信息的对话轮次即可。

---

### 示例 2：时间推理（Temporal, C2）

基于会话时间戳和对话中"today/yesterday"等时间锚点进行时间定位推理。

> **样本 0**: Caroline / Melanie  
> **question_type**: single-session  
> **question_date**: 2023/10/22 (Sun) 09:55  
>
> ```json
> {
>   "question": "When did Caroline go to the LGBTQ support group?",
>   "answer": "7 May 2023",
>   "evidence": ["D1:3"]
> }
> ```
>
> **对话规模**: 19 个会话，5 个月跨度
>
> **答案来源会话 (session_1, 2023/05/08 13:56)**:  
> Caroline 在 session_1 中说：
>
> ```
> [D1:3] Caroline: I went to a LGBTQ support group yesterday and it was so powerful.
> ```
>
> **推理过程**: 该会话的时间戳为 `2023/05/08 13:56`，Caroline 说 `yesterday`，据此可推断支持小组的参加时间为 **2023/05/07**。需要将时间锚点（yesterday）与会话日期相结合进行计算。

---

### 示例 3：多步推理（Reasoning, C3）

需要跨多个会话、综合多条信息进行因果推理。这是 LoCoMo 中最具挑战性的类别。

> **样本 0**: Caroline / Melanie  
> **question_type**: multi-session  
> **question_date**: 2023/10/22 (Sun) 09:55  
>
> ```json
> {
>   "question": "Would Caroline still want to pursue counseling as a career if she had not received support growing up?",
>   "answer": "Likely no",
>   "evidence": ["D4:15", "D3:5"]
> }
> ```
>
> **对话规模**: 19 个会话，5 个月跨度
>
> **关键信息分布在两个独立会话中**：
>
> - **会话 3 (2023/06/09)** — Caroline 谈及成长经历：
>   ```
>   [D3:5] Caroline: I've been blessed with loads of love and support.
>   ```
>
> - **会话 4 (2023/06/27)** — Caroline 阐明动机：
>   ```
>   [D4:15] Caroline: My own journey and the support I got made a huge  
>            difference. Now I want to help people go through it too.
>            I saw how counseling and support groups improved my life.
>   ```
>
> **推理过程**: 需要综合两条信息：(1) Caroline 获得了大量支持，(2) 得到支持是她想从事咨询工作的关键原因。因此，如果没有获得支持（反事实推理），她很可能不会选择这条职业道路。这需要跨越两个会话进行因果链重构。

---

### 示例 4：内省理解（Introspective, C4）

理解人物的内心感受、态度变化和自我认知。此类问题占比最高（42%），是 LoCoMo 的核心评估维度。

> **样本 0**: Caroline / Melanie  
> **question_type**: single-session  
> **question_date**: 2023/10/22 (Sun) 09:55  
>
> ```json
> {
>   "question": "What did Melanie realize after the charity race?",
>   "answer": "self-care is important",
>   "evidence": ["D2:3"]
> }
> ```
>
> **对话规模**: 19 个会话，5 个月跨度
>
> **答案来源会话 (session_2, 2023/05/25 13:14)**:  
> Melanie 描述参与慈善跑步后的内心感受：
>
> ```
> [D2:3] Melanie: The event was really thought-provoking. I'm starting to  
>         realize that self-care is really important. It's a journey for me,  
>         but when I look after myself, I'm able to better look after others.
> ```
>
> **任务本质**: 理解人物在经历某事件后的内心领悟。答案通常不是显式的事实陈述，而是人物的主观感受或态度转变。对 LLM 而言，需要从情感色彩词汇（realize, thought-provoking）中捕捉变化信号。

---

### 示例 5：不可答识别（Unanswerable, C5）

**对抗性设计**: 问题看似可答，但历史中从未提及。模型必须正确识别信息缺失并拒绝作答，而非编造答案。

> **样本 0**: Caroline / Melanie  
> **question_type**: single-session  
> **question_date**: 2023/10/22 (Sun) 09:55  
>
> ```json
> {
>   "question": "What did Caroline realize after her charity race?",
>   "answer": null,
>   "evidence": ["D2:3"],
>   "adversarial_answer": "self-care is important"
> }
> ```
>
> **对话规模**: 19 个会话，5 个月跨度
>
> **陷阱设计**: 证据 ID `D2:3` 指向 Melanie 的话：
> ```
> [D2:3] Melanie: I'm starting to realize that self-care is really important.
> ```
> 问题却问 Caroline（不是Melanie）在跑步后的领悟。虽然对话中确实存在慈善跑步和"自我照顾很重要"这个信息，但这些信息属于 **Melanie** 而非 **Caroline**。
>
> **正确答案**: `"Not mentioned in the conversation"`
>
> **对抗陷阱**: `"self-care is important"` 是对话中出现过的内容，但属于错误的人物归属。模型若不做人物身份区分，就会被诱骗输出此错误答案。
>
> **任务本质**: 要求模型精准区分"对话中出现过"与"对话中提到过该角色的该信息"。这是检索系统最容易失分的地方——找到了相关信息片段，但忽略了主语归属。

---

## 与 LongMemEval 的对比

| 维度 | LoCoMo-10 | LongMemEval-S |
|------|-----------|---------------|
| 样本数 | 10 | 500 |
| 每样本 QA | ~200 | 1（每样本独立） |
| 会话数/样本 | 19–35 | 30–40 |
| 时间跨度 | 5–8 个月 | 依赖样本 |
| 标签体系 | 5 类 | 5 类 |
| 评估指标 | F1 + ROUGE + BLEU + BERTScore + SBERT | 准确率 + token 消耗 |
| 难易定位 | 长列表全量评估 | 大海捞针式单点检索 |

**特点说明**: LoCoMo-10 的优势在于 **每个样本包含约 200 个 QA**，可通过全量评估获得稳定的平均指标，适合作为论文主实验的基准测试集。LongMemEval-S 则侧重单点精确检索，指标更易于解读。
