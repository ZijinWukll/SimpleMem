# SimpleMem — 论文复现指南

本仓库是 [arXiv 2601.02553](https://arxiv.org/abs/2601.02553) 的实验代码，包含三个子系统：
- **SimpleMem (text)** — 文本记忆：语义无损压缩 + 混合检索
- **Omni-SimpleMem** — 多模态记忆（文本/图片/音频/视频）
- **EvolveMem** — 自我进化检索（AutoResearch 闭环诊断调优）

## 安装

```bash
pip install -e ".[benchmark]"    # 安装 + benchmark 依赖
```

从 `config.py.example` 复制为 `config.py`，填入 API key 和模型名。

## 核心架构

```
simplemem/
├── core/                           # SimpleMem 文本记忆核心
│   ├── memory_builder.py           # Stage 1: 语义结构化压缩
│   ├── hybrid_retriever.py         # Stage 3: 意图感知检索
│   ├── answer_generator.py         # Stage 3: 答案生成
│   ├── database/vector_store.py    # LanceDB 向量存储
│   ├── models/memory_entry.py      # 数据类
│   └── utils/llm_client.py         # LLM API 封装
├── evolver/                        # EvolveMem 自我进化
├── multimodal/                     # Omni-SimpleMem 多模态
└── router.py                       # AutoMemory 统一路由

根目录实验入口:
├── main.py                         # SimpleMemSystem 交互测试
├── test_locomo10.py                # LoCoMo benchmark 评测
├── test_ref/                       # 数据加载 + 评分工具
│   ├── load_dataset.py
│   └── utils.py                    # F1/ROUGE/BERTScore/BLEU/METEOR
├── EvolveMem/
└── OmniSimpleMem/
```

**三阶段流水线**: `add_dialogue() → MemoryBuilder → VectorStore` (Stage 1-2), `ask() → HybridRetriever → AnswerGenerator` (Stage 3)

## 逐级复现计划

### Done ✅
- **Day 1** — 环境搭建 + 最小闭环验证（2条对话，3个 QA，全部通过）
- 环境：WSL2 Ubuntu, Python 3.14, chatanywhere API (gpt-4o-mini-ca), all-MiniLM-L6-v2 (384d), LanceDB + FTS

### Next
- **Day 2** — 核心模块代码阅读 + 拆解调试
  1. 读 `memory_builder.py` — 对话分割、语义压缩、摘要/实体/关键词提取
  2. 读 `hybrid_retriever.py` — 查询规划、三重搜索、智能反思
  3. 读 `answer_generator.py` — prompt 与上下文组装
  4. 读 `llm_client.py` — LLM 调用封装与消息格式
  5. 为每个模块写独立调试脚本，记录中间输出、LLM 调用次数、潜在问题
- **Day 3** — LoCoMo 单样本调试（`test_locomo10.py --num-samples 1`）
- **Day 4** — LoCoMo 全量复现 + 指标评估
- **Optional** — EvolveMem / Omni-SimpleMem

### 基本原则
1. **先调函数，再跑完整实验** — 逐层验证 pipeline 正确性
2. **写小脚本调试，不改源代码**
3. **逐级递进**: minimal pipeline → 模块拆解 → 单样本 → 全量

## 实验配置说明

| 参数 | 说明 |
|------|------|
| `OPENAI_API_KEY/LLM_MODEL/OPENAI_BASE_URL` | LLM API 配置 |
| `EMBEDDING_MODEL/DIMENSION` | 本地 embedding（HuggingFace） |
| `WINDOW_SIZE/OVERLAP_SIZE` | 记忆构建窗口（默认 40/2） |
| `SEMANTIC/KEYWORD/STRUCTURED_TOP_K` | 三重检索 top-k（25/5/5） |
| `ENABLE_PLANNING/REFLECTION` | 查询规划 + 智能反思 |
| `MAX_REFLECTION_ROUNDS` | 反思轮次（默认 2） |
| `ENABLE_PARALLEL_PROCESSING/RETRIEVAL` | 并行加速开关 |

配置优先级：`config.py` > 环境变量 > settings.py 默认值。

## 注意事项

- 主指标 token-level F1，辅以 BERTScore/ROUGE/BLEU/METEOR
- 评测 LLM 调用量较大，先用 `--num-samples 1` 调试
- 数据集路径默认 `test_ref/locomo10.json`，可通过 `--dataset` 指定
- `simplemem.optimize()` 是 EvolveMem 退化模式，复现数据用 `EvolveMem/run_evolution.py`
