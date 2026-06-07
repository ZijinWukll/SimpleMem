# 下一步计划

## 已完成 (Today, June 1)

### 第一次单样本测试 (默认配置)
- 数据集：LoCoMo-10 (1 sample, 199 QA pairs)
- 配置：WINDOW_SIZE=40, OVERLAP_SIZE=2, SEMANTIC_TOP_K=25, temperature=0.1, reflection=on
- 结果：Overall F1=0.4958, ROUGE-L=0.5050, BLEU-4=0.3043
- 结果文件：`results/singlesample_metrics.csv`, `locomo10_test_1sample.json`

### 已修复的问题
| 问题 | 修复 |
|------|------|
| JSON format 崩溃 | `USE_JSON_FORMAT = False` |
| 流式挂起 (代理) | `USE_STREAMING = False` |
| NLTK punkt_tab 缺失 | 脚本中添加下载 |
| BERTScore 为 0 | 手动下载 roberta-large 模型 |
| FTS 索引未创建 | `use_tantivy=True` → `False` |
| 温度 0.1→0.0 | `memory_builder.py` 两处 |
| WINDOW_SIZE 40→10 | `config.py` |
| OVERLAP_SIZE 2→5 | `config.py` |
| SEMANTIC_TOP_K 25→20 | `config.py` |
| Reflection 禁用 | `ENABLE_REFLECTION = False` |
| 旧 LanceDB 数据库 | 已删除 (`rm -rf lancedb_data/`) |

---

## 明天计划 (June 2)

### Step 1: 运行论文标准版单样本测试

```bash
cd /home/agentor/user_wuzijin/SimpleMem
source venv/bin/activate

# 确认 lancedb_data/ 已删除（重建会自动创建新索引）
ls lancedb_data/  # 应该不存在

# 运行测试（已配置好全部论文参数）
nohup python test_locomo10.py --num-samples 1 > log/locomo10_paper_1sample.log 2>&1 &

# 监控进度
tail -f log/locomo10_paper_1sample.log
```

### Step 2: 对比两次结果

| 指标 | 默认配置 (已跑) | 论文标准 (明天跑) | 预期变化 |
|------|----------------|------------------|----------|
| WINDOW_SIZE | 40 | 10 | 更细粒度记忆 |
| OVERLAP_SIZE | 2 (5%) | 5 (50%) | 更多跨窗口连续性 |
| SEMANTIC_TOP_K | 25 | 20 | 减少噪声 |
| Temperature | 0.1 | 0.0 | 输出更确定 |
| Reflection | 2 rounds | Off | 减少 API 调用 |
| FTS 检索 | 崩溃 (0 结果) | 正常 | 额外关键词召回 |

**预期**: 论文参数会提升细粒度事实类 (C1) 和推理类 (C3) 的 F1，但可能小幅降低 temporal (C2) 的召回。

### Step 3: 生成论文格式表格

从结果 JSON 提取：
```bash
python3 -c "
import json
with open('locomo10_test_1sample.json') as f:
    data = json.load(f)
# 输出 CSV
...
"
```

---

## 遗留问题

### 低优先级 (不影响核心指标)
1. **代理连接池泄漏** (CLOSE-WAIT) — httpx 连接池不会主动清理，~2000+ 次 LLM 调用后可能耗尽 fd。修复：给 OpenAI client 加 `http_client=httpx.Client(timeout=..., limits=Limits(...))`
2. **Embedding 384d→1536d** — 需要 OpenAI `text-embedding-3-small` API 访问。当前本地模型 `all-MiniLM-L6-v2` 质量较低。如果中转站支持 embedding API，改 `config.py` 配置即可
3. **Dynamic top-k** — 论文使用 `k ∈ [3, 20]` 动态检索，当前固定 `SEMANTIC_TOP_K=20`。需要实现查询复杂度评估器

### 可选扩展
- **EvolveMem** — 自我进化检索（AutoResearch 闭环）
- **Omni-SimpleMem** — 多模态记忆
- **全量 10 样本复现** — 单样本验证通过后，移除 `--num-samples 1` 跑全部
