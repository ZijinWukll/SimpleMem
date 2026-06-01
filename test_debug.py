"""SimpleMem 全链路调试 — MemoryBuilder → HybridRetriever → AnswerGenerator 完整串联"""

import os
import sys
import io
import json
import contextlib
import atexit
from datetime import datetime
from pathlib import Path
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from simplemem.core.models.memory_entry import Dialogue, MemoryEntry
from simplemem.core.utils.llm_client import LLMClient
from simplemem.core.database.vector_store import VectorStore
from simplemem.core.memory_builder import MemoryBuilder
from simplemem.core.hybrid_retriever import HybridRetriever
from simplemem.core.answer_generator import AnswerGenerator
from simplemem.core.settings import settings as cfg

# ── helpers ──────────────────────────────────────────────────────────
def short(text: str, n: int = 80) -> str:
    return text if len(text) <= n else text[:n] + "…"

def section(title: str, char: str = "═", width: int = 62):
    print(f"\n{char * width}")
    print(f" {title}")
    print(f"{char * width}")

def sub(title: str):
    print(f"\n  ◆ {title}")


class TeeTimestamped:
    def __init__(self, stream, log_path: Path):
        self.stream = stream
        self.log_file = log_path.open("w", encoding="utf-8")
        self._buffer = ""

    def write(self, data: str) -> int:
        self.stream.write(data)
        self._buffer += data
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            self.log_file.write(f"{ts} {line}\n")
        return len(data)

    def flush(self) -> None:
        self.stream.flush()
        self.log_file.flush()

    def close(self) -> None:
        if self._buffer:
            ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            self.log_file.write(f"{ts} {self._buffer}\n")
        self.log_file.close()


# ── log 输出 ─────────────────────────────────────────────────────────
log_dir = Path("log")
log_dir.mkdir(exist_ok=True)
log_path = log_dir / f"{datetime.now():%Y%m%d_%H%M%S}_full_pipeline_debug.log"
tee = TeeTimestamped(sys.stdout, log_path)
sys.stdout = tee
atexit.register(lambda: (tee.close(), setattr(sys, "stdout", tee.stream)))


# ── token 统计 ───────────────────────────────────────────────────────
token_stats = {"input": 0, "output": 0}

def count_tokens(text: str) -> int:
    if not text:
        return 0
    try:
        import tiktoken
        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))
    except Exception:
        return max(1, len(text) // 4)


# ═════════════════════════════════════════════════════════════════════
#  初始化
# ═════════════════════════════════════════════════════════════════════
section("配置")
print(f"  LLM:              {cfg.LLM_MODEL}")
print(f"  Embedding:        {cfg.EMBEDDING_MODEL} ({cfg.EMBEDDING_DIMENSION}d)")
print(f"  Planning:         {cfg.ENABLE_PLANNING}")
print(f"  Reflection:       {cfg.ENABLE_REFLECTION}  (max {cfg.MAX_REFLECTION_ROUNDS} rounds)")
print(f"  Database:         lancedb_data_debug")

llm_client = LLMClient()
vector_store = VectorStore(db_path="./lancedb_data_debug", table_name="memory_entries_debug")
vector_store.clear()

# Patch LLM 计数
_orig_chat = llm_client.chat_completion

def _counting_chat_completion(messages, **kwargs):
    input_text = "\n".join(m.get("content", "") for m in messages)
    token_stats["input"] += count_tokens(input_text)
    response = _orig_chat(messages, **kwargs)
    token_stats["output"] += count_tokens(response)
    return response

llm_client.chat_completion = _counting_chat_completion


# ═════════════════════════════════════════════════════════════════════
#  Step 1: MemoryBuilder — 对话 → 结构化记忆
# ═════════════════════════════════════════════════════════════════════
section("Step 1: MemoryBuilder — 从对话构建记忆")

builder = MemoryBuilder(
    llm_client=llm_client,
    vector_store=vector_store,
    enable_parallel_processing=False,
)

dialogues = [
    Dialogue(dialogue_id=1, speaker="Alice", content="Bob, let's meet at Starbucks tomorrow at 2pm to discuss the new product", timestamp="2025-11-15T14:30:00"),
    Dialogue(dialogue_id=2, speaker="Bob", content="Okay, I'll prepare the materials", timestamp="2025-11-15T14:31:00"),
    Dialogue(dialogue_id=3, speaker="Alice", content="Remember to bring the market research report from last time", timestamp="2025-11-15T14:32:00"),
]

# 静默执行 MemoryBuilder
with contextlib.redirect_stdout(io.StringIO()):
    for d in dialogues:
        builder.add_dialogue(d, auto_process=False)
    builder.process_remaining()

memories = vector_store.get_all_entries()
print(f"\n  生成了 {len(memories)} 条记忆")
for i, m in enumerate(memories, 1):
    print(f"  [{i}] {short(m.lossless_restatement, 120)}")
    info = []
    if m.timestamp: info.append(f"时间={m.timestamp}")
    if m.location: info.append(f"地点={m.location}")
    if m.persons: info.append(f"人物={', '.join(m.persons)}")
    if info: print(f"      {' | '.join(info)}")


# ═════════════════════════════════════════════════════════════════════
#  Step 2: HybridRetriever — 检索
# ═════════════════════════════════════════════════════════════════════
section("Step 2: HybridRetriever — 混合检索")

retriever = HybridRetriever(
    llm_client=llm_client,
    vector_store=vector_store,
    enable_parallel_retrieval=False,
)

questions = [
    "When and where will Alice and Bob meet?",
    "What will Bob bring?",
    "What will they discuss?",
]

retrieved = []
for idx, q in enumerate(questions, 1):
    sub(f"Q{idx}: {q}")
    # 静默执行检索（规划+三重搜索+反思的内部日志不展示）
    with contextlib.redirect_stdout(io.StringIO()):
        results = retriever.retrieve(q)
    retrieved.append(results)
    print(f"  命中: {len(results)} 条记忆")
    for j, m in enumerate(results, 1):
        print(f"    [{j}] {short(m.lossless_restatement, 110)}")


# ═════════════════════════════════════════════════════════════════════
#  Step 3: AnswerGenerator — 答案生成
# ═════════════════════════════════════════════════════════════════════
section("Step 3: AnswerGenerator — 答案生成")

generator = AnswerGenerator(llm_client=llm_client)
answers = []

for idx, (q, ctx) in enumerate(zip(questions, retrieved), 1):
    sub(f"Q{idx}: {q}")
    print(f"  上下文: {len(ctx)} 条记忆")

    # 展示格式化后的上下文
    context_str = generator._format_contexts(ctx)
    for line in context_str.split("\n"):
        print(f"    {line}")

    # 生成答案
    answer = generator.generate_answer(q, ctx)
    answers.append({"question": q, "answer": answer})

    # 解析并展示
    try:
        parsed = json.loads(answer) if isinstance(answer, str) and answer.strip().startswith("{") else None
    except json.JSONDecodeError:
        parsed = None

    if parsed:
        print(f"  → reasoning: {short(parsed.get('reasoning', '—'), 80)}")
        print(f"  → answer:    {parsed.get('answer', '—')}")
    else:
        print(f"  → {short(answer, 120)}")


# ═════════════════════════════════════════════════════════════════════
#  总结
# ═════════════════════════════════════════════════════════════════════
section("总结")

print(f"\n  LLM 调用统计")
print(f"    Input tokens:  {token_stats['input']:>6}")
print(f"    Output tokens: {token_stats['output']:>6}")
print(f"    总计:          {token_stats['input'] + token_stats['output']:>6}")

print(f"\n  问答结果")
for item in answers:
    print(f"  Q: {item['question']}")
    try:
        parsed = json.loads(item["answer"]) if isinstance(item["answer"], str) and item["answer"].strip().startswith("{") else None
    except json.JSONDecodeError:
        parsed = None
    if parsed:
        print(f"  A: {short(parsed.get('answer', '—'), 80)}")
    else:
        print(f"  A: {short(item['answer'], 80)}")
    print()

print(f"{'═' * 62}")
print(f"  调试完成 — 日志已保存: {log_path.name}")
print(f"{'═' * 62}")
