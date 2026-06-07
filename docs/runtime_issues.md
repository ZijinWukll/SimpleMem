---
name: runtime-issues
description: Bugs and runtime issues encountered during single-sample test run — to fix before full reproduction
metadata:
  type: project
---

## Issues Found During Single-Sample Test (PID 11895, 10832, 8554)

### 1. NLTK `punkt_tab` Missing (CRASH)

**Symptom**: Process crashed on first QA metrics calculation:
```
LookupError: Resource 'punkt_tab' not found.
  >>> nltk.download('punkt_tab')
```

**Root Cause**: NLTK 3.9+ renamed `punkt` to `punkt_tab`. Script only downloads `punkt` and `wordnet`.

**Fix Applied**: Added `nltk.download('punkt_tab', quiet=True)` to:
- `test_locomo10.py` line 30
- `test_ref/utils.py` line 22
- Also ran manual download in venv

**Verification**: Run `python -c "from nltk.tokenize import word_tokenize; print(word_tokenize('hello world'))"`

---

### 2. `USE_JSON_FORMAT=True` with OpenAI `json_object` Mode (BLOCKER)

**Symptom**: Memory builder produced 0 entries:
```
All 3 attempts failed to parse LLM response: Expected JSON array but got: <class 'dict'>
Generated 0 memory entries
```

**Root Cause**: `config.py` had `USE_JSON_FORMAT = True`, which sets `response_format={"type": "json_object"}`. OpenAI's `json_object` mode **forces** the response to be a JSON object (dict starting with `{`), but `memory_builder.py`'s `_parse_llm_response()` expects a JSON **array** (list starting with `[`). The prompt explicitly asks for an array, but `json_object` wraps it in a dict.

**Fix Applied**: Set `USE_JSON_FORMAT = False` in `config.py`. LLM returns free text; `extract_json()` parses array from it successfully.

**Note**: This is a design conflict in the codebase — the setting exists but the prompts and parsers don't support json_object mode for array outputs.

---

### 3. Streaming Mode (`USE_STREAMING=True`) Hangs with Proxy

**Symptom**: Process stuck at "Processing window: 40 dialogues (processed 0 so far)" for 3+ minutes. Connection shows CLOSE-WAIT sockets from httpx connection pool leaks.

**Root Cause**: The environment has `http_proxy=http://114.212.84.90:10811` (system proxy). The OpenAI streaming API (SSE) through this proxy causes httpx connections to leak into CLOSE-WAIT state. With `USE_STREAMING=False`, the non-streaming POST requests work normally (single request-response, no SSE).

**Fix Applied**: Set `USE_STREAMING = False` in `config.py`.

**How to detect**: Check `ss -tpn | grep <pid>` for CLOSE-WAIT connections to the proxy.

---

### 4. BERTScore Returns 0.0 Silently ✅ FIXED

**Symptom**: BERTScore always returns 0.0. Log showed two errors:
- `We couldn't connect to 'https://hf-mirror.com' to load the files`
- `roberta-large does not appear to have a file named pytorch_model.bin or model.safetensors`

**Root Cause**: `roberta-large` model not cached locally. The proxy/hf-mirror connection failed during the test run, causing `calculate_bert_scores()` to catch the exception and return 0.0 silently.

**Fix Applied**: Ran `bert_score.score(['test'], ['test'], lang='en', verbose=True)` manually with proxy configured — downloaded roberta-large (~1.5GB) to HF cache. Verified: BERTScore returns correct values (P=1.0, R=1.0, F1=1.0) on identical strings.

- [ ] ~~Investigate and fix BERTScore model loading~~ ✅ Done

---

### 5. Keyword Search FTS Error (Non-Critical) ✅ FIXED

**Symptom**: Log shows repeatedly:
```
Error during keyword search: lance error: Invalid user input: Cannot perform full text search unless an INVERTED index has been created on at least one column
```

**Root Cause**: LanceDB v0.30+ removed Tantivy backend. `vector_store.py` line 92 used `use_tantivy=True`, which silently failed in `create_fts_index()`, so no inverted index was created.

**Impact**: Keyword search always returns 0 results. Semantic and structured search still work fine.

**Fix Applied**: Changed `use_tantivy=True` → `use_tantivy=False` in `vector_store.py:92`. Now uses native LanceDB inverted index.

- [ ] ~~Create inverted index or remove keyword search~~ ✅ Done

---

### 6. Proxy Connection Pool Leaks (Stability)

**Symptom**: After several API calls through proxy `114.212.84.90:10811`, connections accumulate in CLOSE-WAIT state. Over many calls, this could exhaust file descriptors.

**Root Cause**: The httpx connection pool doesn't properly clean up connections closed by the proxy server. Environment has `http_proxy` and `https_proxy` set.

**Current Workaround**: Works for single-sample test with ~200 API calls. For full 10-sample test (~2000+ API calls), could cause fd exhaustion.

**Fix needed**: 
- Add proper connection timeout settings to the OpenAI client
- Or configure httpx to limit pool size and force connection recycling
- Or use environment variable `no_proxy` for internal requests

---

## Fix Checklist for Next Run

- [x] `USE_JSON_FORMAT` — set to `False` ✅
- [x] `USE_STREAMING` — set to `False` ✅  
- [x] `nltk.download('punkt_tab')` — added to scripts ✅
- [x] BERTScore 0.0 — downloaded roberta-large model manually ✅
- [x] FTS keyword search error — changed `use_tantivy=True` → `use_tantivy=False` ✅
- [ ] Proxy connection pool — add timeout settings to LLM client (still open, minor)
- [ ] WINDOW_SIZE 40→10 ✅ (config.py)
- [ ] OVERLAP_SIZE 2→5 ✅ (config.py)
- [ ] SEMANTIC_TOP_K 25→20 ✅ (config.py)
- [ ] Temperature 0.1→0.0 ✅ (memory_builder.py)
- [ ] ENABLE_REFLECTION True→False ✅ (config.py)
