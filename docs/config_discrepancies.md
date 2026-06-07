---
name: config-discrepancies
description: Current config.py vs paper (arXiv 2601.02553) Table 6 discrepancies — to fix for paper-standard reproduction
metadata:
  type: project
---

## Stage 1: Semantic Structured Compression

| Parameter | Paper (Table 6) | Current config.py | Fix needed |
|-----------|----------------|-------------------|------------|
| WINDOW_SIZE | 10 turns | 10 ✅ | Fixed — changed to 10 |
| OVERLAP_SIZE (stride) | 5 (50% overlap, stride=5) | 5 ✅ | Fixed — changed to 5 (stride=5) |
| Temperature (memory builder) | 0.0 | 0.0 ✅ | Fixed — changed both occurrences in memory_builder.py |
| USE_JSON_FORMAT | Strict JSON schema | False | Already broken with json_object mode; keep False for now |

**Why**: Paper uses small windows (10 turns) with 50% overlap for fine-grained memory extraction. Current 40-turn window with 5% overlap loses granularity and cross-window continuity.

## Stage 2: Online Semantic Synthesis

| Parameter | Paper (Table 6) | Current | Fix needed |
|-----------|----------------|---------|------------|
| EMBEDDING_MODEL | text-embedding-3-small (1536d) | all-MiniLM-L6-v2 (384d) | Yes — if OpenAI API access available, switch; otherwise accept lower dimension |
| Consolidation Threshold (τ_cluster) | 0.85 | Not implemented in code | Check if Stage 2 is fully implemented |
| Temporal Decay (λ) | 0.1 | Not implemented in code | Check if Stage 2 is fully implemented |

**Why**: 384d vs 1536d embedding causes ~4× information loss in semantic search. Embedding quality directly impacts retrieval recall.

## Stage 3: Adaptive Retrieval

| Parameter | Paper (Table 6) | Current | Fix needed |
|-----------|----------------|---------|------------|
| Semantic Top-K | dynamic k ∈ [3, 20] | 20 ✅ | Fixed — reduced to 20 max (static, no dynamic k impl.) |
| Keyword Top-K | Unified k (no separate) | 5 | Consider unifying with semantic |
| Structured Top-K | Unified k (no separate) | 5 | Consider unifying with semantic |
| Re-ranking | Disabled | Not implemented | ✅ Already matches |
| ENABLE_PLANNING | Query complexity estimator | True | ✅ Matches |
| ENABLE_REFLECTION | Not mentioned in paper | False ✅ | Disabled to match paper |
| MAX_REFLECTION_ROUNDS | N/A | 0 ✅ | Set to 0 (reflection disabled) |

**Why**: Paper uses adaptive k (query-dependent depth). Fixed top_k=25 may retrieve excessive irrelevant context. Reflection is an undocumented addition that increases API cost.

## Impact Summary

Fixing in order of expected impact on F1:
1. WINDOW_SIZE=40→10 and OVERLAP_SIZE=2→5 (largest impact — changes memory granularity)
2. EMBEDDING_MODEL 384d→1536d (large impact — retrieval quality)
3. SEMANTIC_TOP_K=25→20 (medium impact — relevance vs recall tradeoff)
4. Temperature 0.1→0.0 (small impact — output consistency)
5. Disable ENABLE_REFLECTION (medium impact — reduces API calls, may change F1)

**Why:** Fixed in this session after first single-sample run, documented for next iteration.

**How to apply:**
- Edit `/home/agentor/user_wuzijin/SimpleMem/config.py` (WINDOW_SIZE, OVERLAP_SIZE, SEMANTIC_TOP_K)
- Edit `/home/agentor/user_wuzijin/SimpleMem/simplemem/core/memory_builder.py` lines 212 and 419 (temperature)
- Edit `/home/agentor/user_wuzijin/SimpleMem/config.py` (ENABLE_REFLECTION=False, MAX_REFLECTION_ROUNDS=0) if disabling reflection
- EMBEDDING_MODEL change requires OpenAI API or accept lower dimension
