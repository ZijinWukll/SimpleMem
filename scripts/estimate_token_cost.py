"""
Estimate token costs for the 5-sample SimpleMem experiment using tiktoken.
Reconstructs each prompt type with representative content and counts tokens.
"""
import tiktoken
import json

enc = tiktoken.encoding_for_model("gpt-4.1-mini")

# ============================================================
# Representative prompt templates (from actual code)
# ============================================================

# --- Memory Extraction Prompt (memory_builder.py:245) ---
MEMORY_SYSTEM = "You are a professional information extraction assistant, skilled at extracting structured, unambiguous information from conversations. You must output valid JSON format."

MEMORY_USER_TEMPLATE = """
Your task is to extract all valuable information from the following dialogues and convert them into structured memory entries.



[Current Window Dialogues]
{dialogue_text}

[Requirements]
1. **Complete Coverage**: Generate enough memory entries to ensure ALL information in the dialogues is captured
2. **Force Disambiguation**: Absolutely PROHIBIT using pronouns (he, she, it, they, this, that) and relative time (yesterday, today, last week, tomorrow)
3. **Lossless Information**: Each entry's lossless_restatement must be a complete, independent, understandable sentence
4. **Precise Extraction**:
   - keywords: Core keywords (names, places, entities, topic words)
   - timestamp: Absolute time in ISO 8601 format (if explicit time mentioned in dialogue)
   - location: Specific location name (if mentioned)
   - persons: All person names mentioned
   - entities: Companies, products, organizations, etc.
   - topic: The topic of this information

[Output Format]
Return a JSON array, each element is a memory entry:

```json
[
  {{
    "lossless_restatement": "Complete unambiguous restatement (must include all subjects, objects, time, location, etc.)",
    "keywords": ["keyword1", "keyword2", ...],
    "timestamp": "YYYY-MM-DDTHH:MM:SS or null",
    "location": "location name or null",
    "persons": ["name1", "name2", ...],
    "entities": ["entity1", "entity2", ...],
    "topic": "topic phrase"
  }},
  ...
]
```

[Example]
Dialogues:
[2025-11-15T14:30:00] Alice: Bob, let's meet at Starbucks tomorrow at 2pm to discuss the new product
[2025-11-15T14:31:00] Bob: Okay, I'll prepare the materials

Output:
```json
[
  {{
    "lossless_restatement": "Alice suggested at 2025-11-15T14:30:00 to meet with Bob at Starbucks on 2025-11-16T14:00:00 to discuss the new product.",
    "keywords": ["Alice", "Bob", "Starbucks", "new product", "meeting"],
    "timestamp": "2025-11-16T14:00:00",
    "location": "Starbucks",
    "persons": ["Alice", "Bob"],
    "entities": ["new product"],
    "topic": "Product discussion meeting arrangement"
  }},
  {{
    "lossless_restatement": "Bob agreed to attend the meeting and committed to prepare relevant materials.",
    "keywords": ["Bob", "prepare materials", "agree"],
    "timestamp": null,
    "location": null,
    "persons": ["Bob"],
    "entities": [],
    "topic": "Meeting preparation confirmation"
  }}
]
```

Now process the above dialogues. Return ONLY the JSON array, no other explanations.
"""

# Representative 10-turn dialogue window (from Sample 0, session 1)
SAMPLE_DIALOGUE = """[2023-05-08T13:56:00] Caroline: Hey Melanie! How have you been? It feels like it's been forever since we last caught up.
[2023-05-08T13:57:00] Melanie: Hi Caroline! I know, right? Life has been so hectic lately. I started a new job at the animal shelter and it's been keeping me busy.
[2023-05-08T13:58:00] Caroline: That's amazing! I'm so happy for you. I've been thinking about making some changes in my life too.
[2023-05-08T13:59:00] Melanie: Oh really? What kind of changes are you considering?
[2023-05-08T14:00:00] Caroline: I went to a LGBTQ support group yesterday and it was so powerful. It made me realize I want to be more open about who I am.
[2023-05-08T14:01:00] Melanie: That's wonderful, Caroline! I'm so proud of you for taking that step. It takes a lot of courage.
[2023-05-08T14:02:00] Caroline: Thanks, Mel. Your support means everything to me. I'm also thinking about adoption, it's been a dream of mine.
[2023-05-08T14:03:00] Melanie: Wow, adoption? That's a big step! Have you looked into the process at all?
[2023-05-08T14:04:00] Caroline: Researching adoption agencies — it's been a dream to have a family and give a loving home to kids who need it.
[2023-05-08T14:05:00] Melanie: That's really beautiful, Caroline. I think you'd make a wonderful parent. Let me know if you need any support with the process."""

# Representative 10-turn dialogue with high information density (Sample 2)
SAMPLE_DIALOGUE_2 = """[2023-06-15T10:00:00] John: I've been working on the new project proposal for the community center.
[2023-06-15T10:01:00] Sarah: That sounds great! What's the proposal about specifically?
[2023-06-15T10:02:00] John: We want to create an after-school program for teenagers, focusing on coding and digital skills. The center has received a grant of $50,000 from the city council.
[2023-06-15T10:03:00] Sarah: That's fantastic! When does the program start?
[2023-06-15T10:04:00] John: We're planning to launch in September 2023. I've already recruited three volunteer instructors from the local tech company.
[2023-06-15T10:05:00] Sarah: I know some people at the public library who might be able to help with resources too.
[2023-06-15T10:06:00] John: That would be great! The library on Main Street has a great digital lab. I spoke with the director last week.
[2023-06-15T10:07:00] Sarah: Perfect. I'll reach out to my contacts there and set up a meeting for next Tuesday at 2pm.
[2023-06-15T10:08:00] John: Thanks Sarah! Also, we need to order 15 laptops with the grant money. I have a quote from Dell for $800 each.
[2023-06-15T10:09:00] Sarah: That sounds reasonable. Let me review the budget and I'll get back to you by Friday."""


# --- Query Analysis Prompt (hybrid_retriever.py:231) ---
QUERY_ANALYSIS_SYSTEM = "You are a query analysis assistant. You must output valid JSON format."

QUERY_ANALYSIS_USER_TEMPLATE = """
Analyze the following query and extract key information:

Query: {query}

Please extract:
1. keywords: List of keywords (names, places, topic words, etc.)
2. persons: Person names mentioned
3. time_expression: Time expression (if any)
4. location: Location (if any)
5. entities: Entities (companies, products, etc.)

Return in JSON format:
```json
{{
  "keywords": ["keyword1", "keyword2", ...],
  "persons": ["name1", "name2", ...],
  "time_expression": "time expression or null",
  "location": "location or null",
  "entities": ["entity1", ...]
}}
```

Return ONLY JSON, no other content.
"""

# --- Information Requirements Analysis Prompt (hybrid_retriever.py:709) ---
INFO_REQ_SYSTEM = "You are an intelligent information requirement analyst. You must output valid JSON format."

INFO_REQ_USER_TEMPLATE = """
Analyze the following question and determine what specific information is required to answer it comprehensively.

Question: {query}

Think step by step:
1. What type of question is this? (factual, temporal, relational, explanatory, etc.)
2. What key entities, events, or concepts need to be identified?
3. What relationships or connections need to be established?
4. What minimal set of information pieces would be sufficient to answer this question?

Return your analysis in JSON format:
```json
{{
  "question_type": "type of question",
  "key_entities": ["entity1", "entity2", ...],
  "required_info": [
    {{
      "info_type": "what kind of information",
      "description": "specific information needed",
      "priority": "high/medium/low"
    }}
  ],
  "relationships": ["relationship1", "relationship2", ...],
  "minimal_queries_needed": 2
}}
```

Focus on identifying the minimal essential information needed, not exhaustive details.

Return ONLY the JSON, no other text.
"""

# --- Targeted Query Generation Prompt (hybrid_retriever.py:778) ---
QUERY_GEN_SYSTEM = "You are a query generation specialist. You must output valid JSON format."

QUERY_GEN_USER_TEMPLATE = """
Based on the information requirements analysis, generate the minimal set of targeted search queries needed to gather the required information.

Original Question: {query}

Information Requirements Analysis:
- Question Type: {qtype}
- Key Entities: {entities}
- Required Information: {req_info}
- Relationships: {relationships}
- Minimal Queries Needed: {min_queries}

Generate the minimal set of search queries that would efficiently gather all the required information. Each query should be focused and specific to retrieve distinct types of information.

Guidelines:
1. Always include the original query as one option
2. Generate only the minimal necessary queries (usually 1-3)
3. Each query should target a specific information requirement
4. Avoid redundant or overlapping queries
5. Focus on efficiency - fewer, more targeted queries are better

Return your response in JSON format:
```json
{{
  "reasoning": "Brief explanation of the query strategy",
  "queries": [
    "targeted query 1",
    "targeted query 2",
    ...
  ]
}}
```

Return ONLY the JSON, no other text.
"""

# --- Answer Generation Prompt (answer_generator.py:113) ---
ANSWER_SYSTEM = "You are a professional Q&A assistant. Extract concise answers from context. You must output valid JSON format."

ANSWER_USER_TEMPLATE = """
Answer the user's question based on the provided context.

User Question: {query}

Relevant Context:
{context}

Requirements:
1. First, think through the reasoning process
2. Then provide a very CONCISE answer (short phrase about core information)
3. Answer must be based ONLY on the provided context
4. All dates in the response must be formatted as 'DD Month YYYY' but you can output more or less details if needed
5. Return your response in JSON format

Output Format:
```json
{{
  "reasoning": "Brief explanation of your thought process",
  "answer": "Concise answer in a short phrase"
}}
```

Example:
Question: "When will they meet?"
Context: "Alice suggested meeting Bob at 2025-11-16T14:00:00..."

Output:
```json
{{
  "reasoning": "The context explicitly states the meeting time as 2025-11-16T14:00:00",
  "answer": "16 November 2025 at 2:00 PM"
}}
```

Now answer the question. Return ONLY the JSON, no other text.
"""

# Representative QA pairs from different categories
QA_SAMPLES = {
    "factual": {
        "query": "What did Caroline research?",
        "answer": "Adoption agencies",
        "context_count": 8
    },
    "temporal": {
        "query": "When did Caroline go to the LGBTQ support group?",
        "answer": "7 May 2023",
        "context_count": 12
    },
    "reasoning": {
        "query": "Would Caroline still want to pursue counseling as a career if she had not received support growing up?",
        "answer": "Likely no",
        "context_count": 20
    },
    "introspective": {
        "query": "What did Melanie realize after the charity race?",
        "answer": "Self-care is important",
        "context_count": 10
    },
    "unanswerable": {
        "query": "What did Caroline realize after her charity race?",
        "answer": "Not mentioned in the conversation",
        "context_count": 10
    }
}


def count_tokens(text):
    """Count tokens in text."""
    return len(enc.encode(text))


def generate_answer_context(sample, num_entries=8):
    """Generate representative answer context."""
    contexts = []
    for i in range(num_entries):
        contexts.append(
            f"[Context {i+1}]\n"
            f"Content: Caroline mentioned researching adoption agencies at the conversation on 2023-05-25. "
            f"She expressed that having a family and giving a loving home to kids who need it has been a dream of hers.\n"
            f"Time: 2023-05-25T13:14:00\n"
            f"Persons: Caroline, Melanie\n"
            f"Topic: Adoption research discussion"
        )
    return "\n\n".join(contexts)


def generate_info_req(sample):
    """Generate representative info requirement analysis JSON."""
    return json.dumps({
        "question_type": {
            "factual": "factual",
            "temporal": "temporal",
            "reasoning": "relational",
            "introspective": "psychological",
            "unanswerable": "factual"
        }[sample],
        "key_entities": ["Caroline", "Melanie"] if sample != "unanswerable" else ["Caroline"],
        "required_info": [
            {"info_type": "entity_descriptor", "description": "Information about what Caroline researched",
             "priority": "high"}
        ],
        "relationships": [],
        "minimal_queries_needed": 2
    })


def estimate():
    results = []

    # ================================================================
    # 1. Memory Extraction
    # ================================================================
    sys_tokens = count_tokens(MEMORY_SYSTEM)
    # With context (previous entries)
    user_with_context = MEMORY_USER_TEMPLATE.format(
        dialogue_text=SAMPLE_DIALOGUE + "\n\n[Previous Window Memory Entries (for reference to avoid duplication)]\n"
                                        "- Alice suggested at 2025-11-15T14:30:00 to meet with Bob at Starbucks.\n"
                                        "- Bob agreed to attend the meeting and committed to prepare relevant materials.\n"
                                        "- Caroline mentioned researching adoption agencies as a dream of hers."
    )
    # Without context
    user_no_context = MEMORY_USER_TEMPLATE.format(dialogue_text=SAMPLE_DIALOGUE)

    user_tokens_wc = count_tokens(user_with_context)
    user_tokens_nc = count_tokens(user_no_context)

    # Estimate: ~80% of windows have context (previous entries), ~20% don't
    avg_user_tokens = int(user_tokens_wc * 0.8 + user_tokens_nc * 0.2)
    total_input = sys_tokens + avg_user_tokens
    # Average output: ~10 entries × ~200 tokens each = ~400 tokens
    avg_output = 400

    n_calls = 544  # From log: 544 processing windows
    results.append({
        "stage": "Memory Extraction",
        "calls": n_calls,
        "input_per_call": total_input,
        "output_per_call": avg_output,
        "total_input": total_input * n_calls,
        "total_output": avg_output * n_calls,
        "note": f"sys={sys_tokens} + user≈{avg_user_tokens} ({user_tokens_wc} w/ ctx, {user_tokens_nc} w/o)"
    })

    # ================================================================
    # 2. Query Analysis (_analyze_query)
    # ================================================================
    qa_sys_tokens = count_tokens(QUERY_ANALYSIS_SYSTEM)

    # Average across categories
    qa_user_tokens_total = 0
    for sample_name, sample in QA_SAMPLES.items():
        qa_user = QUERY_ANALYSIS_USER_TEMPLATE.format(query=sample["query"])
        qa_user_tokens_total += count_tokens(qa_user)
    qa_user_avg = qa_user_tokens_total // len(QA_SAMPLES)

    qa_input_total = qa_sys_tokens + qa_user_avg
    qa_output = 120  # Average JSON response with keywords, persons, etc.

    n_qa = 999
    results.append({
        "stage": "Query Analysis",
        "calls": n_qa,
        "input_per_call": qa_input_total,
        "output_per_call": qa_output,
        "total_input": qa_input_total * n_qa,
        "total_output": qa_output * n_qa,
        "note": f"sys={qa_sys_tokens} + user≈{qa_user_avg} (avg over 5 QA types)"
    })

    # ================================================================
    # 3. Information Requirements Analysis (_analyze_information_requirements)
    # ================================================================
    ir_sys_tokens = count_tokens(INFO_REQ_SYSTEM)

    ir_user_tokens_total = 0
    for sample_name, sample in QA_SAMPLES.items():
        ir_user = INFO_REQ_USER_TEMPLATE.format(query=sample["query"])
        ir_user_tokens_total += count_tokens(ir_user)
    ir_user_avg = ir_user_tokens_total // len(QA_SAMPLES)

    ir_input_total = ir_sys_tokens + ir_user_avg
    ir_output = 140  # Average JSON with question_type, entities, etc.

    results.append({
        "stage": "Info Requirements Planning",
        "calls": n_qa,
        "input_per_call": ir_input_total,
        "output_per_call": ir_output,
        "total_input": ir_input_total * n_qa,
        "total_output": ir_output * n_qa,
        "note": f"sys={ir_sys_tokens} + user≈{ir_user_avg} (avg over 5 QA types)"
    })

    # ================================================================
    # 4. Targeted Query Generation (_generate_targeted_queries)
    # ================================================================
    qg_sys_tokens = count_tokens(QUERY_GEN_SYSTEM)

    qg_user_tokens_total = 0
    for sample_name, sample in QA_SAMPLES.items():
        req_info = json.dumps([
            {"info_type": "entity_descriptor", "description": f"Information about {sample['query']}",
             "priority": "high"}
        ])
        qg_user = QUERY_GEN_USER_TEMPLATE.format(
            query=sample["query"],
            qtype=sample_name,
            entities='["Caroline", "Melanie"]',
            req_info=req_info,
            relationships='[]',
            min_queries=2
        )
        qg_user_tokens_total += count_tokens(qg_user)
    qg_user_avg = qg_user_tokens_total // len(QA_SAMPLES)

    qg_input_total = qg_sys_tokens + qg_user_avg
    qg_output = 110  # Average JSON with 2-3 search queries

    results.append({
        "stage": "Targeted Query Generation",
        "calls": n_qa,
        "input_per_call": qg_input_total,
        "output_per_call": qg_output,
        "total_input": qg_input_total * n_qa,
        "total_output": qg_output * n_qa,
        "note": f"sys={qg_sys_tokens} + user≈{qg_user_avg} (avg over 5 QA types)"
    })

    # ================================================================
    # 5. Answer Generation
    # ================================================================
    ans_sys_tokens = count_tokens(ANSWER_SYSTEM)

    ans_user_tokens_total = 0
    for sample_name, sample in QA_SAMPLES.items():
        ctx = generate_answer_context(sample_name, sample["context_count"])
        ans_user = ANSWER_USER_TEMPLATE.format(query=sample["query"], context=ctx)
        ans_user_tokens_total += count_tokens(ans_user)
    ans_user_avg = ans_user_tokens_total // len(QA_SAMPLES)
    # Weight by actual category distribution in the 5-sample experiment
    # C1:142, C2:156, C3:46, C4:418, C5:237
    # Use per-category context counts for more accurate estimate
    ans_user_weighted = 0
    cat_weights = {"factual": 142, "temporal": 156, "reasoning": 46, "introspective": 418, "unanswerable": 237}
    for sample_name, sample in QA_SAMPLES.items():
        ctx = generate_answer_context(sample_name, sample["context_count"])
        ans_user = ANSWER_USER_TEMPLATE.format(query=sample["query"], context=ctx)
        ans_user_weighted += count_tokens(ans_user) * cat_weights[sample_name]
    ans_user_weighted //= sum(cat_weights.values())

    ans_input_total = ans_sys_tokens + ans_user_weighted
    ans_output = 80  # Short answer JSON

    results.append({
        "stage": "Answer Generation",
        "calls": n_qa,
        "input_per_call": ans_input_total,
        "output_per_call": ans_output,
        "total_input": ans_input_total * n_qa,
        "total_output": ans_output * n_qa,
        "note": f"sys={ans_sys_tokens} + user≈{ans_user_weighted} (weighted by category distribution)"
    })

    # ================================================================
    # Summary
    # ================================================================
    print("=" * 90)
    print("  SimpleMem 5-Sample Token Cost Estimate (tiktoken gpt-4.1-mini)")
    print("=" * 90)
    print(f"\n{'Stage':<35} {'Calls':>6} {'Input/call':>10} {'Out/call':>9} "
          f"{'Total In':>10} {'Total Out':>10} {'Total':>10}")
    print("-" * 90)

    total_in = 0
    total_out = 0
    total_calls = 0
    for r in results:
        t = r["total_input"] + r["total_output"]
        total_in += r["total_input"]
        total_out += r["total_output"]
        total_calls += r["calls"]
        print(f"  {r['stage']:<33} {r['calls']:>6} {r['input_per_call']:>10} {r['output_per_call']:>9} "
              f"{r['total_input']:>10,} {r['total_output']:>10,} {t:>10,}")

    print("-" * 90)
    grand_total = total_in + total_out
    print(f"  {'TOTAL':<33} {total_calls:>6} {'':>10} {'':>9} "
          f"{total_in:>10,} {total_out:>10,} {grand_total:>10,}")
    print()

    # Monetary cost
    price_in = 0.0028 / 1000  # $0.0028 per 1K input tokens
    price_out = 0.0112 / 1000  # $0.0112 per 1K output tokens
    cost = total_in * price_in + total_out * price_out

    print(f"  {'Avg tokens per QA':<35} {'':>6} {'':>10} {'':>9}"
          f" {total_in // n_qa:>10,} {total_out // n_qa:>9,} {(total_in + total_out) // n_qa:>10,}")
    print()

    print(f"  {'Price (input)':<35} ${total_in * price_in:.2f}  @ $0.0028/1K")
    print(f"  {'Price (output)':<35} ${total_out * price_out:.2f}  @ $0.0112/1K")
    print(f"  {'Total estimated cost':<35} ${cost:.2f}")
    print()

    # Per-QA average (paper comparison)
    per_qa_tokens = grand_total // n_qa
    print(f"  {'Avg tokens per QA (this experiment)':<35} {per_qa_tokens:,}")
    print(f"  {'Paper reported avg tokens per QA':<35} 531")
    print(f"  {'Difference':<35} {per_qa_tokens - 531:+d} tokens ({((per_qa_tokens/531)-1)*100:+.1f}%)")
    print()

    # Per category breakdown
    print("=" * 90)
    print("  Per-Category Input Token Breakdown (Answer Generation)")
    print("=" * 90)
    print(f"\n  {'Category':<20} {'Ctx entries':>12} {'Input tokens':>13}")
    print("-" * 50)
    for sample_name, sample in QA_SAMPLES.items():
        for ctx_count in [sample["context_count"]]:
            ctx = generate_answer_context(sample_name, ctx_count)
            ans_user = ANSWER_USER_TEMPLATE.format(query=sample["query"], context=ctx)
            tokens = count_tokens(ans_user) + ans_sys_tokens
            w = cat_weights[sample_name]
            print(f"  {sample_name.capitalize():<20} {ctx_count:>12} {tokens:>10,}  (n={w})")
    print()

    # Comparison with paper
    print("=" * 90)
    print("  Comparison with Paper Values")
    print("=" * 90)
    paper_total_tokens = 531 * 1986  # 531 tok/Q × 1986 QA (full 10 samples)
    this_5sample_tokens = grand_total
    this_10sample_proj = grand_total * 2  # Rough projection
    print(f"\n  Paper (10 samples, 1986 QA):  {paper_total_tokens:>10,} total tokens")
    print(f"  This experiment (5 samples):   {this_5sample_tokens:>10,} total tokens")
    print(f"  Projected (10 samples):        {this_10sample_proj:>10,} total tokens")
    print(f"\n  Note: Paper tokens include retrieval context, this estimate includes")
    print(f"  LLM input/output for all pipeline stages. The paper reports only")
    print(f"  retrieval-stage context tokens per QA, not total pipeline tokens.")
    print()

    # Per-call breakdown
    print("=" * 90)
    print("  Details per call type")
    print("=" * 90)
    for r in results:
        per_call = r["input_per_call"] + r["output_per_call"]
        print(f"\n  {r['stage']}:")
        print(f"    Calls:        {r['calls']}")
        print(f"    Input/call:   {r['input_per_call']:,} tokens")
        print(f"    Output/call:  {r['output_per_call']:,} tokens")
        print(f"    Total/call:   {per_call:,} tokens")
        print(f"    Total input:  {r['total_input']:,} tokens")
        print(f"    Total output: {r['total_output']:,} tokens")
        print(f"    Note: {r['note']}")


if __name__ == "__main__":
    estimate()
