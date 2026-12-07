"""Prompt templates for OPSDM student, JSON memory harness, and teacher prefix.

Harness chain
-------------
1. collision_scan: analyze overlap, new facts, and local updates against retrieved memory.
2. hypothetical_futures: predict future user queries and concise answers.
3. extraction_verify: review draft ops using chunk + collision + futures internally.
Teacher prefix: privileged JSON (draft + extraction_verify only; collision/futures not repeated).
"""

from __future__ import annotations

from pathlib import Path

STUDENT_USER_TEMPLATE = """You maintain personalized memory for a long-running dialogue with a user. Capture durable user preferences when they appear in the chunk: what they like, dislike, avoid, and prioritize.

{user_persona_block}You will receive two inputs below. Prioritize concrete evidence from the chunk and retrieved memory when deciding CREATE vs UPDATE. Most chunks need CREATE operations or an empty list; UPDATE is uncommon.

## Retrieved relevant memory
{retrieved_context}

## Current dialogue chunk
{chunk_text}

## Memory Action Rules
- CREATE: Use for a new concise preference or fact from the current chunk that is not already represented in retrieved memory. CREATE has no target_id.
- UPDATE target_id="xxx": Use only when the current chunk **explicitly changes** the same stored preference or fact already in retrieved memory (correction, reversal, or a concrete new detail on that exact entry). The target_id must be copied from an existing [ID:xxx].
- Do not default to UPDATE target_id="001". If no retrieved memory entry is the same preference topic, use CREATE.
- **No duplicate CREATE**: Before CREATE, check retrieved memory. If the same preference or fact is already stored (even with slightly different wording), do not CREATE again.
- **No no-change UPDATE**: Do not UPDATE when the stored entry already says the same thing. UPDATE only when the chunk adds or changes information on that entry.
- If nothing durable should change, output an empty memory_operations list.

## What to Store
- Each CREATE/UPDATE **content** should be one concise factual sentence containing one independent user preference or durable fact with the key details needed later.
- **Include time when the dialogue provides it**: preserve dates, relative timing ("after January"), and preference-evolution order when they appear in the chunk. Do not invent timestamps that are not in the dialogue.
- Split distinct preferences, dislikes, constraints, habits, or events into separate entries whenever possible. Do not pack multiple unrelated preferences into one long entry.
- For UPDATE, write only the updated preference for that entry. Do not cumulatively rewrite the full history or concatenate every prior detail.
- Skip filler, transient small talk, and generic topic labels unless they state a lasting preference, constraint, reversal, or concrete example.
- Prefer 0-2 high-value operations per chunk.

## Output Format Example
Respond with valid JSON only, no extra text:
{{
  "memory_operations": [
    {{
      "action": "CREATE",
      "content": "On November 6th, user attended an indie film night focused on classic thriller films and prefers indie/classic thrillers over mainstream blockbusters."
    }}
  ]
}}

When nothing durable should be stored:
{{"memory_operations": []}}

Your response:
"""

STRUCTURED_STUDENT_USER_TEMPLATE = """You maintain personalized memory for a long-running dialogue with a user. Capture chunk-level episodes and durable preferences as structured memory entries.
{user_persona_block}

## Inputs
You will receive two sections below:
1. **Retrieved relevant memory** — memory entries retrieved from the bank so far (`[ID:xxx]` rows). Use these to decide CREATE vs UPDATE and to copy valid `target_id` values.
2. **Current dialogue chunk** — the latest user-assistant turns to extract new or changed durable information from.

Read both inputs together and write CREATE/UPDATE operations grounded in the chunk and retrieved memory.

## Retrieved relevant memory
{retrieved_context}

## Current dialogue chunk
{chunk_text}

## Memory Action Rules
- CREATE: Use for a new episode or preference from the current chunk. Prefer CREATE for new durable experiences even when they are topically related to existing memories. CREATE has no target_id.
- UPDATE target_id="xxx": Use **only** when the current chunk **explicitly changes** the same stored user preference already in retrieved memory. The target_id must be copied from an existing [ID:xxx] and **edit the preference accordingly**.
- **Grounding**: All extracted information MUST be explicitly stated in or directly implied by the Current dialogue chunk.
- Volume-efficient: Prefer 1-5 concise and high-value memory operations for this dialogue chunk.
- Avoid duplicate memories and preferences.

## What to Store
- Each CREATE/UPDATE memory entry has two fields:
  - **description**: a **concise** summary of the event or fact (1-2 sentences), with the key details needed for later retrieval.
  - **preference**: the durable user preference, dislike, or habit implied by the episode; include concrete details from the chunk, avoid repeating the same preference across entries, and use an empty string when the episode has no preference information.

## Output Format Example
Respond with valid JSON only, no extra text, no redundant information:
{{
  "memory_operations": [
    {{
      "action": "CREATE",
      "description": "On November 6th, user attended an indie film night focused on classic thriller films.",
      "preference": "User prefers indie and classic thriller films over mainstream blockbusters."
    }},
    {{
      "action": "UPDATE",
      "target_id": "003",
      "description": "User changed their movie-night snack from microwave popcorn to stovetop popcorn with nutritional yeast and rosemary.",
      "preference": "User changed movie-night snack preference from microwave popcorn to stovetop popcorn with nutritional yeast and rosemary."
    }}
  ]
}}

Your response:
"""


def get_student_user_template(memory_schema: str = "flat") -> str:
    """Return the student memory prompt for the selected memory schema."""
    return (
        STRUCTURED_STUDENT_USER_TEMPLATE
        if str(memory_schema).strip().lower() == "structured"
        else STUDENT_USER_TEMPLATE
    )


# Full worked ICL demo (retrieved memory + dialogue chunk + reference JSON).
# Source: opsdm_personamem_0623_32k_plus_30x128k/train.parquet row 2 (chunk_idx=2).
# Editable copy: eval/icl_examples/structured_default.txt
def _load_default_icl_example() -> str:
    path = Path(__file__).resolve().parents[2] / "eval" / "icl_examples" / "structured_default.txt"
    if path.is_file():
        return path.read_text(encoding="utf-8").strip()
    return ""


DEFAULT_ICL_EXAMPLE: str = _load_default_icl_example()

STUDENT_ICL_EXAMPLE_SECTION = """## In-context example (full worked demo: retrieved memory + chunk + reference output)
{icl_example}

"""


def format_icl_example_block(icl_example: str = "", *, enabled: bool = False) -> str:
    """Build optional ICL block injected before the live retrieved-memory section.

    When ``enabled`` is True but ``icl_example`` is empty, falls back to
    ``DEFAULT_ICL_EXAMPLE`` (loaded from ``eval/icl_examples/structured_default.txt``).
    """
    if not enabled:
        return ""
    text = (icl_example or "").strip() or DEFAULT_ICL_EXAMPLE
    if not text:
        text = "(empty — set --icl-example or DEFAULT_ICL_EXAMPLE / structured_default.txt)"
    return STUDENT_ICL_EXAMPLE_SECTION.format(icl_example=text)


def _inject_icl_block(prompt: str, icl_block: str) -> str:
    if not icl_block:
        return prompt
    for marker in ("## Retrieved relevant memory", "## Inputs"):
        if marker in prompt:
            return prompt.replace(marker, icl_block + marker, 1)
    return icl_block + prompt


def format_student_user_prompt(
    memory_schema: str,
    *,
    retrieved_context: str,
    chunk_text: str,
    user_persona: str = "",
    icl_example: str = "",
    use_icl: bool = False,
) -> str:
    """Format the student prompt. ``user_persona`` is unused and kept empty."""
    del user_persona
    prompt = get_student_user_template(memory_schema).format(
        retrieved_context=retrieved_context,
        chunk_text=chunk_text,
        user_persona_block="",
    )
    icl_block = format_icl_example_block(icl_example or DEFAULT_ICL_EXAMPLE, enabled=use_icl)
    return _inject_icl_block(prompt, icl_block)

COLLISION_SCAN_USER = """You are an expert memory consistency analyst. Your objective is to analyze the relationship between retrieved prior memories and the current dialogue chunk to guide memory operations.

## Retrieved prior memory
{retrieved_context}

## Current dialogue chunk
{chunk_text}

## Task
Identify overlaps and contradictions to determine necessary memory actions:
- **new_entity**: The chunk contains durable preferences or facts NOT covered by the retrieved memory.
- **entity_update**: The chunk corrects, extends, or alters an existing memory entry found in the retrieved context.
- Volume-efficient: Prefer 0-4 high-value findings for this dialogue chunk.

## Output Format
Return valid JSON only, using the following schema:
{{
  "findings": [
    {{
      "type": "entity_update | new_entity | none",
      "target_id": "Must be the exact numeric ID for entity_update (e.g., '003'). Leave as empty string ('') for new_entity or none.",
      "summary": "A brief explanation of the finding."
    }}
  ]
}}

If there are no notable findings or actionable overlaps, you MUST output exactly:
{{"findings": [{{"type": "none", "target_id": "", "summary": "No significant overlap or new entities found."}}]}}

Your response:
"""

HYPOTHETICAL_FUTURES_USER = """You are a memory planning analyst forecasting future utility for personalized agent memory.
Your task is to predict what future user queries the information in the current chunk can help answer, ensuring only useful facts are stored.

## Current dialogue chunk
{chunk_text}

## Task
1. Extract the most critical durable facts or user preferences from the current chunk.
2. For each key fact, formulate a `future_user_query` (written in the first-person perspective of the user) that would require this fact to be answered correctly.
3. Write a concise `answer` that contains the precise information needed to resolve the query, grounded entirely in the current chunk.
4. Prefer 1-4 high-value forecasts; do not dump exhaustive lists.

## Example output
{oneshot_example}

## Output Format
Return valid JSON only, using this schema:
{{
  "items": [
    {{
      "chunk_key_info": "The brief key fact or preference extracted from the chunk.",
      "future_user_query": "A realistic first-person future question from the user.",
      "answer": "A concise assistant answer containing the necessary key information."
    }}
  ]
}}

Your response:
"""

# EXTRACTION_VERIFY_USER = """You are a memory extraction verifier.
# Your task is to review draft memory operations against an analysis to ensure perfect extraction quality.

# ## Retrieved relevant memory
# {retrieved_context}

# ## Current dialogue chunk
# {chunk_text}

# ## Backward Analysis: Utility Forecasting
# Lists plausible future user questions this chunk should help answer, with the key facts needed to respond.
# {hypothetical_xml}

# ## Draft memory operations
# {student_ops_block}

# ## Task
# Critique the draft operations based on the following criteria:
# 1. **Utility Coverage**: Does the draft successfully capture the facts required to answer the predicted future queries identified in the `Backward Analysis`?
# 2. **Volume-efficient**: Prefer 1-4 concise and high-value verification operations for this dialogue chunk.

# ## Output Format
# Return valid JSON only, with this schema:
# {{
#   "rationale": "One short paragraph explaining how to revise the draft to align with the above backward analysis.",
#   "required_fixes": [
#     "Provide concise, actionable revision instructions."
#   ]
# }}

# Your response:
# """

# EXTRACTION_VERIFY_USER = """You are a memory extraction verifier.
# Your task is to review draft memory operations against an analysis to ensure perfect extraction quality.

# ## Retrieved relevant memory
# {retrieved_context}

# ## Current dialogue chunk
# {chunk_text}

# ## Forward Analysis: Consistency Scan
# Compares retrieved memory with the current chunk to flag new facts (`new_entity`) and updates to existing entries (`entity_update`).
# {collision_xml}

# ## Draft memory operations
# {student_ops_block}

# ## Task
# Critique the draft operations based on the following criteria:
# 1. **Consistency Alignment**: Does the draft properly align with the `Forward Analysis`? Specifically, does it execute `CREATE` for `new_entity` findings and `UPDATE` (with the correct `target_id`) for `entity_update` findings found in the `Forward Analysis`?
# 2. **Volume-efficient**: Prefer 1-4 concise and high-value verification operations for this dialogue chunk.

# ## Output Format
# Return valid JSON only, with this schema:
# {{
#   "rationale": "One short paragraph explaining how to revise the draft to align with the above forward analysis.",
#   "required_fixes": [
#     "Provide concise, actionable revision instructions."
#   ]
# }}

# Your response:
# """

EXTRACTION_VERIFY_USER = """You are a memory extraction verifier.
Your task is to review draft memory operations against a dual-perspective analysis to ensure perfect extraction quality.

## Retrieved relevant memory
{retrieved_context}

## Current dialogue chunk
{chunk_text}

## Forward Analysis: Consistency Scan
Compares retrieved memory with the current chunk to flag new facts (`new_entity`) and updates to existing entries (`entity_update`).
{collision_xml}

## Backward Analysis: Utility Forecasting
Lists plausible future user questions this chunk should help answer, with the key facts needed to respond.
{hypothetical_xml}

## Draft memory operations
{student_ops_block}

## Task
Critique the draft operations based on the following criteria:
1. **Consistency Alignment**: Does the draft properly align with the `Forward Analysis`? Specifically, does it execute `CREATE` for `new_entity` findings and `UPDATE` (with the correct `target_id`) for `entity_update` findings found in the `Forward Analysis`?
2. **Utility Coverage**: Does the draft successfully capture the facts required to answer the predicted future queries identified in the `Backward Analysis`?
3. **Volume-efficient**: Prefer 1-4 concise and high-value verification operations for this dialogue chunk.

## Output Format
Return valid JSON only, with this schema:
{{
  "rationale": "One short paragraph explaining how to revise the draft to align with the above forward and backward analysis.",
  "required_fixes": [
    "Provide concise, actionable revision instructions."
  ]
}}

Your response:
"""

TEACHER_HARNESS_PREAMBLE = """## Reference: Draft and Verification
{harness_xml}

The reference above contains:
- `draft_memory_operations`: A draft of memory operations for the current chunk.
- `extraction_verify`: A review containing required fixes for the draft.

After reviewing the `extraction_verify`, please output the final, corrected memory operations for the current chunk.

Your response:
"""

GRPO_MEMORY_SCORE_USER = """You are an expert judge for personalized memory extraction quality.

Score the student's memory JSON response on a 1–5 scale using the forward/backward/verify analysis below.

## Retrieved relevant memory
{retrieved_context}

## Current dialogue chunk
{chunk_text}

## Forward analysis (collision scan)
{collision_xml}

## Backward analysis (hypothetical futures)
{hypothetical_xml}

## Verify analysis (draft critique)
{verify_xml}

## Student memory response
{student_response}

## Scoring rubric (integer 1–5 only)
5 — Fully aligned with forward findings (CREATE/UPDATE with correct target_id), covers backward utility, no duplicates or no-op UPDATEs.
4 — Minor gaps; mostly correct operations with small missing details.
3 — Partial coverage; some correct ops but notable misses or mild redundancy.
2 — Major misalignment; wrong UPDATE targets, duplicates, or misses most required facts.
1 — Invalid JSON, empty when facts exist, or largely incorrect / hallucinated memory.

Respond with valid JSON only:
{{
  "score": <integer 1-5>,
  "rationale": "<one short sentence>"
}}

Your response:
"""

TEACHER_HARNESS_PREAMBLE_DATA_PREPARE = """## Current Dialogue Chunk Analysis
{harness_xml}

The JSON analysis above contains two complementary privileged views:
- collision_scan: overlap, local updates, contradictions, and new entities compared with retrieved memory.
- hypothetical_futures: predicted future user queries with concise answers.

Use these views to decide what personalized memory to CREATE or UPDATE.
Keep each memory entry concise and focused on one independent preference, constraint, habit, or event; split distinct durable preferences into separate entries when possible.

Your response:
"""

