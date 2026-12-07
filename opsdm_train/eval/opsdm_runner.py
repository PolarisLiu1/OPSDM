"""OPSDM eval: 4096-token chunk ingest + memory bank retrieval + final MCQ."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

logger = logging.getLogger(__name__)

from data_prep.embeddings import load_bge_m3_embedder
from data_prep.opsdm_memory import MemoryBank
from data_prep.opsdm_context import (
    DEFAULT_CHUNK_SOFT_OVERFLOW,
    DEFAULT_SIMILARITY_THRESHOLD,
    EMPTY_RETRIEVED_CONTEXT,
    build_episode_chunk_plan,
)
from data_prep.opsdm_curriculum_questions import (
    link_curriculum_questions_to_chunks,
    resolve_correct_option_text,
    strip_option_label,
)
from eval.context_resolve import resolve_eval_turns
from harnesses.memory.prompts import format_student_user_prompt
from eval.memory_writer import ChunkMemoryResult, MemWriterConfig, generate_chunk_memory
from eval.schema import PersonaMemRow
from eval.vllm_chat import chat_user_only


FINAL_ANSWER = (
    "Based on your memory during interaction, select the correct "
    "answer to the following question.\n"
    "You MUST output exactly one option letter within \\boxed{{}}.\n"
    "<question>\n{prompt}\n</question>\n\n"
    "<options>\n{options}\n</options>\n\n"
    "<memory>\n{memory}\n</memory>\n\n"
    "Your answer:\n"
)

# Prefixed to the numbered final-MCQ memory block before it is inserted into FINAL_ANSWER.
# FINAL_MEMORY_GUIDE = (
#     "The items below are relevant memories retrieved from prior interactions. "
#     "Each item includes a short episode description and the user's durable preference."
# )
FINAL_MEMORY_GUIDE = (
    "The items below are relevant memories retrieved from prior interactions, ranked by relevance. "
    "Each item includes a short episode description and the user's durable preference. "
)
# FINAL_DELAY = (
#     "\n\nUse the most relevant memories to select the option that best answers the user query (question)."
# )

def prepare_final_qa_memory(memory_block: str) -> str:
    """Add a short usage guide before the numbered final-MCQ memory block."""
    text = (memory_block or "").strip()
    if not text or text == EMPTY_RETRIEVED_CONTEXT:
        return text or EMPTY_RETRIEVED_CONTEXT
    # return f"{FINAL_MEMORY_GUIDE}\n\n{text}{FINAL_DELAY}"
    return f"{FINAL_MEMORY_GUIDE}\n\n{text}"


def _io_print(enabled: bool, msg: str) -> None:
    if not enabled:
        return
    try:
        from tqdm import tqdm
        tqdm.write(msg)
    except ImportError:
        print(msg, flush=True)


def _io_block(enabled: bool, title: str, body: str, *, max_chars: int = 0) -> None:
    if not enabled:
        return
    text = body if max_chars <= 0 or len(body) <= max_chars else body[:max_chars] + "\n... [truncated]"
    _io_print(enabled, f"\n{'=' * 72}\n{title}\n{'-' * 72}\n{text}\n{'=' * 72}")


def _final_retrieval_query(sample: PersonaMemRow) -> str:
    """Query text for BGE retrieval at MCQ time (question + options)."""
    parts = [sample.question.strip()]
    if sample.options.strip():
        parts.append(sample.options.strip())
    return "\n\n".join(parts)


def retrieve_memory_for_question(
    bank: MemoryBank,
    question_query: str,
    encode: Callable[[list[str]], np.ndarray],
    *,
    top_k: int = 10,
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    retrieval_format: str = "summary",
    score_margin: float | None = None,
) -> tuple[list[int], list[float], str]:
    """Embed question; return top-k memory indices and formatted block.

    Uses the same token-overlap dedup as training (drop entries with >90% token
    overlap against a higher-scoring kept entry).

    When ``score_margin`` is set (e.g. 0.03), keep only entries within
    ``top1_score - score_margin`` (strongly relevant relative to the best match)
    instead of the absolute ``similarity_threshold``; ``top_k`` still caps the count.

    Structured schema final MCQ uses ``retrieval_format="summary"``:
    numbered lines ``1. description (User Preference: preference)`` (no memory IDs).
    """
    if not bank.entries:
        return [], [], EMPTY_RETRIEVED_CONTEXT
    q_emb = encode([question_query])[0]
    return bank.retrieve(
        q_emb,
        encode,
        k=top_k,
        similarity_threshold=similarity_threshold,
        retrieval_format=retrieval_format,
        score_margin=score_margin,
    )


@dataclass
class OPSDMEvalResult:
    prediction: str
    memory_snapshot: str
    memory_snapshot_full: str
    final_retrieved_indices: list[int]
    final_retrieved_scores: list[float]
    num_chunks: int
    chunk_log: list[dict] = field(default_factory=list)
    duration_ms: float = 0.0
    mem_mode: str = "student"
    final_retrieved_token_count: int = 0
    final_search_latency_ms: float = 0.0


def _eval_question_dict_from_sample(sample: PersonaMemRow) -> dict:
    """Build a curriculum-style MCQ dict from the current eval sample."""
    extra = sample.extra_info if isinstance(sample.extra_info, dict) else {}
    ground_truth = (
        (sample.ground_truth or "").strip()
        or ((sample.ground_truths or [""])[0] or "").strip()
    )
    correct_option = resolve_correct_option_text(ground_truth, sample.options)
    return {
        "question_id": str(extra.get("question_id") or sample.index),
        "question_type": str(extra.get("question_type") or ""),
        "topic": str(extra.get("topic") or "") if extra.get("topic") is not None else "",
        "end_index": extra.get("end_index"),
        "mcq_question": sample.question.strip(),
        "mcq_options": sample.options.strip(),
        "mcq_ground_truth": ground_truth,
        "mcq_correct_option": correct_option,
        "answer": strip_option_label(correct_option),
    }


def _resolve_eval_chunk_question_links(
    sample: PersonaMemRow,
    turns: list[str],
    encode: Callable[[list[str]], np.ndarray],
    count_tokens_fn,
    *,
    chunk_tokens: int,
    chunk_soft_overflow: int,
) -> dict[int, list[dict]]:
    """Per-chunk linked MCQs for harness futures during eval.

    Prefer explicit ``chunk_question_links`` / ``chunk_linked_mcqs_by_idx`` in
    ``extra_info`` when present. Otherwise derive from the eval sample's own
    question + options + ground-truth answer and BGE-link to chunks (same as
    training data prep).
    """
    extra = sample.extra_info if isinstance(sample.extra_info, dict) else {}

    links = extra.get("chunk_question_links")
    if isinstance(links, dict) and links:
        return {
            int(k) if isinstance(k, str) and k.isdigit() else k: list(v or [])
            for k, v in links.items()
        }

    by_chunk = extra.get("chunk_linked_mcqs_by_idx")
    if isinstance(by_chunk, dict) and by_chunk:
        return {
            int(k) if isinstance(k, str) and k.isdigit() else k: [
                q for q in (v or []) if isinstance(q, dict)
            ]
            for k, v in by_chunk.items()
        }

    if not sample.question.strip():
        return {}

    question = _eval_question_dict_from_sample(sample)
    return link_curriculum_questions_to_chunks(
        turns,
        [question],
        encode,
        count_tokens_fn,
        chunk_tokens=chunk_tokens,
        chunk_soft_overflow=chunk_soft_overflow,
    )


def _linked_mcqs_for_chunk(
    chunk_question_links: dict,
    chunk_idx: int,
) -> list[dict]:
    for key in (chunk_idx, str(chunk_idx)):
        items = chunk_question_links.get(key)
        if isinstance(items, list):
            return [q for q in items if isinstance(q, dict)]
    return []


def run_opsdm(
    sample: PersonaMemRow,
    *,
    count_tokens_fn,
    chunk_tokens: int,
    chunk_soft_overflow: int,
    retrieval_top_k: int,
    per_query_top_k: int = 2,
    similarity_threshold: float,
    embedding_model: str,
    mem_base_url: str,
    mem_api_key: str,
    mem_model: str,
    answer_base_url: str,
    answer_api_key: str,
    answer_model: str,
    final_memory_top_k: int = 10,
    final_score_margin: float | None = None,
    max_mem_tokens: int,
    max_answer_tokens: int,
    temperature: float,
    answer_temperature: float | None = None,
    print_io: bool = False,
    print_io_max_chars: int = 8000,
    sample_label: str = "",
    contexts_32k: str = "",
    contexts_128k: str = "",
    questions_32k_csv: str = "",
    questions_128k_csv: str = "",
    memory_schema: str = "flat",
    encode_fn: Callable[[list[str]], np.ndarray] | None = None,
    mem_writer: MemWriterConfig | None = None,
    icl_example: str = "",
    use_icl: bool = False,
    llm_seed: int | None = 42,
    answer_enable_thinking: bool | None = None,
    skip_memory: bool = False,
) -> OPSDMEvalResult:
    t0 = time.time()
    ans_temp = temperature if answer_temperature is None else answer_temperature
    if skip_memory:
        effective_seed = llm_seed
        if mem_writer is not None and mem_writer.seed is not None:
            effective_seed = mem_writer.seed
        if answer_enable_thinking is None:
            answer_thinking = (
                mem_writer.student_enable_thinking if mem_writer is not None else False
            )
        else:
            answer_thinking = answer_enable_thinking
        memory_for_qa = prepare_final_qa_memory(EMPTY_RETRIEVED_CONTEXT)
        final_prompt = FINAL_ANSWER.format(
            prompt=sample.question,
            options=sample.options,
            memory=memory_for_qa,
        )
        label = sample_label or f"index={sample.index}"
        if print_io:
            _io_block(
                True,
                f"[{label}] FINAL MCQ INPUT (no memory; context not ingested)",
                final_prompt,
                max_chars=print_io_max_chars,
            )
        pred = chat_user_only(
            base_url=answer_base_url,
            api_key=answer_api_key,
            model=answer_model,
            user_text=final_prompt,
            max_tokens=max_answer_tokens,
            temperature=ans_temp,
            enable_thinking=answer_thinking,
            seed=effective_seed,
        )
        if print_io:
            _io_block(True, f"[{label}] FINAL MCQ OUTPUT", pred, max_chars=print_io_max_chars)
        return OPSDMEvalResult(
            prediction=pred,
            memory_snapshot=memory_for_qa,
            memory_snapshot_full=memory_for_qa,
            final_retrieved_indices=[],
            final_retrieved_scores=[],
            num_chunks=0,
            chunk_log=[],
            duration_ms=(time.time() - t0) * 1000,
            mem_mode="no_memory",
            final_retrieved_token_count=int(count_tokens_fn(memory_for_qa or "")),
            final_search_latency_ms=0.0,
        )
    encode = encode_fn or load_bge_m3_embedder(embedding_model)
    writer = mem_writer or MemWriterConfig(
        mode="student",
        mem_base_url=mem_base_url,
        mem_api_key=mem_api_key,
        mem_model=mem_model,
        max_mem_tokens=max_mem_tokens,
        temperature=temperature,
        seed=llm_seed,
    )
    # Prefer writer.seed when provided via MemWriterConfig; fall back to llm_seed.
    effective_seed = writer.seed if writer.seed is not None else llm_seed
    mem_mode = str(writer.mode)

    turns = resolve_eval_turns(
        context=sample.context,
        extra_info=sample.extra_info,
        contexts_32k=contexts_32k,
        contexts_128k=contexts_128k,
        questions_32k_csv=questions_32k_csv,
        questions_128k_csv=questions_128k_csv,
    )
    plan = build_episode_chunk_plan(
        turns,
        count_tokens_fn,
        chunk_tokens=chunk_tokens,
        chunk_soft_overflow=chunk_soft_overflow,
    )
    chunk_question_links = _resolve_eval_chunk_question_links(
        sample,
        turns,
        encode,
        count_tokens_fn,
        chunk_tokens=chunk_tokens,
        chunk_soft_overflow=chunk_soft_overflow,
    )

    bank = MemoryBank(memory_schema=memory_schema)
    chunk_log: list[dict] = []
    label = sample_label or f"index={sample.index}"

    if print_io:
        _io_print(
            True,
            f"\n>>> OPSDM sample {label}: {plan.num_chunks} chunk(s), "
            f"{len(turns)} turn(s), mem_mode={mem_mode} "
            f"(target={chunk_tokens}+soft{chunk_soft_overflow}) <<<",
        )

    for chunk_idx, turn_indices in enumerate(plan.turn_groups):
        chunk_text = plan.chunk_texts[chunk_idx]
        retrieved_idx, retrieved_scores, retrieved_context = bank.retrieve_by_user_queries(
            chunk_text,
            encode,
            per_query_top_k=per_query_top_k,
            similarity_threshold=similarity_threshold,
            merged_top_k=retrieval_top_k,
        )

        user_prompt = format_student_user_prompt(
            memory_schema,
            retrieved_context=retrieved_context,
            chunk_text=chunk_text,
            icl_example=icl_example,
            use_icl=use_icl,
        )
        if print_io:
            _io_block(
                True,
                f"[{label}] CHUNK {chunk_idx + 1}/{plan.num_chunks} INPUT "
                f"(retrieved={retrieved_idx}, bank={len(bank.entries)}, mode={mem_mode})",
                user_prompt,
                max_chars=print_io_max_chars,
            )

        chunk_mem: ChunkMemoryResult = generate_chunk_memory(
            user_prompt,
            retrieved_context=retrieved_context,
            chunk_text=chunk_text,
            writer=writer,
            linked_mcqs=_linked_mcqs_for_chunk(chunk_question_links, chunk_idx),
        )
        raw = chunk_mem.response
        if print_io and chunk_mem.student_draft:
            _io_block(
                True,
                f"[{label}] CHUNK {chunk_idx + 1}/{plan.num_chunks} STUDENT DRAFT "
                f"(draft_model={chunk_mem.draft_llm_model})",
                chunk_mem.student_draft,
                max_chars=print_io_max_chars,
            )
        if print_io and chunk_mem.harness_xml_excerpt:
            _io_block(
                True,
                f"[{label}] CHUNK {chunk_idx + 1}/{plan.num_chunks} HARNESS "
                f"(harness_model={chunk_mem.harness_llm_model})",
                chunk_mem.harness_xml_excerpt,
                max_chars=print_io_max_chars,
            )
        bank_size_before = len(bank.entries)
        n_ops, _touched = bank.apply_from_response_tracked(raw)

        if print_io:
            _io_block(
                True,
                f"[{label}] CHUNK {chunk_idx + 1}/{plan.num_chunks} OUTPUT "
                f"(n_ops={n_ops}, bank {bank_size_before}->{len(bank.entries)})",
                raw,
                max_chars=print_io_max_chars,
            )

        chunk_log.append({
            "chunk_idx": chunk_idx,
            "mem_mode": mem_mode,
            "linked_mcqs": _linked_mcqs_for_chunk(chunk_question_links, chunk_idx),
            "retrieval_source": "memory_bank",
            "retrieved_memory_indices": retrieved_idx,
            "retrieved_memory_scores": retrieved_scores,
            "memory_bank_size_before": bank_size_before,
            "memory_bank_size_after": len(bank.entries),
            "raw_ops": raw[:2000],
            "n_ops": n_ops,
            "mem_llm_model": chunk_mem.mem_llm_model or mem_model,
            "draft_llm_model": chunk_mem.draft_llm_model,
            "harness_llm_model": chunk_mem.harness_llm_model,
            "student_draft_excerpt": chunk_mem.student_draft,
            "harness_xml_excerpt": chunk_mem.harness_xml_excerpt,
        })

    memory_full = bank.snapshot()
    q_query = _final_retrieval_query(sample)
    search_t0 = time.time()
    final_idx, final_scores, memory_for_qa = retrieve_memory_for_question(
        bank,
        q_query,
        encode,
        top_k=final_memory_top_k,
        similarity_threshold=similarity_threshold,
        retrieval_format="summary",
        score_margin=final_score_margin,
    )
    final_search_latency_ms = (time.time() - search_t0) * 1000
    memory_for_qa = prepare_final_qa_memory(memory_for_qa)
    final_retrieved_token_count = int(count_tokens_fn(memory_for_qa or ""))
    score_pairs = [
        (int(i), float(s)) for i, s in zip(final_idx, final_scores)
    ]
    scores_only = [float(s) for s in final_scores]
    if final_score_margin is not None and final_score_margin > 0:
        select_desc = f"top1-margin={final_score_margin} (cap top_k={final_memory_top_k})"
    else:
        select_desc = f"threshold={similarity_threshold} (top_k={final_memory_top_k})"
    logger.info(
        "[%s] FINAL MCQ retrieval: %s n=%d tokens=%d latency_ms=%.2f "
        "indices=%s scores=%s pairs=%s",
        label,
        select_desc,
        len(final_scores),
        final_retrieved_token_count,
        final_search_latency_ms,
        final_idx,
        scores_only,
        score_pairs,
    )
    print(
        f"[{label}] FINAL question retrieval similarities "
        f"(n={len(scores_only)}, tokens={final_retrieved_token_count}, "
        f"latency_ms={final_search_latency_ms:.2f}, {select_desc}): {scores_only}",
        flush=True,
    )

    final_prompt = FINAL_ANSWER.format(
        prompt=sample.question,
        options=sample.options,
        memory=memory_for_qa,
    )
    if print_io:
        _io_block(
            True,
            f"[{label}] FINAL MCQ INPUT (retrieved={final_idx}, scores={scores_only})",
            final_prompt,
            max_chars=print_io_max_chars,
        )

    if answer_enable_thinking is None:
        answer_thinking = writer.student_enable_thinking if writer is not None else False
    else:
        answer_thinking = answer_enable_thinking
    pred = chat_user_only(
        base_url=answer_base_url,
        api_key=answer_api_key,
        model=answer_model,
        user_text=final_prompt,
        max_tokens=max_answer_tokens,
        temperature=ans_temp,
        enable_thinking=answer_thinking,
        seed=effective_seed,
    )

    if print_io:
        _io_block(True, f"[{label}] FINAL MCQ OUTPUT", pred, max_chars=print_io_max_chars)

    return OPSDMEvalResult(
        prediction=pred,
        memory_snapshot=memory_for_qa,
        memory_snapshot_full=memory_full,
        final_retrieved_indices=final_idx,
        final_retrieved_scores=final_scores,
        num_chunks=plan.num_chunks,
        chunk_log=chunk_log,
        duration_ms=(time.time() - t0) * 1000,
        mem_mode=mem_mode,
        final_retrieved_token_count=final_retrieved_token_count,
        final_search_latency_ms=final_search_latency_ms,
    )
