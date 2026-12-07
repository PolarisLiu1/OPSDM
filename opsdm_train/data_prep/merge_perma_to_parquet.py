"""Merge perma data with PersonaMem and regenerate ALL offline memory using student model.

This script:
1. Loads existing PersonaMem parquet (ignoring old memory operations)
2. Loads and processes perma data
3. Merges all chunks together
4. Regenerates offline memory for ALL data using student model (4B, no-think)

Pipeline per episode:
1. Group chunks by episode_id (shared_context_id for PersonaMem, user_id for perma)
2. For each chunk in order:
   - Retrieve from memory bank built so far
   - Call student model to generate memory operations
   - Apply operations to update memory bank
   - Store retrieved context and student operations

Usage:
    python data_prep/merge_perma_to_parquet.py \
        --perma-jsonl /path/to/perma_user6_4_train.jsonl \
        --existing-parquet /path/to/train.parquet \
        --out-dir /path/to/opsdm_personamem_plus_perma \
        --embedding-model /path/to/bge-m3 \
        --student-base-url http://127.0.0.1:8199/v1
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import pandas as pd

from harnesses.memory.prompts import get_student_user_template
from data_prep.embeddings import load_bge_m3_embedder
from data_prep.opsdm_memory import MemoryBank
from data_prep.opsdm_context import (
    DEFAULT_CHUNK_SOFT_OVERFLOW,
    DEFAULT_SIMILARITY_THRESHOLD,
    EMPTY_RETRIEVED_CONTEXT,
    build_episode_chunk_plan,
    make_count_tokens_fn,
    split_context_to_turns,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


# Regex to strip <think>...</think> blocks from student output
_THINK_RE = re.compile(r"<think>[\s\S]*?</think>\s*", re.IGNORECASE)
_THINK_PARTIAL_RE = re.compile(r"<think>[\s\S]*$", re.IGNORECASE)


class StudentMemoryClient:
    """Client to call student model for memory operations generation."""
    
    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key: str = "EMPTY",
        temperature: float = 0.6,
        max_tokens: int = 2048,
        enable_thinking: bool = False,
    ):
        from openai import OpenAI
        self.client = OpenAI(api_key=api_key, base_url=base_url.rstrip("/"))
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.enable_thinking = enable_thinking
    
    def generate_memory_operations(self, user_content: str) -> str:
        """Generate memory operations from student model."""
        messages = [{"role": "user", "content": user_content}]
        
        extra_body = {}
        if not self.enable_thinking:
            extra_body["chat_template_kwargs"] = {"enable_thinking": False}
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            extra_body=extra_body if extra_body else None,
        )
        
        content = response.choices[0].message.content or ""
        # Strip thinking blocks
        content = _THINK_RE.sub("", content)
        content = _THINK_PARTIAL_RE.sub("", content)
        return content.strip()


def resolve_student_model_id(client, preferred: str) -> str:
    """Resolve student model ID from vLLM server."""
    try:
        models = client.models.list()
        available = [m.id for m in models.data]
        if preferred in available:
            return preferred
        if available:
            logger.info("Model %s not found, using %s", preferred, available[0])
            return available[0]
    except Exception as e:
        logger.warning("Failed to list models: %s, using %s", e, preferred)
    return preferred


_PARQUET_STRING_FIELDS = frozenset({
    "question_type",
    "task_type",
    "topic",
    "question_id",
    "primary_question_id",
    "dataset",
    "split",
    "data_source",
    "episode_id",
    "persona_id",
    "user_id",
    "task_id",
})


def _normalize_value_for_parquet(value: Any) -> Any:
    if isinstance(value, dict):
        out: dict = {}
        for k, v in value.items():
            if k in _PARQUET_STRING_FIELDS and v is not None:
                out[k] = str(v)
            else:
                out[k] = _normalize_value_for_parquet(v)
        return out
    if isinstance(value, list):
        return [_normalize_value_for_parquet(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    return value


def _normalize_rows_for_parquet(rows: list[dict]) -> list[dict]:
    normalized: list[dict] = []
    for row in rows:
        out = dict(row)
        if "extra_info" in out and isinstance(out["extra_info"], dict):
            out["extra_info"] = _normalize_value_for_parquet(out["extra_info"])
        normalized.append(out)
    return normalized


def _truncate_for_log(text: str, max_chars: int) -> str:
    s = (text or "").strip()
    if max_chars <= 0 or len(s) <= max_chars:
        return s
    return s[:max_chars] + "\n... [truncated]"


def _split_mcq_prompt(content: str) -> tuple[str, str]:
    marker = "\n\nOptions:\n"
    if marker in content:
        question, options = content.split(marker, 1)
        return question.strip(), options.strip()
    return content.strip(), ""


def _parse_perma_options(options: str) -> dict[str, str]:
    """Parse perma MCQ options in format 'A: text\\nB: text\\n...'
    
    Returns dict mapping letter -> option text (without the label).
    """
    out: dict[str, str] = {}
    if not options:
        return out
    
    # Pattern for "A: text" or "A : text"
    import re
    pattern = re.compile(r'^([A-Za-z])\s*:\s*(.+?)(?=\n[A-Za-z]\s*:|\Z)', re.MULTILINE | re.DOTALL)
    
    for match in pattern.finditer(options):
        letter = match.group(1).lower()
        text = match.group(2).strip()
        out[letter] = text
    
    return out


def _resolve_perma_correct_option(ground_truth: str, options: str) -> tuple[str, str]:
    """Resolve perma ground truth to (mcq_correct_option, answer).
    
    ground_truth is like "(h)" or "h"
    Returns (e.g., "(h) full option text", "full option text")
    """
    import re
    gt = (ground_truth or "").strip()
    
    # Extract letter from ground_truth like "(h)" or "h"
    match = re.search(r'\(?([a-z])\)?', gt, re.IGNORECASE)
    if not match:
        return gt, gt
    
    letter = match.group(1).lower()
    
    # Parse options
    opt_map = _parse_perma_options(options)
    opt_text = opt_map.get(letter, "")
    
    if opt_text:
        return f"({letter}) {opt_text}", opt_text
    return f"({letter})", ""


def _extract_all_mcqs_from_perma(jsonl_path: str) -> dict[str, list[dict]]:
    """Extract all MCQ questions from perma JSONL, grouped by user_id.
    
    Each perma row contains one MCQ question in the prompt field.
    Perma uses 'A: text' format for options (not '(a) text').
    Returns dict mapping user_id -> list of MCQ dicts.
    """
    user_mcqs: dict[str, list[dict]] = {}
    
    for line_idx, row in _iter_perma_jsonl(jsonl_path):
        extra = row.get("extra_info") or {}
        user_id = str(extra.get("user_id") or "")
        task_id = str(extra.get("task_id") or f"perma_{line_idx}")
        task_type = extra.get("task_type", 3)
        
        if not user_id:
            continue
        
        # Extract MCQ from prompt
        prompt_msgs = row.get("prompt") or []
        prompt_content = ""
        if isinstance(prompt_msgs, list) and prompt_msgs:
            prompt_content = str(prompt_msgs[0].get("content") or "")
        
        mcq_question, mcq_options = _split_mcq_prompt(prompt_content)
        
        # Extract ground truth
        rm = row.get("reward_model") or {}
        ground_truth = ""
        if isinstance(rm, dict):
            gt = rm.get("ground_truth") or []
            if isinstance(gt, list) and gt:
                ground_truth = str(gt[0])
            elif gt:
                ground_truth = str(gt)
        
        # Resolve correct option using perma-specific format (A:, B:, etc.)
        mcq_correct_option, answer = _resolve_perma_correct_option(ground_truth, mcq_options)
        
        mcq = {
            "question_id": task_id,
            "question_type": str(task_type),
            "topic": "perma",
            "end_index": 0,
            "mcq_question": mcq_question,
            "mcq_options": mcq_options,
            "mcq_ground_truth": ground_truth,
            "mcq_correct_option": mcq_correct_option,
            "answer": answer,  # Clean answer text for harness
        }
        
        if user_id not in user_mcqs:
            user_mcqs[user_id] = []
        user_mcqs[user_id].append(mcq)
    
    logger.info("Extracted MCQs for %d users from perma data", len(user_mcqs))
    for user_id, mcqs in user_mcqs.items():
        logger.info("  %s: %d MCQs", user_id, len(mcqs))
    
    return user_mcqs


def _link_mcqs_to_chunks_by_question_only(
    turns: list[str],
    questions: list[dict],
    encode,
    count_tokens,
    *,
    chunk_tokens: int,
    chunk_soft_overflow: int,
) -> dict[int, list[dict]]:
    """Link MCQs to chunks using ONLY question text for embedding similarity.
    
    Unlike link_curriculum_questions_to_chunks which uses question + options,
    this function only embeds the question for similarity computation.
    """
    if not turns or not questions:
        return {}
    
    plan = build_episode_chunk_plan(
        turns,
        count_tokens,
        chunk_tokens=chunk_tokens,
        chunk_soft_overflow=chunk_soft_overflow,
    )
    if not plan.turn_groups:
        return {}
    
    # Embed chunks
    chunk_embs = encode(plan.chunk_texts)
    
    # Embed questions ONLY (no options)
    q_texts = [q.get("mcq_question", "").strip() for q in questions]
    q_embs = encode(q_texts)
    
    # Compute cosine similarity
    def cosine_sim_matrix(query_embs, doc_embs):
        if query_embs.size == 0 or doc_embs.size == 0:
            return np.zeros((query_embs.shape[0], doc_embs.shape[0]), dtype=np.float32)
        q = query_embs.astype(np.float32)
        q = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-8)
        d = doc_embs.astype(np.float32)
        d = d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-8)
        return (q @ d.T).astype(np.float32)
    
    sims = cosine_sim_matrix(q_embs, chunk_embs)
    
    # Assign each MCQ to best-matching chunk
    out: dict[int, list[dict]] = {i: [] for i in range(plan.num_chunks)}
    for qi, q in enumerate(questions):
        best_chunk = int(np.argmax(sims[qi]))
        linked_q = dict(q)
        linked_q["link_similarity"] = float(sims[qi, best_chunk])
        out[best_chunk].append(linked_q)
    
    return out


def _iter_perma_jsonl(jsonl_path: str):
    """Yield (line_idx, row) from perma JSONL."""
    with open(jsonl_path, encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            yield line_idx, json.loads(line)


def _load_perma_unique_contexts(jsonl_path: str) -> list[tuple[str, str, dict, list[str]]]:
    """Load unique contexts per user from perma JSONL.
    
    Returns list of (user_id, context, first_row_extra, all_task_ids).
    Since each user has exactly one context with multiple task_ids,
    we deduplicate by user_id and collect all associated task_ids.
    """
    from collections import defaultdict
    
    user_data: dict[str, dict] = {}
    user_task_ids: dict[str, list[str]] = defaultdict(list)
    
    for line_idx, row in _iter_perma_jsonl(jsonl_path):
        extra = row.get("extra_info") or {}
        user_id = str(extra.get("user_id") or "")
        task_id = str(extra.get("task_id") or "")
        context = (row.get("context") or "").strip()
        
        if not user_id or not context:
            continue
        
        if user_id not in user_data:
            user_data[user_id] = {
                "context": context,
                "line_idx": line_idx,
                "row": row,
            }
        
        if task_id:
            user_task_ids[user_id].append(task_id)
    
    result = []
    for user_id in sorted(user_data.keys()):
        data = user_data[user_id]
        result.append((
            user_id,
            data["context"],
            data["row"],
            user_task_ids[user_id],
        ))
    
    logger.info(
        "Loaded %d unique contexts from %d users in %s",
        len(result), len(user_data), jsonl_path,
    )
    return result


def _extra_from_perma_row(row: dict, line_idx: int, all_task_ids: list[str] | None = None) -> dict:
    """Build extra metadata from a perma row.
    
    Args:
        row: The original JSONL row.
        line_idx: Line index in the JSONL file.
        all_task_ids: All task_ids associated with this user's context.
    """
    extra = dict(row.get("extra_info") or {})
    prompt_msgs = row.get("prompt") or []
    prompt_content = ""
    if isinstance(prompt_msgs, list) and prompt_msgs:
        prompt_content = str(prompt_msgs[0].get("content") or "")
    mcq_question, mcq_options = _split_mcq_prompt(prompt_content)
    
    rm = row.get("reward_model") or {}
    ground_truth = ""
    if isinstance(rm, dict):
        gt = rm.get("ground_truth") or []
        if isinstance(gt, list) and gt:
            ground_truth = str(gt[0])
        elif gt:
            ground_truth = str(gt)

    user_id = str(extra.get("user_id") or "")
    task_type = extra.get("task_type", 3)
    
    # Use user_id as episode_id since each user has one unique context
    episode_id = f"perma_{user_id}" if user_id else f"perma_{line_idx}"
    
    # Store all associated task_ids for reference
    task_ids = all_task_ids or []
    primary_task_id = task_ids[0] if task_ids else f"perma_{line_idx}"

    extra.update({
        "dataset": "perma",
        "data_source": "opsdm_perma",
        "split": "train",
        "first_chunk_only": False,
        "episode_id": episode_id,
        "shared_context_id": episode_id,  # Same as episode_id for consistency
        "user_id": user_id,
        "persona_id": user_id,  # Use user_id as persona_id
        "task_type": task_type,
        "all_task_ids": task_ids,
        "n_tasks": len(task_ids),
        "question_id": primary_task_id,
        "mcq_question": mcq_question,
        "mcq_options": mcq_options,
        "mcq_ground_truth": ground_truth,
        "curriculum_question_ids": task_ids,
        "curriculum_n_questions": len(task_ids),
        "primary_question_id": primary_task_id,
        "primary_end_index": 0,
        "line_idx": line_idx,  # Add line_idx for consistency with PersonaMem
        "jsonl_line_idx": line_idx,
        "context_tier": "perma",
        # Unused core_memory fields kept for parquet schema compatibility.
        "core_memory": "",
        "teacher_core_memory": "",
        "teacher_core_memory_after": "",
    })
    return extra


@dataclass(frozen=True)
class _EpisodeJob:
    order_idx: int
    line_idx: int
    episode_id: str
    turns: list[str]
    extra: dict


def _build_rows_for_episode(
    job: _EpisodeJob,
    encode,
    student: StudentMemoryClient,
    *,
    chunk_tokens: int,
    chunk_soft_overflow: int,
    retrieval_top_k: int,
    similarity_threshold: float,
    count_tokens: Callable[[str], int],
    memory_schema: str = "structured",
    print_student_decisions: bool = False,
    print_student_decision_max_chars: int = 2000,
) -> list[dict]:
    """Process one episode with student model generating memory operations.
    
    For each chunk in order:
    1. Retrieve from memory bank built so far
    2. Call student model to generate memory operations
    3. Apply operations to update memory bank
    4. Store retrieved context and student operations (as offline data)
    
    This enables ablation without online replay - can use pre-computed retrieval.
    """
    turns = job.turns
    extra = dict(job.extra)
    line_idx = job.line_idx

    if not turns:
        return []

    plan = build_episode_chunk_plan(
        turns,
        count_tokens,
        chunk_tokens=chunk_tokens,
        chunk_soft_overflow=chunk_soft_overflow,
    )
    if not plan.turn_groups:
        return []

    # Compute chunk embeddings
    chunk_embs = (
        encode(plan.chunk_texts) if plan.chunk_texts else np.zeros((0, 0), dtype=np.float32)
    )

    # Initialize memory bank for this episode
    bank = MemoryBank(memory_schema=memory_schema)
    student_template = get_student_user_template(memory_schema)
    out: list[dict] = []
    data_source = "opsdm_perma"
    prior_chunk_texts: list[str] = []

    for chunk_idx, turn_indices in enumerate(plan.turn_groups):
        chunk_text = plan.chunk_texts[chunk_idx]

        # Retrieve from memory bank built so far
        retrieved_indices, retrieved_scores, retrieved_context = bank.retrieve_by_user_queries(
            chunk_text,
            encode,
            per_query_top_k=2,
            similarity_threshold=similarity_threshold,
            merged_top_k=retrieval_top_k,
        )

        # Build student prompt with retrieved context
        student_user_content = student_template.format(
            retrieved_context=retrieved_context,
            chunk_text=chunk_text,
            user_persona_block="",
        )

        # Call student model to generate memory operations
        bank_size_before = len(bank.entries)
        student_response = student.generate_memory_operations(student_user_content)
        n_ops = bank.apply_from_response(student_response)
        
        if print_student_decisions:
            logger.info(
                "\n[student_memory_decision] episode=%s chunk=%s/%s "
                "bank=%s->%s n_ops=%s schema=%s\n%s",
                extra.get("episode_id", ""),
                chunk_idx,
                plan.num_chunks,
                bank_size_before,
                len(bank.entries),
                n_ops,
                memory_schema,
                _truncate_for_log(student_response, print_student_decision_max_chars),
            )

        chunk_total = plan.num_chunks
        out.append({
            "data_source": data_source,
            "prompt": [{"role": "user", "content": student_user_content}],
            "ability": "memory",
            "reward_model": {"style": "rule", "ground_truth": ""},
            "extra_info": {
                "line_idx": line_idx,
                "episode_id": extra.get("episode_id"),
                "dataset": extra.get("dataset"),
                "split": extra.get("split"),
                "first_chunk_only": False,
                "chunk_idx": chunk_idx,
                "chunk_total": chunk_total,
                "chunk_tokens": chunk_tokens,
                "chunk_soft_overflow": chunk_soft_overflow,
                "chunk_text": chunk_text,
                "prior_chunk_texts": list(prior_chunk_texts),
                "chunk_embedding": chunk_embs[chunk_idx].astype(np.float32).tolist(),
                # Offline retrieved context (from student-built memory bank)
                "retrieved_context": retrieved_context,
                "retrieval_source": "student_memory_bank",
                "memory_schema": memory_schema,
                "retrieved_memory_indices": retrieved_indices,
                "retrieved_memory_scores": retrieved_scores,
                "memory_bank_size_before": bank_size_before,
                "memory_bank_size_after": len(bank.entries),
                # Student-generated memory operations (offline)
                "student_memory_operations": student_response,
                "student_n_ops_applied": n_ops,
                # Teacher fields empty - not using teacher for this mode
                "teacher_retrieved_context": "",
                "teacher_retrieved_memory_indices": [],
                "teacher_retrieved_memory_scores": [],
                "teacher_memory_operations": "",
                "teacher_n_ops_applied": 0,
                "teacher_harness_xml": "",
                "similarity_threshold": similarity_threshold,
                "retrieval_top_k": retrieval_top_k,
                "turn_indices_in_chunk": turn_indices,
                "shared_context_id": extra.get("episode_id"),
                "context_tier": extra.get("context_tier", "perma"),
                "persona_id": extra.get("user_id"),
                "user_id": extra.get("user_id"),
                "task_type": extra.get("task_type", 3),
                "all_task_ids": extra.get("all_task_ids", []),
                "n_tasks": extra.get("n_tasks", 0),
                "question_id": extra.get("question_id"),
                "chunk_linked_mcqs": [],
                "mcq_question": extra.get("mcq_question", ""),
                "mcq_options": extra.get("mcq_options", ""),
                "mcq_ground_truth": extra.get("mcq_ground_truth", ""),
                "curriculum_question_ids": extra.get("curriculum_question_ids", []),
                "curriculum_n_questions": extra.get("curriculum_n_questions", 1),
                "primary_question_id": extra.get("primary_question_id"),
                "primary_end_index": extra.get("primary_end_index", 0),
                "is_terminal_chunk": chunk_idx == chunk_total - 1,
            },
        })
        prior_chunk_texts.append(chunk_text)

    return out


def _threadsafe_encode(encode, lock):
    if lock is None:
        return encode
    def _wrapped(texts):
        with lock:
            return encode(texts)
    return _wrapped


def prepare_perma_episodes(
    jsonl_path: str,
    encode,
    *,
    chunk_tokens: int,
    chunk_soft_overflow: int,
    count_tokens: Callable[[str], int],
    limit_episodes: int = 0,
) -> dict[str, list[dict]]:
    """Prepare perma data into episode format (chunks with embeddings, no memory yet).
    
    Returns dict mapping episode_id -> list of chunk data for merging.
    Memory operations will be generated later by merge_and_regenerate.
    MCQs are linked to the most relevant chunks via BGE embedding similarity (question only).
    """
    unique_contexts = _load_perma_unique_contexts(jsonl_path)
    
    # Extract all MCQs grouped by user_id
    user_mcqs = _extract_all_mcqs_from_perma(jsonl_path)
    
    episodes: dict[str, list[dict]] = {}
    
    for user_id, context, row, all_task_ids in unique_contexts:
        if limit_episodes > 0 and len(episodes) >= limit_episodes:
            break
        if not context:
            logger.warning("User %s: empty context, skipping", user_id)
            continue
        
        turns = split_context_to_turns(context)
        extra = _extra_from_perma_row(row, 0, all_task_ids)
        episode_id = extra["episode_id"]
        
        # Build chunk plan
        plan = build_episode_chunk_plan(
            turns,
            count_tokens,
            chunk_tokens=chunk_tokens,
            chunk_soft_overflow=chunk_soft_overflow,
        )
        if not plan.turn_groups:
            logger.warning("User %s: no chunks produced, skipping", user_id)
            continue
        
        # Compute chunk embeddings
        chunk_embs = encode(plan.chunk_texts) if plan.chunk_texts else []
        
        # Get MCQs for this user and link to chunks via embedding similarity (question only)
        mcqs_for_user = user_mcqs.get(user_id, [])
        chunk_question_links: dict[int, list[dict]] = {}
        
        if mcqs_for_user:
            # Link MCQs using ONLY question text for similarity (not options)
            chunk_question_links = _link_mcqs_to_chunks_by_question_only(
                turns,
                mcqs_for_user,
                encode,
                count_tokens,
                chunk_tokens=chunk_tokens,
                chunk_soft_overflow=chunk_soft_overflow,
            )
            
            # Log linking distribution
            linked_counts = {k: len(v) for k, v in chunk_question_links.items() if v}
            logger.info(
                "User %s: linked %d MCQs to chunks: %s",
                user_id, len(mcqs_for_user), linked_counts,
            )
        
        # Build chunk data for this episode
        chunks = []
        prior_chunk_texts = []
        all_question_ids = [m["question_id"] for m in mcqs_for_user]
        
        for chunk_idx, turn_indices in enumerate(plan.turn_groups):
            chunk_text = plan.chunk_texts[chunk_idx]
            is_terminal = chunk_idx == plan.num_chunks - 1
            
            # Get MCQs linked to this specific chunk
            chunk_linked_mcqs = chunk_question_links.get(chunk_idx, [])
            
            chunk_data = {
                "data_source": "opsdm_perma",
                "extra_info": {
                    **extra,
                    "chunk_idx": chunk_idx,
                    "chunk_total": plan.num_chunks,
                    "chunk_tokens": chunk_tokens,
                    "chunk_soft_overflow": chunk_soft_overflow,
                    "turn_indices_in_chunk": turn_indices,
                    "is_terminal_chunk": is_terminal,
                    "chunk_linked_mcqs": chunk_linked_mcqs,
                    "curriculum_question_ids": all_question_ids,
                    "curriculum_n_questions": len(mcqs_for_user),
                    # These must be in extra_info for training to read them
                    "chunk_text": chunk_text,
                    "prior_chunk_texts": list(prior_chunk_texts),
                },
                "chunk_idx": chunk_idx,
                "chunk_total": plan.num_chunks,
                "chunk_text": chunk_text,
                "chunk_embedding": chunk_embs[chunk_idx].astype(np.float32).tolist() if len(chunk_embs) > chunk_idx else [],
                "turn_indices_in_chunk": turn_indices,
                "prior_chunk_texts": list(prior_chunk_texts),
            }
            chunks.append(chunk_data)
            prior_chunk_texts.append(chunk_text)
        
        episodes[episode_id] = chunks
        mcq_chunks_count = sum(1 for c in chunks if c["extra_info"].get("chunk_linked_mcqs"))
        logger.info(
            "User %s (episode %s): %d turns -> %d chunks, %d MCQs linked to %d chunks",
            user_id, episode_id[:20], len(turns), len(chunks), len(mcqs_for_user), mcq_chunks_count,
        )
    
    logger.info(
        "Prepared %d perma episodes from %s",
        len(episodes), jsonl_path,
    )
    return episodes


def process_perma_episodes(
    jsonl_path: str,
    encode,
    student: StudentMemoryClient,
    *,
    chunk_tokens: int,
    chunk_soft_overflow: int,
    retrieval_top_k: int,
    similarity_threshold: float,
    count_tokens: Callable[[str], int],
    context_workers: int = 1,
    memory_schema: str = "structured",
    print_student_decisions: bool = False,
    print_student_decision_max_chars: int = 2000,
    limit_episodes: int = 0,
) -> list[dict]:
    """Process all perma episodes and return parquet rows (legacy, not used in new flow).
    
    Note: Each user in perma has exactly one unique context with multiple task_ids.
    We deduplicate by user_id to avoid processing the same context multiple times.
    
    Uses student model (4B) to generate memory operations offline, building
    memory bank progressively for each user context.
    """
    jobs: list[_EpisodeJob] = []
    
    # Load unique contexts per user (deduplication)
    unique_contexts = _load_perma_unique_contexts(jsonl_path)
    
    for user_id, context, row, all_task_ids in unique_contexts:
        if limit_episodes > 0 and len(jobs) >= limit_episodes:
            break
        if not context:
            logger.warning("User %s: empty context, skipping", user_id)
            continue
        
        turns = split_context_to_turns(context)
        extra = _extra_from_perma_row(row, 0, all_task_ids)
        
        jobs.append(_EpisodeJob(
            order_idx=len(jobs),
            line_idx=0,
            episode_id=extra["episode_id"],
            turns=turns,
            extra=extra,
        ))
        
        logger.info(
            "User %s: %d turns, %d chars, %d associated tasks",
            user_id, len(turns), len(context), len(all_task_ids),
        )
    
    logger.info(
        "Loaded %d unique user contexts from %s (deduplicated from original rows)",
        len(jobs), jsonl_path,
    )
    
    encode_lock = threading.Lock() if context_workers > 1 else None
    safe_encode = _threadsafe_encode(encode, encode_lock)
    
    all_rows: list[dict] = []
    n_done = 0
    t0 = time.time()
    
    def process_job(job):
        return job.order_idx, _build_rows_for_episode(
            job,
            safe_encode,
            student,
            chunk_tokens=chunk_tokens,
            chunk_soft_overflow=chunk_soft_overflow,
            retrieval_top_k=retrieval_top_k,
            similarity_threshold=similarity_threshold,
            count_tokens=count_tokens,
            memory_schema=memory_schema,
            print_student_decisions=print_student_decisions,
            print_student_decision_max_chars=print_student_decision_max_chars,
        )
    
    ordered_rows: list[list[dict] | None] = [None] * len(jobs)
    
    if context_workers <= 1:
        for job in jobs:
            ep_t0 = time.time()
            order_idx, ep_rows = process_job(job)
            ordered_rows[order_idx] = ep_rows
            n_done += 1
            logger.info(
                "  done %s: %d turns, %d chunks in %.1fs (%d/%d episodes)",
                job.episode_id[:20], len(job.turns), len(ep_rows),
                time.time() - ep_t0, n_done, len(jobs),
            )
    else:
        logger.info("Parallel context prep: %d workers, %d episodes", context_workers, len(jobs))
        with ThreadPoolExecutor(max_workers=context_workers) as pool:
            futures = {pool.submit(process_job, job): job for job in jobs}
            for fut in as_completed(futures):
                job = futures[fut]
                order_idx, ep_rows = fut.result()
                ordered_rows[order_idx] = ep_rows
                n_done += 1
                logger.info(
                    "  done %s: %d turns, %d chunks (%d/%d episodes)",
                    job.episode_id[:20], len(job.turns), len(ep_rows), n_done, len(jobs),
                )
    
    for ep_rows in ordered_rows:
        if ep_rows:
            all_rows.extend(ep_rows)
    
    logger.info(
        "Processed %d chunk rows from %d episodes in %.1fs",
        len(all_rows), len(jobs), time.time() - t0,
    )
    return all_rows


def load_existing_parquet_episodes(parquet_path: str) -> dict[str, list[dict]]:
    """Load existing parquet and group chunks by episode_id.
    
    Returns dict mapping episode_id -> list of chunk rows (sorted by chunk_idx).
    """
    logger.info("Loading existing parquet: %s", parquet_path)
    df = pd.read_parquet(parquet_path)
    logger.info("Loaded %d rows from existing parquet", len(df))
    
    episodes: dict[str, list[dict]] = {}
    
    for idx, row in df.iterrows():
        extra = row.get("extra_info") or {}
        if isinstance(extra, str):
            extra = json.loads(extra)
        
        # Get episode identifier
        episode_id = str(
            extra.get("shared_context_id") 
            or extra.get("episode_id") 
            or f"unknown_{idx}"
        )
        
        chunk_data = {
            "data_source": row.get("data_source", "opsdm_personamem"),
            "extra_info": dict(extra),
            "chunk_idx": extra.get("chunk_idx", 0),
            "chunk_total": extra.get("chunk_total", 1),
            "chunk_text": extra.get("chunk_text", ""),
            "chunk_embedding": extra.get("chunk_embedding", []),
            "turn_indices_in_chunk": extra.get("turn_indices_in_chunk", []),
            "prior_chunk_texts": extra.get("prior_chunk_texts", []),
        }
        
        if episode_id not in episodes:
            episodes[episode_id] = []
        episodes[episode_id].append(chunk_data)
    
    # Sort chunks within each episode by chunk_idx
    for episode_id in episodes:
        episodes[episode_id].sort(key=lambda x: x["chunk_idx"])
    
    logger.info("Grouped into %d episodes from existing parquet", len(episodes))
    return episodes


def regenerate_episode_memory(
    episode_id: str,
    chunks: list[dict],
    encode,
    student: StudentMemoryClient,
    *,
    retrieval_top_k: int,
    similarity_threshold: float,
    memory_schema: str = "structured",
    print_student_decisions: bool = False,
    print_student_decision_max_chars: int = 2000,
) -> list[dict]:
    """Regenerate offline memory for an episode using student model.
    
    Takes existing chunk data and rebuilds memory bank with student model.
    """
    if not chunks:
        return []
    
    bank = MemoryBank(memory_schema=memory_schema)
    student_template = get_student_user_template(memory_schema)
    out: list[dict] = []
    
    for chunk in chunks:
        extra = dict(chunk["extra_info"])
        chunk_text = chunk["chunk_text"]
        chunk_idx = chunk["chunk_idx"]
        chunk_total = chunk["chunk_total"]
        chunk_embedding = chunk.get("chunk_embedding", [])
        
        # Retrieve from memory bank built so far
        retrieved_indices, retrieved_scores, retrieved_context = bank.retrieve_by_user_queries(
            chunk_text,
            encode,
            per_query_top_k=2,
            similarity_threshold=similarity_threshold,
            merged_top_k=retrieval_top_k,
        )
        
        # Build student prompt with retrieved context
        student_user_content = student_template.format(
            retrieved_context=retrieved_context,
            chunk_text=chunk_text,
            user_persona_block="",
        )
        
        # Call student model to generate memory operations
        bank_size_before = len(bank.entries)
        student_response = student.generate_memory_operations(student_user_content)
        n_ops = bank.apply_from_response(student_response)
        
        if print_student_decisions:
            logger.info(
                "\n[student_memory_decision] episode=%s chunk=%s/%s "
                "bank=%s->%s n_ops=%s\n%s",
                episode_id[:20],
                chunk_idx,
                chunk_total,
                bank_size_before,
                len(bank.entries),
                n_ops,
                _truncate_for_log(student_response, print_student_decision_max_chars),
            )
        
        # Update extra_info with new memory data
        extra.update({
            "retrieved_context": retrieved_context,
            "retrieval_source": "student_memory_bank",
            "memory_schema": memory_schema,
            "retrieved_memory_indices": retrieved_indices,
            "retrieved_memory_scores": retrieved_scores,
            "memory_bank_size_before": bank_size_before,
            "memory_bank_size_after": len(bank.entries),
            "student_memory_operations": student_response,
            "student_n_ops_applied": n_ops,
            # Add retrieval parameters for consistency with PersonaMem
            "similarity_threshold": similarity_threshold,
            "retrieval_top_k": retrieval_top_k,
            # Clear old teacher fields
            "teacher_retrieved_context": "",
            "teacher_retrieved_memory_indices": [],
            "teacher_retrieved_memory_scores": [],
            "teacher_memory_operations": "",
            "teacher_n_ops_applied": 0,
            "teacher_harness_xml": "",
        })
        
        out.append({
            "data_source": chunk["data_source"],
            "prompt": [{"role": "user", "content": student_user_content}],
            "ability": "memory",
            "reward_model": {"style": "rule", "ground_truth": ""},
            "extra_info": extra,
        })
    
    return out


def merge_and_regenerate(
    existing_parquet: str,
    perma_episodes: dict[str, list[dict]],
    encode,
    student: StudentMemoryClient,
    out_dir: str,
    *,
    retrieval_top_k: int,
    similarity_threshold: float,
    memory_schema: str = "structured",
    print_student_decisions: bool = False,
    print_student_decision_max_chars: int = 2000,
    episode_workers: int = 4,
) -> None:
    """Merge PersonaMem and perma data, then regenerate ALL offline memory.
    
    Different episodes are processed in parallel (each has independent memory bank).
    Within each episode, chunks are processed sequentially to build memory bank.
    """
    os.makedirs(out_dir, exist_ok=True)
    
    # Load existing PersonaMem episodes
    personamem_episodes = load_existing_parquet_episodes(existing_parquet)
    
    # Merge episodes
    all_episodes = dict(personamem_episodes)
    for ep_id, chunks in perma_episodes.items():
        if ep_id in all_episodes:
            logger.warning("Episode %s exists in both datasets, using perma version", ep_id)
        all_episodes[ep_id] = chunks
    
    logger.info(
        "Total episodes to process: %d (PersonaMem: %d, Perma: %d), workers: %d",
        len(all_episodes), len(personamem_episodes), len(perma_episodes), episode_workers,
    )
    
    # Thread-safe encode wrapper
    encode_lock = threading.Lock() if episode_workers > 1 else None
    safe_encode = _threadsafe_encode(encode, encode_lock)
    
    # Process function for each episode
    def process_episode(item: tuple[int, str, list[dict]]) -> tuple[int, str, list[dict]]:
        order_idx, episode_id, chunks = item
        ep_rows = regenerate_episode_memory(
            episode_id,
            chunks,
            safe_encode,
            student,
            retrieval_top_k=retrieval_top_k,
            similarity_threshold=similarity_threshold,
            memory_schema=memory_schema,
            print_student_decisions=print_student_decisions,
            print_student_decision_max_chars=print_student_decision_max_chars,
        )
        return order_idx, episode_id, ep_rows
    
    # Build job list with order index
    jobs = [(i, ep_id, chunks) for i, (ep_id, chunks) in enumerate(all_episodes.items())]
    
    # Regenerate memory for all episodes (parallel)
    t0 = time.time()
    n_done = 0
    ordered_results: list[tuple[str, list[dict]] | None] = [None] * len(jobs)
    
    if episode_workers <= 1:
        # Serial processing
        for order_idx, episode_id, chunks in jobs:
            ep_t0 = time.time()
            _, _, ep_rows = process_episode((order_idx, episode_id, chunks))
            ordered_results[order_idx] = (episode_id, ep_rows)
            n_done += 1
            logger.info(
                "  done %s: %d chunks in %.1fs (%d/%d episodes)",
                episode_id[:20], len(ep_rows), time.time() - ep_t0, n_done, len(jobs),
            )
    else:
        # Parallel processing
        logger.info("Processing episodes in parallel with %d workers...", episode_workers)
        with ThreadPoolExecutor(max_workers=episode_workers) as pool:
            futures = {pool.submit(process_episode, job): job for job in jobs}
            for fut in as_completed(futures):
                order_idx, episode_id, ep_rows = fut.result()
                ordered_results[order_idx] = (episode_id, ep_rows)
                n_done += 1
                logger.info(
                    "  done %s: %d chunks (%d/%d episodes)",
                    episode_id[:20], len(ep_rows), n_done, len(jobs),
                )
    
    # Collect all rows in order
    all_rows: list[dict] = []
    for result in ordered_results:
        if result:
            _, ep_rows = result
            all_rows.extend(ep_rows)
    
    logger.info(
        "Regenerated %d chunk rows from %d episodes in %.1fs",
        len(all_rows), len(all_episodes), time.time() - t0,
    )
    
    # Reindex and save
    for i, row in enumerate(all_rows):
        row["extra_info"]["index"] = i
    
    out_path = os.path.join(out_dir, "train.parquet")
    df = pd.DataFrame(_normalize_rows_for_parquet(all_rows))
    df.to_parquet(out_path, index=False)
    logger.info("Saved combined parquet: %d rows -> %s", len(df), out_path)
    
    # Save manifest
    manifest = {
        "source_parquet": existing_parquet,
        "personamem_episodes": len(personamem_episodes),
        "perma_episodes": len(perma_episodes),
        "total_episodes": len(all_episodes),
        "total_rows": len(all_rows),
        "memory_regenerated": True,
        "memory_schema": memory_schema,
    }
    manifest_path = os.path.join(out_dir, "merge_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    logger.info("Saved manifest -> %s", manifest_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--perma-jsonl",
        default="",
        help="Path to perma_user6_4_train.jsonl",
    )
    parser.add_argument(
        "--existing-parquet",
        default="",
        help="Path to existing train.parquet to merge with",
    )
    parser.add_argument(
        "--out-dir",
        default="",
        help="Output directory for merged dataset",
    )
    parser.add_argument("--embedding-model", default=os.environ.get("EMBEDDING_MODEL", "BAAI/bge-m3"))
    parser.add_argument("--tokenizer", default=os.environ.get("TOKENIZER", os.environ.get("MODEL_PATH", "")))
    parser.add_argument("--chunk-tokens", type=int, default=2048)
    parser.add_argument("--chunk-soft-overflow", type=int, default=DEFAULT_CHUNK_SOFT_OVERFLOW)
    parser.add_argument("--retrieval-top-k", type=int, default=10)
    parser.add_argument("--similarity-threshold", type=float, default=0.3)
    parser.add_argument("--episode-workers", type=int, default=4, help="Parallel workers for different episodes (each episode processed sequentially)")
    parser.add_argument("--limit-episodes", type=int, default=0)
    parser.add_argument("--encode-batch-size", type=int, default=4)
    parser.add_argument("--no-fp16", action="store_true")
    parser.add_argument(
        "--memory-schema",
        choices=("flat", "structured"),
        default="structured",
    )
    parser.add_argument("--print-student-decisions", action="store_true")
    parser.add_argument("--print-student-decision-max-chars", type=int, default=2000)
    # Student model arguments
    parser.add_argument("--student-base-url", default="http://127.0.0.1:8199/v1")
    parser.add_argument("--student-model", default="")
    parser.add_argument("--student-model-path", default=os.environ.get("MODEL_PATH", ""))
    parser.add_argument("--student-api-key", default="EMPTY")
    parser.add_argument("--student-temperature", type=float, default=0.6)
    parser.add_argument("--student-max-tokens", type=int, default=2048)
    parser.add_argument("--student-enable-thinking", action="store_true")
    
    args = parser.parse_args()
    if not args.perma_jsonl or not args.existing_parquet or not args.out_dir:
        parser.error("--perma-jsonl, --existing-parquet, and --out-dir are required")

    # Load embedding model
    logger.info("Loading BGE-M3 embedder...")
    encode = load_bge_m3_embedder(
        args.embedding_model,
        use_fp16=not args.no_fp16,
        encode_batch_size=args.encode_batch_size,
    )
    
    # Load tokenizer for chunk packing
    tokenizer_path = (args.tokenizer or "").strip() or None
    count_tokens = make_count_tokens_fn(tokenizer_path)
    if tokenizer_path:
        logger.info("Chunk packing tokenizer: %s", tokenizer_path)
    
    # Initialize student client
    from openai import OpenAI
    s_model = args.student_model.strip() or os.path.basename(args.student_model_path.rstrip("/"))
    s_client = OpenAI(
        api_key=args.student_api_key or "EMPTY",
        base_url=args.student_base_url.rstrip("/"),
    )
    s_model = resolve_student_model_id(s_client, s_model)
    student = StudentMemoryClient(
        args.student_base_url,
        s_model,
        api_key=args.student_api_key,
        temperature=args.student_temperature,
        max_tokens=args.student_max_tokens,
        enable_thinking=args.student_enable_thinking,
    )
    logger.info("Student model: %s @ %s", s_model, args.student_base_url)
    
    # Step 1: Process perma data into episodes (chunks with embeddings, no memory yet)
    logger.info("Step 1: Processing perma data into chunks...")
    perma_episodes = prepare_perma_episodes(
        args.perma_jsonl,
        encode,
        chunk_tokens=args.chunk_tokens,
        chunk_soft_overflow=args.chunk_soft_overflow,
        count_tokens=count_tokens,
        limit_episodes=args.limit_episodes,
    )
    
    if not perma_episodes:
        logger.error("No perma episodes produced, exiting")
        return
    
    # Step 2: Merge with PersonaMem and regenerate ALL memory using student model
    logger.info("Step 2: Merging datasets and regenerating ALL offline memory...")
    merge_and_regenerate(
        args.existing_parquet,
        perma_episodes,
        encode,
        student,
        args.out_dir,
        retrieval_top_k=args.retrieval_top_k,
        similarity_threshold=args.similarity_threshold,
        memory_schema=args.memory_schema,
        print_student_decisions=args.print_student_decisions,
        print_student_decision_max_chars=args.print_student_decision_max_chars,
        episode_workers=args.episode_workers,
    )
    logger.info("Done!")


if __name__ == "__main__":
    main()
