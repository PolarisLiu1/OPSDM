"""Expand PersonaMem shared contexts into independent OPSDM chunk training parquet rows.

**Default** uses contexts from ``personamem_curriculum_train.jsonl`` (via ``questions_*.csv``
→ ``shared_context_id``), not every row in ``shared_contexts_32k.jsonl``. Optional 128k
contexts are sampled from ``shared_contexts_128k.jsonl`` while excluding any context
that appears in ``personamem_curriculum_test_128k.jsonl``.

Per episode: drop all ``system`` blocks; train on user–assistant turns only. MCQ metadata
from curriculum is stored in ``extra_info`` for downstream question-aware training.

**Default (memory-bank) pipeline** — sequential teacher labeling + memory retrieval:

1. Pack dialogue into chunks (4096 tokens).
2. For each chunk in order: BGE-retrieve top-k from the **memory bank** built so far
   (not raw prior turns).
3. Call strong teacher (Qwen3-32B via vLLM) with the same student prompt to produce
   ``<memory_operations>``; apply ops to the bank for the next chunk.

Legacy ``--retrieval-source raw_turns`` skips teacher and retrieves prior **turns** only.

``--retrieval-source online_replay`` stores chunk metadata + teacher labels only. The
student prompt uses empty retrieved memory; training rebuilds memory online via
``opsdm.online_student_replay``.

Retrieval: per-chunk user queries each retrieve top-2 above ``--similarity-threshold``,
deduplicate, then keep top ``--retrieval-top-k`` (default **10**) by similarity.
``--context-workers`` runs multiple contexts in parallel; each context keeps its own
memory bank and processes chunks strictly in order (no cross-context sharing).

Usage::

    python data_prep/prepare_opsdm_personamem.py \\
        --curriculum-train-jsonl .../personamem_curriculum_train.jsonl \\
        --curriculum-test-128k-jsonl .../personamem_curriculum_test_128k.jsonl \\
        --contexts-jsonl .../shared_contexts_32k.jsonl \\
        --contexts-128k-jsonl .../shared_contexts_128k.jsonl \\
        --sample-128k 50 \\
        --stats-only
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import logging
import os
import random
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
    format_retrieved_turns,
    make_count_tokens_fn,
    messages_to_user_assistant_turns,
    resolve_turns_for_messages,
    retrieve_from_prior_turn_indices,
    split_context_to_turns,
)
from data_prep.opsdm_curriculum_questions import link_curriculum_questions_to_chunks
from data_prep.teacher_client import TeacherMemoryClient, resolve_teacher_model_id

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

EpisodeTuple = tuple[int, str, list, str, dict]


def _requires_teacher_labeling(retrieval_source: str) -> bool:
    return retrieval_source in ("memory_bank", "online_replay")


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
    """Coerce nested extra_info values so PyArrow can write mixed-dataset parquet."""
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


def _write_parquet_rows(rows: list[dict], output_path: str) -> None:
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    pd.DataFrame(_normalize_rows_for_parquet(rows)).to_parquet(output_path, index=False)


def _parse_extra_info(extra: Any) -> dict:
    if extra is None:
        return {}
    if isinstance(extra, dict):
        return dict(extra)
    if isinstance(extra, str):
        try:
            parsed = json.loads(extra)
        except json.JSONDecodeError:
            parsed = ast.literal_eval(extra)
        return dict(parsed) if isinstance(parsed, dict) else {}
    return {}


def _parse_prompt_messages(prompt: Any) -> list[dict]:
    if isinstance(prompt, list):
        return [dict(m) for m in prompt if isinstance(m, dict)]
    if isinstance(prompt, str):
        try:
            parsed = json.loads(prompt)
        except json.JSONDecodeError:
            parsed = ast.literal_eval(prompt)
        if isinstance(parsed, list):
            return [dict(m) for m in parsed if isinstance(m, dict)]
    return []


def _split_mcq_prompt(content: str) -> tuple[str, str]:
    marker = "\n\nOptions:\n"
    if marker in content:
        question, options = content.split(marker, 1)
        return question.strip(), options.strip()
    return content.strip(), ""


def _load_question_maps(
    questions_32k_csv: str,
    questions_128k_csv: str,
) -> dict[str, dict[str, str]]:
    """Map ``question_id`` → shared context metadata from PersonaMem CSVs."""
    qmap: dict[str, dict[str, str]] = {}
    for tier, path in (("32k", questions_32k_csv), ("128k", questions_128k_csv)):
        if not path or not os.path.isfile(path):
            logger.warning("Questions CSV missing for %s tier: %s", tier, path)
            continue
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                qid = (row.get("question_id") or "").strip()
                ctx_id = (row.get("shared_context_id") or "").strip()
                if not qid or not ctx_id:
                    continue
                qmap[qid] = {
                    "shared_context_id": ctx_id,
                    "context_tier": tier,
                    "persona_id": (row.get("persona_id") or "").strip(),
                    "question_type": (row.get("question_type") or "").strip(),
                    "topic": (row.get("topic") or "").strip(),
                }
    logger.info(
        "Loaded %d question→context mappings (%s, %s)",
        len(qmap), questions_32k_csv, questions_128k_csv,
    )
    return qmap


def _iter_curriculum_rows(jsonl_path: str):
    with open(jsonl_path, encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            yield line_idx, row


def _collect_curriculum_context_meta(
    curriculum_jsonl: str,
    qmap: dict[str, dict[str, str]],
) -> dict[str, dict]:
    """Group curriculum rows by ``shared_context_id`` with attached MCQ metadata."""
    by_ctx: dict[str, dict] = {}
    missing = 0
    for _line_idx, row in _iter_curriculum_rows(curriculum_jsonl):
        extra = _parse_extra_info(row.get("extra_info"))
        qid = str(extra.get("question_id") or "").strip()
        if not qid or qid not in qmap:
            missing += 1
            continue

        ctx_id = qmap[qid]["shared_context_id"]
        prompt_msgs = _parse_prompt_messages(row.get("prompt"))
        prompt_content = ""
        if prompt_msgs:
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

        entry = by_ctx.setdefault(
            ctx_id,
            {
                "context_tier": qmap[qid]["context_tier"],
                "persona_id": qmap[qid].get("persona_id") or extra.get("persona_id"),
                "questions": [],
            },
        )
        entry["questions"].append({
            "question_id": qid,
            "question_type": extra.get("question_type") or qmap[qid].get("question_type"),
            "topic": extra.get("topic") or qmap[qid].get("topic"),
            "end_index": int(extra.get("end_index") or 0),
            "mcq_question": mcq_question,
            "mcq_options": mcq_options,
            "mcq_ground_truth": ground_truth,
        })

    for ctx_id, meta in by_ctx.items():
        questions = meta["questions"]
        primary = max(questions, key=lambda q: q.get("end_index", 0))
        meta["curriculum_question_ids"] = [q["question_id"] for q in questions]
        meta["curriculum_n_questions"] = len(questions)
        meta["mcq_question"] = primary["mcq_question"]
        meta["mcq_options"] = primary["mcq_options"]
        meta["mcq_ground_truth"] = primary["mcq_ground_truth"]
        meta["primary_question_id"] = primary["question_id"]
        meta["primary_end_index"] = primary["end_index"]

    if missing:
        logger.warning(
            "Skipped %d curriculum rows without question_id mapping in %s",
            missing, curriculum_jsonl,
        )
    logger.info(
        "Curriculum %s → %d unique shared_context_id(s)",
        os.path.basename(curriculum_jsonl), len(by_ctx),
    )
    return by_ctx


def _collect_exclude_context_ids(
    curriculum_jsonl: str,
    qmap: dict[str, dict[str, str]],
) -> set[str]:
    exclude: set[str] = set()
    for _line_idx, row in _iter_curriculum_rows(curriculum_jsonl):
        extra = _parse_extra_info(row.get("extra_info"))
        qid = str(extra.get("question_id") or "").strip()
        if qid in qmap:
            exclude.add(qmap[qid]["shared_context_id"])
    logger.info(
        "Exclude %d shared_context_id(s) from sampling via %s",
        len(exclude), os.path.basename(curriculum_jsonl),
    )
    return exclude


def _episode_extra_from_curriculum_meta(ctx_id: str, meta: dict) -> dict:
    return {
        "dataset": "personamem",
        "data_source": "opsdm_personamem",
        "shared_context_id": ctx_id,
        "context_tier": meta.get("context_tier"),
        "persona_id": meta.get("persona_id"),
        "curriculum_source": "personamem_curriculum_train",
        "curriculum_question_ids": meta.get("curriculum_question_ids", []),
        "curriculum_n_questions": meta.get("curriculum_n_questions", 0),
        "curriculum_questions": meta.get("questions", []),
        "primary_question_id": meta.get("primary_question_id"),
        "primary_end_index": meta.get("primary_end_index"),
        "mcq_question": meta.get("mcq_question", ""),
        "mcq_options": meta.get("mcq_options", ""),
        "mcq_ground_truth": meta.get("mcq_ground_truth", ""),
    }


def _chunk_curriculum_extra(extra: dict, chunk_idx: int, chunk_total: int) -> dict:
    fields = (
        "mcq_question",
        "mcq_options",
        "mcq_ground_truth",
        "curriculum_question_ids",
        "curriculum_n_questions",
        "primary_question_id",
        "primary_end_index",
    )
    out = {k: extra[k] for k in fields if k in extra}
    out["is_terminal_chunk"] = chunk_idx == chunk_total - 1
    return out


def _chunk_linked_mcqs_for_idx(extra: dict, chunk_idx: int) -> list[dict]:
    links = extra.get("chunk_question_links") or {}
    return list(links.get(chunk_idx) or links.get(str(chunk_idx)) or [])


def _episode_data_source(extra: dict) -> str:
    return str(extra.get("data_source") or "opsdm_personamem")


def _chunk_indices_to_process(
    plan,
    first_chunk_only: bool,
) -> list[tuple[int, list[int]]]:
    if first_chunk_only:
        if not plan.turn_groups:
            return []
        return [(0, plan.turn_groups[0])]
    return list(enumerate(plan.turn_groups))


def _build_rows_teacher_memory_bank(
    line_idx: int,
    turns: list[str],
    extra: dict,
    encode,
    teacher: TeacherMemoryClient,
    chunk_tokens: int,
    chunk_soft_overflow: int,
    retrieval_top_k: int,
    similarity_threshold: float,
    count_tokens: Callable[[str], int],
    *,
    first_chunk_only: bool = False,
    memory_schema: str = "flat",
    print_teacher_decisions: bool = False,
    print_teacher_decision_max_chars: int = 2000,
) -> list[dict]:
    """Sequential teacher labeling; retrieve from memory bank (not raw dialogue)."""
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

    chunk_embs = (
        encode(plan.chunk_texts) if plan.chunk_texts else np.zeros((0, 0), dtype=np.float32)
    )

    bank = MemoryBank(memory_schema=memory_schema)
    student_template = get_student_user_template(memory_schema)
    out: list[dict] = []
    data_source = _episode_data_source(extra)
    prior_chunk_texts: list[str] = []

    for chunk_idx, turn_indices in _chunk_indices_to_process(plan, first_chunk_only):
        chunk_text = plan.chunk_texts[chunk_idx]

        # Multi-query retrieval: per user query top-2, dedup, then cap at retrieval_top_k.
        retrieved_indices, retrieved_scores, retrieved_context = bank.retrieve_by_user_queries(
            chunk_text,
            encode,
            per_query_top_k=2,
            similarity_threshold=similarity_threshold,
            merged_top_k=retrieval_top_k,
        )

        user_content = student_template.format(
            retrieved_context=retrieved_context,
            chunk_text=chunk_text,
            user_persona_block="",
        )
        linked_mcqs = _chunk_linked_mcqs_for_idx(extra, chunk_idx)
        teacher_response, teacher_harness_xml = teacher.generate_memory_operations_with_data_prep_harness(
            user_content,
            retrieved_context=retrieved_context,
            chunk_text=chunk_text,
            linked_mcqs=linked_mcqs,
        )
        bank_size_before = len(bank.entries)
        n_ops = bank.apply_from_response(teacher_response)
        if print_teacher_decisions:
            logger.info(
                "\n[teacher_memory_decision] line_idx=%s episode=%s chunk=%s/%s "
                "bank=%s->%s n_ops=%s schema=%s\n%s",
                line_idx,
                extra.get("shared_context_id", extra.get("episode_id", "")),
                chunk_idx,
                (1 if first_chunk_only else plan.num_chunks),
                bank_size_before,
                len(bank.entries),
                n_ops,
                memory_schema,
                _truncate_for_log(teacher_response, print_teacher_decision_max_chars),
            )

        chunk_total = 1 if first_chunk_only else plan.num_chunks
        out.append({
            "data_source": data_source,
            "prompt": [{"role": "user", "content": user_content}],
            "ability": "memory",
            "reward_model": {"style": "rule", "ground_truth": ""},
            "extra_info": {
                "line_idx": line_idx,
                "episode_id": extra.get(
                    "episode_id",
                    extra.get("shared_context_id", extra.get("persona_id", line_idx)),
                ),
                "dataset": extra.get("dataset"),
                "split": extra.get("split"),
                "first_chunk_only": first_chunk_only,
                "chunk_idx": chunk_idx,
                "chunk_total": chunk_total,
                "chunk_tokens": chunk_tokens,
                "chunk_soft_overflow": chunk_soft_overflow,
                "chunk_text": chunk_text,
                "prior_chunk_texts": list(prior_chunk_texts),
                "retrieved_context": retrieved_context,
                "retrieval_source": "memory_bank",
                "memory_schema": memory_schema,
                "retrieved_memory_indices": retrieved_indices,
                "retrieved_memory_scores": retrieved_scores,
                "memory_bank_size_before": bank_size_before,
                "memory_bank_size_after": len(bank.entries),
                "teacher_memory_operations": teacher_response,
                "teacher_n_ops_applied": n_ops,
                "similarity_threshold": similarity_threshold,
                "retrieval_top_k": retrieval_top_k,
                "turn_indices_in_chunk": turn_indices,
                "shared_context_id": extra.get("shared_context_id"),
                "context_tier": extra.get("context_tier"),
                "persona_id": extra.get("persona_id"),
                "question_id": extra.get("primary_question_id") or extra.get("question_id"),
                "chunk_linked_mcqs": linked_mcqs,
                "teacher_harness_xml": teacher_harness_xml,
                **_chunk_curriculum_extra(extra, chunk_idx, chunk_total),
            },
        })
        prior_chunk_texts.append(chunk_text)

    return out


def _build_rows_teacher_online_replay(
    line_idx: int,
    turns: list[str],
    extra: dict,
    encode,
    teacher: TeacherMemoryClient,
    chunk_tokens: int,
    chunk_soft_overflow: int,
    retrieval_top_k: int,
    similarity_threshold: float,
    count_tokens: Callable[[str], int],
    *,
    first_chunk_only: bool = False,
    memory_schema: str = "flat",
    print_teacher_decisions: bool = False,
    print_teacher_decision_max_chars: int = 2000,
) -> list[dict]:
    """Teacher labels + metadata only; student memory is rebuilt during training."""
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

    chunk_embs = (
        encode(plan.chunk_texts) if plan.chunk_texts else np.zeros((0, 0), dtype=np.float32)
    )

    bank = MemoryBank(memory_schema=memory_schema)
    student_template = get_student_user_template(memory_schema)
    out: list[dict] = []
    data_source = _episode_data_source(extra)
    prior_chunk_texts: list[str] = []

    for chunk_idx, turn_indices in _chunk_indices_to_process(plan, first_chunk_only):
        chunk_text = plan.chunk_texts[chunk_idx]

        # Multi-query retrieval: per user query top-2, dedup, then cap at retrieval_top_k.
        retrieved_indices, retrieved_scores, teacher_retrieved_context = bank.retrieve_by_user_queries(
            chunk_text,
            encode,
            per_query_top_k=2,
            similarity_threshold=similarity_threshold,
            merged_top_k=retrieval_top_k,
        )

        student_user_content = student_template.format(
            retrieved_context=EMPTY_RETRIEVED_CONTEXT,
            chunk_text=chunk_text,
            user_persona_block="",
        )
        linked_mcqs = _chunk_linked_mcqs_for_idx(extra, chunk_idx)
        teacher_response, teacher_harness_xml = teacher.generate_memory_operations_with_data_prep_harness(
            student_user_content,
            retrieved_context=teacher_retrieved_context,
            chunk_text=chunk_text,
            linked_mcqs=linked_mcqs,
        )
        bank_size_before = len(bank.entries)
        n_ops = bank.apply_from_response(teacher_response)
        if print_teacher_decisions:
            logger.info(
                "\n[teacher_memory_decision] line_idx=%s episode=%s chunk=%s/%s "
                "bank=%s->%s n_ops=%s schema=%s mode=online_replay\n%s",
                line_idx,
                extra.get("shared_context_id", extra.get("episode_id", "")),
                chunk_idx,
                (1 if first_chunk_only else plan.num_chunks),
                bank_size_before,
                len(bank.entries),
                n_ops,
                memory_schema,
                _truncate_for_log(teacher_response, print_teacher_decision_max_chars),
            )

        chunk_total = 1 if first_chunk_only else plan.num_chunks
        out.append({
            "data_source": data_source,
            "prompt": [{"role": "user", "content": student_user_content}],
            "ability": "memory",
            "reward_model": {"style": "rule", "ground_truth": ""},
            "extra_info": {
                "line_idx": line_idx,
                "episode_id": extra.get(
                    "episode_id",
                    extra.get("shared_context_id", extra.get("persona_id", line_idx)),
                ),
                "dataset": extra.get("dataset"),
                "split": extra.get("split"),
                "first_chunk_only": first_chunk_only,
                "chunk_idx": chunk_idx,
                "chunk_total": chunk_total,
                "chunk_tokens": chunk_tokens,
                "chunk_soft_overflow": chunk_soft_overflow,
                "chunk_text": chunk_text,
                "prior_chunk_texts": list(prior_chunk_texts),
                "chunk_embedding": chunk_embs[chunk_idx].astype(np.float32).tolist(),
                "retrieved_context": EMPTY_RETRIEVED_CONTEXT,
                "retrieval_source": "online_replay",
                "memory_schema": memory_schema,
                "teacher_retrieved_context": teacher_retrieved_context,
                "teacher_retrieved_memory_indices": retrieved_indices,
                "teacher_retrieved_memory_scores": retrieved_scores,
                "memory_bank_size_before": bank_size_before,
                "memory_bank_size_after": len(bank.entries),
                "teacher_memory_operations": teacher_response,
                "teacher_n_ops_applied": n_ops,
                "similarity_threshold": similarity_threshold,
                "retrieval_top_k": retrieval_top_k,
                "turn_indices_in_chunk": turn_indices,
                "shared_context_id": extra.get("shared_context_id"),
                "context_tier": extra.get("context_tier"),
                "persona_id": extra.get("persona_id"),
                "question_id": extra.get("primary_question_id") or extra.get("question_id"),
                "chunk_linked_mcqs": linked_mcqs,
                "teacher_harness_xml": teacher_harness_xml,
                **_chunk_curriculum_extra(extra, chunk_idx, chunk_total),
            },
        })
        prior_chunk_texts.append(chunk_text)

    return out


def _build_rows_raw_turns(
    line_idx: int,
    turns: list[str],
    extra: dict,
    encode,
    chunk_tokens: int,
    chunk_soft_overflow: int,
    retrieval_top_k: int,
    similarity_threshold: float,
    count_tokens: Callable[[str], int],
    *,
    first_chunk_only: bool = False,
    memory_schema: str = "flat",
) -> list[dict]:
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

    # One BGE forward pass for all turns in this episode.
    turn_embs_all = encode(turns)
    chunk_embs = (
        encode(plan.chunk_texts) if plan.chunk_texts else np.zeros((0, 0), dtype=np.float32)
    )

    out: list[dict] = []
    prior_turn_indices: list[int] = []
    prior_chunk_texts: list[str] = []
    data_source = _episode_data_source(extra)
    student_template = get_student_user_template(memory_schema)

    for chunk_idx, turn_indices in _chunk_indices_to_process(plan, first_chunk_only):
        chunk_text = plan.chunk_texts[chunk_idx]

        if prior_turn_indices:
            query_emb = chunk_embs[chunk_idx]
            retrieved_global, retrieved_scores = retrieve_from_prior_turn_indices(
                query_emb,
                prior_turn_indices,
                turn_embs_all,
                k=retrieval_top_k,
                similarity_threshold=similarity_threshold,
            )
        else:
            retrieved_global, retrieved_scores = [], []

        retrieved_context = format_retrieved_turns(turns, retrieved_global)
        user_content = student_template.format(
            retrieved_context=retrieved_context,
            chunk_text=chunk_text,
            user_persona_block="",
        )

        chunk_total = 1 if first_chunk_only else plan.num_chunks
        out.append({
            "data_source": data_source,
            "prompt": [{"role": "user", "content": user_content}],
            "ability": "memory",
            "reward_model": {"style": "rule", "ground_truth": ""},
            "extra_info": {
                "line_idx": line_idx,
                "episode_id": extra.get(
                    "episode_id",
                    extra.get("shared_context_id", extra.get("persona_id", line_idx)),
                ),
                "dataset": extra.get("dataset"),
                "split": extra.get("split"),
                "first_chunk_only": first_chunk_only,
                "chunk_idx": chunk_idx,
                "chunk_total": chunk_total,
                "chunk_tokens": chunk_tokens,
                "chunk_soft_overflow": chunk_soft_overflow,
                "chunk_text": chunk_text,
                "prior_chunk_texts": list(prior_chunk_texts),
                "retrieved_context": retrieved_context,
                "retrieval_source": "raw_turns",
                "memory_schema": memory_schema,
                "retrieved_turn_indices": retrieved_global,
                "retrieved_similarities": retrieved_scores,
                "similarity_threshold": similarity_threshold,
                "retrieval_top_k": retrieval_top_k,
                "turn_indices_in_chunk": turn_indices,
                "prior_turn_pool_size": len(prior_turn_indices),
                "shared_context_id": extra.get("shared_context_id"),
                "context_tier": extra.get("context_tier"),
                "persona_id": extra.get("persona_id"),
                "question_id": extra.get("primary_question_id") or extra.get("question_id"),
                "chunk_linked_mcqs": _chunk_linked_mcqs_for_idx(extra, chunk_idx),
                **_chunk_curriculum_extra(extra, chunk_idx, chunk_total),
            },
        })

        # After building this sample, current chunk turns become visible to later chunks.
        prior_turn_indices.extend(turn_indices)
        prior_chunk_texts.append(chunk_text)

    return out


@dataclass(frozen=True)
class _EpisodeJob:
    """One shared context / episode; processed in isolation (own memory bank)."""

    order_idx: int
    line_idx: int
    ctx_id: str
    turns: list[str]
    extra: dict
    tier: str = ""


def _threadsafe_encode(
    encode: Callable[[list[str]], np.ndarray],
    lock: threading.Lock | None,
) -> Callable[[list[str]], np.ndarray]:
    if lock is None:
        return encode

    def _wrapped(texts: list[str]) -> np.ndarray:
        with lock:
            return encode(texts)

    return _wrapped


def _build_rows_for_episode(
    line_idx: int,
    turns: list[str],
    extra: dict,
    encode,
    teacher: TeacherMemoryClient | None,
    *,
    retrieval_source: str,
    chunk_tokens: int,
    chunk_soft_overflow: int,
    retrieval_top_k: int,
    similarity_threshold: float,
    count_tokens: Callable[[str], int],
    memory_schema: str = "flat",
    print_teacher_decisions: bool = False,
    print_teacher_decision_max_chars: int = 2000,
) -> list[dict]:
    if retrieval_source == "memory_bank":
        if teacher is None:
            raise ValueError("memory_bank retrieval requires a TeacherMemoryClient")
        return _build_rows_teacher_memory_bank(
            line_idx,
            turns,
            extra,
            encode,
            teacher,
            chunk_tokens,
            chunk_soft_overflow,
            retrieval_top_k,
            similarity_threshold,
            count_tokens,
            first_chunk_only=bool(extra.get("first_chunk_only")),
            memory_schema=memory_schema,
            print_teacher_decisions=print_teacher_decisions,
            print_teacher_decision_max_chars=print_teacher_decision_max_chars,
        )
    if retrieval_source == "online_replay":
        if teacher is None:
            raise ValueError("online_replay retrieval requires a TeacherMemoryClient")
        return _build_rows_teacher_online_replay(
            line_idx,
            turns,
            extra,
            encode,
            teacher,
            chunk_tokens,
            chunk_soft_overflow,
            retrieval_top_k,
            similarity_threshold,
            count_tokens,
            first_chunk_only=bool(extra.get("first_chunk_only")),
            memory_schema=memory_schema,
            print_teacher_decisions=print_teacher_decisions,
            print_teacher_decision_max_chars=print_teacher_decision_max_chars,
        )
    return _build_rows_raw_turns(
        line_idx,
        turns,
        extra,
        encode,
        chunk_tokens,
        chunk_soft_overflow,
        retrieval_top_k,
        similarity_threshold,
        count_tokens,
        first_chunk_only=bool(extra.get("first_chunk_only")),
        memory_schema=memory_schema,
    )


def _process_episode_job(
    job: _EpisodeJob,
    encode,
    teacher: TeacherMemoryClient | None,
    *,
    retrieval_source: str,
    chunk_tokens: int,
    chunk_soft_overflow: int,
    retrieval_top_k: int,
    similarity_threshold: float,
    count_tokens: Callable[[str], int],
    memory_schema: str = "flat",
    print_teacher_decisions: bool = False,
    print_teacher_decision_max_chars: int = 2000,
) -> tuple[int, list[dict], str, int]:
    """Worker: one context, sequential chunks, isolated MemoryBank."""
    ep_rows = _build_rows_for_episode(
        job.line_idx,
        job.turns,
        dict(job.extra),
        encode,
        teacher,
        retrieval_source=retrieval_source,
        chunk_tokens=chunk_tokens,
        chunk_soft_overflow=chunk_soft_overflow,
        retrieval_top_k=retrieval_top_k,
        similarity_threshold=similarity_threshold,
        count_tokens=count_tokens,
        memory_schema=memory_schema,
        print_teacher_decisions=print_teacher_decisions,
        print_teacher_decision_max_chars=print_teacher_decision_max_chars,
    )
    label = job.ctx_id[:12] if job.ctx_id else str(job.line_idx)
    return job.order_idx, ep_rows, label, len(job.turns)


def _attach_chunk_question_links(
    extra: dict,
    turns: list[str],
    encode,
    count_tokens: Callable[[str], int],
    *,
    chunk_tokens: int,
    chunk_soft_overflow: int,
) -> dict:
    """Embed-link curriculum MCQs to chunks; store in ``extra['chunk_question_links']``."""
    out = dict(extra)
    questions = out.get("curriculum_questions") or []
    if not questions:
        out["chunk_question_links"] = {}
        return out
    out["chunk_question_links"] = link_curriculum_questions_to_chunks(
        turns,
        questions,
        encode,
        count_tokens,
        chunk_tokens=chunk_tokens,
        chunk_soft_overflow=chunk_soft_overflow,
    )
    return out


def _run_episode_jobs(
    jobs: list[_EpisodeJob],
    encode,
    teacher: TeacherMemoryClient | None,
    *,
    retrieval_source: str,
    chunk_tokens: int,
    chunk_soft_overflow: int,
    retrieval_top_k: int,
    similarity_threshold: float,
    count_tokens: Callable[[str], int],
    context_workers: int = 1,
    log_every: int = 1,
    memory_schema: str = "flat",
    print_teacher_decisions: bool = False,
    print_teacher_decision_max_chars: int = 2000,
) -> list[dict]:
    """Run episodes; parallel workers only across contexts (never shared state)."""
    if not jobs:
        return []

    encode_lock = threading.Lock() if context_workers > 1 else None
    safe_encode = _threadsafe_encode(encode, encode_lock)
    n_done = 0
    t0 = time.time()
    ordered_rows: list[list[dict] | None] = [None] * len(jobs)

    def _submit_kwargs():
        return dict(
            encode=safe_encode,
            teacher=teacher,
            retrieval_source=retrieval_source,
            chunk_tokens=chunk_tokens,
            chunk_soft_overflow=chunk_soft_overflow,
            retrieval_top_k=retrieval_top_k,
            similarity_threshold=similarity_threshold,
            count_tokens=count_tokens,
            memory_schema=memory_schema,
            print_teacher_decisions=print_teacher_decisions,
            print_teacher_decision_max_chars=print_teacher_decision_max_chars,
        )

    if context_workers <= 1:
        for job in jobs:
            ep_t0 = time.time()
            order_idx, ep_rows, label, n_turns = _process_episode_job(job, **_submit_kwargs())
            ordered_rows[order_idx] = ep_rows
            n_done += 1
            if log_every > 0 and (n_done % log_every == 0):
                tier = job.tier or "?"
                logger.info(
                    "  done [%s] %s: %d turns, %d chunks in %.1fs (%d/%d contexts)",
                    tier, label, n_turns, len(ep_rows), time.time() - ep_t0,
                    n_done, len(jobs),
                )
    else:
        logger.info(
            "Parallel context prep: %d workers, %d contexts (isolated memory bank each)",
            context_workers, len(jobs),
        )
        with ThreadPoolExecutor(max_workers=context_workers) as pool:
            futures = {
                pool.submit(_process_episode_job, job, **_submit_kwargs()): job
                for job in jobs
            }
            for fut in as_completed(futures):
                job = futures[fut]
                ep_t0 = time.time()
                order_idx, ep_rows, label, n_turns = fut.result()
                ordered_rows[order_idx] = ep_rows
                n_done += 1
                if log_every > 0 and (n_done % log_every == 0):
                    tier = job.tier or "?"
                    logger.info(
                        "  done [%s] %s: %d turns, %d chunks in %.1fs (%d/%d contexts)",
                        tier, label, n_turns, len(ep_rows), time.time() - ep_t0,
                        n_done, len(jobs),
                    )

    if any(r is None for r in ordered_rows):
        raise RuntimeError("Episode processing incomplete (missing results)")

    all_rows: list[dict] = []
    for ep_rows in ordered_rows:
        base = len(all_rows)
        for i, r in enumerate(ep_rows):
            r["extra_info"]["index"] = base + i
        all_rows.extend(ep_rows)

    logger.info(
        "Collected %d chunk rows from %d contexts in %.1fs (workers=%d)",
        len(all_rows), len(jobs), time.time() - t0, max(1, context_workers),
    )
    return all_rows


def count_training_chunks(
    jsonl_path: str = "",
    *,
    contexts_32k: str | None = None,
    contexts_128k: str | None = None,
    sample_128k: int = 0,
    sample_128k_seed: int = 42,
    chunk_tokens: int = 4096,
    chunk_soft_overflow: int = DEFAULT_CHUNK_SOFT_OVERFLOW,
    tokenizer_path: str | None = None,
    use_shared_contexts: bool = True,
    use_curriculum: bool = True,
    curriculum_train_jsonl: str = "",
    curriculum_test_128k_jsonl: str = "",
    questions_32k_csv: str = "",
    questions_128k_csv: str = "",
    legacy_all_contexts: bool = False,
) -> dict:
    """Count parquet rows (chunks) without loading BGE. Retrieval does not change chunk count."""
    count_tokens = make_count_tokens_fn(tokenizer_path)

    n_contexts = 0
    n_turns = 0
    n_chunks = 0
    n_system_skipped = 0
    n_32k = 0
    n_128k = 0
    per_context: list[tuple[str, str, int, int]] = []

    if use_shared_contexts and contexts_32k:
        if use_curriculum and not legacy_all_contexts:
            episodes_with_meta, _manifest = build_curriculum_episode_list(
                curriculum_train_jsonl,
                curriculum_test_128k_jsonl,
                questions_32k_csv,
                questions_128k_csv,
                contexts_32k,
                contexts_128k,
                sample_128k,
                sample_128k_seed,
            )
            episodes = [
                (line_idx, ctx_id, messages, tier)
                for line_idx, ctx_id, messages, tier, _extra in episodes_with_meta
            ]
        else:
            episodes = build_episode_list(
                contexts_32k, contexts_128k, sample_128k, sample_128k_seed,
            )
        for _line_idx, ctx_id, messages, tier in episodes:
            n_system_skipped += sum(1 for m in messages if (m.get("role") or "").lower() == "system")
            turns = resolve_turns_for_messages(messages)
            plan = build_episode_chunk_plan(
                turns, count_tokens,
                chunk_tokens=chunk_tokens,
                chunk_soft_overflow=chunk_soft_overflow,
            )
            n_contexts += 1
            n_turns += len(turns)
            n_chunks += plan.num_chunks
            if tier == "32k":
                n_32k += 1
            else:
                n_128k += 1
            per_context.append((ctx_id[:12], tier, len(turns), plan.num_chunks))
    elif use_shared_contexts and jsonl_path:
        for _line_idx, ctx_id, messages in iter_shared_context_episodes(jsonl_path):
            n_system_skipped += sum(1 for m in messages if (m.get("role") or "").lower() == "system")
            turns = resolve_turns_for_messages(messages)
            plan = build_episode_chunk_plan(
                turns, count_tokens,
                chunk_tokens=chunk_tokens,
                chunk_soft_overflow=chunk_soft_overflow,
            )
            n_contexts += 1
            n_turns += len(turns)
            n_chunks += plan.num_chunks
            per_context.append((ctx_id[:12], "?", len(turns), plan.num_chunks))
    else:
        with open(jsonl_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                turns = _turns_from_legacy_row(row)
                plan = build_episode_chunk_plan(
                    turns, count_tokens,
                    chunk_tokens=chunk_tokens,
                    chunk_soft_overflow=chunk_soft_overflow,
                )
                n_contexts += 1
                n_turns += len(turns)
                n_chunks += plan.num_chunks

    return {
        "n_contexts": n_contexts,
        "n_turns": n_turns,
        "n_chunks": n_chunks,
        "n_32k_contexts": n_32k,
        "n_128k_contexts": n_128k,
        "n_system_skipped": n_system_skipped,
        "chunk_tokens": chunk_tokens,
        "chunk_soft_overflow": chunk_soft_overflow,
        "per_context": per_context,
    }


def iter_shared_context_episodes(jsonl_path: str):
    """Yield ``(line_idx, shared_context_id, messages)`` from PersonaMem contexts JSONL."""
    with open(jsonl_path, encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if not isinstance(obj, dict):
                raise ValueError(f"Line {line_idx}: expected JSON object, got {type(obj)}")
            for ctx_id, messages in obj.items():
                if not isinstance(messages, list):
                    raise ValueError(
                        f"Line {line_idx} context {ctx_id!r}: expected message list, got {type(messages)}",
                    )
                yield line_idx, str(ctx_id), messages


def load_shared_context_episodes(jsonl_path: str) -> list[tuple[int, str, list]]:
    return list(iter_shared_context_episodes(jsonl_path))


def sample_shared_context_episodes(
    jsonl_path: str,
    n: int,
    *,
    seed: int = 42,
    exclude_ids: set[str] | None = None,
) -> list[tuple[int, str, list]]:
    """Sample ``n`` contexts (stable across runs for fixed ``seed``)."""
    pool = [
        ep for ep in load_shared_context_episodes(jsonl_path)
        if exclude_ids is None or ep[1] not in exclude_ids
    ]
    if n <= 0:
        return []
    if n >= len(pool):
        logger.info(
            "Requested %d samples from %s but only %d available; using all.",
            n, jsonl_path, len(pool),
        )
        return pool
    rng = random.Random(seed)
    return rng.sample(pool, n)


def load_shared_context_index(
    *jsonl_paths: str,
) -> dict[str, tuple[int, list, str]]:
    """Map ``shared_context_id`` → ``(line_idx, messages, tier_label)``."""
    index: dict[str, tuple[int, list, str]] = {}
    for path in jsonl_paths:
        if not path or not os.path.isfile(path):
            continue
        tier = "128k" if "128k" in os.path.basename(path) else "32k"
        for line_idx, ctx_id, messages in iter_shared_context_episodes(path):
            if ctx_id not in index:
                index[ctx_id] = (line_idx, messages, tier)
    return index


def build_curriculum_episode_list(
    curriculum_train_jsonl: str,
    curriculum_test_128k_jsonl: str,
    questions_32k_csv: str,
    questions_128k_csv: str,
    contexts_32k: str,
    contexts_128k: str | None,
    sample_128k: int,
    sample_128k_seed: int,
    limit_episodes: int = 0,
) -> tuple[list[tuple[int, str, list, str, dict]], dict]:
    """Build training episodes from curriculum train contexts + optional 128k sample.

    Returns:
        episodes: ``(line_idx, ctx_id, messages, tier, extra_meta)``
        manifest: ids written under ``out_dir`` for reproducibility
    """
    qmap = _load_question_maps(questions_32k_csv, questions_128k_csv)
    curriculum_meta = _collect_curriculum_context_meta(curriculum_train_jsonl, qmap)
    exclude_test_128k = _collect_exclude_context_ids(curriculum_test_128k_jsonl, qmap)

    ctx_index = load_shared_context_index(contexts_32k, contexts_128k or "")
    episodes: list[tuple[int, str, list, str, dict]] = []
    seen_ids: set[str] = set()
    missing: list[str] = []

    for ctx_id in sorted(curriculum_meta.keys()):
        if ctx_id not in ctx_index:
            missing.append(ctx_id)
            continue
        line_idx, messages, file_tier = ctx_index[ctx_id]
        meta = curriculum_meta[ctx_id]
        tier = meta.get("context_tier") or file_tier
        extra = _episode_extra_from_curriculum_meta(ctx_id, meta)
        extra["jsonl_line_idx"] = line_idx
        episodes.append((line_idx, ctx_id, messages, tier, extra))
        seen_ids.add(ctx_id)

    if missing:
        logger.warning(
            "Skipped %d curriculum train context(s) missing from shared_contexts: %s",
            len(missing), ", ".join(missing[:5]) + ("..." if len(missing) > 5 else ""),
        )

    sampled_128k_ids: list[str] = []
    if contexts_128k and sample_128k > 0:
        exclude_ids = set(exclude_test_128k) | seen_ids
        sampled = sample_shared_context_episodes(
            contexts_128k,
            sample_128k,
            seed=sample_128k_seed,
            exclude_ids=exclude_ids,
        )
        for line_idx, ctx_id, messages in sampled:
            episodes.append((
                line_idx,
                ctx_id,
                messages,
                "128k",
                {
                    "dataset": "personamem",
                    "data_source": "opsdm_personamem",
                    "shared_context_id": ctx_id,
                    "context_tier": "128k",
                    "jsonl_line_idx": line_idx,
                    "curriculum_source": "sampled_128k",
                },
            ))
            seen_ids.add(ctx_id)
            sampled_128k_ids.append(ctx_id)
        logger.info(
            "Sampled %d / %d requested 128k contexts (seed=%d), excluding %d test_128k "
            "and %d curriculum train ids",
            len(sampled),
            sample_128k,
            sample_128k_seed,
            len(exclude_test_128k),
            len(curriculum_meta),
        )

    if limit_episodes > 0:
        episodes = episodes[:limit_episodes]

    manifest = {
        "curriculum_train_context_ids": sorted(curriculum_meta.keys()),
        "excluded_test_128k_context_ids": sorted(exclude_test_128k),
        "sampled_128k_context_ids": sampled_128k_ids,
        "n_curriculum_train": len(curriculum_meta),
        "n_episodes": len(episodes),
        "sample_128k_seed": sample_128k_seed,
    }
    logger.info(
        "Curriculum episodes: %d train-mapped + %d sampled 128k = %d total",
        len(curriculum_meta) - len(missing),
        len(sampled_128k_ids),
        len(episodes),
    )
    return episodes, manifest


def build_episode_list(
    contexts_32k: str,
    contexts_128k: str | None,
    sample_128k: int,
    sample_128k_seed: int,
    limit_episodes: int = 0,
) -> list[tuple[int, str, list, str]]:
    """Legacy: all 32k contexts + sampled 128k (no curriculum filter)."""
    episodes: list[tuple[int, str, list, str]] = []
    seen_ids: set[str] = set()

    for line_idx, ctx_id, messages in iter_shared_context_episodes(contexts_32k):
        episodes.append((line_idx, ctx_id, messages, "32k"))
        seen_ids.add(ctx_id)

    if contexts_128k and sample_128k > 0:
        sampled = sample_shared_context_episodes(
            contexts_128k, sample_128k, seed=sample_128k_seed, exclude_ids=seen_ids,
        )
        for line_idx, ctx_id, messages in sampled:
            episodes.append((line_idx, ctx_id, messages, "128k"))
            seen_ids.add(ctx_id)
        logger.info(
            "Sampled %d / %d requested 128k contexts (seed=%d) from %s",
            len(sampled), sample_128k, sample_128k_seed, contexts_128k,
        )

    if limit_episodes > 0:
        episodes = episodes[:limit_episodes]
    return episodes


def _turns_from_legacy_row(row: dict) -> list[str]:
    """Support old question-split JSONL (``context`` string with ``<persona>``)."""
    context = (row.get("context") or "").strip()
    if context:
        return split_context_to_turns(context)
    messages = row.get("messages")
    if isinstance(messages, list):
        return messages_to_user_assistant_turns(messages)
    return []


def prepare_shared_contexts_jsonl(
    output_path: str,
    embedding_model: str,
    chunk_tokens: int,
    chunk_soft_overflow: int,
    retrieval_top_k: int,
    similarity_threshold: float,
    contexts_32k: str,
    contexts_128k: str | None = None,
    sample_128k: int = 50,
    sample_128k_seed: int = 42,
    out_dir: str | None = None,
    limit_episodes: int = 0,
    use_fp16: bool = True,
    encode_batch_size: int = 8,
    log_every: int = 1,
    *,
    retrieval_source: str = "memory_bank",
    teacher: TeacherMemoryClient | None = None,
    context_workers: int = 1,
    curriculum_train_jsonl: str = "",
    curriculum_test_128k_jsonl: str = "",
    questions_32k_csv: str = "",
    questions_128k_csv: str = "",
    legacy_all_contexts: bool = False,
    tokenizer_path: str | None = None,
    memory_schema: str = "flat",
    print_teacher_decisions: bool = False,
    print_teacher_decision_max_chars: int = 2000,
) -> None:
    """Build parquet from curriculum train contexts + optional sampled 128k."""
    if legacy_all_contexts:
        raw_episodes = build_episode_list(
            contexts_32k, contexts_128k, sample_128k, sample_128k_seed, limit_episodes,
        )
        episodes = [
            (line_idx, ctx_id, messages, tier, {"shared_context_id": ctx_id, "context_tier": tier})
            for line_idx, ctx_id, messages, tier in raw_episodes
        ]
        manifest: dict = {}
    else:
        episodes, manifest = build_curriculum_episode_list(
            curriculum_train_jsonl,
            curriculum_test_128k_jsonl,
            questions_32k_csv,
            questions_128k_csv,
            contexts_32k,
            contexts_128k,
            sample_128k,
            sample_128k_seed,
            limit_episodes,
        )

    if not episodes:
        raise ValueError("No episodes to process")

    if out_dir and manifest:
        os.makedirs(out_dir, exist_ok=True)
        manifest_path = os.path.join(out_dir, "curriculum_train_manifest.json")
        with open(manifest_path, "w", encoding="utf-8") as mf:
            json.dump(manifest, mf, indent=2)
        logger.info("Wrote curriculum manifest -> %s", manifest_path)

    if _requires_teacher_labeling(retrieval_source) and teacher is None:
        raise ValueError(f"{retrieval_source} retrieval requires a TeacherMemoryClient")

    logger.info(
        "Loading BGE-M3 (%d contexts: %d curriculum + %d sampled 128k), retrieval=%s...",
        len(episodes),
        sum(1 for *_, t, _e in episodes if t == "32k"),
        sum(1 for *_, t, _e in episodes if t == "128k"),
        retrieval_source,
    )
    encode = load_bge_m3_embedder(
        embedding_model, use_fp16=use_fp16, encode_batch_size=encode_batch_size,
    )
    count_tokens = make_count_tokens_fn(tokenizer_path)
    if tokenizer_path:
        logger.info("Chunk packing tokenizer: %s", tokenizer_path)
    else:
        logger.info("Chunk packing tokenizer: heuristic len(text)//4")

    jobs: list[_EpisodeJob] = []
    for order_idx, (line_idx, ctx_id, messages, tier, extra_meta) in enumerate(episodes):
        turns = resolve_turns_for_messages(messages)
        if log_every > 0 and (order_idx % log_every == 0):
            logger.info(
                "Queue context %d [%s] (line %d, id=%s…): %d turns",
                order_idx, tier, line_idx, ctx_id[:12], len(turns),
            )
        extra = dict(extra_meta)
        extra.setdefault("shared_context_id", ctx_id)
        extra.setdefault("jsonl_line_idx", line_idx)
        extra.setdefault("context_tier", tier)
        extra = _attach_chunk_question_links(
            extra,
            turns,
            encode,
            count_tokens,
            chunk_tokens=chunk_tokens,
            chunk_soft_overflow=chunk_soft_overflow,
        )
        jobs.append(_EpisodeJob(
            order_idx=order_idx,
            line_idx=line_idx,
            ctx_id=ctx_id,
            turns=turns,
            extra=extra,
            tier=tier,
        ))

    all_rows = _run_episode_jobs(
        jobs,
        encode,
        teacher,
        retrieval_source=retrieval_source,
        chunk_tokens=chunk_tokens,
        chunk_soft_overflow=chunk_soft_overflow,
        retrieval_top_k=retrieval_top_k,
        similarity_threshold=similarity_threshold,
        count_tokens=count_tokens,
        context_workers=context_workers,
        log_every=log_every,
        memory_schema=memory_schema,
        print_teacher_decisions=print_teacher_decisions,
        print_teacher_decision_max_chars=print_teacher_decision_max_chars,
    )
    n_episodes = len(jobs)

    if not all_rows:
        raise ValueError("No chunk rows produced")

    _write_parquet_rows(all_rows, output_path)
    logger.info(
        "Wrote %d chunk rows (%d contexts) -> %s (sim_threshold=%.2f, top_k=%d)",
        len(all_rows), n_episodes, output_path, similarity_threshold, retrieval_top_k,
    )


def prepare_jsonl(
    jsonl_path: str,
    output_path: str,
    embedding_model: str,
    chunk_tokens: int,
    chunk_soft_overflow: int,
    retrieval_top_k: int,
    similarity_threshold: float,
    limit_episodes: int = 0,
    use_fp16: bool = True,
    encode_batch_size: int = 8,
    log_every: int = 1,
    *,
    retrieval_source: str = "memory_bank",
    teacher: TeacherMemoryClient | None = None,
    context_workers: int = 1,
    tokenizer_path: str | None = None,
    memory_schema: str = "flat",
    print_teacher_decisions: bool = False,
    print_teacher_decision_max_chars: int = 2000,
) -> None:
    if _requires_teacher_labeling(retrieval_source) and teacher is None:
        raise ValueError(f"{retrieval_source} retrieval requires a TeacherMemoryClient")

    logger.info(
        "Loading BGE-M3 (first episode may take several minutes on long contexts), retrieval=%s...",
        retrieval_source,
    )
    encode = load_bge_m3_embedder(
        embedding_model, use_fp16=use_fp16, encode_batch_size=encode_batch_size,
    )
    count_tokens = make_count_tokens_fn(tokenizer_path)
    jobs: list[_EpisodeJob] = []
    with open(jsonl_path, encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            if limit_episodes > 0 and len(jobs) >= limit_episodes:
                break
            row = json.loads(line)
            turns = _turns_from_legacy_row(row)
            extra = dict(row.get("extra_info") or {})
            order_idx = len(jobs)
            if log_every > 0 and (order_idx % log_every == 0):
                logger.info(
                    "Queue episode %d (jsonl line %d): %d turns",
                    order_idx, line_idx, len(turns),
                )
            jobs.append(_EpisodeJob(
                order_idx=order_idx,
                line_idx=line_idx,
                ctx_id=str(extra.get("shared_context_id", line_idx)),
                turns=turns,
                extra=extra,
            ))

    all_rows = _run_episode_jobs(
        jobs,
        encode,
        teacher,
        retrieval_source=retrieval_source,
        chunk_tokens=chunk_tokens,
        chunk_soft_overflow=chunk_soft_overflow,
        retrieval_top_k=retrieval_top_k,
        similarity_threshold=similarity_threshold,
        count_tokens=count_tokens,
        context_workers=context_workers,
        log_every=log_every,
        memory_schema=memory_schema,
        print_teacher_decisions=print_teacher_decisions,
        print_teacher_decision_max_chars=print_teacher_decision_max_chars,
    )
    n_episodes = len(jobs)

    if not all_rows:
        raise ValueError(f"No chunk rows produced from {jsonl_path}")

    _write_parquet_rows(all_rows, output_path)
    logger.info(
        "Wrote %d chunk rows (%d episodes) -> %s (sim_threshold=%.2f, top_k=%d)",
        len(all_rows), n_episodes, output_path, similarity_threshold, retrieval_top_k,
    )


def prepare_multi_dataset(
    output_path: str,
    datasets: list[str],
    *,
    processed_dir: str,
    embedding_model: str,
    chunk_tokens: int,
    chunk_soft_overflow: int,
    retrieval_top_k: int,
    similarity_threshold: float,
    out_dir: str | None = None,
    limit_episodes: int = 0,
    use_fp16: bool = True,
    encode_batch_size: int = 8,
    log_every: int = 1,
    retrieval_source: str = "memory_bank",
    teacher: TeacherMemoryClient | None = None,
    context_workers: int = 1,
    tokenizer_path: str | None = None,
    personamem_kwargs: dict | None = None,
    prefeval_explicit_jsonl: str = "",
    prefeval_implicit_jsonl: str = "",
    prefeval_train_size: int = 200,
    prefeval_test_size: int = 800,
    perma_train_users: tuple[str, ...] | list[str] = ("user354", "user334"),
    memory_schema: str = "flat",
    print_teacher_decisions: bool = False,
    print_teacher_decision_max_chars: int = 2000,
) -> None:
    """Build combined train.parquet from multiple datasets; write test JSONL splits."""
    from data_prep.opsdm_multi_dataset import (
        build_multi_dataset_episodes,
        write_jsonl_records,
    )

    if _requires_teacher_labeling(retrieval_source) and teacher is None:
        raise ValueError(f"{retrieval_source} retrieval requires a TeacherMemoryClient")

    pm_kwargs = dict(personamem_kwargs or {})
    episodes, test_by_name, manifest = build_multi_dataset_episodes(
        datasets,
        processed_dir=processed_dir,
        personamem_kwargs=pm_kwargs,
        prefeval_explicit_jsonl=prefeval_explicit_jsonl,
        prefeval_implicit_jsonl=prefeval_implicit_jsonl,
        prefeval_train_size=prefeval_train_size,
        prefeval_test_size=prefeval_test_size,
        perma_train_users=perma_train_users,
    )
    if limit_episodes > 0:
        episodes = episodes[:limit_episodes]

    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        for name, records in test_by_name.items():
            write_jsonl_records(records, os.path.join(out_dir, f"{name}.jsonl"))
        manifest_path = os.path.join(out_dir, "dataset_manifest.json")
        with open(manifest_path, "w", encoding="utf-8") as mf:
            json.dump(manifest, mf, indent=2, ensure_ascii=False)
        logger.info("Wrote dataset manifest -> %s", manifest_path)

    if not episodes:
        raise ValueError("No episodes to process for datasets: %s" % datasets)

    logger.info(
        "Loading BGE-M3 for multi-dataset prep (%d episodes, datasets=%s), retrieval=%s...",
        len(episodes), ",".join(datasets), retrieval_source,
    )
    encode = load_bge_m3_embedder(
        embedding_model, use_fp16=use_fp16, encode_batch_size=encode_batch_size,
    )
    count_tokens = make_count_tokens_fn(tokenizer_path)

    jobs: list[_EpisodeJob] = []
    for order_idx, (line_idx, episode_id, content, tier, extra_meta) in enumerate(episodes):
        if content and isinstance(content[0], dict):
            turns = resolve_turns_for_messages(content)
        else:
            turns = list(content)
        if log_every > 0 and (order_idx % log_every == 0):
            logger.info(
                "Queue context %d [%s] (line %d, id=%s…): %d turns",
                order_idx, tier, line_idx, str(episode_id)[:12], len(turns),
            )
        extra = dict(extra_meta)
        extra.setdefault("episode_id", episode_id)
        extra.setdefault("jsonl_line_idx", line_idx)
        extra.setdefault("context_tier", tier)
        extra = _attach_chunk_question_links(
            extra,
            turns,
            encode,
            count_tokens,
            chunk_tokens=chunk_tokens,
            chunk_soft_overflow=chunk_soft_overflow,
        )
        jobs.append(_EpisodeJob(
            order_idx=order_idx,
            line_idx=line_idx,
            ctx_id=str(episode_id),
            turns=turns,
            extra=extra,
            tier=tier,
        ))

    all_rows = _run_episode_jobs(
        jobs,
        encode,
        teacher,
        retrieval_source=retrieval_source,
        chunk_tokens=chunk_tokens,
        chunk_soft_overflow=chunk_soft_overflow,
        retrieval_top_k=retrieval_top_k,
        similarity_threshold=similarity_threshold,
        count_tokens=count_tokens,
        context_workers=context_workers,
        log_every=log_every,
        memory_schema=memory_schema,
        print_teacher_decisions=print_teacher_decisions,
        print_teacher_decision_max_chars=print_teacher_decision_max_chars,
    )
    if not all_rows:
        raise ValueError("No chunk rows produced")

    _write_parquet_rows(all_rows, output_path)
    logger.info(
        "Wrote %d chunk rows (%d episodes, datasets=%s) -> %s",
        len(all_rows), len(jobs), ",".join(datasets), output_path,
    )


def main() -> None:
    repo = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
    memagent_data = os.path.join(repo, os.pardir, "MemAgent-mine", "data")
    memagent_processed = os.path.join(memagent_data, "processed")
    default_contexts = os.path.join(memagent_data, "shared_contexts_32k.jsonl")
    default_contexts_128k = os.path.join(memagent_data, "shared_contexts_128k.jsonl")
    default_curriculum_train = os.path.join(
        memagent_processed, "personamem_curriculum_train.jsonl",
    )
    default_curriculum_test_128k = os.path.join(
        memagent_processed, "personamem_curriculum_test_128k.jsonl",
    )
    default_questions_32k = os.path.join(memagent_data, "questions_32k.csv")
    default_questions_128k = os.path.join(memagent_data, "questions_128k.csv")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--curriculum-train-jsonl",
        default=default_curriculum_train,
        help="PersonaMem curriculum train JSONL (defines which shared_context_id to use).",
    )
    parser.add_argument(
        "--curriculum-test-128k-jsonl",
        default=default_curriculum_test_128k,
        help="128k test curriculum JSONL; its contexts are excluded from 128k sampling.",
    )
    parser.add_argument(
        "--questions-32k-csv",
        default=default_questions_32k,
        help="questions_32k.csv for question_id → shared_context_id mapping.",
    )
    parser.add_argument(
        "--questions-128k-csv",
        default=default_questions_128k,
        help="questions_128k.csv for question_id → shared_context_id mapping.",
    )
    parser.add_argument(
        "--contexts-jsonl",
        default=default_contexts,
        help="shared_contexts_32k.jsonl (lookup messages for curriculum train ids).",
    )
    parser.add_argument(
        "--contexts-128k-jsonl",
        default=default_contexts_128k,
        help="shared_contexts_128k.jsonl for optional extra sampling.",
    )
    parser.add_argument(
        "--legacy-all-contexts",
        action="store_true",
        help="Use every 32k context + sampled 128k (old behavior, ignores curriculum train).",
    )
    parser.add_argument(
        "--sample-128k",
        type=int,
        default=80,
        help="Number of 128k contexts to sample and merge (0 = 32k only). Default 50.",
    )
    parser.add_argument(
        "--sample-128k-seed",
        type=int,
        default=42,
        help="RNG seed for 128k sampling (default 42).",
    )
    parser.add_argument(
        "--no-128k",
        action="store_true",
        help="Do not add sampled 128k contexts (32k only).",
    )
    parser.add_argument(
        "--train-json",
        default="",
        help="Legacy question-split JSONL (overlapping contexts). If set, overrides shared contexts.",
    )
    parser.add_argument("--out-dir", default=os.path.join(repo, "data", "opsdm_personamem_dpo"))
    parser.add_argument("--embedding-model", default=os.environ.get("EMBEDDING_MODEL", "BAAI/bge-m3"))
    parser.add_argument("--chunk-tokens", type=int, default=4096)
    parser.add_argument(
        "--tokenizer",
        default="",
        help="HF tokenizer path for chunk packing (match eval/train model). "
        "Empty = legacy len(text)//4 heuristic.",
    )
    parser.add_argument(
        "--chunk-soft-overflow",
        type=int,
        default=DEFAULT_CHUNK_SOFT_OVERFLOW,
        help="Extra tokens allowed per chunk to finish a whole turn (default 512).",
    )
    parser.add_argument("--retrieval-top-k", type=int, default=10)
    parser.add_argument(
        "--similarity-threshold",
        type=float,
        default=DEFAULT_SIMILARITY_THRESHOLD,
        help="Min cosine similarity for BGE retrieval (memory/turn). Default 0.2.",
    )
    parser.add_argument(
        "--context-workers",
        type=int,
        default=4,
        help="Parallel workers across contexts (each context has isolated memory bank "
        "and sequential chunks). Default 4; use 1 for strict single-threaded.",
    )
    parser.add_argument("--limit-episodes", type=int, default=0)
    parser.add_argument(
        "--encode-batch-size",
        type=int,
        default=4,
        help="BGE encode batch size (lower if OOM on long chunks; default 8).",
    )
    parser.add_argument(
        "--no-fp16",
        action="store_true",
        help="Disable FP16 for BGE (slower, more VRAM).",
    )
    parser.add_argument(
        "--log-every",
        type=int,
        default=1,
        help="Log progress every N episodes (default 1).",
    )
    parser.add_argument(
        "--stats-only",
        action="store_true",
        help="Only count training chunks (no BGE, no parquet).",
    )
    parser.add_argument(
        "--retrieval-source",
        choices=("memory_bank", "raw_turns", "online_replay"),
        default="memory_bank",
        help="memory_bank: teacher builds store + BGE over memory (default). "
        "online_replay: metadata + teacher labels; student memory rebuilt at train time. "
        "raw_turns: legacy prior-turn retrieval, no teacher.",
    )
    parser.add_argument(
        "--memory-schema",
        choices=("flat", "structured"),
        default=os.environ.get("OPSDM_MEMORY_SCHEMA", "flat"),
        help="flat: legacy one-field memory entries. structured: description + "
        "preference, with retrieval over description.",
    )
    parser.add_argument(
        "--print-teacher-decisions",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Print each final teacher memory decision during data generation.",
    )
    parser.add_argument(
        "--print-teacher-decision-max-chars",
        type=int,
        default=2000,
        help="Max chars printed per teacher memory decision (0 = no truncation).",
    )
    parser.add_argument(
        "--teacher-base-url",
        default="http://127.0.0.1:8001/v1",
        help="vLLM OpenAI URL for teacher labeling (Qwen3-32B).",
    )
    parser.add_argument(
        "--teacher-model",
        default="",
        help="Model id on teacher vLLM server (default: basename of --teacher-model-path).",
    )
    parser.add_argument(
        "--teacher-model-path",
        default=os.environ.get("TEACHER_MODEL_PATH", ""),
        help="Local path label for logs; served model id via --teacher-model.",
    )
    parser.add_argument("--teacher-api-key", default="EMPTY")
    parser.add_argument("--teacher-temperature", type=float, default=0.1)
    parser.add_argument("--teacher-max-tokens", type=int, default=2048)
    parser.add_argument(
        "--teacher-enable-thinking",
        action="store_true",
        help="Enable Qwen3 thinking in teacher vLLM (default off).",
    )
    parser.add_argument(
        "--datasets",
        default="",
        help="Comma-separated datasets to merge into train.parquet: "
        "personamem, prefeval_explicit, prefeval_implicit, perma. "
        "Empty = PersonaMem-only (legacy default).",
    )
    parser.add_argument(
        "--processed-dir",
        default=memagent_processed,
        help="MemAgent processed JSONL directory (PrefEval / Perma).",
    )
    parser.add_argument(
        "--prefeval-explicit-jsonl",
        default=os.path.join(memagent_processed, "prefeval_test_explicit.jsonl"),
        help="PrefEval explicit JSONL (1000 rows; first N train, next M test).",
    )
    parser.add_argument(
        "--prefeval-implicit-jsonl",
        default=os.path.join(memagent_processed, "prefeval_test_implicit.jsonl"),
        help="PrefEval implicit JSONL (1000 rows; first N train, next M test).",
    )
    parser.add_argument(
        "--prefeval-train-size",
        type=int,
        default=200,
        help="PrefEval train rows per type (first chunk only). Default 200.",
    )
    parser.add_argument(
        "--prefeval-test-size",
        type=int,
        default=800,
        help="PrefEval test rows per type. Default 800.",
    )
    parser.add_argument(
        "--perma-train-users",
        default="user354,user334",
        help="Perma persona user_ids for training (comma-separated). "
        "All other personas go to test JSONL.",
    )
    args = parser.parse_args()
    tokenizer_path = (args.tokenizer or "").strip() or None

    sample_128k = 0 if args.no_128k else args.sample_128k
    contexts_128k = None if sample_128k <= 0 else args.contexts_128k_jsonl

    if args.stats_only:
        if args.train_json:
            stats = count_training_chunks(
                args.train_json,
                chunk_tokens=args.chunk_tokens,
                chunk_soft_overflow=args.chunk_soft_overflow,
                tokenizer_path=tokenizer_path,
                use_shared_contexts=False,
            )
        else:
            stats = count_training_chunks(
                contexts_32k=args.contexts_jsonl,
                contexts_128k=contexts_128k,
                sample_128k=sample_128k,
                sample_128k_seed=args.sample_128k_seed,
                chunk_tokens=args.chunk_tokens,
                chunk_soft_overflow=args.chunk_soft_overflow,
                tokenizer_path=tokenizer_path,
                use_shared_contexts=True,
                use_curriculum=not args.legacy_all_contexts,
                curriculum_train_jsonl=args.curriculum_train_jsonl,
                curriculum_test_128k_jsonl=args.curriculum_test_128k_jsonl,
                questions_32k_csv=args.questions_32k_csv,
                questions_128k_csv=args.questions_128k_csv,
                legacy_all_contexts=args.legacy_all_contexts,
            )
        mode = "legacy all contexts" if args.legacy_all_contexts else "curriculum train"
        logger.info(
            "Training set size [%s] = %d chunks from %d contexts (%d x 32k + %d x 128k), "
            "%d turns (chunk_tokens=%d, soft_overflow=%d)",
            mode,
            stats["n_chunks"], stats["n_contexts"],
            stats.get("n_32k_contexts", 0), stats.get("n_128k_contexts", 0),
            stats["n_turns"], stats["chunk_tokens"], stats["chunk_soft_overflow"],
        )
        if stats.get("n_system_skipped"):
            logger.info("Skipped %d system messages (leading + mid-dialogue)", stats["n_system_skipped"])
        if stats["per_context"]:
            logger.info("Per context (id_prefix, tier, turns, chunks):")
            for row in stats["per_context"]:
                cid, tier, nt, nc = row
                logger.info("  %s… [%s]  turns=%d  chunks=%d", cid, tier, nt, nc)
        return

    out_train = os.path.join(args.out_dir, "train.parquet")
    teacher = None
    if _requires_teacher_labeling(args.retrieval_source):
        from openai import OpenAI

        t_model = args.teacher_model.strip() or os.path.basename(
            args.teacher_model_path.rstrip("/"),
        )
        t_client = OpenAI(
            api_key=args.teacher_api_key or "EMPTY",
            base_url=args.teacher_base_url.rstrip("/"),
        )
        t_model = resolve_teacher_model_id(t_client, t_model)
        teacher = TeacherMemoryClient(
            args.teacher_base_url,
            t_model,
            api_key=args.teacher_api_key,
            temperature=args.teacher_temperature,
            max_tokens=args.teacher_max_tokens,
            enable_thinking=args.teacher_enable_thinking,
        )
        logger.info(
            "Teacher labeling: %s @ %s (path ref %s)",
            t_model, args.teacher_base_url, args.teacher_model_path,
        )

    common = dict(
        embedding_model=args.embedding_model,
        chunk_tokens=args.chunk_tokens,
        chunk_soft_overflow=args.chunk_soft_overflow,
        retrieval_top_k=args.retrieval_top_k,
        similarity_threshold=args.similarity_threshold,
        limit_episodes=args.limit_episodes,
        use_fp16=not args.no_fp16,
        encode_batch_size=args.encode_batch_size,
        log_every=args.log_every,
        retrieval_source=args.retrieval_source,
        teacher=teacher,
        context_workers=max(1, args.context_workers),
        tokenizer_path=tokenizer_path,
        memory_schema=args.memory_schema,
        print_teacher_decisions=args.print_teacher_decisions,
        print_teacher_decision_max_chars=args.print_teacher_decision_max_chars,
    )
    use_multi_dataset = bool((args.datasets or "").strip())

    if use_multi_dataset:
        from data_prep.opsdm_multi_dataset import parse_datasets_list

        dataset_list = parse_datasets_list(args.datasets)
        perma_users = tuple(
            u.strip() for u in args.perma_train_users.split(",") if u.strip()
        )
        personamem_kwargs = {
            "curriculum_train_jsonl": args.curriculum_train_jsonl,
            "curriculum_test_128k_jsonl": args.curriculum_test_128k_jsonl,
            "questions_32k_csv": args.questions_32k_csv,
            "questions_128k_csv": args.questions_128k_csv,
            "contexts_32k": args.contexts_jsonl,
            "contexts_128k": contexts_128k,
            "sample_128k": sample_128k,
            "sample_128k_seed": args.sample_128k_seed,
            "limit_episodes": args.limit_episodes,
        }
        logger.info(
            "Multi-dataset prep: %s (PrefEval train=%d/test=%d per type, "
            "Perma train users=%s)",
            ",".join(dataset_list),
            args.prefeval_train_size,
            args.prefeval_test_size,
            ",".join(perma_users),
        )
        prepare_multi_dataset(
            out_train,
            dataset_list,
            processed_dir=args.processed_dir,
            out_dir=args.out_dir,
            personamem_kwargs=personamem_kwargs,
            prefeval_explicit_jsonl=args.prefeval_explicit_jsonl,
            prefeval_implicit_jsonl=args.prefeval_implicit_jsonl,
            prefeval_train_size=args.prefeval_train_size,
            prefeval_test_size=args.prefeval_test_size,
            perma_train_users=perma_users,
            **common,
        )
    elif args.train_json:
        logger.warning(
            "Using legacy --train-json %s (overlapping contexts). "
            "Prefer shared_contexts_32k + sampled 128k.",
            args.train_json,
        )
        prepare_jsonl(args.train_json, out_train, **common)
    else:
        if args.legacy_all_contexts:
            logger.warning(
                "Using --legacy-all-contexts: all shared_contexts_32k + sampled 128k "
                "(not curriculum train).",
            )
        else:
            logger.info(
                "Curriculum train contexts from %s; exclude test_128k from sampling via %s",
                args.curriculum_train_jsonl,
                args.curriculum_test_128k_jsonl,
            )
        prepare_shared_contexts_jsonl(
            out_train,
            contexts_32k=args.contexts_jsonl,
            contexts_128k=contexts_128k,
            sample_128k=sample_128k,
            sample_128k_seed=args.sample_128k_seed,
            out_dir=args.out_dir,
            curriculum_train_jsonl=args.curriculum_train_jsonl,
            curriculum_test_128k_jsonl=args.curriculum_test_128k_jsonl,
            questions_32k_csv=args.questions_32k_csv,
            questions_128k_csv=args.questions_128k_csv,
            legacy_all_contexts=args.legacy_all_contexts,
            **common,
        )


if __name__ == "__main__":
    main()
