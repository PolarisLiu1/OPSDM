"""Link PersonaMem curriculum MCQs to dialogue chunks via BGE embeddings."""

from __future__ import annotations

import ast
import json
import re
from typing import Any, Callable

import numpy as np

from data_prep.opsdm_context import build_episode_chunk_plan

_OPTION_BLOCK_RE = re.compile(
    r"(?m)^\(([a-z])\)\s*(.+?)(?=\n\([a-z]\)\s|\Z)",
    re.IGNORECASE | re.DOTALL,
)
_OPTION_ITEM_RE = re.compile(r"^\(([a-z])\)\s*(.+)$", re.IGNORECASE | re.DOTALL)
_GT_LETTER_RE = re.compile(r"\(([a-z])\)", re.IGNORECASE)

# Static fallback when a chunk has no linked curriculum MCQ.
STATIC_FUTURES_ONESHOT_XML = """<hypothetical_futures>
  <item>
    <chunk_key_info>User wants age-appropriate documentaries and animation for family movie night; prefers Mediterranean/Japanese fusion for dinner delivery.</chunk_key_info>
    <future_user_query>Can you help me plan a family movie night? I need age-appropriate films, dinner delivery, and a viewing schedule.</future_user_query>
    <answer>Choose family-friendly documentaries like 'Our Planet' and animation like 'Big Hero 6'; order Mediterranean/Japanese fusion (e.g. Le Jardin Fusion); plan a weekend evening.</answer>
  </item>
</hypothetical_futures>"""


def parse_options_by_letter(options: str) -> dict[str, str]:
    """Map option letter → full option body (without the leading ``(x)``)."""
    out: dict[str, str] = {}
    text = (options or "").strip()
    if not text:
        return out

    option_items: list[str] = []
    if text.startswith("["):
        for loader in (json.loads, ast.literal_eval):
            try:
                parsed = loader(text)
            except Exception:
                continue
            if isinstance(parsed, list):
                option_items = [str(item).strip() for item in parsed if str(item).strip()]
                break

    for item in option_items:
        m = _OPTION_ITEM_RE.match(item)
        if m:
            out[m.group(1).lower()] = m.group(2).strip()
    if out:
        return out

    for m in _OPTION_BLOCK_RE.finditer(text):
        letter = m.group(1).lower()
        out[letter] = m.group(2).strip()
    return out


def extract_ground_truth_letter(ground_truth: str) -> str:
    """Parse ``(d)`` / ``d`` → ``d``."""
    gt = (ground_truth or "").strip()
    if not gt:
        return ""
    m = _GT_LETTER_RE.search(gt)
    if m:
        return m.group(1).lower()
    cleaned = gt.strip("()").strip().lower()
    return cleaned[:1] if len(cleaned) == 1 and cleaned.isalpha() else ""


def resolve_correct_option_text(ground_truth: str, options: str) -> str:
    """Resolve letter label to ``(d) full correct option text``."""
    letter = extract_ground_truth_letter(ground_truth)
    if not letter:
        return (ground_truth or "").strip()

    opt_map = parse_options_by_letter(options)
    body = opt_map.get(letter, "")
    if body:
        return f"({letter}) {body}"
    # Letter only if options text cannot be parsed.
    return f"({letter})"


def strip_option_label(option_text: str) -> str:
    """Remove a leading ``(a)`` label from a resolved MCQ option."""
    text = (option_text or "").strip()
    m = _GT_LETTER_RE.match(text)
    if m and text[m.end() :].strip():
        return text[m.end() :].strip()
    return text


def format_linked_mcq_future_xml(question: str, options: str, ground_truth: str = "") -> str:
    """Linked curriculum question formatted like hypothetical future outputs."""
    question_text = question.strip()
    correct = resolve_correct_option_text(ground_truth, options)
    answer_body = strip_option_label(correct)
    return (
        f"<future_user_query>{question_text}</future_user_query>\n"
        f"<answer>{answer_body}</answer>"
    )


def format_mcq_embedding_text(question: str, options: str) -> str:
    """Text embedded when linking a curriculum question to a chunk (uses full options)."""
    parts = [question.strip()]
    opts = (options or "").strip()
    if opts:
        parts.append(f"Options:\n{opts}")
    return "\n\n".join(parts)


def format_linked_mcqs_xml(linked_mcqs: list[dict]) -> str:
    """XML block injected into teacher harness privileged info."""
    if not linked_mcqs:
        return ""
    items: list[str] = []
    for q in linked_mcqs:
        qid = (q.get("question_id") or "").strip()
        mcq = format_linked_mcq_future_xml(
            q.get("mcq_question", ""),
            q.get("mcq_options", ""),
            q.get("mcq_ground_truth", ""),
        )
        items.append(
            "  <item>\n"
            f"    <source>curriculum_train</source>\n"
            f"    <question_id>{qid}</question_id>\n"
            f"    {mcq}\n"
            "  </item>"
        )
    return "<linked_curriculum_questions>\n" + "\n".join(items) + "\n</linked_curriculum_questions>"


def pick_oneshot_linked_mcq(linked_mcqs: list[dict]) -> dict | None:
    """Choose one linked MCQ for dynamic one-shot (highest link similarity)."""
    if not linked_mcqs:
        return None
    return max(linked_mcqs, key=lambda q: float(q.get("link_similarity") or 0.0))


def build_dynamic_futures_oneshot_xml(linked_mcqs: list[dict]) -> str:
    """Build one-shot example from a real linked curriculum MCQ for this chunk."""
    q = pick_oneshot_linked_mcq(linked_mcqs)
    if not q:
        return STATIC_FUTURES_ONESHOT_XML

    question = (q.get("mcq_question") or "").strip()
    correct = resolve_correct_option_text(
        q.get("mcq_ground_truth", ""),
        q.get("mcq_options", ""),
    )
    qid = (q.get("question_id") or "").strip()
    topic = (q.get("topic") or "").strip()

    chunk_key_hint = (
        f"Facts in the current chunk needed to support the answer for curriculum question {qid}"
        + (f" (topic: {topic})" if topic else "")
        + "."
    )
    answer_body = strip_option_label(correct)
    return f"""<hypothetical_futures>
  <item>
    <chunk_key_info>{chunk_key_hint}</chunk_key_info>
    <future_user_query>{question}</future_user_query>
    <answer>{answer_body}</answer>
  </item>
</hypothetical_futures>"""


def _cosine_sim_matrix(query_embs: np.ndarray, doc_embs: np.ndarray) -> np.ndarray:
    if query_embs.size == 0 or doc_embs.size == 0:
        return np.zeros((query_embs.shape[0], doc_embs.shape[0]), dtype=np.float32)
    q = query_embs.astype(np.float32)
    q = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-8)
    d = doc_embs.astype(np.float32)
    d = d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-8)
    return (q @ d.T).astype(np.float32)


def link_curriculum_questions_to_chunks(
    turns: list[str],
    questions: list[dict[str, Any]],
    encode: Callable[[list[str]], np.ndarray],
    count_tokens: Callable[[str], int],
    *,
    chunk_tokens: int = 4096,
    chunk_soft_overflow: int = 512,
) -> dict[int, list[dict[str, Any]]]:
    """Assign each curriculum MCQ to its best-matching chunk by BGE similarity.

    Returns ``chunk_idx -> [question dicts]``; display uses question + correct option only.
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

    chunk_embs = encode(plan.chunk_texts)

    q_texts = [
        format_mcq_embedding_text(q.get("mcq_question", ""), q.get("mcq_options", ""))
        for q in questions
    ]
    q_embs = encode(q_texts)
    sims = _cosine_sim_matrix(q_embs, chunk_embs)

    out: dict[int, list[dict[str, Any]]] = {i: [] for i in range(plan.num_chunks)}
    for qi, q in enumerate(questions):
        best_chunk = int(np.argmax(sims[qi]))
        correct_option = resolve_correct_option_text(
            q.get("mcq_ground_truth", ""),
            q.get("mcq_options", ""),
        )
        out[best_chunk].append({
            "question_id": str(q.get("question_id", "") or ""),
            "question_type": str(q.get("question_type", "") or ""),
            "topic": str(q.get("topic", "") or "") if q.get("topic") is not None else "",
            "end_index": q.get("end_index"),
            "mcq_question": q.get("mcq_question", ""),
            "mcq_options": q.get("mcq_options", ""),
            "mcq_ground_truth": q.get("mcq_ground_truth", ""),
            "mcq_correct_option": correct_option,
            "answer": strip_option_label(correct_option),
            "link_similarity": float(sims[qi, best_chunk]),
        })
    return out


def merge_hypothetical_futures_xml(generated_xml: str, linked_xml: str) -> str:
    """Append linked curriculum questions after harness-generated futures."""
    gen = (generated_xml or "").strip()
    linked = (linked_xml or "").strip()
    if not linked:
        return gen
    if not gen:
        return f"<hypothetical_futures>\n{linked}\n</hypothetical_futures>"
    # Extract inner body of generated futures and append linked questions after
    inner = gen
    if inner.lower().startswith("<hypothetical_futures"):
        start = inner.lower().find(">") + 1
        end = inner.lower().rfind("</hypothetical_futures>")
        inner_body = inner[start:end].strip() if end > start else inner
        return f"<hypothetical_futures>\n{inner_body}\n\n{linked}\n</hypothetical_futures>"
    return f"<hypothetical_futures>\n{gen}\n\n{linked}\n</hypothetical_futures>"
