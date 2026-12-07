"""PersonaMem context splitting + token chunking + turn-level retrieval."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

import numpy as np

_PERSONA_RE = re.compile(r"<persona>.*?</persona>\s*", re.DOTALL)
_DUP_USER_RE = re.compile(r"User:\s*User:")
_DUP_ASST_RE = re.compile(r"Assistant:\s*Assistant:")
_ROLE_START_RE = re.compile(r"(?m)^(User|Assistant):")
_DUP_USER_LINE_RE = re.compile(r"^User:\s*User:\s*", re.IGNORECASE)
_DUP_ASST_LINE_RE = re.compile(r"^Assistant:\s*Assistant:\s*", re.IGNORECASE)
_ASSISTANT_MARK = re.compile(r"(?m)^Assistant:\s*", re.MULTILINE)

# Default cosine threshold on L2-normalized BGE-M3 vectors.
DEFAULT_SIMILARITY_THRESHOLD = 0.2
# Drop retrieved memory entries whose token overlap with a kept entry exceeds this ratio.
DEFAULT_TOKEN_OVERLAP_DEDUP_THRESHOLD = 0.8

# Shown inside <retrieved_context> when no prior turn passes the similarity threshold.
EMPTY_RETRIEVED_CONTEXT = "No relavant memory."

DEFAULT_CHUNK_TOKENS = 4096
# Allow finishing the current turn even if the chunk slightly exceeds the target.
DEFAULT_CHUNK_SOFT_OVERFLOW = 512


def make_count_tokens_fn(tokenizer_path: str | None = None) -> Callable[[str], int]:
    """Shared token counter for data prep and eval (prefer real tokenizer over //4)."""
    if not tokenizer_path:
        return lambda text: max(1, len(text) // 4)
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    except Exception as exc:
        import logging

        logging.getLogger(__name__).warning(
            "Failed to load tokenizer %s (%s); falling back to len(text)//4",
            tokenizer_path,
            exc,
        )
        return lambda text: max(1, len(text) // 4)

    def _count(text: str) -> int:
        if not text:
            return 0
        return len(tok.encode(text, add_special_tokens=False))

    return _count


def truncate_messages_to_end_index(messages: list[dict], end_index: int | None) -> list[dict]:
    """Slice shared-context messages like PersonaMem preprocess (inclusive end_index)."""
    if not messages or end_index is None:
        return list(messages)
    try:
        end = int(end_index)
    except (TypeError, ValueError):
        return list(messages)
    if end < 0:
        return []
    return list(messages[: end + 1])


def resolve_turns_for_messages(
    messages: list[dict],
    *,
    end_index: int | None = None,
) -> list[str]:
    """Training/eval path: drop system blocks, pack user–assistant turns."""
    sliced = truncate_messages_to_end_index(messages, end_index)
    return messages_to_user_assistant_turns(sliced)


def _clean_role_block_prefix(block: str) -> str:
    b = block.strip()
    while _DUP_USER_LINE_RE.match(b):
        b = _DUP_USER_LINE_RE.sub("User: ", b, count=1)
    while _DUP_ASST_LINE_RE.match(b):
        b = _DUP_ASST_LINE_RE.sub("Assistant: ", b, count=1)
    return b


def _normalize_role_blocks_for_split(dialogue: str) -> str:
    s = (dialogue or "").strip()
    if not s:
        return s
    matches = list(_ROLE_START_RE.finditer(s))
    if len(matches) <= 1:
        return s
    blocks: list[str] = []
    for i, cur in enumerate(matches):
        start = cur.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(s)
        blk = _clean_role_block_prefix(s[start:end])
        if blk:
            blocks.append(blk)
    if len(blocks) <= 1:
        return s
    return "\n\n".join(blocks)


def _format_user_assistant_line(role: str, content: str) -> str:
    """Normalize PersonaMem API message content to ``User:`` / ``Assistant:`` lines."""
    text = (content or "").strip()
    if role == "user":
        if text.lower().startswith("user:"):
            text = text[5:].lstrip()
        return f"User: {text}"
    if role == "assistant":
        if text.lower().startswith("assistant:"):
            text = text[len("assistant:") :].lstrip()
        return f"Assistant: {text}"
    return text


def messages_to_user_assistant_turns(messages: list[dict]) -> list[str]:
    """Build user–assistant turns from PersonaMem ``shared_contexts_*.jsonl`` messages.

    - Drops the leading ``system`` message (persona block) and any other ``system`` turns.
    - Keeps only ``user`` / ``assistant`` dialogue, grouped like ``split_context_to_turns``.
    - Strips duplicate ``User:`` / ``Assistant:`` prefixes already present in raw content.
    """
    if not messages:
        return []

    start = 0
    if messages[0].get("role") == "system":
        start = 1

    turns: list[str] = []
    cur_user_parts: list[str] = []

    for msg in messages[start:]:
        role = (msg.get("role") or "").strip().lower()
        if role == "system":
            # Mid-dialogue persona blocks: drop content and break turn grouping.
            if cur_user_parts:
                turns.append("\n\n".join(cur_user_parts))
                cur_user_parts = []
            continue
        if role not in ("user", "assistant"):
            continue

        line = _format_user_assistant_line(role, msg.get("content", ""))
        if role == "user":
            cur_user_parts.append(line)
        elif role == "assistant":
            if cur_user_parts:
                turns.append("\n\n".join(cur_user_parts + [line]))
                cur_user_parts = []
            else:
                turns.append(line)

    if cur_user_parts:
        turns.append("\n\n".join(cur_user_parts))

    return turns


def split_context_to_turns(context: str) -> list[str]:
    """One turn = one User block + following Assistant block (user–assistant pair)."""
    dialogue = _PERSONA_RE.sub("", (context or "").strip()).strip()
    if not dialogue:
        return []
    dialogue = _normalize_role_blocks_for_split(dialogue)
    blocks = re.split(r"\n\n(?=(?:User:|Assistant:))", dialogue)
    turns: list[str] = []
    current_user: list[str] = []
    for b in blocks:
        b = b.strip()
        if not b:
            continue
        if b.startswith("User:"):
            current_user.append(b)
        elif b.startswith("Assistant:"):
            turns.append("\n\n".join(current_user + [b]))
            current_user = []
        else:
            current_user.append(b)
    if current_user:
        turns.append("\n\n".join(current_user))
    cleaned: list[str] = []
    for t in turns:
        t = _DUP_USER_RE.sub("User:", t)
        t = _DUP_ASST_RE.sub("Assistant:", t)
        cleaned.append(t)
    return cleaned


def _truncate_text_to_token_budget(
    text: str,
    token_budget: int,
    count_tokens: Callable[[str], int],
) -> str:
    if token_budget <= 0 or not text:
        return ""
    if count_tokens(text) <= token_budget:
        return text
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if count_tokens(text[:mid]) <= token_budget:
            lo = mid
        else:
            hi = mid - 1
    suffix = "…" if lo < len(text) else ""
    return text[:lo] + suffix


def _split_turn_user_assistant(turn: str) -> tuple[str, str]:
    """Return (user_block, assistant_block_including_header)."""
    m = _ASSISTANT_MARK.search(turn)
    if not m:
        return turn.strip(), ""
    return turn[: m.start()].strip(), turn[m.start() :].strip()


def materialize_turn_for_chunk(
    turn: str,
    count_tokens: Callable[[str], int],
    max_turn_tokens: int = DEFAULT_CHUNK_TOKENS,
) -> str:
    """Keep the full user block; truncate only an overly long assistant reply."""
    if count_tokens(turn) <= max_turn_tokens:
        return turn
    user_part, asst_part = _split_turn_user_assistant(turn)
    if not asst_part:
        return _truncate_text_to_token_budget(turn, max_turn_tokens, count_tokens)
    user_tok = count_tokens(user_part) if user_part else 0
    asst_budget = max(1, max_turn_tokens - user_tok)
    asst_trim = _truncate_text_to_token_budget(asst_part, asst_budget, count_tokens)
    if user_part:
        return f"{user_part}\n\n{asst_trim}"
    return asst_trim


def join_chunk_turn_texts(
    turns: list[str],
    turn_indices: list[int],
    count_tokens: Callable[[str], int],
    max_turn_tokens: int = DEFAULT_CHUNK_TOKENS,
    turn_separator: str = "\n\n--- NEXT TURN ---\n\n",
) -> str:
    parts = [
        materialize_turn_for_chunk(turns[i], count_tokens, max_turn_tokens=max_turn_tokens)
        for i in turn_indices
    ]
    return turn_separator.join(parts)


def pack_turns_into_chunks(
    turns: list[str],
    count_tokens: Callable[[str], int],
    max_tokens: int = DEFAULT_CHUNK_TOKENS,
    soft_overflow_tokens: int = DEFAULT_CHUNK_SOFT_OVERFLOW,
) -> list[list[int]]:
    """Pack whole user–assistant turns into chunks.

    Rules:
      - Prefer complete turns; never split user/assistant across chunks.
      - Target ~``max_tokens`` per chunk but may exceed by up to ``soft_overflow_tokens``
        to avoid leaving a turn stranded.
      - If a single turn exceeds ``max_tokens``, only the assistant span may be truncated
        when materializing chunk text (see ``materialize_turn_for_chunk``).
    """
    if not turns:
        return []

    def packed_len(i: int) -> int:
        return count_tokens(materialize_turn_for_chunk(turns[i], count_tokens, max_tokens))

    soft_cap = max_tokens + max(0, soft_overflow_tokens)
    chunks: list[list[int]] = []
    current: list[int] = []
    current_len = 0

    for i in range(len(turns)):
        tlen = packed_len(i)

        if not current:
            current = [i]
            current_len = tlen
            continue

        if current_len + tlen <= max_tokens:
            current.append(i)
            current_len += tlen
            continue

        if current_len + tlen <= soft_cap:
            current.append(i)
            current_len += tlen
            continue

        chunks.append(current)
        current = [i]
        current_len = tlen

    if current:
        chunks.append(current)
    return chunks


@dataclass(frozen=True)
class EpisodeChunkPlan:
    """Shared train/eval chunking result: 4096 target + soft overflow, whole turns."""

    turns: list[str]
    turn_groups: list[list[int]]
    chunk_texts: list[str]
    chunk_tokens: int
    chunk_soft_overflow: int

    @property
    def num_chunks(self) -> int:
        return len(self.turn_groups)


def build_episode_chunk_plan(
    turns: list[str],
    count_tokens: Callable[[str], int],
    *,
    chunk_tokens: int = DEFAULT_CHUNK_TOKENS,
    chunk_soft_overflow: int = DEFAULT_CHUNK_SOFT_OVERFLOW,
) -> EpisodeChunkPlan:
    """Single entry point for OPSDM train + eval chunk packing.

    Rules (identical in data prep and eval):
      - Target ``chunk_tokens`` (default 4096) per chunk.
      - Allow up to ``chunk_soft_overflow`` (default 512) extra tokens to finish a turn.
      - Never split a user–assistant turn across chunks.
      - Oversized single turns: truncate assistant span only at materialization time.
    """
    turn_groups = pack_turns_into_chunks(
        turns,
        count_tokens,
        max_tokens=chunk_tokens,
        soft_overflow_tokens=chunk_soft_overflow,
    )
    chunk_texts = [
        join_chunk_turn_texts(
            turns, ti, count_tokens, max_turn_tokens=chunk_tokens,
        )
        for ti in turn_groups
    ]
    return EpisodeChunkPlan(
        turns=turns,
        turn_groups=turn_groups,
        chunk_texts=chunk_texts,
        chunk_tokens=chunk_tokens,
        chunk_soft_overflow=chunk_soft_overflow,
    )


def format_retrieved_turns(turns: list[str], indices: list[int]) -> str:
    """Placeholder when no prior turn passes threshold or chunk has no history."""
    if not indices:
        return EMPTY_RETRIEVED_CONTEXT
    parts = []
    for ti in indices:
        if 0 <= ti < len(turns):
            parts.append(f"--- Prior turn {ti + 1} ---\n{turns[ti]}")
    return "\n\n".join(parts) if parts else EMPTY_RETRIEVED_CONTEXT


def retrieve_top_k_turns(
    query_emb: np.ndarray,
    turn_embs: np.ndarray,
    k: int = 10,
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
) -> list[int]:
    """Return local indices into ``turn_embs`` with cosine sim >= threshold, top-k by score.

    ``turn_embs`` must already be L2-normalized (BGE-M3 dense). Cosine similarity
    equals dot product in that case.
    """
    if turn_embs.shape[0] == 0 or k <= 0:
        return []
    q = query_emb.astype(np.float32).reshape(-1)
    q = q / (np.linalg.norm(q) + 1e-8)
    norms = np.linalg.norm(turn_embs, axis=1, keepdims=True) + 1e-8
    sims = ((turn_embs / norms) @ q).astype(np.float32)

    above = np.where(sims >= similarity_threshold)[0]
    if above.size == 0:
        return []
    above = above[np.argsort(-sims[above])]
    k = min(k, above.size)
    return [int(i) for i in above[:k]]


def retrieve_from_prior_turn_indices(
    query_emb: np.ndarray,
    prior_turn_indices: list[int],
    turn_embs_all: np.ndarray,
    k: int = 10,
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
) -> tuple[list[int], list[float]]:
    """Retrieve among **prior** turns only (global turn indices).

    Returns (global_indices, similarities) for turns that pass the threshold.
    """
    if not prior_turn_indices:
        return [], []
    prior_embs = turn_embs_all[np.asarray(prior_turn_indices, dtype=np.int64)]
    local_hits = retrieve_top_k_turns(
        query_emb, prior_embs, k=k, similarity_threshold=similarity_threshold,
    )
    if not local_hits:
        return [], []
    q = query_emb.astype(np.float32).reshape(-1)
    q = q / (np.linalg.norm(q) + 1e-8)
    norms = np.linalg.norm(prior_embs, axis=1, keepdims=True) + 1e-8
    sims = (prior_embs / norms) @ q
    global_idx = [prior_turn_indices[j] for j in local_hits]
    scores = [float(sims[j]) for j in local_hits]
    return global_idx, scores


def retrieve_top_k_memory_entries(
    query_emb: np.ndarray,
    entry_embs: np.ndarray,
    k: int = 10,
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    *,
    entry_texts: list[str] | None = None,
    entry_ids: list[str] | None = None,
    overlap_threshold: float = DEFAULT_TOKEN_OVERLAP_DEDUP_THRESHOLD,
    score_margin: float | None = None,
) -> tuple[list[int], list[float]]:
    """Retrieve top-k memory bank entries by cosine similarity (BGE-normalized vectors).

    When ``entry_texts`` is provided, drop near-duplicates whose token overlap exceeds
    ``overlap_threshold`` (default 0.9), keeping the entry with the largest memory ID.

    Candidate selection has two modes:

    - Default (``score_margin`` is ``None``): keep entries with ``sim >= similarity_threshold``.
    - Relative margin (``score_margin`` set, e.g. 0.03): ignore the absolute threshold and
      keep only entries whose similarity is within ``top1_score - score_margin`` (strongly
      relevant relative to the best match). Dedup runs afterwards and ``k`` still caps the
      final count.

    Returns (indices into ``entry_embs`` rows, similarity scores).
    """
    if entry_embs.shape[0] == 0 or k <= 0:
        return [], []
    q = query_emb.astype(np.float32).reshape(-1)
    q = q / (np.linalg.norm(q) + 1e-8)
    norms = np.linalg.norm(entry_embs, axis=1, keepdims=True) + 1e-8
    sims = ((entry_embs / norms) @ q).astype(np.float32)

    if score_margin is not None and score_margin > 0:
        order = np.argsort(-sims)
        top1 = float(sims[order[0]])
        cutoff = top1 - score_margin
        indices = [int(j) for j in order if float(sims[j]) >= cutoff]
    else:
        indices = retrieve_top_k_turns(
            query_emb, entry_embs, k=k, similarity_threshold=similarity_threshold,
        )
    if not indices:
        return [], []
    scores = [float(sims[j]) for j in indices]
    if entry_texts:
        indices, scores = deduplicate_retrieval_by_token_overlap(
            entry_texts,
            indices,
            scores,
            entry_ids=entry_ids,
            overlap_threshold=overlap_threshold,
        )
    if len(indices) > k:
        indices = indices[:k]
        scores = scores[:k]
    return indices, scores


# ── User query extraction & multi-query retrieval ────────────────────────────


_USER_BLOCK_RE = re.compile(r"(?m)^User:\s*(.+?)(?=\n\nAssistant:|\n\n--- NEXT TURN ---|\Z)", re.DOTALL)


def extract_user_queries_from_chunk(chunk_text: str) -> list[str]:
    """Extract all user query blocks from a chunk text.

    A chunk may contain multiple user–assistant turns separated by
    ``--- NEXT TURN ---``. This function returns a list of user query
    texts (with the ``User:`` prefix stripped).
    """
    if not chunk_text:
        return []
    matches = _USER_BLOCK_RE.findall(chunk_text)
    queries = [m.strip() for m in matches if m.strip()]
    return queries


def retrieve_by_user_queries(
    user_queries: list[str],
    entry_embs: np.ndarray,
    encode: Callable[[list[str]], np.ndarray],
    *,
    per_query_top_k: int = 2,
    similarity_threshold: float = 0.3,
    merged_top_k: int | None = 10,
    entry_texts: list[str] | None = None,
    entry_ids: list[str] | None = None,
    overlap_threshold: float = DEFAULT_TOKEN_OVERLAP_DEDUP_THRESHOLD,
) -> tuple[list[int], list[float]]:
    """Retrieve memory entries using multiple user queries, then deduplicate.

    For each user query in the chunk:
      1. Encode the query.
      2. Retrieve top ``per_query_top_k`` entries with similarity >= threshold.
      3. Merge results, keeping the highest score for each unique entry index.
      4. Optionally drop near-duplicates by token overlap (``entry_texts``),
         keeping the entry with the largest memory ID.
      5. Keep at most ``merged_top_k`` entries by descending similarity score.

    Returns (deduplicated_indices, corresponding_scores) sorted by score descending.
    """
    if entry_embs.shape[0] == 0 or not user_queries:
        return [], []

    query_embs = encode(user_queries)
    index_to_score: dict[int, float] = {}

    for q_emb in query_embs:
        hits, scores = retrieve_top_k_memory_entries(
            q_emb,
            entry_embs,
            k=per_query_top_k,
            similarity_threshold=similarity_threshold,
            entry_texts=entry_texts,
            entry_ids=entry_ids,
            overlap_threshold=overlap_threshold,
        )
        for idx, score in zip(hits, scores):
            if idx not in index_to_score or score > index_to_score[idx]:
                index_to_score[idx] = score

    if not index_to_score:
        return [], []

    sorted_items = sorted(index_to_score.items(), key=lambda x: -x[1])
    indices = [item[0] for item in sorted_items]
    scores = [item[1] for item in sorted_items]
    if entry_texts:
        indices, scores = deduplicate_retrieval_by_token_overlap(
            entry_texts,
            indices,
            scores,
            entry_ids=entry_ids,
            overlap_threshold=overlap_threshold,
        )
    if merged_top_k is not None and merged_top_k > 0:
        indices = indices[:merged_top_k]
        scores = scores[:merged_top_k]
    return indices, scores


_TOKEN_RE = re.compile(r"[a-z0-9]+")


def token_overlap_ratio(text_a: str, text_b: str) -> float:
    """Token overlap ratio relative to the shorter text (|A∩B| / min(|A|, |B|))."""
    tokens_a = _TOKEN_RE.findall((text_a or "").lower())
    tokens_b = _TOKEN_RE.findall((text_b or "").lower())
    if not tokens_a or not tokens_b:
        return 0.0
    set_a, set_b = set(tokens_a), set(tokens_b)
    inter = len(set_a & set_b)
    return inter / min(len(set_a), len(set_b))


def parse_memory_entry_id(entry_id: str | int | None, *, fallback: int = 0) -> int:
    """Parse ``[ID:031]`` / ``031`` style memory IDs for recency comparisons."""
    if entry_id is None:
        return fallback
    text = str(entry_id).strip()
    if text.upper().startswith("[ID:") and text.endswith("]"):
        text = text[4:-1].strip()
    elif text.upper().startswith("ID:"):
        text = text[3:].strip()
    try:
        return int(text)
    except ValueError:
        return fallback


def deduplicate_retrieval_by_token_overlap(
    entry_texts: list[str],
    indices: list[int],
    scores: list[float],
    *,
    entry_ids: list[str] | None = None,
    overlap_threshold: float = DEFAULT_TOKEN_OVERLAP_DEDUP_THRESHOLD,
) -> tuple[list[int], list[float]]:
    """Remove near-duplicate entries, keeping the row with the largest memory ID.

    When two candidates exceed ``overlap_threshold`` token overlap, the entry with
    the larger parsed memory ID wins (aligned with ``MemoryBank.deduplicate_entries``).
    Survivors are returned sorted by retrieval score descending.
    """
    if not indices:
        return [], []

    kept_indices: list[int] = []
    kept_scores: list[float] = []
    kept_texts: list[str] = []
    kept_ids: list[int] = []

    for idx, score in zip(indices, scores):
        if not (0 <= idx < len(entry_texts)):
            continue
        text = (entry_texts[idx] or "").strip()
        if not text:
            continue
        cur_id = parse_memory_entry_id(
            entry_ids[idx] if entry_ids is not None and 0 <= idx < len(entry_ids) else None,
            fallback=idx,
        )

        overlapping = [
            j
            for j, kept in enumerate(kept_texts)
            if token_overlap_ratio(text, kept) > overlap_threshold
        ]
        if overlapping:
            max_kept_id = max(kept_ids[j] for j in overlapping)
            if cur_id <= max_kept_id:
                continue
            for j in sorted(overlapping, reverse=True):
                kept_indices.pop(j)
                kept_scores.pop(j)
                kept_texts.pop(j)
                kept_ids.pop(j)

        kept_indices.append(idx)
        kept_scores.append(score)
        kept_texts.append(text)
        kept_ids.append(cur_id)

    ranked = sorted(zip(kept_indices, kept_scores), key=lambda item: -item[1])
    if not ranked:
        return [], []
    kept_indices, kept_scores = zip(*ranked)
    return list(kept_indices), list(kept_scores)
