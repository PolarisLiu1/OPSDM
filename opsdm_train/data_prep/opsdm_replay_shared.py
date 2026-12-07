"""Shared online-replay helpers aligned with ``prepare_opsdm_personamem.py``.

Data prep pre-computes ``chunk_embs = encode(plan.chunk_texts)`` once per episode
and passes ``query_emb=chunk_embs[chunk_idx]`` into ``MemoryBank.retrieve``.
Training replay must follow the same pattern instead of re-encoding each chunk text
on every retrieve call.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from data_prep.opsdm_memory import MemoryBank


def chunk_texts_for_episode_items(
    items: list[tuple[object, dict, int]],
    *,
    normalize_prior_chunk_texts: Callable[[dict], list[str]],
) -> list[str]:
    """Unique chunk texts appearing across episode rows (order preserved)."""
    seen: set[str] = set()
    ordered: list[str] = []
    for _batch_idx, extra, _chunk_idx in items:
        for text in normalize_prior_chunk_texts(extra):
            if text not in seen:
                seen.add(text)
                ordered.append(text)
        current = str(extra.get("chunk_text") or "").strip()
        if current and current not in seen:
            seen.add(current)
            ordered.append(current)
    return ordered


def load_stored_chunk_embedding(extra: dict) -> np.ndarray | None:
    """Load ``chunk_embedding`` written by data prep (online_replay rows)."""
    raw = extra.get("chunk_embedding")
    if raw is None:
        return None
    if hasattr(raw, "tolist"):
        raw = raw.tolist()
    if not raw:
        return None
    return np.asarray(raw, dtype=np.float32)


def build_chunk_embedding_cache(
    chunk_texts: list[str],
    encode: Callable[[list[str]], np.ndarray],
    *,
    preloaded: dict[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    """Batch-encode missing chunk texts (mirrors ``encode(plan.chunk_texts)``)."""
    cache: dict[str, np.ndarray] = dict(preloaded or {})
    missing = [t for t in chunk_texts if t and t not in cache]
    if not missing:
        return cache
    embs = encode(missing)
    for text, emb in zip(missing, embs):
        cache[text] = np.asarray(emb, dtype=np.float32)
    return cache


def retrieve_bank_with_query_emb(
    bank: MemoryBank,
    query_emb: np.ndarray,
    encode: Callable[[list[str]], np.ndarray],
    *,
    k: int,
    similarity_threshold: float,
) -> tuple[str, list[int], list[float]]:
    """Same as data prep: ``bank.retrieve(query_emb, encode, ...)``."""
    indices, scores, context = bank.retrieve(
        query_emb,
        encode,
        k=k,
        similarity_threshold=similarity_threshold,
    )
    return context, indices, scores


def retrieve_bank_with_user_queries(
    bank: MemoryBank,
    chunk_text: str,
    encode: Callable[[list[str]], np.ndarray],
    *,
    per_query_top_k: int = 2,
    similarity_threshold: float = 0.3,
    merged_top_k: int | None = 10,
) -> tuple[str, list[int], list[float]]:
    """Multi-query retrieval: extract user queries from chunk, retrieve for each, deduplicate.

    Each user query in the chunk retrieves top-``per_query_top_k`` entries above threshold,
    results are deduplicated, then capped at ``merged_top_k`` by similarity score.
    """
    indices, scores, context = bank.retrieve_by_user_queries(
        chunk_text,
        encode,
        per_query_top_k=per_query_top_k,
        similarity_threshold=similarity_threshold,
        merged_top_k=merged_top_k,
    )
    return context, indices, scores
