"""OPSDM memory bank: CRUD store + BGE retrieval (shared by data prep and eval).

Supports **memory versioning**: UPDATE archives the prior text instead of
discarding it.  Historical versions do not participate in embedding retrieval
but are surfaced alongside the current entry when it is retrieved, giving the
model temporal context about how a preference evolved.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from data_prep.opsdm_context import (
    DEFAULT_SIMILARITY_THRESHOLD,
    DEFAULT_TOKEN_OVERLAP_DEDUP_THRESHOLD,
    EMPTY_RETRIEVED_CONTEXT,
    deduplicate_retrieval_by_token_overlap,
    retrieve_top_k_memory_entries,
)


_MEMORY_OPS_RE = re.compile(
    r"<(CREATE|UPDATE|DELETE)\s*([^>]*)>(.*?)</\1>",
    re.S | re.I,
)
def _strip_code_fence(text: str) -> str:
    s = (text or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.I)
        s = re.sub(r"\s*```$", "", s)
    return s.strip()


def _extract_json_obj(text: str) -> dict | None:
    s = _strip_code_fence(text)
    decoder = json.JSONDecoder()
    for i, ch in enumerate(s):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(s[i:])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


def _parse_json_memory_operations(text: str) -> list[dict[str, str]]:
    obj = _extract_json_obj(text or "")
    if not isinstance(obj, dict):
        return []
    raw_ops = obj.get("memory_operations", [])
    if not isinstance(raw_ops, list):
        return []

    entries: list[dict[str, str]] = []
    for raw in raw_ops:
        if not isinstance(raw, dict):
            continue
        action = str(raw.get("action") or "").strip().upper()
        if action not in {"CREATE", "UPDATE", "DELETE"}:
            continue
        body = str(
            raw.get("content")
            or raw.get("body")
            or raw.get("text")
            or ""
        ).strip()
        # Structured schema uses description (+ preference). Legacy outputs may
        # still emit episodic_memory; absorb it into description when present.
        description = str(raw.get("description") or "").strip()
        episodic_memory = str(raw.get("episodic_memory") or "").strip()
        if description and episodic_memory and description != episodic_memory:
            description = (
                episodic_memory
                if len(episodic_memory) >= len(description)
                else description
            )
        else:
            description = description or episodic_memory
        preference = str(raw.get("preference") or "").strip()
        target_id = str(raw.get("target_id") or "").strip()
        entries.append({
            "action": action,
            "target_id": target_id,
            "body": body[:4096],
            "description": description[:4096],
            "preference": preference[:2048],
        })
    return entries


def _parse_xml_memory_operations(text: str) -> list[dict[str, str]]:
    entries = []
    for m in _MEMORY_OPS_RE.finditer(text or ""):
        tag, attrs, body = m.group(1).upper(), m.group(2), m.group(3).strip()
        tid = ""
        am = re.search(r'target_id\s*=\s*["\']?([^"\'>\s]+)', attrs, re.I)
        if am:
            tid = am.group(1)
        entries.append({"action": tag, "target_id": tid, "body": body[:4096]})
    return entries


def parse_memory_operations(text: str) -> list[dict[str, str]]:
    """Parse memory operations from the new JSON format or legacy XML format."""
    json_ops = _parse_json_memory_operations(text)
    if json_ops:
        return json_ops
    return _parse_xml_memory_operations(text)


@dataclass
class MemoryEntry:
    id: str
    text: str
    description: str = ""
    preference: str = ""
    # versions: list[str] = field(default_factory=list)


@dataclass
class MemoryBank:
    """In-order memory store updated by JSON or legacy XML memory operations.

    Version history: when UPDATE replaces an entry's text, the old text is
    pushed onto ``entry.versions`` (oldest-first).  Only the current ``text``
    is embedded for retrieval; historical versions appear as annotations
    when the entry is retrieved.
    """

    entries: list[MemoryEntry] = field(default_factory=list)
    memory_schema: str = "flat"
    _entry_embs: list[np.ndarray | None] = field(default_factory=list, repr=False, compare=False)

    def __len__(self) -> int:
        return len(self.entries)

    @property
    def use_structured_schema(self) -> bool:
        return str(self.memory_schema).strip().lower() == "structured"

    def _entry_from_op(self, entry_id: str, op: dict[str, str]) -> MemoryEntry:
        if not self.use_structured_schema:
            return MemoryEntry(id=entry_id, text=op.get("body", ""))

        description = (op.get("description") or op.get("body") or "").strip()
        preference = (op.get("preference") or "").strip()
        text = format_structured_memory_text(description, preference)
        return MemoryEntry(
            id=entry_id,
            text=text,
            description=description,
            preference=preference,
        )

    def _sync_embedding_slots(self) -> None:
        while len(self._entry_embs) < len(self.entries):
            self._entry_embs.append(None)
        if len(self._entry_embs) > len(self.entries):
            self._entry_embs = self._entry_embs[: len(self.entries)]

    def _invalidate_embeddings(self) -> None:
        self._entry_embs = [None] * len(self.entries)

    def _invalidate_embedding_at(self, index: int) -> None:
        self._sync_embedding_slots()
        if 0 <= index < len(self._entry_embs):
            self._entry_embs[index] = None

    def _invalidate_embedding_by_id(self, entry_id: str) -> None:
        tid = self._normalize_target_id(entry_id)
        for i, entry in enumerate(self.entries):
            if entry.id == tid:
                self._invalidate_embedding_at(i)
                return

    @staticmethod
    def _normalize_target_id(target_id: str) -> str:
        """Accept ``003`` or ``[ID:003]`` / ``ID:003`` from model output."""
        tid = str(target_id or "").strip()
        if tid.upper().startswith("[ID:") and tid.endswith("]"):
            tid = tid[4:-1].strip()
        elif tid.upper().startswith("ID:"):
            tid = tid[3:].strip()
        return tid

    def _next_entry_id(self) -> str:
        """Monotonic numeric ID; safe after DELETE (unlike ``len(entries)+1``)."""
        max_id = 0
        for entry in self.entries:
            try:
                max_id = max(max_id, int(entry.id))
            except ValueError:
                continue
        return f"{max_id + 1:03d}"

    def deduplicate_entries(
        self,
        *,
        overlap_threshold: float = DEFAULT_TOKEN_OVERLAP_DEDUP_THRESHOLD,
    ) -> int:
        """Drop near-duplicate bank entries, keeping the row with the largest memory ID.

        Uses the same token-overlap rule as retrieval dedup
        (``deduplicate_retrieval_by_token_overlap``).
        """
        n_before = len(self.entries)
        if n_before <= 1:
            return 0

        texts = self.retrieval_display_texts()
        indices = list(range(n_before))
        scores = [0.0] * n_before
        entry_ids = [e.id for e in self.entries]
        kept_indices, _ = deduplicate_retrieval_by_token_overlap(
            texts,
            indices,
            scores,
            entry_ids=entry_ids,
            overlap_threshold=overlap_threshold,
        )
        if len(kept_indices) == n_before:
            return 0

        kept_set = set(kept_indices)
        self._sync_embedding_slots()
        self.entries = [self.entries[i] for i in range(n_before) if i in kept_set]
        # Keep cached embeddings for surviving rows; drop removed slots only.
        self._entry_embs = [
            self._entry_embs[i] if i < len(self._entry_embs) else None
            for i in range(n_before)
            if i in kept_set
        ]
        return n_before - len(self.entries)

    def entry_embedding_matrix(
        self,
        encode: Callable[[list[str]], np.ndarray],
    ) -> np.ndarray:
        """Return (N, D) embeddings for bank entries, encoding only uncached rows."""
        if not self.entries:
            return np.zeros((0, 0), dtype=np.float32)
        self._sync_embedding_slots()
        missing = [i for i, emb in enumerate(self._entry_embs) if emb is None]
        if missing:
            texts = [self.texts()[i] for i in missing]
            new_embs = encode(texts)
            for idx, emb in zip(missing, new_embs):
                self._entry_embs[idx] = np.asarray(emb, dtype=np.float32)
        return np.vstack(self._entry_embs)

    def apply_operations(
        self,
        ops: list[dict[str, str]],
        *,
        return_touched_ids: bool = False,
    ) -> int | tuple[int, list[tuple[str, str]]]:
        n = 0
        touched: list[tuple[str, str]] = []
        for op in ops:
            action = op["action"]
            target_id = self._normalize_target_id(op.get("target_id", ""))
            if action == "CREATE":
                entry_id = self._next_entry_id()
                self.entries.append(self._entry_from_op(entry_id, op))
                self._sync_embedding_slots()  # new slot stays None → encode on demand
                touched.append((entry_id, action))
                n += 1
            elif action == "UPDATE":
                for i, e in enumerate(self.entries):
                    if e.id == target_id:
                        # e.versions.append(e.text)
                        updated = self._entry_from_op(e.id, op)
                        e.text = updated.text
                        e.description = updated.description
                        e.preference = updated.preference
                        self._invalidate_embedding_at(i)
                        touched.append((e.id, action))
                        n += 1
                        break
            elif action == "DELETE":
                before = len(self.entries)
                self._sync_embedding_slots()
                keep = [i for i, e in enumerate(self.entries) if e.id != target_id]
                if len(keep) < before:
                    self.entries = [self.entries[i] for i in keep]
                    self._entry_embs = [
                        self._entry_embs[i] if i < len(self._entry_embs) else None
                        for i in keep
                    ]
                    touched.append((target_id, action))
                    n += 1
        if n > 0:
            # Only touched / new rows are uncached; do not wipe the whole bank.
            self.deduplicate_entries()
        if return_touched_ids:
            return n, touched
        return n

    def apply_from_response(self, response: str) -> int:
        out = self.apply_operations(parse_memory_operations(response))
        return int(out)  # type: ignore[arg-type]

    def apply_from_response_tracked(
        self,
        response: str,
    ) -> tuple[int, list[tuple[str, str]]]:
        """Return ``(n_applied, [(entry_id, action), ...])`` in op order."""
        out = self.apply_operations(
            parse_memory_operations(response),
            return_touched_ids=True,
        )
        n, touched = out  # type: ignore[misc]
        return int(n), list(touched)

    def snapshot(self) -> str:
        if not self.entries:
            return "(empty memory)"
        return "\n".join(f"[ID:{e.id}] {e.text}" for e in self.entries)

    def texts(self) -> list[str]:
        if self.use_structured_schema:
            return [e.description or e.text for e in self.entries]
        return [e.text for e in self.entries]

    def retrieval_display_texts(self) -> list[str]:
        """Texts used for token-overlap dedup during retrieval."""
        if self.use_structured_schema:
            return [
                format_structured_retrieved_entry(e, retrieval_format="chunk") or ""
                for e in self.entries
            ]
        return [e.text for e in self.entries]

    def retrieve(
        self,
        query_emb: np.ndarray,
        encode: Callable[[list[str]], np.ndarray],
        *,
        k: int = 10,
        similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
        retrieval_format: str = "summary",
        score_margin: float | None = None,
    ) -> tuple[list[int], list[float], str]:
        """Top-k over current entries; returns indices, scores, formatted block.

        Only current ``text`` is embedded.  Historical versions are appended
        to retrieved entries as annotations (not embedded, not ranked).

        When ``score_margin`` is set (e.g. 0.03), candidates are kept relative to the
        top-1 similarity (``sim >= top1 - score_margin``) instead of the absolute
        ``similarity_threshold``; ``k`` still caps the final count.
        """
        if not self.entries:
            return [], [], EMPTY_RETRIEVED_CONTEXT
        entry_embs = self.entry_embedding_matrix(encode)
        display_texts = self.retrieval_display_texts()
        entry_ids = [e.id for e in self.entries]
        indices, scores = retrieve_top_k_memory_entries(
            query_emb,
            entry_embs,
            k=k,
            similarity_threshold=similarity_threshold,
            entry_texts=display_texts,
            entry_ids=entry_ids,
            score_margin=score_margin,
        )
        return indices, scores, format_retrieved_memory(
            self.entries,
            indices,
            memory_schema=self.memory_schema,
            retrieval_format=retrieval_format,
        )

    def retrieve_by_user_queries(
        self,
        chunk_text: str,
        encode: Callable[[list[str]], np.ndarray],
        *,
        per_query_top_k: int = 2,
        similarity_threshold: float = 0.3,
        merged_top_k: int | None = 10,
    ) -> tuple[list[int], list[float], str]:
        """Retrieve using all user queries in chunk (multi-query retrieval).

        1. Extract user queries from ``chunk_text``.
        2. For each query, retrieve top ``per_query_top_k`` entries above threshold.
        3. Deduplicate by keeping highest score per entry.
        4. Keep top ``merged_top_k`` entries by similarity after dedup.

        Returns (indices, scores, formatted_context) using chunk retrieval format.
        """
        if not self.entries:
            return [], [], EMPTY_RETRIEVED_CONTEXT

        from .opsdm_context import extract_user_queries_from_chunk, retrieve_by_user_queries

        user_queries = extract_user_queries_from_chunk(chunk_text)
        if not user_queries:
            return [], [], EMPTY_RETRIEVED_CONTEXT

        entry_embs = self.entry_embedding_matrix(encode)
        display_texts = self.retrieval_display_texts()
        entry_ids = [e.id for e in self.entries]
        indices, scores = retrieve_by_user_queries(
            user_queries,
            entry_embs,
            encode,
            per_query_top_k=per_query_top_k,
            similarity_threshold=similarity_threshold,
            merged_top_k=merged_top_k,
            entry_texts=display_texts,
            entry_ids=entry_ids,
        )
        return indices, scores, format_retrieved_memory(
            self.entries,
            indices,
            memory_schema=self.memory_schema,
            retrieval_format="chunk",
        )


def format_structured_retrieved_entry(
    entry: MemoryEntry,
    *,
    retrieval_format: str = "chunk",
) -> str | None:
    """Prompt-facing format for one structured memory row in retrieved_context.

    ``chunk``: multi-line block for intermediate chunk retrieval (keeps real memory IDs).
    ``summary``: one-line description + preference for final MCQ (no ID; caller may number).
    """
    description = (entry.description or "").strip()
    preference = (entry.preference or "").strip()
    fmt = str(retrieval_format).strip().lower()
    if fmt == "summary":
        if not description:
            return None
        if preference:
            return f"{description} (User Preference: {preference})"
        return description

    if not description and not preference:
        return None
    return (
        f"[ID:{entry.id}]\n"
        f"description: {description}\n"
        f"preference: {preference}"
    )


def format_structured_memory_text(
    description: str,
    preference: str,
) -> str:
    parts = [f"Description: {description.strip()}"]
    pref = preference.strip()
    if pref:
        parts.append(f"Preference: {pref}")
    else:
        parts.append("Preference: ")
    return "\n".join(parts)


def format_retrieved_memory(
    entries: list[MemoryEntry],
    indices: list[int],
    *,
    memory_schema: str = "flat",
    retrieval_format: str = "chunk",
) -> str:
    if not indices:
        return EMPTY_RETRIEVED_CONTEXT
    structured = str(memory_schema).strip().lower() == "structured"
    use_summary_numbers = str(retrieval_format).strip().lower() == "summary"
    parts = []
    for i in indices:
        if 0 <= i < len(entries):
            e = entries[i]
            if structured:
                formatted = format_structured_retrieved_entry(
                    e,
                    retrieval_format=retrieval_format,
                )
                if formatted:
                    parts.append(formatted)
            else:
                parts.append(e.text if use_summary_numbers else f"[ID:{e.id}] {e.text}")
    if not parts:
        return EMPTY_RETRIEVED_CONTEXT
    if use_summary_numbers:
        return "\n".join(f"{n}. {text}" for n, text in enumerate(parts, start=1))
    return "\n".join(parts)