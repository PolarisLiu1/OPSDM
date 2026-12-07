"""Resolve eval dialogue turns the same way as OPSDM training data prep.

Chunk packing (4096 + soft 512, whole turns) is **not** done here — both train and
eval call ``data_prep.opsdm_context.build_episode_chunk_plan`` with the same
``make_count_tokens_fn(tokenizer)`` after turns are resolved.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from data_prep.opsdm_context import (
    resolve_turns_for_messages,
    split_context_to_turns,
)


@dataclass(frozen=True)
class MemAgentDataPaths:
    contexts_32k: str
    contexts_128k: str
    questions_32k_csv: str
    questions_128k_csv: str


def default_memagent_data_paths(*, train_root: str | Path | None = None) -> MemAgentDataPaths:
    """Optional MemAgent-mine/data paths. Missing files become empty so JSONL ``context`` is used."""
    if train_root is None:
        train_root = Path(__file__).resolve().parent.parent
    # opsdm_train → repo root → sibling MemAgent-mine/data
    memagent_data = (Path(train_root).resolve().parent.parent / "MemAgent-mine" / "data").resolve()

    def _existing(path: Path) -> str:
        return str(path) if path.is_file() else ""

    return MemAgentDataPaths(
        contexts_32k=_existing(memagent_data / "shared_contexts_32k.jsonl"),
        contexts_128k=_existing(memagent_data / "shared_contexts_128k.jsonl"),
        questions_32k_csv=_existing(memagent_data / "questions_32k.csv"),
        questions_128k_csv=_existing(memagent_data / "questions_128k.csv"),
    )


def add_shared_context_cli_args(
    parser: argparse.ArgumentParser,
    *,
    defaults: MemAgentDataPaths | None = None,
) -> None:
    """Register PersonaMem shared-context paths with training-aligned defaults."""
    paths = defaults or default_memagent_data_paths()
    parser.add_argument(
        "--contexts-jsonl",
        default=paths.contexts_32k,
        help="shared_contexts_32k.jsonl (training-consistent turn resolution).",
    )
    parser.add_argument(
        "--contexts-128k-jsonl",
        default=paths.contexts_128k,
        help="shared_contexts_128k.jsonl (training-consistent turn resolution).",
    )
    parser.add_argument(
        "--questions-32k-csv",
        default=paths.questions_32k_csv,
        help="questions_32k.csv: question_id → shared_context_id.",
    )
    parser.add_argument(
        "--questions-128k-csv",
        default=paths.questions_128k_csv,
        help="questions_128k.csv: question_id → shared_context_id.",
    )


def requires_shared_context_resolution(extra_info: dict[str, Any] | None) -> bool:
    """PersonaMem curriculum rows carry ``end_index``; Perma/PrefEval do not."""
    return "end_index" in (extra_info or {})


class SharedContextIndex:
    """In-memory index: shared_context_id → message list."""

    def __init__(self) -> None:
        self._by_id: dict[str, list[dict]] = {}

    def load(self, *jsonl_paths: str) -> None:
        for path in jsonl_paths:
            if not path or not os.path.isfile(path):
                continue
            with open(path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    for ctx_id, messages in obj.items():
                        if isinstance(messages, list):
                            self._by_id[ctx_id] = messages

    def get(self, shared_context_id: str) -> list[dict] | None:
        return self._by_id.get(shared_context_id)


_INDEX: SharedContextIndex | None = None
_INDEX_KEY: tuple[str, ...] | None = None


def _shared_context_index(
    *,
    contexts_32k: str,
    contexts_128k: str,
) -> SharedContextIndex:
    global _INDEX, _INDEX_KEY
    key = (contexts_32k, contexts_128k)
    if _INDEX is None or _INDEX_KEY != key:
        idx = SharedContextIndex()
        idx.load(contexts_32k, contexts_128k)
        _INDEX = idx
        _INDEX_KEY = key
    return _INDEX


def load_shared_context_messages(
    shared_context_id: str,
    *,
    contexts_32k: str = "",
    contexts_128k: str = "",
) -> list[dict] | None:
    """Load raw message list for a shared context id from PersonaMem JSONL."""
    if not shared_context_id:
        return None
    if contexts_32k or contexts_128k:
        return _shared_context_index(
            contexts_32k=contexts_32k,
            contexts_128k=contexts_128k,
        ).get(shared_context_id)
    for path in (contexts_32k, contexts_128k):
        if not path or not os.path.isfile(path):
            continue
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if shared_context_id in obj:
                    return obj[shared_context_id]
    return None


def question_id_to_shared_context_id(
    question_id: str,
    *,
    questions_32k_csv: str = "",
    questions_128k_csv: str = "",
) -> str | None:
    if not question_id:
        return None
    for path in (questions_32k_csv, questions_128k_csv):
        if not path or not os.path.isfile(path):
            continue
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                qid = (row.get("question_id") or "").strip()
                if qid == question_id:
                    return (row.get("shared_context_id") or "").strip() or None
    return None


def resolve_eval_turns(
    *,
    context: str = "",
    extra_info: dict[str, Any] | None = None,
    contexts_32k: str = "",
    contexts_128k: str = "",
    questions_32k_csv: str = "",
    questions_128k_csv: str = "",
) -> list[str]:
    """Resolve turns like training: shared_context messages + end_index when required."""
    extra = extra_info or {}
    end_index = extra.get("end_index")
    require_shared = requires_shared_context_resolution(extra)

    shared_context_id = (extra.get("shared_context_id") or "").strip()
    question_id = str(extra.get("question_id") or "").strip()
    if not shared_context_id and question_id:
        shared_context_id = (
            question_id_to_shared_context_id(
                question_id,
                questions_32k_csv=questions_32k_csv,
                questions_128k_csv=questions_128k_csv,
            )
            or ""
        )

    if shared_context_id:
        messages = load_shared_context_messages(
            shared_context_id,
            contexts_32k=contexts_32k,
            contexts_128k=contexts_128k,
        )
        if messages:
            return resolve_turns_for_messages(messages, end_index=end_index)

    if (context or "").strip():
        return split_context_to_turns(context)

    if require_shared:
        missing: list[str] = []
        if not question_id:
            missing.append("extra_info.question_id")
        elif not shared_context_id:
            missing.append(
                f"shared_context_id for question_id={question_id!r} "
                f"(check questions_32k_csv={questions_32k_csv!r}, "
                f"questions_128k_csv={questions_128k_csv!r})"
            )
        if not contexts_32k and not contexts_128k:
            missing.append("contexts-jsonl / contexts-128k-jsonl")
        detail = "; ".join(missing) if missing else "shared context lookup failed"
        raise ValueError(
            "PersonaMem eval must resolve turns via shared_context + end_index "
            f"(training-consistent), or from the JSONL context field. {detail}"
        )
    return []
