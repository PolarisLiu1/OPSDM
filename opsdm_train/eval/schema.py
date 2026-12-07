"""PersonaMem JSONL row parser (copied from MemAgent-mine/baselines/schema.py)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator


@dataclass
class PersonaMemRow:
    index: int
    context: str
    question: str
    options: str
    full_prompt_user_content: str
    ground_truth: str
    ground_truths: list[str]
    metric_kind: str
    data_source: str
    extra_info: dict[str, Any]


def _ground_truths_from_reward(row: dict[str, Any]) -> list[str]:
    rm = row.get("reward_model") or {}
    gt = rm.get("ground_truth")
    if isinstance(gt, list):
        return [str(x).strip() for x in gt if str(x).strip()]
    if isinstance(gt, str) and gt.strip():
        return [gt.strip()]
    return []


def _default_metric_kind(row: dict[str, Any], data_source: str) -> str:
    ei = row.get("extra_info") or {}
    mk = (ei.get("metric_kind") or "").strip().lower()
    if mk:
        return mk
    return "letter_mcq"


def parse_row(row: dict[str, Any], line_index: int = 0) -> PersonaMemRow:
    chat = row.get("prompt") or []
    if not chat:
        raise ValueError("row missing prompt")
    content = (chat[0] or {}).get("content") or ""
    sep = "\n\nOptions:\n"
    if sep in content:
        question, options = content.split(sep, 1)
    else:
        question, options = content, ""
    gts = _ground_truths_from_reward(row)
    data_source = str(row.get("data_source") or "")
    return PersonaMemRow(
        index=int((row.get("extra_info") or {}).get("index", line_index)),
        context=(row.get("context") or "").strip(),
        question=question.strip(),
        options=options.strip(),
        full_prompt_user_content=content.strip(),
        ground_truth=(gts[0] if gts else ""),
        ground_truths=gts,
        metric_kind=_default_metric_kind(row, data_source),
        data_source=data_source,
        extra_info=dict(row.get("extra_info") or {}),
    )


def iter_jsonl(path: str | Path) -> Iterator[PersonaMemRow]:
    with Path(path).open(encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if line:
                yield parse_row(json.loads(line), line_index=i)
