"""Qwen3-Thinking helpers: parse answer vs reasoning for data prep, eval, and training.

Qwen3-4B-Thinking-2507 always emits a reasoning block closed by
``</think>`` (token id 151668).  The opening tag may be omitted
because the chat template injects ``<think>`` in the generation
prompt.  Official parsing uses the last ``</think>`` token as the
boundary between reasoning and final answer.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizer

THINK_START_MARKER = "<think>"
THINK_END_MARKER = "</think>"
THINK_END_TOKEN_ID = 151668

_THINK_BLOCK_RE = re.compile(
    rf"{re.escape(THINK_START_MARKER)}.*?{re.escape(THINK_END_MARKER)}\s*",
    re.S | re.I,
)
_THINK_TAIL_RE = re.compile(
    rf"^.*?{re.escape(THINK_END_MARKER)}\s*",
    re.S | re.I,
)


def is_qwen3_thinking_model(model_path: str) -> bool:
    """Heuristic: Qwen3 *Thinking* checkpoints always reason."""
    name = (model_path or "").lower()
    return "thinking" in name


def get_think_end_token_id(tokenizer: PreTrainedTokenizer) -> int | None:
    """Return token id for ``</think>`` if present in vocab."""
    try:
        tid = tokenizer.convert_tokens_to_ids(THINK_END_MARKER)
        if tid is None or getattr(tokenizer, "unk_token_id", None) == tid:
            return None
        return int(tid)
    except Exception:
        return THINK_END_TOKEN_ID


def strip_think_text(text: str) -> str:
    """Keep only the final answer; drop reasoning blocks."""
    out = (text or "").strip()
    if not out:
        return ""

    for _ in range(4):
        new = _THINK_BLOCK_RE.sub("", out)
        if new == out:
            break
        out = new

    if THINK_END_MARKER in out:
        out = _THINK_TAIL_RE.sub("", out)

    return out.strip()


def find_think_end_index(response_ids: list[int], tokenizer: PreTrainedTokenizer) -> int | None:
    """Index of the last ``</think>`` token, or None."""
    think_end_id = get_think_end_token_id(tokenizer)
    if think_end_id is None:
        return None
    last = -1
    for i, tid in enumerate(response_ids):
        if int(tid) == think_end_id:
            last = i
    return last if last >= 0 else None


def split_response_token_ids(
    response_ids: list[int],
    tokenizer: PreTrainedTokenizer,
) -> tuple[list[int], list[int]]:
    """Split rollout tokens into (reasoning, answer) using the think-end boundary."""
    end_idx = find_think_end_index(response_ids, tokenizer)
    if end_idx is not None:
        return response_ids[: end_idx + 1], response_ids[end_idx + 1 :]

    text = tokenizer.decode(response_ids, skip_special_tokens=False)
    answer_text = strip_think_text(text)
    if answer_text and answer_text != text.strip():
        answer_ids = tokenizer.encode(answer_text, add_special_tokens=False)
        if answer_ids and len(answer_ids) <= len(response_ids):
            return response_ids[: len(response_ids) - len(answer_ids)], answer_ids

    return [], list(response_ids)


def answer_region_mask(
    response_ids: list[int],
    tokenizer: PreTrainedTokenizer,
) -> list[int]:
    """Per-token mask: 1 = answer region, 0 = reasoning region."""
    if not response_ids:
        return []
    end_idx = find_think_end_index(response_ids, tokenizer)
    if end_idx is not None:
        return [0] * (end_idx + 1) + [1] * (len(response_ids) - end_idx - 1)

    text = tokenizer.decode(response_ids, skip_special_tokens=False)
    if strip_think_text(text) != text.strip():
        _, answer_ids = split_response_token_ids(response_ids, tokenizer)
        n_think = len(response_ids) - len(answer_ids)
        return [0] * n_think + [1] * len(answer_ids)

    return [1] * len(response_ids)
