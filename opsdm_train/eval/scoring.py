"""Minimal MCQ scoring for OPSDM eval (PersonaMem letter_mcq)."""

from __future__ import annotations

import re
import sys
from pathlib import Path

_BOXED_RE = re.compile(r"\\box(?:ed)?\s*\{([^}]*)\}", re.IGNORECASE)
_PAREN_LETTER_RE = re.compile(r"\(([a-z])\)", re.IGNORECASE)
_BARE_LETTER_RE = re.compile(r"\b([a-z])\b", re.IGNORECASE)

_MEMAGENT_ROOT = Path(__file__).resolve().parents[3] / "MemAgent-mine"
if _MEMAGENT_ROOT.is_dir() and str(_MEMAGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(_MEMAGENT_ROOT))

try:
    from personamem_rl.answer_scoring import (
        extract_predicted_letter,
        mcq_is_correct,
        normalize_option_letter,
    )
except Exception:
    extract_predicted_letter = None
    mcq_is_correct = None
    normalize_option_letter = None


def normalize_letter(s: str) -> str:
    if normalize_option_letter is not None:
        letter = normalize_option_letter(s)
        if letter:
            return letter
    s = (s or "").strip().lower()
    m = _PAREN_LETTER_RE.search(s)
    if m:
        return m.group(1).lower()
    if len(s) == 1 and s.isalpha():
        return s.lower()
    m = re.match(r"^([a-z])[\.\)\],;]*$", s, re.IGNORECASE)
    if m:
        return m.group(1).lower()
    return s


def parse_prediction_boxed(text: str, *, options_text: str = "") -> str:
    if not text:
        return ""
    if extract_predicted_letter is not None:
        letter = extract_predicted_letter(text, options_text=options_text)
        if letter:
            return letter
    for m in _BOXED_RE.finditer(text):
        inner = (m.group(1) or "").strip()
        letter = normalize_letter(inner)
        if letter:
            return letter
    m = _PAREN_LETTER_RE.findall(text)
    if m:
        return m[-1].lower()
    bare = _BARE_LETTER_RE.findall(text[-500:])
    if len(bare) == 1:
        return bare[0].lower()
    return ""


def is_correct(pred: str, gold: str, *, options_text: str = "") -> bool:
    if mcq_is_correct is not None:
        return mcq_is_correct(pred, [gold], options_text=options_text)
    p = parse_prediction_boxed(pred, options_text=options_text)
    g = normalize_letter(gold)
    return bool(p and g and p == g)


def score_sample(pred: str, ground_truths: list[str], metric_kind: str, options: str = "") -> bool:
    del metric_kind
    for gt in ground_truths:
        if is_correct(pred, gt, options_text=options):
            return True
    return False
