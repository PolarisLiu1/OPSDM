"""Memory harness: (collision ∥ futures) → extraction_verify → teacher JSON."""

from __future__ import annotations

import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor

from .._api import DEFAULT_MAX_RETRIES, call_api, strip_think
from .config import (
    COLLISION_MAX_TOKENS,
    EXTRACTION_VERIFY_MAX_TOKENS,
    FUTURES_MAX_TOKENS,
    HARNESS_TEMPERATURE,
)
from .prompts import (
    COLLISION_SCAN_USER,
    EXTRACTION_VERIFY_USER,
    HYPOTHETICAL_FUTURES_USER,
    TEACHER_HARNESS_PREAMBLE_DATA_PREPARE,
    TEACHER_HARNESS_PREAMBLE,
)

logger = logging.getLogger(__name__)


def _user_only_messages(content: str) -> list[dict]:
    """Single user turn (no system role) for Qwen3 / weak-reasoning chat templates."""
    return [{"role": "user", "content": content}]


_MEMORY_OPS_RE = re.compile(r"<memory_operations>.*?</memory_operations>", re.S | re.I)


def _json_dumps(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2)


def _strip_code_fence(text: str) -> str:
    s = (text or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.I)
        s = re.sub(r"\s*```$", "", s)
    return s.strip()


def _extract_json_obj(text: str):
    """Extract the first JSON object from a model response."""
    s = _strip_code_fence(strip_think(text or ""))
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


def _json_or_fallback(text: str, key: str, fallback_value):
    obj = _extract_json_obj(text)
    if isinstance(obj, dict):
        return obj
    return {key: fallback_value}


def _limit_collision_findings(obj: dict, max_findings: int = 5) -> dict:
    """Keep collision scan focused on findings that affect memory actions."""
    findings = obj.get("findings")
    if not isinstance(findings, list) or len(findings) <= max_findings:
        return obj

    priority = {"new_entity": 0, "entity_update": 1, "semantic_overlap": 2, "none": 3}

    def rank(item):
        if not isinstance(item, dict):
            return 99
        return priority.get(str(item.get("type") or "").strip(), 50)

    # kept = sorted(findings, key=rank)
    return {**obj, "findings": findings[:max_findings]}


def _answer_from_linked_mcq(q: dict) -> str:
    answer = str(q.get("answer") or "").strip()
    if answer:
        return answer
    correct = str(q.get("mcq_correct_option") or "").strip()
    if correct:
        return re.sub(r"^\([a-z]\)\s*", "", correct, flags=re.I).strip() or correct
    return str(q.get("mcq_ground_truth") or "").strip()


def _format_linked_mcq_items(linked_mcqs: list[dict] | None) -> list[dict]:
    items: list[dict] = []
    for q in linked_mcqs or []:
        if not isinstance(q, dict):
            continue
        question = str(q.get("mcq_question") or "").strip()
        if not question:
            continue
        qid = str(q.get("question_id") or "").strip()
        topic = str(q.get("topic") or "").strip()
        key_info = (
            f"Facts in the current chunk needed to support curriculum question {qid}"
            + (f" (topic: {topic})" if topic else "")
            + "."
        )
        items.append({
            "chunk_key_info": key_info,
            "future_user_query": question,
            "answer": _answer_from_linked_mcq(q),
        })
    return items


def _build_futures_oneshot_json(linked_mcqs: list[dict] | None) -> str:
    linked_items = _format_linked_mcq_items(linked_mcqs)
    if linked_items:
        return _json_dumps({"items": [linked_items[0]]})
    return _json_dumps({
        "items": [
            {
                "chunk_key_info": (
                    "User wants age-appropriate documentaries and animation for "
                    "family movie night, plus Mediterranean/Japanese fusion dinner."
                ),
                "future_user_query": (
                    "Can you help me plan a family movie night with suitable films "
                    "and dinner ideas?"
                ),
                "answer": (
                    "Choose family-friendly documentaries like Our Planet and "
                    "animation like Big Hero 6; pair them with Mediterranean/Japanese "
                    "fusion dinner for a relaxed weekend evening."
                ),
            }
        ]
    })


def _extract_memory_operations_text(text: str) -> str:
    clean = strip_think(text or "").strip()
    m_ops = _MEMORY_OPS_RE.search(clean)
    if m_ops:
        return m_ops.group(0)
    obj = _extract_json_obj(clean)
    if isinstance(obj, dict) and "memory_operations" in obj:
        return _json_dumps({"memory_operations": obj.get("memory_operations", [])})
    return ""


def _strip_response_suffix(user_content: str) -> str:
    """Remove the student generation cue as a literal suffix before appending teacher context."""
    text = (user_content or "").rstrip()
    suffix = "Your response:"
    if text.endswith(suffix):
        text = text[: -len(suffix)].rstrip()
    return text


_NO_COLLISION_FINDINGS = "No notable findings or actionable overlaps."
_NO_HYPOTHETICAL_ITEMS = "No predicted future queries."


def _format_collision_for_extraction_verify(collision_xml: str) -> str:
    """Flatten collision_scan JSON into numbered lines for extraction_verify."""
    obj = _extract_json_obj(collision_xml)
    if not isinstance(obj, dict):
        stripped = (collision_xml or "").strip()
        if stripped and stripped not in ("", "{}"):
            return stripped
        return _NO_COLLISION_FINDINGS

    findings = obj.get("findings")
    if not isinstance(findings, list) or not findings:
        return _NO_COLLISION_FINDINGS

    lines: list[str] = []
    for item in findings:
        if not isinstance(item, dict):
            continue
        ftype = str(item.get("type") or "").strip().lower()
        summary = str(item.get("summary") or "").strip()
        if ftype == "none" and (
            not summary or summary.lower().startswith("no significant")
        ):
            continue
        type_label = ftype or "unknown"
        target_id = str(item.get("target_id") or "").strip()
        if target_id and ftype == "entity_update":
            type_label = f"{ftype}, target_id: {target_id}"
        lines.append(f"{len(lines) + 1}. (type: {type_label}): {summary or '(no summary)'}")

    return "\n".join(lines) if lines else _NO_COLLISION_FINDINGS


def _format_hypothetical_for_extraction_verify(hypothetical_xml: str) -> str:
    """Flatten hypothetical_futures JSON into numbered query/answer blocks."""
    obj = _extract_json_obj(hypothetical_xml)
    if not isinstance(obj, dict):
        stripped = (hypothetical_xml or "").strip()
        if stripped and stripped not in ("", "{}"):
            return stripped
        return _NO_HYPOTHETICAL_ITEMS

    items = obj.get("items")
    if not isinstance(items, list) or not items:
        return _NO_HYPOTHETICAL_ITEMS

    blocks: list[str] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        query = str(item.get("future_user_query") or "").strip()
        answer = str(item.get("answer") or "").strip()
        key_info = str(item.get("chunk_key_info") or "").strip()
        if not query and not answer and not key_info:
            continue
        if answer and key_info:
            answer_line = f"{answer} ({key_info})"
        elif answer:
            answer_line = answer
        elif key_info:
            answer_line = f"({key_info})"
        else:
            answer_line = "(no answer)"
        idx = len(blocks) + 1
        if query:
            blocks.append(f"{idx}. {query}\n{answer_line}")
        else:
            blocks.append(f"{idx}. {answer_line}")

    return "\n\n".join(blocks) if blocks else _NO_HYPOTHETICAL_ITEMS


def _parse_draft_memory_operations(student_ops: str) -> dict:
    """Normalize student draft ops to ``{"memory_operations": [...]}`` for teacher JSON."""
    text = (student_ops or "").strip()
    if not text:
        return {"memory_operations": []}
    obj = _extract_json_obj(text)
    if isinstance(obj, dict):
        if "memory_operations" in obj:
            ops = obj.get("memory_operations")
            return {"memory_operations": ops if isinstance(ops, list) else []}
        return obj
    return {"memory_operations": []}


def assemble_teacher_harness(
    student_ops: str,
    extraction_verify: str,
) -> str:
    """Privileged harness JSON for teacher: draft + verify (collision/futures omitted)."""
    return _json_dumps({
        "draft_memory_operations": _parse_draft_memory_operations(student_ops),
        "extraction_verify": _json_or_fallback(extraction_verify, "required_fixes", [])["required_fixes"],
    })


def assemble_teacher_harness_data_prepare(
    collision: str,
    hypothetical: str,
) -> str:
    return _json_dumps({
        "collision_scan": _json_or_fallback(collision, "findings", []),
        "hypothetical_futures": _json_or_fallback(hypothetical, "items", []),
    })


def build_teacher_user_content(student_user_content: str, harness_xml: str) -> str:
    """Append harness analysis + review instructions to the student user prompt."""
    return (
        f"{_strip_response_suffix(student_user_content)}\n"
        f"{TEACHER_HARNESS_PREAMBLE.format(harness_xml=harness_xml.strip())}"
    )


def build_teacher_user_content_data_prepare(student_user_content: str, harness_xml: str) -> str:
    """Data-prep teacher prompt: privileged analysis without student-draft verify."""
    return (
        f"{_strip_response_suffix(student_user_content)}\n"
        f"{TEACHER_HARNESS_PREAMBLE_DATA_PREPARE.format(harness_xml=harness_xml.strip())}"
    )


class MemoryHarness:
    """Three harness API calls + JSON assembly (deployable as separate endpoints)."""

    def __init__(
        self,
        client,
        model: str,
        temperature: float = HARNESS_TEMPERATURE,
        enable_thinking: bool = False,
        seed: int | None = None,
        empty_collision: bool = False,
        empty_futures: bool = False,
        use_vllm_chat_template: bool = True,
        max_retries: int = DEFAULT_MAX_RETRIES,
    ):
        self.client = client
        self.model = model
        self.temperature = temperature
        self.enable_thinking = enable_thinking
        self.seed = seed
        # Ablations: skip generating one analysis and pass an empty section to verify.
        self.empty_collision = empty_collision
        self.empty_futures = empty_futures
        # Local vLLM accepts Qwen3 chat_template_kwargs. External APIs do not.
        self.use_vllm_chat_template = use_vllm_chat_template
        self.max_retries = max_retries

    def _generate(self, messages: list[dict], *, max_tokens: int) -> str:
        if self.use_vllm_chat_template:
            return call_api(
                self.client, self.model, messages,
                temperature=self.temperature, max_tokens=max_tokens,
                enable_thinking=self.enable_thinking,
                seed=self.seed,
                max_retries=self.max_retries,
            )
        return call_api(
            self.client, self.model, messages,
            temperature=self.temperature, max_tokens=max_tokens,
            seed=self.seed,
            max_retries=self.max_retries,
        )

    def collision_scan(
        self,
        retrieved_context: str,
        chunk_text: str,
    ) -> str:
        """Analyze relationship between current chunk and retrieved prior dialogue."""
        msgs = _user_only_messages(
            COLLISION_SCAN_USER.format(
                retrieved_context=retrieved_context,
                chunk_text=chunk_text,
            ),
        )
        raw = self._generate(msgs, max_tokens=COLLISION_MAX_TOKENS)
        obj = _json_or_fallback(
            raw,
            "findings",
            [{"type": "none", "target_id": "", "summary": strip_think(raw).strip()}],
        )
        obj = _limit_collision_findings(obj)
        return _json_dumps(obj)

    def hypothetical_futures(
        self,
        retrieved_context: str,
        chunk_text: str,
        linked_mcqs: list[dict] | None = None,
    ) -> str:
        """Predict future user queries and answers; append linked curriculum MCQs."""
        linked_items = _format_linked_mcq_items(linked_mcqs)
        oneshot_example = _build_futures_oneshot_json(linked_mcqs)
        msgs = _user_only_messages(
            HYPOTHETICAL_FUTURES_USER.format(
                chunk_text=chunk_text,
                oneshot_example=oneshot_example,
            ),
        )
        raw = self._generate(msgs, max_tokens=FUTURES_MAX_TOKENS)
        obj = _json_or_fallback(raw, "items", [])
        items = obj.get("items")[:4] if isinstance(obj.get("items"), list) else []
        obj["items"] = items + linked_items
        return _json_dumps(obj)

    def extraction_verify(
        self,
        retrieved_context: str,
        chunk_text: str,
        collision_xml: str,
        hypothetical_xml: str,
        student_ops: str = "",
    ) -> str:
        student_block = (
            student_ops.strip()
            if student_ops.strip()
            else "(empty draft)"
        )
        if self.empty_collision:
            collision_text = ""
        else:
            collision_text = _format_collision_for_extraction_verify(collision_xml)
        if self.empty_futures:
            hypothetical_text = ""
        else:
            hypothetical_text = _format_hypothetical_for_extraction_verify(hypothetical_xml)
        msgs = _user_only_messages(
            EXTRACTION_VERIFY_USER.format(
                retrieved_context=retrieved_context,
                chunk_text=chunk_text,
                collision_xml=collision_text,
                hypothetical_xml=hypothetical_text,
                student_ops_block=student_block,
            ),
        )
        raw = self._generate(msgs, max_tokens=EXTRACTION_VERIFY_MAX_TOKENS)
        obj = _json_or_fallback(
            raw,
            "required_fixes",
            [strip_think(raw).strip()] if strip_think(raw).strip() else [],
        )
        return _json_dumps(obj)

    def predict(
        self,
        retrieved_context: str,
        chunk_text: str,
        student_response: str = "",
        linked_mcqs: list[dict] | None = None,
    ) -> dict:
        """Full harness pipeline; returns harness trace dict."""
        student_ops = _extract_memory_operations_text(student_response)

        # Step 1: collision_scan and hypothetical_futures run in parallel.
        # An emptied branch is not generated; verify receives "".
        with ThreadPoolExecutor(max_workers=2) as executor:
            if self.empty_collision:
                collision_future = None
            else:
                collision_future = executor.submit(
                    self.collision_scan,
                    retrieved_context,
                    chunk_text,
                )
            if self.empty_futures:
                futures_future = None
            else:
                futures_future = executor.submit(
                    self.hypothetical_futures,
                    retrieved_context,
                    chunk_text,
                    linked_mcqs,
                )
            collision = "" if collision_future is None else collision_future.result()
            futures = "" if futures_future is None else futures_future.result()

        # Step 2: Verify student draft against chunk + collision + futures
        verify = self.extraction_verify(
            retrieved_context,
            chunk_text,
            collision,
            futures,
            student_ops,
        )

        harness_xml = assemble_teacher_harness(
            student_ops,
            verify,
        )

        trace = {
            "collision_scan": {"json": collision, "xml": collision},
            "hypothetical_futures": {"json": futures, "xml": futures},
            "extraction_verify": {"json": verify, "xml": verify},
            "draft_memory_operations": student_ops,
            "harness": {"json": harness_xml, "xml": harness_xml},
        }

        return {
            "final_response": student_response or student_ops,
            "mode": "memory_harness",
            "trace": trace,
            "harness_xml": harness_xml,
        }
