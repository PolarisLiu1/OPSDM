"""Chunk-level memory generation for OPSDM eval (student vs teacher paths)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from openai import OpenAI

from eval.vllm_chat import chat_user_only
from harnesses.memory.config import HARNESS_TEMPERATURE
from harnesses.memory.harness import (
    MemoryHarness,
    assemble_teacher_harness_data_prepare,
    build_teacher_user_content,
    build_teacher_user_content_data_prepare,
)

MemMode = Literal["student", "teacher", "teacher_full_harness", "teacher_data_prep"]


@dataclass
class MemWriterConfig:
    """LLM endpoints and decoding knobs for chunk memory generation."""

    mode: MemMode = "student"
    # Student / default memorization server (--llm-*).
    mem_base_url: str = ""
    mem_api_key: str = "EMPTY"
    mem_model: str = ""
    # Student draft for full harness (defaults to mem_*).
    draft_base_url: str = ""
    draft_api_key: str = "EMPTY"
    draft_model: str = ""
    # Harness API server (defaults to draft_*).
    harness_base_url: str = ""
    harness_api_key: str = "EMPTY"
    harness_model: str = ""
    harness_temperature: float = HARNESS_TEMPERATURE
    # Teacher memorization server for teacher* modes (defaults to mem_*).
    teacher_base_url: str = ""
    teacher_api_key: str = "EMPTY"
    teacher_model: str = ""
    max_mem_tokens: int = 1024
    temperature: float = 0.0
    seed: int | None = 42
    student_enable_thinking: bool = False
    teacher_enable_thinking: bool = True


@dataclass
class ChunkMemoryResult:
    """Model response applied to the memory bank plus debug metadata."""

    response: str
    mem_mode: str
    mem_llm_model: str = ""
    draft_llm_model: str = ""
    harness_llm_model: str = ""
    student_draft: str = ""
    harness_xml_excerpt: str = ""
    extra: dict = field(default_factory=dict)


def _openai_client(base_url: str, api_key: str) -> OpenAI:
    return OpenAI(api_key=api_key or "EMPTY", base_url=base_url.rstrip("/"))


def resolve_writer_endpoints(cfg: MemWriterConfig) -> MemWriterConfig:
    """Fill draft/harness/teacher defaults from mem_* when unset."""
    draft_url = cfg.draft_base_url.strip() or cfg.mem_base_url
    draft_model = cfg.draft_model.strip() or cfg.mem_model
    draft_key = cfg.draft_api_key.strip() or cfg.mem_api_key

    harness_url = cfg.harness_base_url.strip() or draft_url
    harness_model = cfg.harness_model.strip() or draft_model
    harness_key = cfg.harness_api_key.strip() or draft_key

    teacher_url = cfg.teacher_base_url.strip() or cfg.mem_base_url
    teacher_model = cfg.teacher_model.strip() or cfg.mem_model
    teacher_key = cfg.teacher_api_key.strip() or cfg.mem_api_key

    return MemWriterConfig(
        mode=cfg.mode,
        mem_base_url=cfg.mem_base_url,
        mem_api_key=cfg.mem_api_key,
        mem_model=cfg.mem_model,
        draft_base_url=draft_url,
        draft_api_key=draft_key,
        draft_model=draft_model,
        harness_base_url=harness_url,
        harness_api_key=harness_key,
        harness_model=harness_model,
        harness_temperature=cfg.harness_temperature,
        teacher_base_url=teacher_url,
        teacher_api_key=teacher_key,
        teacher_model=teacher_model,
        max_mem_tokens=cfg.max_mem_tokens,
        temperature=cfg.temperature,
        seed=cfg.seed,
        student_enable_thinking=cfg.student_enable_thinking,
        teacher_enable_thinking=cfg.teacher_enable_thinking,
    )


def _chat(
    cfg: MemWriterConfig,
    *,
    base_url: str,
    api_key: str,
    model: str,
    user_text: str,
    enable_thinking: bool,
) -> str:
    return chat_user_only(
        base_url=base_url,
        api_key=api_key,
        model=model,
        user_text=user_text,
        max_tokens=cfg.max_mem_tokens,
        temperature=cfg.temperature,
        enable_thinking=enable_thinking,
        seed=cfg.seed,
    )


def generate_chunk_memory(
    user_prompt: str,
    *,
    retrieved_context: str,
    chunk_text: str,
    writer: MemWriterConfig,
    linked_mcqs: list[dict] | None = None,
) -> ChunkMemoryResult:
    """Generate chunk memory_operations JSON to apply to the eval memory bank.

    Modes
    -----
    student:
        Student prompt only (default eval path).
    teacher:
        Student prompt, but served by the teacher model (no harness).
    teacher_data_prep:
        Data-prep harness (collision + futures) + teacher prompt; matches parquet labeling.
    teacher_full_harness:
        Student draft → full harness (collision ∥ futures → extraction_verify) → teacher
        prompt; matches online training KL teacher context.
    """
    cfg = resolve_writer_endpoints(writer)
    mode = str(cfg.mode).strip().lower()

    if mode == "student":
        raw = _chat(
            cfg,
            base_url=cfg.mem_base_url,
            api_key=cfg.mem_api_key,
            model=cfg.mem_model,
            user_text=user_prompt,
            enable_thinking=cfg.student_enable_thinking,
        )
        return ChunkMemoryResult(
            response=raw,
            mem_mode=mode,
            mem_llm_model=cfg.mem_model,
        )

    if mode == "teacher":
        raw = _chat(
            cfg,
            base_url=cfg.teacher_base_url,
            api_key=cfg.teacher_api_key,
            model=cfg.teacher_model,
            user_text=user_prompt,
            enable_thinking=cfg.teacher_enable_thinking,
        )
        return ChunkMemoryResult(
            response=raw,
            mem_mode=mode,
            mem_llm_model=cfg.teacher_model,
        )

    harness_client = _openai_client(cfg.harness_base_url, cfg.harness_api_key)
    harness = MemoryHarness(
        client=harness_client,
        model=cfg.harness_model,
        temperature=cfg.harness_temperature,
        enable_thinking=cfg.teacher_enable_thinking,
        seed=cfg.seed,
    )

    if mode == "teacher_data_prep":
        collision = harness.collision_scan(retrieved_context, chunk_text)
        futures = harness.hypothetical_futures(
            retrieved_context,
            chunk_text,
            linked_mcqs=linked_mcqs,
        )
        harness_xml = assemble_teacher_harness_data_prepare(collision, futures)
        teacher_prompt = build_teacher_user_content_data_prepare(user_prompt, harness_xml)
        raw = _chat(
            cfg,
            base_url=cfg.teacher_base_url,
            api_key=cfg.teacher_api_key,
            model=cfg.teacher_model,
            user_text=teacher_prompt,
            enable_thinking=cfg.teacher_enable_thinking,
        )
        return ChunkMemoryResult(
            response=raw,
            mem_mode=mode,
            mem_llm_model=cfg.teacher_model,
            harness_llm_model=cfg.harness_model,
            harness_xml_excerpt=harness_xml[:2000],
        )

    if mode == "teacher_full_harness":
        student_draft = _chat(
            cfg,
            base_url=cfg.draft_base_url,
            api_key=cfg.draft_api_key,
            model=cfg.draft_model,
            user_text=user_prompt,
            enable_thinking=cfg.student_enable_thinking,
        )
        harness_out = harness.predict(
            retrieved_context=retrieved_context,
            chunk_text=chunk_text,
            student_response=student_draft,
            linked_mcqs=linked_mcqs,
        )
        harness_xml = harness_out.get("harness_xml") or ""
        if not harness_xml and harness_out.get("trace"):
            harness_xml = (harness_out["trace"].get("harness") or {}).get("xml", "")

        teacher_prompt = build_teacher_user_content(user_prompt, harness_xml)
        raw = _chat(
            cfg,
            base_url=cfg.teacher_base_url,
            api_key=cfg.teacher_api_key,
            model=cfg.teacher_model,
            user_text=teacher_prompt,
            enable_thinking=cfg.teacher_enable_thinking,
        )
        return ChunkMemoryResult(
            response=raw,
            mem_mode=mode,
            mem_llm_model=cfg.teacher_model,
            draft_llm_model=cfg.draft_model,
            harness_llm_model=cfg.harness_model,
            student_draft=student_draft[:2000],
            harness_xml_excerpt=harness_xml[:2000],
        )

    raise ValueError(
        f"Unknown mem_mode={mode!r}; expected student, teacher, teacher_data_prep, "
        "or teacher_full_harness"
    )
