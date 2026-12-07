"""Strong teacher LLM (e.g. Qwen3-32B on vLLM) for sequential memory labeling in data prep."""

from __future__ import annotations

import logging
from typing import Optional

from openai import OpenAI

from harnesses._api import strip_think, vllm_extra_body

logger = logging.getLogger(__name__)


class TeacherMemoryClient:
    """OpenAI-compatible client for chunk-level teacher memory_operations."""

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key: str = "EMPTY",
        temperature: float = 0.1,
        max_tokens: int = 2048,
        enable_thinking: bool = False,
        timeout: int = 600,
    ):
        self.client = OpenAI(api_key=api_key or "EMPTY", base_url=base_url.rstrip("/"))
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.enable_thinking = enable_thinking
        self.timeout = timeout

    def generate_memory_operations(self, user_prompt: str) -> str:
        from harnesses._api import call_api

        messages = [{"role": "user", "content": user_prompt}]
        raw = call_api(
            self.client,
            self.model,
            messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            timeout=self.timeout,
            enable_thinking=self.enable_thinking,
        )
        if not self.enable_thinking:
            raw = strip_think(raw)
        return raw

    def generate_memory_operations_with_data_prep_harness(
        self,
        user_prompt: str,
        *,
        retrieved_context: str,
        chunk_text: str,
        linked_mcqs: list[dict] | None = None,
    ) -> tuple[str, str]:
        """Generate teacher label using collision + futures privileged analysis.

        Data prep has no on-policy student draft, so it deliberately omits the
        extraction_verify stage used during online training.
        """
        from harnesses.memory.harness import (
            MemoryHarness,
            assemble_teacher_harness_data_prepare,
            build_teacher_user_content_data_prepare,
        )

        harness = MemoryHarness(
            client=self.client,
            model=self.model,
            temperature=self.temperature,
            enable_thinking=self.enable_thinking,
        )
        collision = harness.collision_scan(
            retrieved_context, chunk_text,
        )
        futures = harness.hypothetical_futures(
            retrieved_context,
            chunk_text,
            linked_mcqs=linked_mcqs,
        )
        harness_xml = assemble_teacher_harness_data_prepare(collision, futures)
        teacher_prompt = build_teacher_user_content_data_prepare(user_prompt, harness_xml)
        return self.generate_memory_operations(teacher_prompt), harness_xml


def resolve_teacher_model_id(client: OpenAI, model: str) -> str:
    """Use registered model id when ``model`` path/name is not served."""
    try:
        registered = [m.id for m in client.models.list().data]
        if registered and model not in registered:
            logger.warning(
                "Teacher model %r not in vLLM registry %s; using %s",
                model, registered[:5], registered[0],
            )
            return registered[0]
    except Exception as exc:
        logger.warning("Could not list vLLM models: %s", exc)
    return model
