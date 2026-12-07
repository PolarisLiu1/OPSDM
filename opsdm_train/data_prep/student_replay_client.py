"""External vLLM client for online student memory-prefix replay during OPSDM training."""

from __future__ import annotations

import logging

from openai import OpenAI

from harnesses._api import call_api, strip_think, vllm_extra_body

logger = logging.getLogger(__name__)


class StudentMemoryReplayClient:
    """OpenAI-compatible client for student memory_operations during online replay.

    Mirrors ``TeacherMemoryClient`` but is used only for the student rollout prompt
    (no harness stages). Intended for a dedicated vLLM server that serves the
    latest exported student checkpoint, decoupled from the colocated training vLLM.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key: str = "EMPTY",
        temperature: float = 0.0,
        max_tokens: int = 1024,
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


def resolve_replay_model_id(client: OpenAI, model: str) -> str:
    """Use registered model id when ``model`` path/name is not served."""
    try:
        registered = [m.id for m in client.models.list().data]
        if registered and model not in registered:
            logger.warning(
                "Replay model %r not in vLLM registry %s; using %s",
                model, registered[:5], registered[0],
            )
            return registered[0]
    except Exception as exc:
        logger.warning("Could not list replay vLLM models: %s", exc)
    return model
