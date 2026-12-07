"""Shared vLLM chat-completion helpers used by every task harness.

All harnesses talk to a *colocated* vLLM server (the same one that serves the
on-policy student rollout during OPSDM training).  The HTTP path is therefore
local-only and fast; the helpers here just wrap retry / context-overflow logic
so that individual harnesses do not have to reinvent it.
"""

from __future__ import annotations

import logging
import re
import time

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT: int = 300
DEFAULT_MAX_RETRIES: int = 3
DEFAULT_TEMPERATURE: float = 0.0
DEFAULT_MAX_TOKENS: int = 8192   # Qwen3 thinking traces are long, give a bit of room


def call_api(
    client,
    model: str,
    messages: list[dict],
    *,
    temperature: float = DEFAULT_TEMPERATURE,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    timeout: int = DEFAULT_TIMEOUT,
    max_retries: int = DEFAULT_MAX_RETRIES,
    enable_thinking: bool | None = None,
    seed: int | None = None,
    **extra_kwargs,
) -> str:
    """Call ``client.chat.completions.create`` with retries.

    Special-case: when vLLM rejects with HTTP 400 + ``input_tokens`` (request
    exceeds ``max_model_len``), halve ``max_tokens`` and try again immediately.
    Returns the decoded text or ``""`` on persistent failure.

    ``seed`` is forwarded to vLLM's OpenAI-compatible API when not ``None``.
    """
    if enable_thinking is not None:
        extra_kwargs = merge_vllm_extra_body(extra_kwargs, enable_thinking, model=model)
    if seed is not None and "seed" not in extra_kwargs:
        extra_kwargs = {**extra_kwargs, "seed": int(seed)}

    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.0 if temperature is None else float(temperature),
                max_tokens=max_tokens,
                **extra_kwargs,
            )
            return resp.choices[0].message.content.strip()
        except Exception as exc:
            err_str = str(exc)
            if "input_tokens" in err_str and "400" in err_str and max_tokens > 512:
                new_max = max(512, max_tokens // 2)
                logger.warning(
                    "Context length exceeded (max_tokens=%d → %d); retrying",
                    max_tokens, new_max,
                )
                max_tokens = new_max
                continue
            logger.warning("API attempt %d/%d failed: %s", attempt + 1, max_retries, exc)
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
            else:
                logger.error("API call failed after %d retries", max_retries)
                return ""
    return ""


_THINK_RES = [
    re.compile(r"<think>.*?</think>\s*", re.S | re.I),
    # Truncated thinking (hit max_tokens before </think>)
    re.compile(r"<think>.*\Z", re.S | re.I),
]


def strip_think(text: str) -> str:
    """Remove Qwen3 / R1-style reasoning blocks; keep the answer tail only."""
    out = text or ""
    for pat in _THINK_RES:
        out = pat.sub("", out)
    return out.strip()


def supports_vllm_enable_thinking(model: str | None) -> bool:
    """Whether vLLM chat template for ``model`` accepts chat_template_kwargs.enable_thinking.

    Custom served names (``opsdm``, ``14b``, ``answer``, …) are treated as supporting,
    because this stack almost always serves Qwen3 under those aliases. Only known
    Qwen2 / Qwen2.5 instruct templates are excluded.
    """
    name = (model or "").lower()
    if not name:
        # Unknown / empty: still allow explicit disable via extra_body.
        return True
    # Qwen2 / Qwen2.5 instruct models do not expose enable_thinking in their template.
    # Match qwen2 but not qwen3 (e.g. "qwen2.5-7b-instruct").
    if re.search(r"qwen2(?!\.?3)", name):
        return False
    return True


def vllm_extra_body(
    enable_thinking: bool = True,
    *,
    model: str | None = None,
) -> dict | None:
    """OpenAI-compatible extra_body for vLLM Qwen3 chat template (weak vs full reasoning).

    Returns None to omit extra_body (vLLM server default):
      - enable_thinking=True (let server/template default apply)
      - models that do not support enable_thinking (e.g. Qwen2.5-Instruct)

    Only when explicitly disabling thinking do we pass
    ``{"chat_template_kwargs": {"enable_thinking": False}}``.
    """
    if model is not None and not supports_vllm_enable_thinking(model):
        return None
    if enable_thinking:
        return None
    return {"chat_template_kwargs": {"enable_thinking": False}}


def merge_vllm_extra_body(
    kwargs: dict,
    enable_thinking: bool,
    *,
    model: str | None = None,
) -> dict:
    """Attach vLLM extra_body to OpenAI client kwargs when applicable."""
    body = vllm_extra_body(enable_thinking, model=model)
    if body:
        return {**kwargs, "extra_body": body}
    return kwargs


def strip_similarity(examples: list[dict]) -> list[dict]:
    """Cast similarity scores to plain ``float`` so result dicts are JSON-safe."""
    return [{**ex, "similarity": float(ex.get("similarity", 0.0))} for ex in examples]
