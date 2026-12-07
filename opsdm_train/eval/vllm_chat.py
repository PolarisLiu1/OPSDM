from __future__ import annotations

from openai import OpenAI


def chat_user_only(
    *,
    base_url: str,
    api_key: str,
    model: str,
    user_text: str,
    max_tokens: int,
    temperature: float = 0.0,
    enable_thinking: bool = False,
    seed: int | None = 42,
) -> str:
    from harnesses._api import merge_vllm_extra_body, strip_think

    client = OpenAI(api_key=api_key or "EMPTY", base_url=base_url.rstrip("/"))
    kwargs: dict = {}
    kwargs = merge_vllm_extra_body(kwargs, enable_thinking, model=model)
    if seed is not None:
        kwargs["seed"] = int(seed)
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": user_text}],
        max_tokens=max_tokens,
        temperature=0.0 if temperature is None else float(temperature),
        **kwargs,
    )
    text = (resp.choices[0].message.content or "").strip()
    # Always strip thinking traces regardless of enable_thinking flag
    # enable_thinking controls vLLM chat template (whether to elicit thinking),
    # but we always want to extract just the final answer for downstream use.
    text = strip_think(text)
    return text
