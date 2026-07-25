"""Optional OpenAI-compatible live answerer for REPL / CLI demos."""

from __future__ import annotations

import os
from typing import Any, Callable

from gated_semantic_cache.models.context import RequestContext

DEFAULT_LIVE_MODEL = "gpt-4o-mini"
DEFAULT_LIVE_SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer the user's question concisely and factually in plain text."
)
DEFAULT_LIVE_MAX_TOKENS = 512
DEFAULT_LIVE_TIMEOUT_SECONDS = 60.0

LiveAnswerer = Callable[[str, RequestContext], dict[str, Any]]


def make_openai_live_answerer(
    *,
    api_key: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    system_prompt: str | None = None,
    max_tokens: int | None = None,
    timeout_seconds: float | None = None,
) -> LiveAnswerer:
    """Call a chat model on cache miss; stored payload becomes the judge's answer preview."""

    from openai import OpenAI

    resolved_base_url = base_url or os.environ.get("SEMANTIC_CACHE_LIVE_BASE_URL", "").strip() or None
    key = api_key or os.environ.get("SEMANTIC_CACHE_LIVE_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not key and resolved_base_url:
        # OpenAI-compatible local servers such as Ollama require a non-empty API key
        # parameter but do not validate it.
        key = "ollama"
    if not key:
        raise RuntimeError(
            "Live LLM answerer requires OPENAI_API_KEY or SEMANTIC_CACHE_LIVE_API_KEY (or pass api_key=)."
        )

    resolved_model = (model or os.environ.get("SEMANTIC_CACHE_LIVE_MODEL") or DEFAULT_LIVE_MODEL).strip()
    resolved_system = (
        system_prompt or os.environ.get("SEMANTIC_CACHE_LIVE_SYSTEM_PROMPT") or DEFAULT_LIVE_SYSTEM_PROMPT
    )
    resolved_max_tokens = max_tokens if max_tokens is not None else int(
        os.environ.get("SEMANTIC_CACHE_LIVE_MAX_TOKENS", str(DEFAULT_LIVE_MAX_TOKENS))
    )
    resolved_timeout = timeout_seconds if timeout_seconds is not None else float(
        os.environ.get("SEMANTIC_CACHE_LIVE_TIMEOUT_SECONDS", str(DEFAULT_LIVE_TIMEOUT_SECONDS))
    )

    client_kwargs: dict[str, Any] = {"api_key": key, "timeout": resolved_timeout}
    if resolved_base_url:
        client_kwargs["base_url"] = resolved_base_url
    client = OpenAI(**client_kwargs)

    def live_answer(query: str, _context: RequestContext) -> dict[str, Any]:
        try:
            response = client.chat.completions.create(
                model=resolved_model,
                temperature=0.2,
                max_tokens=resolved_max_tokens,
                messages=[
                    {"role": "system", "content": resolved_system},
                    {"role": "user", "content": query},
                ],
            )
        except Exception as exc:
            return {"answer": "", "success": False, "error": str(exc)}
        content = (response.choices[0].message.content or "").strip()
        if not content:
            return {"answer": "", "success": False, "error": "empty_model_response"}
        return {"answer": content, "success": True, "model": resolved_model}

    return live_answer


def live_answer_from_env(*, strict: bool = False) -> LiveAnswerer | None:
    """Build the live answerer when SEMANTIC_CACHE_LIVE_LLM=1 or CLI --live-llm is used."""
    flag = os.environ.get("SEMANTIC_CACHE_LIVE_LLM", "").strip().lower()
    if flag not in {"1", "true", "yes", "on"}:
        return None
    try:
        return make_openai_live_answerer()
    except RuntimeError:
        if strict:
            raise
        return None
