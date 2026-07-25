from __future__ import annotations

import contextvars
import json
import os
import sys
from dataclasses import dataclass
from typing import Any

from gated_semantic_cache.models.cache_entry import SemanticCacheEntry
from gated_semantic_cache.models.context import DEFAULT_MAX_PRIOR_USER_QUERIES, RequestContext
from gated_semantic_cache.serving.neighbor_judge import NeighborJudge, set_neighbor_judge_observation


DEFAULT_JUDGE_MODEL = "gpt-5-mini"
DEFAULT_LOCAL_JUDGE_MODEL = "llama3.1:8b"
_judge_candidate_similarity: contextvars.ContextVar[float | None] = contextvars.ContextVar(
    "judge_candidate_similarity",
    default=None,
)
DEFAULT_JUDGE_TIMEOUT_SECONDS = 5.0
DEFAULT_JUDGE_REASONING_EFFORT = "low"
# The judge returns only ``{"reuse": bool, "reason": str}``; 128 tokens leaves
# enough room for low-effort reasoning while keeping a gray-zone call bounded.
DEFAULT_JUDGE_MAX_OUTPUT_TOKENS = 128
DEFAULT_JUDGE_CHAT_MAX_TOKENS = 128
DEFAULT_JUDGE_ANSWER_PREVIEW_CHARS = 200
_JUDGE_SYSTEM_PROMPT = (
    "You are a strict semantic cache verifier. Return only compact JSON with keys reuse (bool) and reason (string). "
    "Allow reuse when the new and cached queries request the same answer for the same subject, scope, and answer type. "
    "This includes informational paraphrases, list or recommendation requests, and how-to requests with equivalent intent "
    "(e.g. 'best programming books' vs 'some top books for programming', or 'how do I deploy X' vs 'steps to deploy X'). "
    "Reject reuse when intent or answer type changes, or when any answer-critical entity, target, destination, provider, "
    "product, version, identifier, number, unit, timeframe, polarity, or scope differs. "
    "Different surface wording alone is not a reason to reject if the cached answer would still directly answer the new query. "
    "When uncertain about a safety-critical mismatch, reject reuse."
)
_LOCAL_JUDGE_SYSTEM_PROMPT = (
    "You decide whether a cached answer can safely answer a new query. "
    "Return only JSON: {\"reuse\": bool, \"reason\": string}. "
    "Default reuse=true when both queries ask the same informational, how-to, or FAQ question about the same topic. "
    "Safe paraphrases include 'how does one X' vs 'how to X', 'what is Y' vs 'explain Y', "
    "'what does X stand for' vs 'what is X', and 'steps to Z' vs 'how do I Z'. "
    "Only set reuse=false for concrete mismatches: different identifiers, entities, versions, numbers, negation flip, "
    "different action (cancel vs create), freshness/timeframe change, or provider/product swap. "
    "Product specs with the same waist/length/size/color numbers are the same request even when phrasing differs "
    "(e.g. 'waist 32' vs 'waist is 32', 'buy' vs 'purchase'). "
    "Wording differences alone never justify reuse=false."
)
_LOCAL_JUDGE_FEWSHOT = (
    "Examples:\n"
    'Cached: "how does one configure SSL for MariaDB" | New: "how to configure SSL for MariaDB" '
    '-> {"reuse": true, "reason": "how_to_paraphrase"}\n'
    'Cached: "how does one tune replication performance" | New: "how to tune replication performance" '
    '-> {"reuse": true, "reason": "how_to_paraphrase"}\n'
    'Cached: "dispute details for case #D-7781" | New: "dispute details for case #D-7782" '
    '-> {"reuse": false, "reason": "identifier_mismatch"}\n'
    'Cached: "fees are waived for premium accounts" | New: "fees are not waived for premium accounts" '
    '-> {"reuse": false, "reason": "negation_flip"}\n'
    'Cached: "buy pant - waist 32, length 32 and color is brown" | New: "purchase pant - waist is 32, length is 32 and color must be brown" '
    '-> {"reuse": true, "reason": "same_product_spec_paraphrase"}\n'
    'Cached: "what does FIFA stand for?" | New: "what is FIFA" '
    '-> {"reuse": true, "reason": "definition_paraphrase"}\n\n'
)


@dataclass(frozen=True, slots=True)
class JudgeModelResponse:
    content: str
    status: str | None = None


def _env_truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _env_falsy(name: str, *, default: str) -> bool:
    return os.environ.get(name, default).strip().lower() in {"0", "false", "no", "off"}


def neighbor_judge_enabled_from_env() -> bool:
    """Return whether CLI serving should attach the bounded neighbor judge.

    An explicit ``NEIGHBOR_JUDGE_ENABLED`` value always wins. Otherwise a
    configured cloud key or OpenAI-compatible endpoint enables the judge
    automatically, which keeps the safe default friction-free for first runs.
    """

    explicit = os.environ.get("NEIGHBOR_JUDGE_ENABLED", "").strip()
    if explicit:
        return _env_truthy("NEIGHBOR_JUDGE_ENABLED")
    return bool(
        os.environ.get("SEMANTIC_CACHE_JUDGE_BASE_URL", "").strip()
        or os.environ.get("OPENAI_API_KEY", "").strip()
    )


def _judge_timeout_seconds() -> float:
    return float(os.environ.get("SEMANTIC_CACHE_JUDGE_TIMEOUT_SECONDS", str(DEFAULT_JUDGE_TIMEOUT_SECONDS)))


def set_judge_candidate_similarity(similarity: float | None) -> contextvars.Token[float | None]:
    return _judge_candidate_similarity.set(similarity)


def reset_judge_candidate_similarity(token: contextvars.Token[float | None]) -> None:
    _judge_candidate_similarity.reset(token)


def _resolve_judge_model(*, local: bool) -> str:
    explicit = os.environ.get("SEMANTIC_CACHE_JUDGE_MODEL", "").strip()
    if explicit:
        return explicit
    return DEFAULT_LOCAL_JUDGE_MODEL if local else DEFAULT_JUDGE_MODEL


def make_default_llm_neighbor_judge() -> NeighborJudge | None:
    """Build the default LLM judge from env (OpenAI cloud or local OpenAI-compatible server)."""
    base_url = os.environ.get("SEMANTIC_CACHE_JUDGE_BASE_URL", "").strip() or None
    if base_url:
        return make_openai_neighbor_judge(
            api_key=os.environ.get("SEMANTIC_CACHE_JUDGE_API_KEY", "ollama"),
            model=_resolve_judge_model(local=True),
            timeout_seconds=_judge_timeout_seconds(),
            base_url=base_url,
        )
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return None
    return make_openai_neighbor_judge(
        api_key=api_key,
        model=_resolve_judge_model(local=False),
        timeout_seconds=_judge_timeout_seconds(),
    )


def default_llm_neighbor_judge_from_env() -> NeighborJudge | None:
    """Build the default LLM judge for library/API auto-wiring.

    Set ``SEMANTIC_CACHE_DEFAULT_JUDGE=0`` to opt out. If no OpenAI API key is configured,
    return ``None`` and let the API's fail-closed policy handle it.
    """

    if _env_falsy("SEMANTIC_CACHE_DEFAULT_JUDGE", default="1"):
        return None
    return make_default_llm_neighbor_judge()


def neighbor_judge_from_env(*, strict: bool = False) -> NeighborJudge | None:
    """Build the CLI judge from a configured backend unless explicitly disabled.

    ``NEIGHBOR_JUDGE_ENABLED=0`` disables it. If the flag is unset, a cloud API
    key or OpenAI-compatible endpoint enables it automatically.
    """

    if not neighbor_judge_enabled_from_env():
        return None
    judge = make_default_llm_neighbor_judge()
    if judge is not None:
        return judge
    if strict:
        raise RuntimeError(
            "NEIGHBOR_JUDGE_ENABLED is set but no judge backend is configured. "
            "Set OPENAI_API_KEY for cloud, or SEMANTIC_CACHE_JUDGE_BASE_URL for a local "
            "OpenAI-compatible server (Ollama, vLLM, llama.cpp, etc.)."
        )
    return None


def make_openai_neighbor_judge(
    *,
    api_key: str | None = None,
    model: str = DEFAULT_JUDGE_MODEL,
    timeout_seconds: float = DEFAULT_JUDGE_TIMEOUT_SECONDS,
    base_url: str | None = None,
) -> NeighborJudge:
    """Create a bounded yes/no verifier using OpenAI or an OpenAI-compatible chat API."""

    key = (
        api_key
        or os.environ.get("SEMANTIC_CACHE_JUDGE_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or ("ollama" if base_url else None)
    )
    if not key:
        raise RuntimeError("Judge requires OPENAI_API_KEY, SEMANTIC_CACHE_JUDGE_API_KEY, or api_key=.")

    from openai import OpenAI

    client_kwargs: dict[str, Any] = {"api_key": key, "timeout": timeout_seconds}
    if base_url:
        client_kwargs["base_url"] = base_url
    client = OpenAI(**client_kwargs)
    reasoning_effort = os.environ.get("SEMANTIC_CACHE_JUDGE_REASONING_EFFORT", DEFAULT_JUDGE_REASONING_EFFORT)
    local_judge = bool(base_url)
    system_prompt = _LOCAL_JUDGE_SYSTEM_PROMPT if local_judge else _JUDGE_SYSTEM_PROMPT

    def judge(query: str, entry: SemanticCacheEntry, context: RequestContext) -> str | None:
        prompt = _judge_prompt(query=query, entry=entry, context=context, local=local_judge)
        try:
            model_response = invoke_judge_model_resilient(
                client,
                model=model,
                system_prompt=system_prompt,
                user_prompt=prompt,
                reasoning_effort=reasoning_effort,
                prefer_responses_api=True,
            )
        except Exception:
            _record_judge_observation(content="", decision={"reuse": False, "reason": "neighbor_judge_error"}, status="error")
            return "neighbor_judge_error"

        decision = _parse_decision(model_response.content)
        _record_judge_observation(
            content=model_response.content,
            decision=decision,
            status=model_response.status,
        )
        if decision.get("reuse") is True:
            return None
        reason = str(decision.get("reason") or "neighbor_judge_rejected").strip()
        return _machine_reason(reason)

    return judge


def _invoke_judge_model(
    client: Any,
    *,
    model: str,
    system_prompt: str,
    user_prompt: str,
    reasoning_effort: str,
    use_responses_api: bool | None = None,
) -> JudgeModelResponse:
    """Call the judge model. GPT-5 family uses Responses API + structured JSON output."""

    max_output_tokens = int(
        os.environ.get("SEMANTIC_CACHE_JUDGE_MAX_OUTPUT_TOKENS", str(DEFAULT_JUDGE_MAX_OUTPUT_TOKENS))
    )
    responses_api = _use_responses_api(model) if use_responses_api is None else use_responses_api

    if responses_api:
        response = client.responses.create(
            model=model,
            reasoning={"effort": reasoning_effort},
            input=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            text={"format": {"type": "json_object"}},
            max_output_tokens=max_output_tokens,
        )
        status = getattr(response, "status", None)
        content = str(getattr(response, "output_text", "") or "")
        if status == "incomplete" and not content.strip():
            return JudgeModelResponse(content="", status=str(status))
        return JudgeModelResponse(content=content, status=str(status) if status is not None else None)

    chat_max_tokens = int(
        os.environ.get("SEMANTIC_CACHE_JUDGE_CHAT_MAX_TOKENS", str(DEFAULT_JUDGE_CHAT_MAX_TOKENS))
    )
    chat_kwargs: dict[str, Any] = {
        "model": model,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    if model.startswith("gpt-5"):
        chat_kwargs["max_completion_tokens"] = chat_max_tokens
    else:
        chat_kwargs["max_tokens"] = chat_max_tokens
        chat_kwargs["temperature"] = 0
    response = client.chat.completions.create(**chat_kwargs)
    content = response.choices[0].message.content or ""
    return JudgeModelResponse(content=content, status="completed")


def _decision_is_valid(decision: dict[str, Any]) -> bool:
    return "reuse" in decision and decision.get("reason") != "neighbor_judge_invalid_response"


def invoke_judge_model_resilient(
    client: Any,
    *,
    model: str,
    system_prompt: str,
    user_prompt: str,
    reasoning_effort: str,
    prefer_responses_api: bool = True,
    max_attempts: int = 2,
) -> JudgeModelResponse:
    """Invoke judge/labeler models with chat-API fallback and retries on empty/invalid JSON."""
    modes: list[bool] = []
    if prefer_responses_api and _use_responses_api(model):
        modes.extend([True, False])
    else:
        modes.append(False)

    last_response = JudgeModelResponse(content="", status="error")
    for use_responses in modes:
        for _ in range(max(1, max_attempts)):
            last_response = _invoke_judge_model(
                client,
                model=model,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                reasoning_effort=reasoning_effort,
                use_responses_api=use_responses,
            )
            decision = _parse_decision(last_response.content)
            if _decision_is_valid(decision):
                return last_response
            if not last_response.content.strip() and use_responses:
                break
    return last_response


def _use_responses_api(model: str) -> bool:
    if os.environ.get("SEMANTIC_CACHE_JUDGE_BASE_URL", "").strip():
        return False
    override = os.environ.get("SEMANTIC_CACHE_JUDGE_USE_RESPONSES_API", "").strip().lower()
    if override in {"0", "false", "no", "off"}:
        return False
    if override in {"1", "true", "yes", "on"}:
        return True
    return model.startswith("gpt-5")


def _judge_answer_preview_chars() -> int:
    return int(
        os.environ.get(
            "SEMANTIC_CACHE_JUDGE_ANSWER_PREVIEW_CHARS",
            str(DEFAULT_JUDGE_ANSWER_PREVIEW_CHARS),
        )
    )


def _judge_prompt(*, query: str, entry: SemanticCacheEntry, context: RequestContext, local: bool = False) -> str:
    payload = entry.response_payload
    answer = payload.get("answer", payload)
    preview = str(answer)[: _judge_answer_preview_chars()]
    parts = [_prior_queries_block(context)]
    if local:
        parts.append(_LOCAL_JUDGE_FEWSHOT)
    similarity = _judge_candidate_similarity.get()
    if similarity is not None:
        parts.append(f"Embedding cosine similarity: {similarity:.3f}\n")
    parts.extend(
        [
            f"New: {query}\n",
            f"Cached: {entry.query_text_original}\n",
            f"Answer preview: {preview}\n",
        ]
    )
    if local:
        parts.append(
            "If both queries seek the same how-to or FAQ answer on the same topic, reuse=true unless a "
            "concrete mismatch is present.\n"
        )
    else:
        parts.extend(
            [
                "Allow reuse for same-subject paraphrases (lists/recommendations, how-to variants, FAQ rewordings) "
                "when the preview still fits.\n",
                "Reject reuse if intent, answer type, entities, numbers, provider/product/version, "
                "polarity, scope, or timeframe differ, or if the preview would not answer the new query.\n",
            ]
        )
    parts.append('JSON only: {"reuse": true|false, "reason": "short_code"}')
    return "".join(parts)


def _prior_queries_block(context: RequestContext) -> str:
    prior = context.prior_user_queries[-DEFAULT_MAX_PRIOR_USER_QUERIES:]
    if not prior:
        return ""
    lines = "\n".join(f"- {item}" for item in prior)
    return f"Earlier user queries in this thread (oldest first):\n{lines}\n\n"


def _extract_json_object(text: str) -> dict[str, Any] | None:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.startswith("json"):
            cleaned = cleaned[4:].strip()
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start >= 0 and end > start:
        try:
            parsed = json.loads(cleaned[start : end + 1])
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None
    return None


def _parse_decision(content: str) -> dict[str, Any]:
    parsed = _extract_json_object(content)
    if parsed is None:
        return {"reuse": False, "reason": "neighbor_judge_invalid_response"}
    return parsed


def _machine_reason(reason: str) -> str:
    cleaned = "".join(ch.lower() if ch.isalnum() else "_" for ch in reason)
    cleaned = "_".join(part for part in cleaned.split("_") if part)
    return cleaned[:80] or "neighbor_judge_rejected"


def _judge_debug_enabled() -> bool:
    return os.environ.get("SEMANTIC_CACHE_JUDGE_DEBUG", "").strip().lower() in {"1", "true", "yes", "on"}


def _record_judge_observation(*, content: str, decision: dict[str, Any], status: str | None) -> None:
    observation = {"raw": content, "decision": decision, "status": status}
    set_neighbor_judge_observation(observation)
    invalid = decision.get("reason") == "neighbor_judge_invalid_response"
    if _judge_debug_enabled() or invalid or status == "incomplete":
        print(
            f"[neighbor_judge] status={status!r} raw={content!r} parsed={json.dumps(decision, sort_keys=True)}",
            file=sys.stderr,
            flush=True,
        )
