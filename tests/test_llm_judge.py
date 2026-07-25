from datetime import UTC, datetime

from gated_semantic_cache.models.cache_entry import SemanticCacheEntry
from gated_semantic_cache.models.context import RequestContext
from gated_semantic_cache.serving.llm_judge import (
    DEFAULT_JUDGE_ANSWER_PREVIEW_CHARS,
    DEFAULT_JUDGE_CHAT_MAX_TOKENS,
    DEFAULT_JUDGE_MAX_OUTPUT_TOKENS,
    DEFAULT_JUDGE_MODEL,
    DEFAULT_LOCAL_JUDGE_MODEL,
    _JUDGE_SYSTEM_PROMPT,
    _LOCAL_JUDGE_FEWSHOT,
    _LOCAL_JUDGE_SYSTEM_PROMPT,
    _judge_prompt,
    _parse_decision,
    make_default_llm_neighbor_judge,
    neighbor_judge_enabled_from_env,
    neighbor_judge_from_env,
    set_judge_candidate_similarity,
)


def test_llm_judge_default_model_is_gpt5_mini() -> None:
    assert DEFAULT_JUDGE_MODEL == "gpt-5-mini"
    assert DEFAULT_LOCAL_JUDGE_MODEL == "llama3.1:8b"


def test_local_judge_prompt_includes_fewshot_and_similarity() -> None:
    entry = _entry(
        "how does one tune replication performance",
        {"answer": "Replication tuning steps"},
    )
    token = set_judge_candidate_similarity(0.944)
    try:
        prompt = _judge_prompt(
            query="how to tune replication performance",
            entry=entry,
            context=RequestContext(),
            local=True,
        ).lower()
    finally:
        from gated_semantic_cache.serving.llm_judge import reset_judge_candidate_similarity

        reset_judge_candidate_similarity(token)

    assert "how does one tune replication performance" in prompt
    assert "how to tune replication performance" in prompt
    assert "how_to_paraphrase" in prompt
    assert "identifier_mismatch" in prompt
    assert "embedding cosine similarity: 0.944" in prompt
    assert "concrete mismatch" in prompt


def test_local_judge_system_prompt_defaults_to_reuse_for_how_to_paraphrases() -> None:
    prompt = _LOCAL_JUDGE_SYSTEM_PROMPT.lower()
    assert "default reuse=true" in prompt
    assert "how does one x" in prompt
    assert "how to x" in prompt
    assert "how_to_paraphrase" not in prompt  # few-shot lives in user prompt
    assert "replication performance" in _LOCAL_JUDGE_FEWSHOT


def test_neighbor_judge_from_env_disabled_without_backend(monkeypatch) -> None:
    monkeypatch.delenv("NEIGHBOR_JUDGE_ENABLED", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("SEMANTIC_CACHE_JUDGE_BASE_URL", raising=False)
    assert neighbor_judge_from_env() is None


def test_neighbor_judge_auto_enables_when_cloud_backend_configured(monkeypatch) -> None:
    monkeypatch.delenv("NEIGHBOR_JUDGE_ENABLED", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")

    assert neighbor_judge_enabled_from_env() is True
    assert callable(neighbor_judge_from_env())


def test_neighbor_judge_explicit_disable_overrides_configured_backend(monkeypatch) -> None:
    monkeypatch.setenv("NEIGHBOR_JUDGE_ENABLED", "0")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")

    assert neighbor_judge_enabled_from_env() is False
    assert neighbor_judge_from_env() is None


def test_neighbor_judge_from_env_builds_llm_judge_when_enabled(monkeypatch) -> None:
    monkeypatch.setenv("NEIGHBOR_JUDGE_ENABLED", "1")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    judge = neighbor_judge_from_env()
    assert judge is not None
    assert callable(judge)


def test_neighbor_judge_from_env_strict_raises_without_api_key(monkeypatch) -> None:
    monkeypatch.setenv("NEIGHBOR_JUDGE_ENABLED", "1")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("SEMANTIC_CACHE_JUDGE_BASE_URL", raising=False)
    try:
        neighbor_judge_from_env(strict=True)
        assert False, "expected RuntimeError"
    except RuntimeError as exc:
        assert "OPENAI_API_KEY" in str(exc)
        assert "SEMANTIC_CACHE_JUDGE_BASE_URL" in str(exc)


def test_neighbor_judge_from_env_builds_local_judge_with_base_url_only(monkeypatch) -> None:
    monkeypatch.setenv("NEIGHBOR_JUDGE_ENABLED", "1")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("SEMANTIC_CACHE_JUDGE_BASE_URL", "http://localhost:11434/v1")
    judge = neighbor_judge_from_env(strict=True)
    assert judge is not None
    assert callable(judge)


def test_use_responses_api_false_when_local_base_url_set(monkeypatch) -> None:
    from gated_semantic_cache.serving.llm_judge import _use_responses_api

    monkeypatch.setenv("SEMANTIC_CACHE_JUDGE_BASE_URL", "http://localhost:11434/v1")
    assert _use_responses_api("gpt-5-mini") is False


def test_make_default_llm_neighbor_judge_with_local_base_url(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("SEMANTIC_CACHE_JUDGE_BASE_URL", "http://localhost:11434/v1")
    judge = make_default_llm_neighbor_judge()
    assert judge is not None


def test_make_default_llm_neighbor_judge_returns_none_without_api_key(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("SEMANTIC_CACHE_JUDGE_BASE_URL", raising=False)
    assert make_default_llm_neighbor_judge() is None


def test_llm_judge_system_prompt_requires_strict_intent_match() -> None:
    prompt = _JUDGE_SYSTEM_PROMPT.lower()

    for phrase in [
        "different surface wording alone is not a reason to reject",
        "list or recommendation requests",
        "provider",
        "intent",
        "answer type",
        "entity",
    ]:
        assert phrase in prompt


def test_llm_judge_system_prompt_allows_same_subject_paraphrases() -> None:
    prompt = _JUDGE_SYSTEM_PROMPT.lower()

    assert "best programming books" in prompt
    assert "some top books for programming" in prompt
    assert "informational paraphrases" in prompt


def test_llm_judge_user_prompt_is_compact_and_case_focused() -> None:
    entry = _entry("Compare A vs B", {"answer": "a/b comparison"})
    context = RequestContext()
    prompt = _judge_prompt(query="Is A better than B?", entry=entry, context=context).lower()
    system = _JUDGE_SYSTEM_PROMPT.lower()

    for phrase in [
        "new: is a better than b?",
        "cached: compare a vs b",
        "answer preview:",
        "same-subject paraphrases",
        "provider/product/version",
        'json only: {"reuse": true|false, "reason": "short_code"}',
    ]:
        assert phrase in prompt

    assert "different surface wording alone" not in prompt
    assert system.count("same intent") <= 1
    assert len(prompt) < 600


def test_llm_judge_books_paraphrase_prompt_mentions_allowance() -> None:
    entry = _entry(
        "best programming books",
        {"answer": "live:best programming books"},
    )
    prompt = _judge_prompt(
        query="some top books for programming",
        entry=entry,
        context=RequestContext(),
    ).lower()

    assert "some top books for programming" in prompt
    assert "best programming books" in prompt
    assert "same-subject paraphrases" in prompt


def test_llm_judge_gcp_vs_aws_prompt_surfaces_target_difference() -> None:
    entry = _entry(
        "how do I deploy node.js app to aws?",
        {"answer": "live:how do I deploy node.js app to aws?"},
    )
    prompt = _judge_prompt(
        query="how do I deploy node.js app to gcp?",
        entry=entry,
        context=RequestContext(),
    ).lower()

    assert "new: how do i deploy node.js app to gcp?" in prompt
    assert "cached: how do i deploy node.js app to aws?" in prompt
    assert "provider/product/version" in prompt


def test_llm_judge_answer_preview_is_capped() -> None:
    long_answer = "x" * 500
    entry = _entry("short query", {"answer": long_answer})
    prompt = _judge_prompt(query="short query", entry=entry, context=RequestContext())

    assert long_answer not in prompt
    assert "x" * DEFAULT_JUDGE_ANSWER_PREVIEW_CHARS in prompt


def test_llm_judge_paraphrase_prompt_includes_both_queries() -> None:
    entry = _entry(
        "easy to deploy node js app to gcp ?",
        {"answer": "GCP deploy steps here"},
    )
    prompt = _judge_prompt(
        query="is it simple to deploy a node.js app to gcp?",
        entry=entry,
        context=RequestContext(),
    ).lower()

    assert "easy to deploy node js app to gcp" in prompt
    assert "is it simple to deploy a node.js app to gcp?" in prompt


def test_use_responses_api_for_gpt5_models(monkeypatch) -> None:
    from gated_semantic_cache.serving.llm_judge import _use_responses_api

    monkeypatch.delenv("SEMANTIC_CACHE_JUDGE_BASE_URL", raising=False)
    assert _use_responses_api("gpt-5-mini") is True
    assert _use_responses_api("gpt-4o-mini") is False


def test_llm_judge_user_prompt_includes_prior_thread_queries() -> None:
    entry = _entry("react vs hue", {"answer": "live:react vs hue"})
    context = RequestContext(prior_user_queries=("react vs hue", "is react better than hue ?"))
    prompt = _judge_prompt(query="how about react vs hue vs angular", entry=entry, context=context)

    assert "Earlier user queries in this thread" in prompt
    assert "react vs hue" in prompt
    assert "is react better than hue ?" in prompt


def test_llm_judge_parse_decision_handles_fenced_json() -> None:
    decision = _parse_decision('```json\n{"reuse": false, "reason": "intent_or_scope_changed"}\n```')

    assert decision == {"reuse": False, "reason": "intent_or_scope_changed"}


def test_llm_judge_parse_decision_marks_empty_content_invalid() -> None:
    decision = _parse_decision("")

    assert decision == {"reuse": False, "reason": "neighbor_judge_invalid_response"}


def test_llm_judge_parse_decision_accepts_compact_json() -> None:
    decision = _parse_decision('{"reuse": true, "reason": "same_intent"}')

    assert decision == {"reuse": True, "reason": "same_intent"}


def test_llm_judge_default_reasoning_effort_is_low() -> None:
    from gated_semantic_cache.serving.llm_judge import DEFAULT_JUDGE_REASONING_EFFORT

    assert DEFAULT_JUDGE_REASONING_EFFORT == "low"


def test_llm_judge_parse_decision_accepts_embedded_json() -> None:
    decision = _parse_decision('Sure: {"reuse": true, "reason": "paraphrase"}')

    assert decision == {"reuse": True, "reason": "paraphrase"}


def test_llm_judge_default_max_output_tokens_is_128() -> None:
    assert DEFAULT_JUDGE_MAX_OUTPUT_TOKENS == 128


def test_llm_judge_default_chat_max_tokens_is_128() -> None:
    assert DEFAULT_JUDGE_CHAT_MAX_TOKENS == 128


def _entry(query: str, payload: dict[str, object]) -> SemanticCacheEntry:
    return SemanticCacheEntry(
        cache_id="id",
        namespace="default",
        query_text_original=query,
        query_text_normalized=query.lower(),
        embedding_vector=[1.0, 0.0],
        response_payload=payload,
        response_preview=str(payload.get("answer", ""))[:140],
        created_at=datetime.now(tz=UTC),
        expires_at=None,
        cache_policy_class="semantic",
        agent_version="v1",
        corpus_version=None,
        tool_or_schema_version=None,
        thread_scope_key=None,
        exact_anchor_key=None,
        freshness_class="stable",
    )
