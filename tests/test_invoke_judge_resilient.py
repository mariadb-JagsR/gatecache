from __future__ import annotations

from gated_semantic_cache.serving.llm_judge import (
    JudgeModelResponse,
    _decision_is_valid,
    invoke_judge_model_resilient,
)


class _FakeClient:
    def __init__(self, responses: list[JudgeModelResponse]) -> None:
        self._responses = list(responses)
        self.calls = 0

    @property
    def responses(self) -> _FakeClient:
        return self

    @property
    def chat(self) -> _FakeClient:
        return self

    @property
    def completions(self) -> _FakeClient:
        return self

    def create(self, **_kwargs: object) -> object:
        self.calls += 1
        response = self._responses.pop(0)
        if hasattr(response, "choices"):
            return response
        return response


def test_decision_is_valid() -> None:
    assert _decision_is_valid({"reuse": True, "reason": "ok"}) is True
    assert _decision_is_valid({"reuse": False, "reason": "neighbor_judge_invalid_response"}) is False


def test_invoke_judge_model_resilient_falls_back_to_chat(monkeypatch) -> None:
    monkeypatch.delenv("SEMANTIC_CACHE_JUDGE_BASE_URL", raising=False)

    class _ChatResponse:
        choices = [type("Choice", (), {"message": type("Message", (), {"content": '{"reuse": true, "reason": "ok"}'})()})]

    client = _FakeClient(
        [
            JudgeModelResponse(content="", status="incomplete"),
            _ChatResponse(),
        ]
    )
    response = invoke_judge_model_resilient(
        client,
        model="gpt-5-mini",
        system_prompt="sys",
        user_prompt="user",
        reasoning_effort="low",
        prefer_responses_api=True,
        max_attempts=1,
    )
    assert client.calls == 2
    assert '{"reuse": true' in response.content
