from unittest.mock import MagicMock, patch

import pytest

from gated_semantic_cache.models.context import RequestContext
from gated_semantic_cache.serving.live_answer import make_openai_live_answerer


def test_make_openai_live_answerer_returns_model_text() -> None:
    mock_response = MagicMock()
    mock_response.choices = [MagicMock(message=MagicMock(content="FIFA is the Fédération Internationale de Football Association."))]

    with patch("openai.OpenAI") as openai_cls:
        client = MagicMock()
        client.chat.completions.create.return_value = mock_response
        openai_cls.return_value = client

        live = make_openai_live_answerer(api_key="test-key", model="gpt-4o-mini")
        payload = live("what does FIFA stand for?", RequestContext())

    assert payload["success"] is True
    assert "FIFA" in payload["answer"]
    assert payload["model"] == "gpt-4o-mini"


def test_make_openai_live_answerer_requires_api_key() -> None:
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        make_openai_live_answerer(api_key=None)
