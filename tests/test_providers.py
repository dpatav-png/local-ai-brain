"""Provider layer: model-agnosticism, and the real Ollama HTTP contract.

The Ollama tests use a stub HTTP transport so the wire format is verified
without needing a model running.
"""

from __future__ import annotations

import json

import httpx
import pytest

from brain.app import build_provider
from brain.config import BrainConfig
from brain.errors import ErrorCode, ProviderError
from brain.providers.base import AIProvider, Message
from brain.providers.mock import MockProvider
from brain.providers.ollama import OllamaProvider


def test_mock_provider_speaks_the_protocol() -> None:
    provider = MockProvider()
    reply = provider.complete([Message("user", "hello")])
    assert json.loads(reply.text)["action"] in ("respond", "tool", "plan", "remember")


def test_provider_interface_is_minimal() -> None:
    """Anything with complete() can be a brain - that's the swap point."""

    class Tiny(AIProvider):
        name = "tiny"

        def complete(self, messages, **kwargs):
            from brain.providers.base import ModelResponse
            return ModelResponse(text='{"action":"respond","message":"hi"}')

    from brain.app import create_app

    app = create_app(in_memory_db=True, provider=Tiny())
    assert app.agent.chat("hello").reply == "hi"


def test_ollama_request_shape(monkeypatch) -> None:
    captured: dict = {}

    def fake_post(url, json=None, timeout=None):  # noqa: A002
        captured["url"] = url
        captured["payload"] = json
        return httpx.Response(
            200,
            json={"message": {"role": "assistant", "content": '{"action":"respond","message":"ok"}'}},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx, "post", fake_post)
    provider = OllamaProvider(model="qwen2.5:7b-instruct")
    result = provider.complete([Message("system", "sys"), Message("user", "hi")], json_mode=True)

    assert captured["url"].endswith("/api/chat")
    assert captured["payload"]["model"] == "qwen2.5:7b-instruct"
    assert captured["payload"]["stream"] is False
    assert captured["payload"]["format"] == "json"
    assert captured["payload"]["messages"][0]["role"] == "system"
    assert json.loads(result.text)["message"] == "ok"


def test_ollama_unreachable_raises_typed_error(monkeypatch) -> None:
    def fake_post(*a, **kw):
        raise httpx.ConnectError("connection refused")

    monkeypatch.setattr(httpx, "post", fake_post)
    with pytest.raises(ProviderError) as excinfo:
        OllamaProvider().complete([Message("user", "hi")])
    assert excinfo.value.code is ErrorCode.MODEL_UNAVAILABLE
    assert "Ollama" in str(excinfo.value)


def test_ollama_timeout_is_typed(monkeypatch) -> None:
    def fake_post(*a, **kw):
        raise httpx.TimeoutException("too slow")

    monkeypatch.setattr(httpx, "post", fake_post)
    with pytest.raises(ProviderError) as excinfo:
        OllamaProvider().complete([Message("user", "hi")])
    assert excinfo.value.code is ErrorCode.TIMEOUT


def test_ollama_availability_check(monkeypatch) -> None:
    monkeypatch.setattr(httpx, "get", lambda *a, **kw: httpx.Response(200, json={"models": []}, request=httpx.Request("GET", "http://x")))
    assert OllamaProvider().available() is True

    def dead(*a, **kw):
        raise httpx.ConnectError("nope")

    monkeypatch.setattr(httpx, "get", dead)
    assert OllamaProvider().available() is False


def test_falls_back_to_mock_when_no_local_model(monkeypatch) -> None:
    """A missing Ollama must degrade to the offline brain, not crash."""
    def dead(*a, **kw):
        raise httpx.ConnectError("nope")

    monkeypatch.setattr(httpx, "get", dead)
    config = BrainConfig()
    config.provider.kind = "ollama"
    assert isinstance(build_provider(config), MockProvider)


def test_local_providers_are_never_marked_cloud() -> None:
    assert OllamaProvider().is_cloud is False
    assert MockProvider().is_cloud is False
