"""Local model provider backed by Ollama (http://localhost:11434).

Nothing here leaves the device: is_cloud stays False.
"""

from __future__ import annotations

from typing import Any

import httpx

from ..errors import ErrorCode, ProviderError
from .base import AIProvider, Message, ModelResponse


class OllamaProvider(AIProvider):
    name = "ollama"
    is_cloud = False

    def __init__(
        self,
        model: str = "qwen2.5:7b-instruct",
        base_url: str = "http://127.0.0.1:11434",
        temperature: float = 0.2,
        timeout_s: float = 120.0,
        embed_model: str | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.timeout_s = timeout_s
        self.embed_model = embed_model

    def available(self) -> bool:
        try:
            resp = httpx.get(f"{self.base_url}/api/tags", timeout=2.0)
            return resp.status_code == 200
        except httpx.HTTPError:
            return False

    def complete(self, messages: list[Message], **kwargs: Any) -> ModelResponse:
        payload = {
            "model": kwargs.get("model", self.model),
            "messages": [m.to_dict() for m in messages],
            "stream": False,
            "options": {"temperature": kwargs.get("temperature", self.temperature)},
        }
        if kwargs.get("json_mode"):
            payload["format"] = "json"
        try:
            resp = httpx.post(f"{self.base_url}/api/chat", json=payload, timeout=self.timeout_s)
            resp.raise_for_status()
            data = resp.json()
        except httpx.TimeoutException as exc:
            raise ProviderError(f"Model timed out after {self.timeout_s}s", ErrorCode.TIMEOUT) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(
                f"Cannot reach local model at {self.base_url}. Is Ollama running? ({exc})",
                ErrorCode.MODEL_UNAVAILABLE,
            ) from exc
        text = (data.get("message") or {}).get("content", "")
        return ModelResponse(text=text, raw=data)

    def embed(self, text: str) -> list[float] | None:
        if not self.embed_model:
            return None
        try:
            resp = httpx.post(
                f"{self.base_url}/api/embeddings",
                json={"model": self.embed_model, "prompt": text},
                timeout=self.timeout_s,
            )
            resp.raise_for_status()
            vec = resp.json().get("embedding")
            return list(vec) if vec else None
        except httpx.HTTPError:
            return None
