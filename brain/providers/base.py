"""Model-agnostic provider interface.

    AIProvider
     |-- LocalModel  (OllamaProvider)
     |-- MockModel   (deterministic, offline, used by tests + demo)
     +-- CloudModel  (later; must set is_cloud=True so the UI can warn)

The agent loop only ever sees :class:`AIProvider`, so swapping models never
touches brain logic.
"""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Message:
    role: str  # system | user | assistant | tool
    content: str
    name: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = {"role": self.role, "content": self.content}
        if self.name:
            d["name"] = self.name
        return d


@dataclass
class ModelResponse:
    text: str
    raw: dict[str, Any] = field(default_factory=dict)
    #: Populated when the provider natively supports structured tool calls.
    tool_calls: list[dict[str, Any]] = field(default_factory=list)


class AIProvider(ABC):
    name: str = "provider"
    #: True when this provider sends data off the device.
    is_cloud: bool = False

    @abstractmethod
    def complete(self, messages: list[Message], **kwargs: Any) -> ModelResponse:
        """Return a completion for the given conversation."""

    def available(self) -> bool:
        """Cheap health check so the UI can tell the user what's wrong."""
        return True

    def embed(self, text: str) -> list[float] | None:
        """Optional: real embeddings. None means 'fall back to local hashing'."""
        return None


# ---------------------------------------------------------------------------
# JSON extraction helpers shared by all providers.
# ---------------------------------------------------------------------------

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def extract_json(text: str) -> dict[str, Any] | None:
    """Best-effort extraction of a JSON object from a model's chatter.

    Local models wrap JSON in prose and code fences constantly; being forgiving
    here removes an entire class of MODEL_MALFORMED failures.
    """
    if not text:
        return None
    candidates: list[str] = []
    for match in _FENCE.findall(text):
        candidates.append(match.strip())
    stripped = text.strip()
    candidates.append(stripped)
    # Greedy outermost braces.
    start, end = stripped.find("{"), stripped.rfind("}")
    if start != -1 and end > start:
        candidates.append(stripped[start : end + 1])
    for candidate in candidates:
        if not candidate:
            continue
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None
