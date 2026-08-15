"""Observability: every decision the agent makes emits an event.

The rule is simple - if the agent did something, there is an event explaining
what and why. The CLI, the web UI and the tests all consume the same stream.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

EventKind = str

# Well-known event kinds (free-form strings are allowed, these are the core set).
TURN_START = "turn.start"
TURN_END = "turn.end"
MODEL_REQUEST = "model.request"
MODEL_RESPONSE = "model.response"
MODEL_ERROR = "model.error"
PLAN_CREATED = "plan.created"
PLAN_STATE = "plan.state"
STEP_START = "step.start"
STEP_END = "step.end"
TOOL_REQUEST = "tool.request"
TOOL_RESULT = "tool.result"
TOOL_ERROR = "tool.error"
PERMISSION_REQUEST = "permission.request"
PERMISSION_DECISION = "permission.decision"
VERIFY_START = "verify.start"
VERIFY_RESULT = "verify.result"
MEMORY_WRITE = "memory.write"
MEMORY_RECALL = "memory.recall"
CONTEXT_BUILT = "context.built"
RECOVERY = "recovery"
NOTICE = "notice"


@dataclass
class Event:
    kind: EventKind
    data: dict[str, Any] = field(default_factory=dict)
    ts: float = field(default_factory=time.time)
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    turn_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "ts": self.ts, "kind": self.kind, "turn_id": self.turn_id, "data": self.data}

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), default=str)


Subscriber = Callable[[Event], None]


class EventBus:
    """Thread-safe in-memory event bus with optional JSONL persistence."""

    def __init__(self, log_path: Path | None = None, keep: int = 2000) -> None:
        self._subscribers: list[Subscriber] = []
        self._events: list[Event] = []
        self._keep = keep
        self._lock = threading.RLock()
        self.log_path = log_path
        self.current_turn: str | None = None

    def subscribe(self, fn: Subscriber) -> Callable[[], None]:
        with self._lock:
            self._subscribers.append(fn)

        def unsubscribe() -> None:
            with self._lock:
                if fn in self._subscribers:
                    self._subscribers.remove(fn)

        return unsubscribe

    def emit(self, kind: EventKind, **data: Any) -> Event:
        event = Event(kind=kind, data=data, turn_id=self.current_turn)
        with self._lock:
            self._events.append(event)
            if len(self._events) > self._keep:
                del self._events[: len(self._events) - self._keep]
            subscribers = list(self._subscribers)
        if self.log_path is not None:
            try:
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
                with self.log_path.open("a", encoding="utf-8") as fh:
                    fh.write(event.to_json() + "\n")
            except OSError:
                # Logging must never take the agent down.
                pass
        for fn in subscribers:
            try:
                fn(event)
            except Exception:  # noqa: BLE001 - a bad subscriber can't break the agent
                pass
        return event

    def history(self, turn_id: str | None = None, kinds: Iterable[str] | None = None) -> list[Event]:
        kind_set = set(kinds) if kinds else None
        with self._lock:
            events = list(self._events)
        return [
            e
            for e in events
            if (turn_id is None or e.turn_id == turn_id) and (kind_set is None or e.kind in kind_set)
        ]

    def clear(self) -> None:
        with self._lock:
            self._events.clear()
