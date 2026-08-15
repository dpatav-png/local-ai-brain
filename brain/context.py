"""Context manager: decides what the model needs to know *right now*.

    current request
  + relevant conversation
  + relevant memories
  + relevant documents
  + available tools
  + current task state
  -> the model's context

Everything is budgeted. Sections are added in priority order and truncated when
the character budget runs out, so a long conversation can never push the tools
or the task state out of the prompt.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .config import ContextConfig
from .memory.store import MemoryStore
from .planner import Task
from .providers.base import Message
from .tools.registry import ToolRegistry


@dataclass
class ContextBlock:
    name: str
    body: str
    priority: int  # lower = more important, dropped last

    @property
    def size(self) -> int:
        return len(self.body)


@dataclass
class BuiltContext:
    messages: list[Message]
    blocks: list[ContextBlock] = field(default_factory=list)
    recalled_ids: list[str] = field(default_factory=list)
    dropped: list[str] = field(default_factory=list)

    @property
    def total_chars(self) -> int:
        return sum(len(m.content) for m in self.messages)

    def stats(self) -> dict[str, Any]:
        return {
            "chars": self.total_chars,
            "blocks": [{"name": b.name, "chars": b.size} for b in self.blocks],
            "recalled_memory_ids": self.recalled_ids,
            "dropped_blocks": self.dropped,
        }


class ContextManager:
    def __init__(
        self,
        memory: MemoryStore,
        tools: ToolRegistry,
        config: ContextConfig | None = None,
        min_similarity: float = 0.12,
        max_recalled: int = 6,
    ) -> None:
        self.memory = memory
        self.tools = tools
        self.config = config or ContextConfig()
        self.min_similarity = min_similarity
        self.max_recalled = max_recalled

    def build(
        self,
        user_request: str,
        system_prompt: str,
        session_id: str = "default",
        task: Task | None = None,
        observations: list[str] | None = None,
        extra: dict[str, str] | None = None,
    ) -> BuiltContext:
        cfg = self.config
        blocks: list[ContextBlock] = []

        # 1. Tools - the model cannot act without them. Highest priority.
        blocks.append(ContextBlock("tools", "AVAILABLE TOOLS\n" + self.tools.describe(), priority=0))

        # 2. Task state - what we are in the middle of.
        if task is not None:
            body = f"CURRENT TASK\ngoal: {task.goal}\nstate: {task.state.value}"
            if task.plan:
                body += "\n" + task.plan.pretty()
            blocks.append(ContextBlock("task", body, priority=1))

        # 3. Observations from tools already run this turn.
        obs = observations or []
        if obs:
            recent = obs[-cfg.max_observations :]
            blocks.append(ContextBlock("observations", "OBSERVATIONS SO FAR\n" + "\n".join(recent), priority=2))

        # 4. Semantic recall of long-term memory.
        recalled_ids: list[str] = []
        memories = self.memory.search(user_request, limit=self.max_recalled, touch=True)
        memories = [m for m in memories if m.score > self.min_similarity]
        if memories:
            lines = [f"- ({m.kind}) {m.content}" for m in memories]
            recalled_ids = [m.id for m in memories]
            blocks.append(ContextBlock("memories", "RELEVANT MEMORIES\n" + "\n".join(lines), priority=3))

        # 5. Recent conversation.
        history = self.memory.recent_messages(session_id, limit=cfg.max_recent_messages)
        convo_msgs = [Message(role=m.role, content=m.content) for m in history if m.role in ("user", "assistant")]

        # 6. Caller-supplied extras (e.g. document excerpts).
        for name, body in (extra or {}).items():
            blocks.append(ContextBlock(name, body, priority=4))

        # -- budget ---------------------------------------------------------
        budget = cfg.max_chars - len(system_prompt) - len(user_request)
        kept: list[ContextBlock] = []
        dropped: list[str] = []
        for block in sorted(blocks, key=lambda b: b.priority):
            if block.size <= budget:
                kept.append(block)
                budget -= block.size
            elif budget > 400:  # partial is better than nothing
                kept.append(ContextBlock(block.name, block.body[: budget - 20] + "\n...[truncated]", block.priority))
                dropped.append(f"{block.name} (truncated)")
                budget = 0
            else:
                dropped.append(block.name)

        # Conversation gets whatever is left, newest first.
        convo: list[Message] = []
        for msg in reversed(convo_msgs):
            if len(msg.content) > budget:
                break
            convo.insert(0, msg)
            budget -= len(msg.content)

        system_body = system_prompt + "\n\n" + "\n\n".join(b.body for b in sorted(kept, key=lambda b: b.priority))
        messages = [Message("system", system_body), *convo, Message("user", user_request)]
        return BuiltContext(messages=messages, blocks=kept, recalled_ids=recalled_ids, dropped=dropped)
