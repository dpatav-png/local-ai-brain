"""The brain <-> app protocol.

The model replies with a single JSON object. Keeping the surface tiny is what
makes small local models reliable: four actions, fixed keys.

    {"action": "respond",  "message": "..."}
    {"action": "tool",     "tool": "search_files", "args": {...}, "reason": "..."}
    {"action": "plan",     "goal": "...", "steps": [...], "success_criteria": [...]}
    {"action": "remember", "content": "...", "importance": 0.8}
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .providers.base import extract_json

SYSTEM_PROMPT = """You are a local AI computer agent running entirely on the user's own machine.
You help the user understand and operate their digital environment: their files, their projects, their notes.

HOW YOU REPLY
You always reply with exactly ONE JSON object and nothing else. No prose outside the JSON, no code fences.

The four allowed actions:

1. Answer the user (also used for your final report at the end of a task):
   {"action": "respond", "message": "<what the user reads>"}

2. Call one tool and wait for the result:
   {"action": "tool", "tool": "<tool_name>", "args": {...}, "reason": "<why, one short sentence>"}

3. Lay out a multi-step plan before acting on a non-trivial request:
   {"action": "plan", "goal": "<restated goal>", "rationale": "<one sentence>",
    "steps": [{"description": "...", "tool": "<tool or null>", "args": {...}}],
    "success_criteria": ["<observable condition that proves it worked>"]}

4. Store something durable the user told you about themselves or their work:
   {"action": "remember", "content": "<the fact, written in the third person>", "importance": 0.0-1.0}

RULES
- Use tools to find things out. Never invent file names, paths, counts or contents.
- One tool call per reply. You will be given the result, then you decide the next step.
- Prefer searching before acting. Look before you leap.
- You do not have permission to change anything by yourself. Destructive actions
  (move, delete, overwrite) are shown to the user for approval before they run.
  Request them normally; the permission layer handles consent.
- If a tool fails, read the error code and adapt: try a corrected call, search for
  the right path, or explain the problem to the user. Do not repeat a failing call unchanged.
- When the work is done, reply with "respond" and report what actually happened,
  including anything that failed or was declined. Never claim success you did not observe.
- The user's data stays on this device. Never suggest uploading their files anywhere.
"""

PLANNING_HINT = """The user's request needs more than one step. Reply with the "plan" action."""


@dataclass
class BrainDecision:
    """A parsed, validated model decision."""

    action: str  # respond | tool | plan | remember | error
    message: str = ""
    tool: str | None = None
    args: dict[str, Any] = field(default_factory=dict)
    reason: str = ""
    plan_data: dict[str, Any] = field(default_factory=dict)
    memory_content: str = ""
    importance: float = 0.5
    raw: str = ""
    parse_error: str | None = None

    @property
    def ok(self) -> bool:
        return self.action != "error"

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "message": self.message,
            "tool": self.tool,
            "args": self.args,
            "reason": self.reason,
            "parse_error": self.parse_error,
        }


def parse_decision(text: str) -> BrainDecision:
    """Parse a model reply into a decision, degrading gracefully.

    A local model that emits plain prose instead of JSON is treated as a
    "respond" action rather than a hard failure - the user gets an answer, and
    the event log records that the format was off.
    """
    data = extract_json(text)
    if data is None:
        stripped = (text or "").strip()
        if stripped:
            return BrainDecision(action="respond", message=stripped, raw=text, parse_error="no JSON found; treated as plain text")
        return BrainDecision(action="error", raw=text, parse_error="empty model response")

    action = str(data.get("action") or "").lower().strip()

    # Tolerate common shape drift from small models.
    if not action:
        if data.get("tool"):
            action = "tool"
        elif data.get("steps"):
            action = "plan"
        elif data.get("message") or data.get("response"):
            action = "respond"

    if action in ("tool", "tool_call", "use_tool", "call_tool"):
        tool = data.get("tool") or data.get("name") or data.get("tool_name")
        if not tool:
            return BrainDecision(action="error", raw=text, parse_error="tool action without a tool name")
        args = data.get("args") or data.get("arguments") or data.get("parameters") or {}
        if not isinstance(args, dict):
            return BrainDecision(action="error", raw=text, parse_error="tool args must be an object")
        return BrainDecision(action="tool", tool=str(tool), args=args, reason=str(data.get("reason") or ""), raw=text)

    if action in ("respond", "response", "answer", "final", "message"):
        msg = data.get("message") or data.get("response") or data.get("answer") or data.get("text") or ""
        return BrainDecision(action="respond", message=str(msg), raw=text)

    if action in ("plan", "planning"):
        return BrainDecision(action="plan", plan_data=data, message=str(data.get("rationale") or ""), raw=text)

    if action in ("remember", "memorize", "store"):
        content = data.get("content") or data.get("memory") or data.get("text") or ""
        if not content:
            return BrainDecision(action="error", raw=text, parse_error="remember action without content")
        try:
            importance = float(data.get("importance", 0.5))
        except (TypeError, ValueError):
            importance = 0.5
        return BrainDecision(
            action="remember",
            memory_content=str(content),
            importance=max(0.0, min(1.0, importance)),
            message=str(data.get("message") or ""),
            raw=text,
        )

    return BrainDecision(action="error", raw=text, parse_error=f"unknown action {action!r}")


def format_tool_result(tool: str, result_dict: dict[str, Any]) -> str:
    """Render a tool result for the model, compactly."""
    import json

    return f"TOOL RESULT [{tool}]\n{json.dumps(result_dict, indent=2, default=str)[:2500]}"


def repair_prompt(error: str) -> str:
    return (
        f"Your last reply could not be used: {error}\n"
        "Reply again with ONE valid JSON object using one of the allowed actions "
        '("respond", "tool", "plan", "remember"). No prose, no code fences.'
    )
