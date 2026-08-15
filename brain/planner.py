"""Planning and task state.

The planner turns a vague goal into an ordered, inspectable plan and tracks the
lifecycle state of the task. State matters: a long-running task can pause on
WAITING_FOR_PERMISSION and resume without losing its place.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class TaskState(str, Enum):
    PENDING = "PENDING"
    PLANNING = "PLANNING"
    WAITING_FOR_PERMISSION = "WAITING_FOR_PERMISSION"
    EXECUTING = "EXECUTING"
    VERIFYING = "VERIFYING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"

    @property
    def terminal(self) -> bool:
        return self in (TaskState.COMPLETED, TaskState.FAILED, TaskState.CANCELLED)


#: Legal transitions. Enforced so bugs surface as errors, not silent weirdness.
TRANSITIONS: dict[TaskState, set[TaskState]] = {
    TaskState.PENDING: {TaskState.PLANNING, TaskState.CANCELLED, TaskState.FAILED},
    TaskState.PLANNING: {TaskState.EXECUTING, TaskState.WAITING_FOR_PERMISSION, TaskState.COMPLETED, TaskState.FAILED, TaskState.CANCELLED},
    TaskState.WAITING_FOR_PERMISSION: {TaskState.EXECUTING, TaskState.PLANNING, TaskState.CANCELLED, TaskState.FAILED},
    TaskState.EXECUTING: {TaskState.EXECUTING, TaskState.VERIFYING, TaskState.WAITING_FOR_PERMISSION, TaskState.PLANNING, TaskState.COMPLETED, TaskState.FAILED, TaskState.CANCELLED},
    TaskState.VERIFYING: {TaskState.COMPLETED, TaskState.FAILED, TaskState.PLANNING, TaskState.EXECUTING, TaskState.CANCELLED},
    TaskState.COMPLETED: set(),
    TaskState.FAILED: set(),
    TaskState.CANCELLED: set(),
}


class StepStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class Step:
    description: str
    tool: str | None = None
    args: dict[str, Any] = field(default_factory=dict)
    status: StepStatus = StepStatus.PENDING
    result: Any = None
    error: str | None = None
    attempts: int = 0
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "description": self.description,
            "tool": self.tool,
            "args": self.args,
            "status": self.status.value,
            "error": self.error,
            "attempts": self.attempts,
        }


@dataclass
class Plan:
    goal: str
    steps: list[Step] = field(default_factory=list)
    #: How the agent will know it worked. Drives the verification pass.
    success_criteria: list[str] = field(default_factory=list)
    rationale: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "goal": self.goal,
            "rationale": self.rationale,
            "success_criteria": self.success_criteria,
            "steps": [s.to_dict() for s in self.steps],
        }

    def pretty(self) -> str:
        marks = {
            StepStatus.PENDING: "[ ]",
            StepStatus.RUNNING: "[>]",
            StepStatus.DONE: "[x]",
            StepStatus.FAILED: "[!]",
            StepStatus.SKIPPED: "[-]",
        }
        lines = [f"Goal: {self.goal}"]
        for i, step in enumerate(self.steps, 1):
            tool = f"  ({step.tool})" if step.tool else ""
            lines.append(f"  {marks[step.status]} {i}. {step.description}{tool}")
        if self.success_criteria:
            lines.append("Success criteria:")
            lines.extend(f"  - {c}" for c in self.success_criteria)
        return "\n".join(lines)

    @property
    def next_step(self) -> Step | None:
        for step in self.steps:
            if step.status is StepStatus.PENDING:
                return step
        return None

    @property
    def complete(self) -> bool:
        return all(s.status in (StepStatus.DONE, StepStatus.SKIPPED) for s in self.steps)


@dataclass
class Task:
    goal: str
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    state: TaskState = TaskState.PENDING
    plan: Plan | None = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    history: list[tuple[float, TaskState, str]] = field(default_factory=list)
    result: str | None = None
    error: str | None = None

    def transition(self, new_state: TaskState, note: str = "", strict: bool = True) -> None:
        if new_state is self.state:
            return
        if strict and new_state not in TRANSITIONS[self.state]:
            raise ValueError(f"Illegal task transition {self.state.value} -> {new_state.value}")
        self.state = new_state
        self.updated_at = time.time()
        self.history.append((self.updated_at, new_state, note))

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "goal": self.goal,
            "state": self.state.value,
            "plan": self.plan.to_dict() if self.plan else None,
            "result": self.result,
            "error": self.error,
            "history": [{"ts": ts, "state": s.value, "note": n} for ts, s, n in self.history],
        }


def parse_plan(data: dict[str, Any], goal: str) -> Plan:
    """Build a Plan from a model's JSON, tolerating shape variations."""
    raw_steps = data.get("steps") or data.get("plan") or []
    steps: list[Step] = []
    for raw in raw_steps:
        if isinstance(raw, str):
            steps.append(Step(description=raw))
            continue
        if not isinstance(raw, dict):
            continue
        steps.append(
            Step(
                description=str(raw.get("description") or raw.get("step") or raw.get("goal") or "step"),
                tool=raw.get("tool") or None,
                args=raw.get("args") or raw.get("arguments") or {},
            )
        )
    criteria = data.get("success_criteria") or data.get("verify") or []
    if isinstance(criteria, str):
        criteria = [criteria]
    return Plan(
        goal=str(data.get("goal") or goal),
        steps=steps,
        success_criteria=[str(c) for c in criteria],
        rationale=str(data.get("rationale") or data.get("reasoning") or ""),
    )
