"""The agent loop.

    USER -> BRAIN -> TOOL REQUEST -> PERMISSION -> TOOL EXECUTION -> RESULT
         -> BRAIN -> ... -> VERIFY -> FINAL RESPONSE

Responsibilities kept deliberately in *this* layer rather than in the model:
step budgeting, permission enforcement, error classification and recovery,
verification of mutations, and memory writes.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

from .config import BrainConfig
from .context import ContextManager
from .errors import ErrorCode, ProviderError, Recovery, recovery_for
from .events import (
    CONTEXT_BUILT, MEMORY_RECALL, MEMORY_WRITE, MODEL_ERROR, MODEL_REQUEST, MODEL_RESPONSE,
    PERMISSION_DECISION, PERMISSION_REQUEST, PLAN_CREATED, PLAN_STATE, RECOVERY, STEP_END,
    STEP_START, TOOL_ERROR, TOOL_REQUEST, TOOL_RESULT, TURN_END, TURN_START, VERIFY_RESULT,
    VERIFY_START, EventBus,
)
from .memory.store import MemoryStore
from .permissions import Decision, PermissionManager
from .planner import Plan, StepStatus, Task, TaskState, parse_plan
from .protocol import SYSTEM_PROMPT, BrainDecision, format_tool_result, parse_decision, repair_prompt
from .providers.base import AIProvider, Message
from .tools.registry import ToolRegistry
from .verification import VerificationReport, Verifier


@dataclass
class TurnResult:
    reply: str
    task: Task
    steps_used: int = 0
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    verification: VerificationReport | None = None
    memories_written: list[str] = field(default_factory=list)
    turn_id: str = ""
    duration_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "reply": self.reply,
            "turn_id": self.turn_id,
            "state": self.task.state.value,
            "steps_used": self.steps_used,
            "tool_calls": self.tool_calls,
            "verification": self.verification.to_dict() if self.verification else None,
            "memories_written": self.memories_written,
            "plan": self.task.plan.to_dict() if self.task.plan else None,
            "duration_ms": round(self.duration_ms, 1),
        }


class Agent:
    """The brain. Model-agnostic, permission-bound, verification-backed."""

    def __init__(
        self,
        provider: AIProvider,
        memory: MemoryStore,
        tools: ToolRegistry,
        permissions: PermissionManager,
        verifier: Verifier,
        config: BrainConfig | None = None,
        events: EventBus | None = None,
        context_manager: ContextManager | None = None,
    ) -> None:
        self.config = config or BrainConfig()
        self.provider = provider
        self.memory = memory
        self.tools = tools
        self.permissions = permissions
        self.verifier = verifier
        self.events = events or EventBus()
        self.context = context_manager or ContextManager(
            memory, tools, self.config.context, self.config.memory.min_similarity,
            self.config.memory.max_recalled,
        )
        self.tasks: list[Task] = []
        self._cancelled = False

    # -- public API --------------------------------------------------------
    @property
    def privacy_banner(self) -> str:
        return self.config.privacy_banner

    def cancel(self) -> None:
        """Ask the current turn to stop at the next safe boundary."""
        self._cancelled = True

    def chat(self, user_input: str, session_id: str = "default") -> TurnResult:
        started = time.perf_counter()
        self._cancelled = False
        turn_id = f"turn_{int(time.time() * 1000) % 100_000_000}"
        self.events.current_turn = turn_id
        self.events.emit(TURN_START, input=user_input, session=session_id, privacy=self.config.privacy_mode)

        self.memory.add_message("user", user_input, session_id)
        task = Task(goal=user_input)
        self.tasks.append(task)
        self.verifier.reset()

        observations: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        memories_written: list[str] = []
        reply = ""
        steps_used = 0
        verification: VerificationReport | None = None
        pending_repair: str | None = None
        replans = 0
        format_repaired = False

        task.transition(TaskState.PLANNING, "turn started")
        self.events.emit(PLAN_STATE, task=task.id, state=task.state.value)

        while steps_used < self.config.agent.max_steps:
            if self._cancelled:
                task.transition(TaskState.CANCELLED, "user cancelled")
                reply = "Stopped at your request. Nothing further was changed."
                break

            steps_used += 1
            self.events.emit(STEP_START, step=steps_used)

            decision = self._think(user_input, session_id, task, observations, pending_repair)
            pending_repair = None

            if decision.action == "error":
                self.events.emit(MODEL_ERROR, error=decision.parse_error, raw=decision.raw[:500])
                strategy = recovery_for(ErrorCode.MODEL_MALFORMED)
                if strategy is Recovery.RETRY and steps_used < self.config.agent.max_steps:
                    self.events.emit(RECOVERY, strategy="retry", because=decision.parse_error)
                    pending_repair = repair_prompt(decision.parse_error or "unparseable reply")
                    observations.append(f"NOTE: previous reply was invalid ({decision.parse_error}).")
                    continue
                task.transition(TaskState.FAILED, "model produced unusable output")
                reply = "I couldn't form a valid decision from the local model. Try rephrasing, or check that the model is loaded."
                break

            # -- respond ---------------------------------------------------
            if decision.action == "respond":
                # Prose instead of JSON may mean the model *intended* to act and
                # merely broke format. Accepting it verbatim is how agents end up
                # saying "done!" without doing anything, so ask once for a proper
                # reply before treating it as the final answer.
                if decision.parse_error and not format_repaired and steps_used < self.config.agent.max_steps:
                    format_repaired = True
                    self.events.emit(RECOVERY, strategy="format_repair", because=decision.parse_error)
                    pending_repair = repair_prompt(decision.parse_error)
                    self.events.emit(STEP_END, step=steps_used, action="format_repair")
                    continue
                reply = decision.message
                self.events.emit(STEP_END, step=steps_used, action="respond")
                break

            # -- remember --------------------------------------------------
            if decision.action == "remember":
                record = self.memory.remember(
                    decision.memory_content, kind="long_term", importance=decision.importance, source="user"
                )
                memories_written.append(record.content)
                self.events.emit(MEMORY_WRITE, id=record.id, content=record.content, importance=record.importance)
                observations.append(f"MEMORY STORED: {record.content}")
                reply = decision.message or f"Stored: {record.content}"
                self.events.emit(STEP_END, step=steps_used, action="remember")
                break

            # -- plan ------------------------------------------------------
            if decision.action == "plan":
                if task.plan is not None:
                    # A model that keeps re-planning instead of acting would spin
                    # forever. Nudge it back to execution rather than burning steps.
                    replans += 1
                    self.events.emit(RECOVERY, strategy="replan_guard", count=replans)
                    if replans > self.config.agent.max_replans:
                        task.transition(TaskState.FAILED, "model kept re-planning without acting")
                        reply = "I kept re-planning instead of making progress, so I stopped. Try a more specific request."
                        break
                    observations.append(
                        "NOTE: a plan already exists (above). Do not plan again - "
                        "execute the next pending step with a tool call, or respond with your final answer."
                    )
                    self.events.emit(STEP_END, step=steps_used, action="plan_ignored")
                    continue
                plan = parse_plan(decision.plan_data, task.goal)
                task.plan = plan
                self.events.emit(PLAN_CREATED, plan=plan.to_dict())
                observations.append("PLAN:\n" + plan.pretty())
                task.transition(TaskState.EXECUTING, "plan accepted")
                self.events.emit(PLAN_STATE, task=task.id, state=task.state.value)
                self.events.emit(STEP_END, step=steps_used, action="plan", steps=len(plan.steps))
                continue

            # -- tool ------------------------------------------------------
            if decision.action == "tool":
                if task.state is TaskState.PLANNING:
                    task.transition(TaskState.EXECUTING, "direct tool use")
                outcome = self._run_tool(decision, task, observations)
                tool_calls.append(outcome)
                self.events.emit(STEP_END, step=steps_used, action="tool", tool=decision.tool, ok=outcome["ok"])
                if outcome.get("halt"):
                    reply = outcome.get("reply", "")
                    break
                continue

        else:
            # Loop exhausted without a final answer.
            self.events.emit(RECOVERY, strategy="fail", because="step limit reached")
            if task.state not in (TaskState.COMPLETED, TaskState.FAILED, TaskState.CANCELLED):
                task.transition(TaskState.FAILED, "step limit reached")
            reply = reply or (
                f"I stopped after {self.config.agent.max_steps} steps to avoid running away with this. "
                "Here's where I got to - tell me how you'd like to proceed."
            )

        # -- verification --------------------------------------------------
        if self.verifier.expectations and not task.state.terminal:
            task.transition(TaskState.VERIFYING, "checking outcomes")
            self.events.emit(VERIFY_START, checks=len(self.verifier.expectations))
            verification = self.verifier.verify_all()
            self.events.emit(VERIFY_RESULT, **verification.to_dict())
            if verification.passed:
                task.transition(TaskState.COMPLETED, "verified")
                reply = f"{reply}\n\n{verification.summary()}".strip()
            else:
                task.transition(TaskState.FAILED, "verification failed")
                reply = (
                    f"{reply}\n\n{verification.summary()}\n"
                    "I've reported this rather than claiming success - you may want to re-run the failed part."
                ).strip()
        elif not task.state.terminal:
            task.transition(TaskState.COMPLETED, "no mutations to verify")

        self.events.emit(PLAN_STATE, task=task.id, state=task.state.value)
        task.result = reply
        self.memory.add_message("assistant", reply, session_id)
        self.memory.save_task(task.id, task.goal, task.state.value, task.plan.to_dict() if task.plan else None)

        duration = (time.perf_counter() - started) * 1000
        self.events.emit(TURN_END, state=task.state.value, steps=steps_used, duration_ms=round(duration, 1))
        result = TurnResult(
            reply=reply,
            task=task,
            steps_used=steps_used,
            tool_calls=tool_calls,
            verification=verification,
            memories_written=memories_written,
            turn_id=turn_id,
            duration_ms=duration,
        )
        self.events.current_turn = None
        return result

    # -- internals ---------------------------------------------------------
    def _think(
        self,
        user_input: str,
        session_id: str,
        task: Task,
        observations: list[str],
        repair: str | None,
    ) -> BrainDecision:
        obs = list(observations)
        if repair:
            obs.append(repair)
        built = self.context.build(
            user_request=user_input,
            system_prompt=SYSTEM_PROMPT,
            session_id=session_id,
            task=task,
            observations=obs,
        )
        self.events.emit(CONTEXT_BUILT, **built.stats())
        if built.recalled_ids:
            self.events.emit(MEMORY_RECALL, ids=built.recalled_ids)
        self.events.emit(MODEL_REQUEST, provider=self.provider.name, chars=built.total_chars)
        try:
            response = self.provider.complete(built.messages, json_mode=True)
        except ProviderError as exc:
            self.events.emit(MODEL_ERROR, error=str(exc), code=getattr(exc, "code", ErrorCode.MODEL_UNAVAILABLE).value)
            return BrainDecision(action="error", parse_error=str(exc))
        self.events.emit(MODEL_RESPONSE, text=response.text[:800])
        return parse_decision(response.text)

    def _run_tool(self, decision: BrainDecision, task: Task, observations: list[str]) -> dict[str, Any]:
        assert decision.tool is not None
        name, args = decision.tool, decision.args
        self.events.emit(TOOL_REQUEST, tool=name, args=args, reason=decision.reason)

        tool = self.tools.get(name)
        if tool is None:
            result = self.tools.execute(name, args)  # produces a helpful UNKNOWN_TOOL error
            self.events.emit(TOOL_ERROR, **result.to_dict())
            observations.append(format_tool_result(name, result.to_dict()))
            return {"tool": name, "args": args, "ok": False, "error": result.error}

        # -- permission gate ------------------------------------------------
        verdict, request = self.permissions.evaluate(tool, args, decision.reason)
        if verdict.decision is Decision.ASK:
            self.events.emit(PERMISSION_REQUEST, **request.to_dict())
            prev_state = task.state
            task.transition(TaskState.WAITING_FOR_PERMISSION, f"awaiting approval for {name}")
            self.events.emit(PLAN_STATE, task=task.id, state=task.state.value)
            verdict = self.permissions.check(tool, args, decision.reason)
            task.transition(prev_state if prev_state is not TaskState.PLANNING else TaskState.EXECUTING, "approval resolved")
        else:
            self.permissions.audit_log.append(
                {"ts": time.time(), "tool": name, "args": args, "risk": tool.risk.label,
                 "decision": verdict.decision.value, "reason": verdict.reason, "rule": verdict.rule}
            )
        self.events.emit(PERMISSION_DECISION, tool=name, decision=verdict.decision.value, reason=verdict.reason, rule=verdict.rule)

        if not verdict.allowed:
            note = f"DECLINED by user: {tool.summarize_call(args)} - {verdict.reason}"
            observations.append(note)
            self.events.emit(TOOL_ERROR, tool=name, error_code=ErrorCode.PERMISSION_DENIED.value, error=verdict.reason)
            return {"tool": name, "args": args, "ok": False, "error": verdict.reason, "denied": True}

        # -- execute --------------------------------------------------------
        result = self.tools.execute(name, args)
        attempts = 1
        while (
            not result.ok
            and result.error_code
            and recovery_for(result.error_code) is Recovery.RETRY
            and attempts <= self.config.agent.max_tool_retries
        ):
            self.events.emit(RECOVERY, strategy="retry", tool=name, attempt=attempts, because=result.error_code.value)
            result = self.tools.execute(name, args)
            attempts += 1

        payload = result.to_dict()
        if result.ok:
            self.events.emit(TOOL_RESULT, tool=name, duration_ms=round(result.duration_ms, 2), data=result.data)
            if tool.mutating:
                created = self.verifier.record(name, result.args, result.data)
                if created:
                    self.events.emit(
                        VERIFY_START, recorded=[e.describe() for e in created], tool=name
                    )
            if task.plan:
                self._advance_plan(task.plan, name, ok=True)
        else:
            code = result.error_code or ErrorCode.TOOL_FAILED
            strategy = recovery_for(code)
            self.events.emit(TOOL_ERROR, **payload)
            self.events.emit(RECOVERY, strategy=strategy.value, tool=name, because=code.value)
            payload["recovery_hint"] = {
                Recovery.RETRY: "Transient failure - try the same call once more.",
                Recovery.REPLAN: "The world isn't as assumed. Search for the correct target, then continue.",
                Recovery.ASK_USER: "You need the user's help or consent to proceed.",
                Recovery.FAIL: "Explain the problem to the user instead of retrying.",
            }[strategy]
            if task.plan:
                self._advance_plan(task.plan, name, ok=False, error=result.error)

        observations.append(format_tool_result(name, payload))
        return {"tool": name, "args": args, "ok": result.ok, "error": result.error, "data": result.data}

    @staticmethod
    def _advance_plan(plan: Plan, tool_name: str, ok: bool, error: str | None = None) -> None:
        """Mark the first pending step that matches this tool."""
        for step in plan.steps:
            if step.status is StepStatus.PENDING and (step.tool == tool_name or step.tool is None):
                if step.tool != tool_name:
                    continue
                step.attempts += 1
                step.status = StepStatus.DONE if ok else StepStatus.FAILED
                step.error = error
                return
