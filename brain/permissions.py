"""The permission layer.

Design rule from the architecture: **the LLM is not the authority, this layer
is.** The brain *requests* a capability; policy decides. Nothing in a model
response can raise its own privileges - the risk level comes from the tool
definition in code, never from the model's output.
"""

from __future__ import annotations

import fnmatch
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable

from .tools.base import RiskLevel, Tool


class Decision(str, Enum):
    ALLOW = "allow"
    DENY = "deny"
    ASK = "ask"


class Mode(str, Enum):
    #: Ask for anything above the auto-approve threshold. The default.
    NORMAL = "normal"
    #: Ask for everything that mutates, no exceptions.
    PARANOID = "paranoid"
    #: Read-only: every mutating tool is denied outright.
    READ_ONLY = "read_only"
    #: Testing/automation only - never expose as a one-click UI toggle.
    TRUSTED = "trusted"


@dataclass
class PermissionRequest:
    tool: str
    args: dict[str, Any]
    risk: RiskLevel
    summary: str
    reason: str = ""
    id: str = field(default_factory=lambda: f"req_{int(time.time()*1000)%10_000_000}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "tool": self.tool,
            "args": self.args,
            "risk": self.risk.label,
            "risk_level": int(self.risk),
            "summary": self.summary,
            "reason": self.reason,
        }


@dataclass
class PermissionVerdict:
    decision: Decision
    reason: str
    rule: str = ""
    remembered: bool = False

    @property
    def allowed(self) -> bool:
        return self.decision is Decision.ALLOW


@dataclass
class Rule:
    """A policy rule. First match wins, most specific rules first."""

    tool_pattern: str = "*"
    max_risk: RiskLevel | None = None
    decision: Decision = Decision.ASK
    path_pattern: str | None = None
    note: str = ""

    def matches(self, tool: Tool, args: dict[str, Any]) -> bool:
        if not fnmatch.fnmatch(tool.name, self.tool_pattern):
            return False
        if self.max_risk is not None and tool.risk > self.max_risk:
            return False
        if self.path_pattern:
            paths = [str(v) for k, v in args.items() if k in ("path", "source", "destination")]
            if not any(fnmatch.fnmatch(p, self.path_pattern) for p in paths):
                return False
        return True


#: Asked once, applies for the rest of the session.
ApprovalCallback = Callable[[PermissionRequest], bool]


class PermissionManager:
    def __init__(
        self,
        mode: Mode = Mode.NORMAL,
        rules: list[Rule] | None = None,
        approval_callback: ApprovalCallback | None = None,
        auto_approve_max_risk: RiskLevel = RiskLevel.LOW,
    ) -> None:
        self.mode = mode
        self.rules = rules or []
        self.approval_callback = approval_callback
        self.auto_approve_max_risk = auto_approve_max_risk
        #: tool name -> allow, for "don't ask again this session".
        self.session_grants: dict[str, bool] = {}
        self.audit_log: list[dict[str, Any]] = []
        #: Requests waiting on an async (web UI) decision.
        self.pending: dict[str, PermissionRequest] = {}

    # -- policy ------------------------------------------------------------
    def evaluate(self, tool: Tool, args: dict[str, Any], reason: str = "") -> tuple[PermissionVerdict, PermissionRequest]:
        """Decide without side effects. Returns the verdict and the request object."""
        request = PermissionRequest(
            tool=tool.name,
            args=args,
            risk=tool.risk,
            summary=tool.summarize_call(args),
            reason=reason,
        )

        if self.mode is Mode.READ_ONLY and tool.mutating:
            return PermissionVerdict(Decision.DENY, "Read-only mode: mutating actions are blocked.", "mode:read_only"), request

        if self.mode is Mode.TRUSTED:
            return PermissionVerdict(Decision.ALLOW, "Trusted mode.", "mode:trusted"), request

        for rule in self.rules:
            if rule.matches(tool, args):
                return PermissionVerdict(rule.decision, rule.note or f"Matched rule {rule.tool_pattern}", f"rule:{rule.tool_pattern}"), request

        if tool.name in self.session_grants:
            allowed = self.session_grants[tool.name]
            return PermissionVerdict(
                Decision.ALLOW if allowed else Decision.DENY,
                "Remembered decision for this session.",
                "session_grant",
                remembered=True,
            ), request

        if self.mode is Mode.PARANOID and tool.mutating:
            return PermissionVerdict(Decision.ASK, "Paranoid mode: confirm every change.", "mode:paranoid"), request

        if not tool.mutating and tool.risk <= self.auto_approve_max_risk:
            return PermissionVerdict(Decision.ALLOW, f"{tool.risk.label}-risk read-only action.", "auto:low_risk"), request

        return PermissionVerdict(Decision.ASK, f"{tool.risk.label}-risk action needs your approval.", "default:ask"), request

    # -- enforcement -------------------------------------------------------
    def check(self, tool: Tool, args: dict[str, Any], reason: str = "") -> PermissionVerdict:
        """Evaluate and, when the answer is ASK, resolve it via the callback."""
        verdict, request = self.evaluate(tool, args, reason)
        if verdict.decision is Decision.ASK:
            if self.approval_callback is None:
                verdict = PermissionVerdict(
                    Decision.DENY,
                    "No approval channel available, so the action was refused.",
                    "no_callback",
                )
            else:
                self.pending[request.id] = request
                try:
                    approved = bool(self.approval_callback(request))
                finally:
                    self.pending.pop(request.id, None)
                verdict = PermissionVerdict(
                    Decision.ALLOW if approved else Decision.DENY,
                    "Approved by user." if approved else "Declined by user.",
                    "user",
                )
        self.audit_log.append(
            {
                "ts": time.time(),
                "tool": tool.name,
                "args": args,
                "risk": tool.risk.label,
                "decision": verdict.decision.value,
                "reason": verdict.reason,
                "rule": verdict.rule,
            }
        )
        return verdict

    def grant_for_session(self, tool_name: str, allowed: bool = True) -> None:
        self.session_grants[tool_name] = allowed

    def revoke_session_grants(self) -> None:
        self.session_grants.clear()

    def describe_policy(self) -> dict[str, Any]:
        return {
            "mode": self.mode.value,
            "auto_approve_max_risk": self.auto_approve_max_risk.label,
            "session_grants": dict(self.session_grants),
            "rules": [
                {"tool": r.tool_pattern, "decision": r.decision.value, "path": r.path_pattern, "note": r.note}
                for r in self.rules
            ],
        }
