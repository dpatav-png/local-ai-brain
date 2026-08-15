"""Verification: "did the intended result actually happen?"

The agent does not get to say "Done!" on the strength of a tool returning ok.
After mutating work, each recorded expectation is re-checked against the *live*
filesystem. Plan -> Act -> Verify, not Think -> Act -> Pretend.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from .tools.filesystem import FileSystem


class CheckKind(str, Enum):
    EXISTS = "exists"
    NOT_EXISTS = "not_exists"
    IS_DIR = "is_dir"
    CONTENT_CONTAINS = "content_contains"
    COUNT_IN_DIR = "count_in_dir"


@dataclass
class Expectation:
    """A post-condition recorded when a mutating tool succeeds."""

    kind: CheckKind
    target: str
    detail: Any = None
    origin: str = ""  # which tool call created this expectation

    def describe(self) -> str:
        return {
            CheckKind.EXISTS: f"{self.target} exists",
            CheckKind.NOT_EXISTS: f"{self.target} no longer exists",
            CheckKind.IS_DIR: f"{self.target} is a folder",
            CheckKind.CONTENT_CONTAINS: f"{self.target} contains {self.detail!r}",
            CheckKind.COUNT_IN_DIR: f"{self.target} holds at least {self.detail} item(s)",
        }[self.kind]


@dataclass
class CheckResult:
    expectation: Expectation
    passed: bool
    observed: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "check": self.expectation.describe(),
            "passed": self.passed,
            "observed": self.observed,
            "origin": self.expectation.origin,
        }


@dataclass
class VerificationReport:
    checks: list[CheckResult] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks)

    @property
    def failures(self) -> list[CheckResult]:
        return [c for c in self.checks if not c.passed]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "total": len(self.checks),
            "failed": len(self.failures),
            "checks": [c.to_dict() for c in self.checks],
        }

    def summary(self) -> str:
        if not self.checks:
            return "Nothing to verify - no changes were made."
        if self.passed:
            return f"Verified: {len(self.checks)}/{len(self.checks)} checks passed."
        lines = [f"Verification FAILED: {len(self.failures)}/{len(self.checks)} checks did not pass."]
        lines.extend(f"  - {c.expectation.describe()} (observed: {c.observed})" for c in self.failures)
        return "\n".join(lines)


class Verifier:
    """Turns successful mutating tool calls into expectations, then re-checks them."""

    def __init__(self, fs: FileSystem) -> None:
        self.fs = fs
        self.expectations: list[Expectation] = []

    def reset(self) -> None:
        self.expectations.clear()

    def record(self, tool_name: str, args: dict[str, Any], data: Any) -> list[Expectation]:
        """Derive post-conditions from a tool call that reported success."""
        new: list[Expectation] = []
        d = data if isinstance(data, dict) else {}
        if tool_name == "create_folder":
            new.append(Expectation(CheckKind.IS_DIR, d.get("created", args.get("path", "")), origin=tool_name))
        elif tool_name == "move_file":
            dest = d.get("to") or args.get("destination", "")
            new.append(Expectation(CheckKind.EXISTS, dest, origin=tool_name))
            new.append(Expectation(CheckKind.NOT_EXISTS, args.get("source", ""), origin=tool_name))
        elif tool_name == "copy_file":
            dest = d.get("to") or args.get("destination", "")
            new.append(Expectation(CheckKind.EXISTS, dest, origin=tool_name))
            new.append(Expectation(CheckKind.EXISTS, args.get("source", ""), origin=tool_name))
        elif tool_name == "delete_file":
            new.append(Expectation(CheckKind.NOT_EXISTS, d.get("deleted", args.get("path", "")), origin=tool_name))
        elif tool_name == "write_file":
            new.append(Expectation(CheckKind.EXISTS, args.get("path", ""), origin=tool_name))
        self.expectations.extend(new)
        return new

    def check(self, expectation: Expectation) -> CheckResult:
        target = expectation.target
        if not target:
            return CheckResult(expectation, False, "no target recorded")
        try:
            if expectation.kind is CheckKind.EXISTS:
                ok = self.fs.exists(target)
                return CheckResult(expectation, ok, "found" if ok else "missing")
            if expectation.kind is CheckKind.NOT_EXISTS:
                ok = not self.fs.exists(target)
                return CheckResult(expectation, ok, "gone" if ok else "still present")
            if expectation.kind is CheckKind.IS_DIR:
                ok = self.fs.exists(target) and bool(getattr(self.fs, "is_dir", lambda p: True)(target))
                return CheckResult(expectation, ok, "is a folder" if ok else "not a folder")
            if expectation.kind is CheckKind.CONTENT_CONTAINS:
                text = self.fs.read(target)
                ok = str(expectation.detail) in text
                return CheckResult(expectation, ok, "substring found" if ok else "substring absent")
            if expectation.kind is CheckKind.COUNT_IN_DIR:
                n = len(self.fs.list_dir(target))
                ok = n >= int(expectation.detail or 0)
                return CheckResult(expectation, ok, f"{n} item(s)")
        except Exception as exc:  # noqa: BLE001 - a failed check is data, not a crash
            return CheckResult(expectation, False, f"{type(exc).__name__}: {exc}")
        return CheckResult(expectation, False, "unknown check kind")

    def verify_all(self) -> VerificationReport:
        return VerificationReport(checks=[self.check(e) for e in self.expectations])
