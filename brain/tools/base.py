"""Tool contract.

A tool is a plain Python callable plus metadata the brain can read:
name, description, JSON-ish parameter schema, and a risk level the permission
layer uses. Tools never talk to the model and never ask the user directly.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Callable

from ..errors import ErrorCode


class RiskLevel(IntEnum):
    """Risk drives the permission policy, not the tool's own opinion."""

    LOW = 1        # read file, get system info
    MEDIUM = 2     # create folder, copy file
    HIGH = 3       # move file, modify file
    CRITICAL = 4   # delete file, run program, system command

    @property
    def label(self) -> str:
        return {1: "low", 2: "medium", 3: "high", 4: "critical"}[int(self)]


@dataclass
class Param:
    name: str
    type: str = "string"
    description: str = ""
    required: bool = True
    default: Any = None


@dataclass
class ToolResult:
    ok: bool
    data: Any = None
    error_code: ErrorCode | None = None
    error: str | None = None
    hint: str | None = None
    duration_ms: float = 0.0
    tool: str = ""
    args: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"ok": self.ok, "tool": self.tool}
        if self.ok:
            d["data"] = self.data
        else:
            d["error_code"] = self.error_code.value if self.error_code else "TOOL_FAILED"
            d["error"] = self.error
            if self.hint:
                d["hint"] = self.hint
        return d

    @classmethod
    def success(cls, data: Any = None, **kw: Any) -> "ToolResult":
        return cls(ok=True, data=data, **kw)

    @classmethod
    def failure(cls, code: ErrorCode, message: str, hint: str | None = None, **kw: Any) -> "ToolResult":
        return cls(ok=False, error_code=code, error=message, hint=hint, **kw)


@dataclass
class Tool:
    name: str
    description: str
    fn: Callable[..., Any]
    params: list[Param] = field(default_factory=list)
    risk: RiskLevel = RiskLevel.LOW
    #: Tools that change the world need verification after execution.
    mutating: bool = False
    #: Human-readable template for permission prompts, e.g.
    #: "delete {count} files". Formatted with the call arguments.
    summary_template: str | None = None

    def signature(self) -> str:
        inner = ", ".join(
            f"{p.name}: {p.type}" + ("" if p.required else f" = {p.default!r}") for p in self.params
        )
        return f"{self.name}({inner})"

    def describe(self) -> str:
        lines = [f"- {self.signature()} [risk: {self.risk.label}]", f"    {self.description}"]
        for p in self.params:
            req = "required" if p.required else "optional"
            lines.append(f"    * {p.name} ({p.type}, {req}): {p.description}")
        return "\n".join(lines)

    def summarize_call(self, args: dict[str, Any]) -> str:
        if self.summary_template:
            try:
                return self.summary_template.format(**args)
            except (KeyError, IndexError):
                pass
        pretty = ", ".join(f"{k}={v!r}" for k, v in args.items())
        return f"{self.name}({pretty})"

    def validate(self, args: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
        """Coerce and check arguments. Returns (clean_args, error_message)."""
        clean: dict[str, Any] = {}
        known = {p.name for p in self.params}
        for p in self.params:
            if p.name in args and args[p.name] is not None:
                value = args[p.name]
                try:
                    if p.type == "integer":
                        value = int(value)
                    elif p.type == "number":
                        value = float(value)
                    elif p.type == "boolean":
                        if isinstance(value, str):
                            value = value.strip().lower() in ("true", "1", "yes", "y")
                        else:
                            value = bool(value)
                    elif p.type == "array" and isinstance(value, str):
                        value = [v.strip() for v in value.split(",") if v.strip()]
                    elif p.type == "string":
                        value = str(value)
                except (TypeError, ValueError):
                    return {}, f"parameter '{p.name}' should be {p.type}, got {value!r}"
                clean[p.name] = value
            elif p.required:
                return {}, f"missing required parameter '{p.name}'"
            elif p.default is not None:
                clean[p.name] = p.default
        unknown = set(args) - known
        if unknown:
            # Ignore extras rather than fail: local models love inventing keys.
            pass
        return clean, None

    def run(self, args: dict[str, Any]) -> ToolResult:
        from ..errors import ToolError  # local import to avoid cycles

        started = time.perf_counter()
        clean, err = self.validate(args)
        if err:
            return ToolResult.failure(
                ErrorCode.INVALID_ARGUMENTS,
                err,
                hint=f"Correct signature: {self.signature()}",
                tool=self.name,
                args=args,
                duration_ms=(time.perf_counter() - started) * 1000,
            )
        try:
            data = self.fn(**clean)
            result = ToolResult.success(data, tool=self.name, args=clean)
        except ToolError as exc:
            result = ToolResult.failure(exc.code, exc.message, exc.hint, tool=self.name, args=clean)
        except Exception as exc:  # noqa: BLE001 - tools must never crash the loop
            result = ToolResult.failure(
                ErrorCode.TOOL_FAILED, f"{type(exc).__name__}: {exc}", tool=self.name, args=clean
            )
        result.duration_ms = (time.perf_counter() - started) * 1000
        return result
