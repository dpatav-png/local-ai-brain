"""Tool registry - the only place that knows how to execute a tool call."""

from __future__ import annotations

import difflib
from typing import Any, Iterable

from ..errors import ErrorCode
from .base import Tool, ToolResult


class ToolRegistry:
    def __init__(self, tools: Iterable[Tool] | None = None) -> None:
        self._tools: dict[str, Tool] = {}
        for tool in tools or []:
            self.register(tool)

    def register(self, tool: Tool) -> Tool:
        self._tools[tool.name] = tool
        return tool

    def unregister(self, name: str) -> None:
        self._tools.pop(name, None)

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def __contains__(self, name: object) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)

    def names(self) -> list[str]:
        return sorted(self._tools)

    def all(self) -> list[Tool]:
        return [self._tools[n] for n in sorted(self._tools)]

    def describe(self) -> str:
        return "\n".join(tool.describe() for tool in self.all())

    def execute(self, name: str, args: dict[str, Any] | None = None) -> ToolResult:
        args = args or {}
        tool = self._tools.get(name)
        if tool is None:
            close = difflib.get_close_matches(name, self.names(), n=1, cutoff=0.6)
            hint = f"Did you mean '{close[0]}'?" if close else f"Available tools: {', '.join(self.names())}"
            return ToolResult.failure(
                ErrorCode.UNKNOWN_TOOL, f"No tool named '{name}'.", hint=hint, tool=name, args=args
            )
        return tool.run(args)
