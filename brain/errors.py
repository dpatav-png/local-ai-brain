"""Structured error taxonomy.

Tools never raise raw exceptions at the agent loop. They return a typed failure
so the brain can reason about *what kind* of thing went wrong and choose a
recovery strategy: retry, change strategy, ask the user, or fail gracefully.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class ErrorCode(str, Enum):
    FILE_NOT_FOUND = "FILE_NOT_FOUND"
    DIR_NOT_FOUND = "DIR_NOT_FOUND"
    ALREADY_EXISTS = "ALREADY_EXISTS"
    PERMISSION_DENIED = "PERMISSION_DENIED"
    OUT_OF_SANDBOX = "OUT_OF_SANDBOX"
    INVALID_ARGUMENTS = "INVALID_ARGUMENTS"
    UNKNOWN_TOOL = "UNKNOWN_TOOL"
    TOOL_FAILED = "TOOL_FAILED"
    MODEL_UNAVAILABLE = "MODEL_UNAVAILABLE"
    MODEL_MALFORMED = "MODEL_MALFORMED"
    TIMEOUT = "TIMEOUT"
    CANCELLED = "CANCELLED"
    STEP_LIMIT = "STEP_LIMIT"
    VERIFICATION_FAILED = "VERIFICATION_FAILED"


#: Errors where retrying the exact same call could plausibly succeed.
RETRYABLE = {ErrorCode.TIMEOUT, ErrorCode.TOOL_FAILED, ErrorCode.MODEL_MALFORMED}

#: Errors that mean "the world isn't what the brain assumed" -> re-plan.
REPLANNABLE = {ErrorCode.FILE_NOT_FOUND, ErrorCode.DIR_NOT_FOUND, ErrorCode.ALREADY_EXISTS}

#: Errors that only the human can resolve.
NEEDS_USER = {ErrorCode.PERMISSION_DENIED, ErrorCode.OUT_OF_SANDBOX, ErrorCode.MODEL_UNAVAILABLE}


class Recovery(str, Enum):
    RETRY = "retry"
    REPLAN = "replan"
    ASK_USER = "ask_user"
    FAIL = "fail"


def recovery_for(code: ErrorCode) -> Recovery:
    """Map an error class onto the strategy the agent loop should take."""
    if code in RETRYABLE:
        return Recovery.RETRY
    if code in REPLANNABLE:
        return Recovery.REPLAN
    if code in NEEDS_USER:
        return Recovery.ASK_USER
    return Recovery.FAIL


@dataclass
class ToolError(Exception):
    """Raised inside tool implementations; converted to a ToolResult by the registry."""

    code: ErrorCode
    message: str
    hint: str | None = None

    def __str__(self) -> str:  # pragma: no cover - trivial
        return f"{self.code.value}: {self.message}"


class BrainError(Exception):
    """Unrecoverable internal error."""


class ProviderError(BrainError):
    def __init__(self, message: str, code: ErrorCode = ErrorCode.MODEL_UNAVAILABLE) -> None:
        super().__init__(message)
        self.code = code
