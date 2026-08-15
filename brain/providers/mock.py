"""Deterministic offline provider.

This is not a language model. It is a small rule-based "brain" that speaks the
exact same JSON protocol, so the entire agent loop - planning, tool calls,
permissions, verification, error recovery - can be exercised in CI and on
machines with no GPU. Swapping in :class:`OllamaProvider` changes nothing else.

It also doubles as a conformance harness: if a change to the loop breaks the
mock, it would have broken a real model too.
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable

from .base import AIProvider, Message, ModelResponse

Scenario = Callable[[str, list[Message]], dict[str, Any] | None]


def _last_user(messages: list[Message]) -> str:
    for msg in reversed(messages):
        if msg.role == "user":
            return msg.content
    return ""


def _observations(messages: list[Message]) -> str:
    for msg in messages:
        if msg.role == "system" and "OBSERVATIONS SO FAR" in msg.content:
            return msg.content
    return ""


def _memories(messages: list[Message]) -> list[str]:
    for msg in messages:
        if msg.role == "system" and "RELEVANT MEMORIES" in msg.content:
            block = msg.content.split("RELEVANT MEMORIES", 1)[1]
            block = block.split("\n\n", 1)[0]
            return [line.strip("- ").strip() for line in block.strip().splitlines() if line.strip().startswith("-")]
    return []


def _ran(observations: str, tool: str) -> bool:
    return f"[{tool}]" in observations


def _planned(observations: str) -> bool:
    """A plan is already in context - move on to executing it."""
    return "PLAN:" in observations


def _parse_first_json(text: str) -> dict[str, Any] | None:
    """Parse the first balanced JSON object appearing in ``text``."""
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    for i, ch in enumerate(text[start:], start):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[start : i + 1])
                except json.JSONDecodeError:
                    return None
    return None


def _unwrap(payload: dict[str, Any] | None) -> dict[str, Any]:
    """Tool results arrive as {"ok": true, "tool": ..., "data": {...}}."""
    if not payload:
        return {}
    data = payload.get("data")
    return data if isinstance(data, dict) else payload


def _last_result(observations: str) -> dict[str, Any]:
    """The payload of the most recent TOOL RESULT block."""
    chunks = observations.split("TOOL RESULT ")
    if len(chunks) < 2:
        return {}
    return _unwrap(_parse_first_json(chunks[-1]))


def _result_for(observations: str, tool: str) -> dict[str, Any]:
    """The payload of the most recent result for a specific tool."""
    for chunk in reversed(observations.split("TOOL RESULT ")):
        if chunk.startswith(f"[{tool}]"):
            return _unwrap(_parse_first_json(chunk))
    return {}


class MockProvider(AIProvider):
    """Scripted brain covering the V0.1 demo paths."""

    name = "mock"
    is_cloud = False

    def __init__(self, scenarios: list[Scenario] | None = None) -> None:
        self.calls: list[list[Message]] = []
        self.scenarios: list[Scenario] = scenarios or []
        #: Test hook: force the next N replies to be malformed.
        self.malformed_next = 0

    def complete(self, messages: list[Message], **kwargs: Any) -> ModelResponse:
        self.calls.append(messages)
        if self.malformed_next > 0:
            self.malformed_next -= 1
            return ModelResponse(text="Sure! I'll get right on that.", raw={"mock": "malformed"})
        user = _last_user(messages)
        obs = _observations(messages)
        for scenario in self.scenarios:
            reply = scenario(user, messages)
            if reply is not None:
                return ModelResponse(text=json.dumps(reply), raw={"mock": "scenario"})
        return ModelResponse(text=json.dumps(self._decide(user, obs, messages)), raw={"mock": "builtin"})

    # -- the scripted policy ----------------------------------------------
    def _decide(self, user: str, obs: str, messages: list[Message]) -> dict[str, Any]:
        text = user.lower()

        # "Remember that ..." -> store a durable memory.
        if match := re.match(r"\s*(?:please\s+)?remember(?:\s+that)?[:,]?\s+(.+)", user, re.IGNORECASE):
            fact = match.group(1).strip().rstrip(".")
            return {
                "action": "remember",
                "content": fact,
                "importance": 0.8,
                "message": f"Got it - I'll remember that {fact}.",
            }

        # Recall questions answered from injected memories.
        if any(k in text for k in ("what project", "what am i working on", "what do you remember", "who is my client")):
            mems = _memories(messages)
            if mems:
                return {
                    "action": "respond",
                    "message": "From what you've told me before: " + "; ".join(mems[:3]) + ".",
                }
            return {"action": "respond", "message": "I don't have anything stored about that yet."}

        # Duplicate cleanup: plan -> find -> delete -> report.
        if "duplicate" in text or ("clean" in text and "download" in text):
            if not _planned(obs):
                return {
                    "action": "plan",
                    "goal": "Remove duplicate files from Downloads",
                    "rationale": "Find identical files first, then delete only the redundant copies.",
                    "steps": [
                        {"description": "Scan Downloads for byte-identical duplicates", "tool": "find_duplicates", "args": {"path": "/Downloads"}},
                        {"description": "Delete each redundant copy, keeping one of each", "tool": "delete_file", "args": {}},
                        {"description": "Report what was removed", "tool": None, "args": {}},
                    ],
                    "success_criteria": ["Each duplicate group keeps exactly one file", "No kept file was deleted"],
                }
            if not _ran(obs, "find_duplicates"):
                return {
                    "action": "tool",
                    "tool": "find_duplicates",
                    "args": {"path": "/Downloads"},
                    "reason": "Scanning for byte-identical duplicate files.",
                }
            pending = self._pending_deletions(obs)
            if pending:
                return {
                    "action": "tool",
                    "tool": "delete_file",
                    "args": {"path": pending[0]},
                    "reason": "This file is a byte-identical duplicate of one we're keeping.",
                }
            return {"action": "respond", "message": self._duplicate_report(obs)}

        # PDF organisation: the canonical plan -> act -> verify demo.
        if "pdf" in text and any(k in text for k in ("move", "organi", "into", "folder")):
            if not _planned(obs):
                return {
                    "action": "plan",
                    "goal": "Move all PDFs into Documents/PDF",
                    "rationale": "Locate the PDFs, make the destination, then move them and confirm they arrived.",
                    "steps": [
                        {"description": "Find every PDF on the machine", "tool": "search_files", "args": {"extension": "pdf"}},
                        {"description": "Create the destination folder", "tool": "create_folder", "args": {"path": "/Documents/PDF"}},
                        {"description": "Move each PDF into it", "tool": "move_file", "args": {}},
                        {"description": "Confirm the files are in the destination", "tool": None, "args": {}},
                    ],
                    "success_criteria": ["/Documents/PDF exists", "Every PDF found is present in /Documents/PDF"],
                }
            if not _ran(obs, "search_files"):
                return {
                    "action": "tool",
                    "tool": "search_files",
                    "args": {"extension": "pdf"},
                    "reason": "Locating every PDF before moving anything.",
                }
            if not _ran(obs, "create_folder"):
                return {
                    "action": "tool",
                    "tool": "create_folder",
                    "args": {"path": "/Documents/PDF"},
                    "reason": "The PDFs need a destination folder to move into.",
                }
            pending = self._pending_moves(obs)
            if pending:
                return {
                    "action": "tool",
                    "tool": "move_file",
                    "args": {"source": pending[0], "destination": "/Documents/PDF"},
                    "reason": "Moving this PDF into the destination folder.",
                }
            moved = self._moved_files(obs)
            return {
                "action": "respond",
                "message": f"Moved {len(moved)} PDF file(s) into /Documents/PDF: " + ", ".join(moved) + ".",
            }

        # Find-my-project style questions.
        if any(k in text for k in ("find", "where", "search", "look for")):
            if not _ran(obs, "search_files"):
                query = self._guess_query(user)
                return {
                    "action": "tool",
                    "tool": "search_files",
                    "args": {"query": query, "content": True},
                    "reason": f"Searching local files for '{query}'.",
                }
            files = _result_for(obs, "search_files").get("files", [])
            if not files:
                return {"action": "respond", "message": "I searched the whole workspace and found no matching files."}
            listing = ", ".join(f["path"] for f in files[:8])
            return {"action": "respond", "message": f"Found {len(files)} matching file(s): {listing}."}

        if "system" in text or "how many files" in text:
            if not _ran(obs, "get_system_info"):
                return {"action": "tool", "tool": "get_system_info", "args": {}, "reason": "Reading environment details."}
            info = _result_for(obs, "get_system_info")
            return {
                "action": "respond",
                "message": f"You're on {info.get('os')} with {info.get('file_count')} files in the workspace ({info.get('filesystem')} filesystem).",
            }

        if _ran(obs, "read_file"):
            result = _result_for(obs, "read_file")
            return {"action": "respond", "message": f"Here's what {result.get('path')} contains:\n\n{result.get('content','')[:600]}"}

        if "read" in text:
            path = self._guess_path(user)
            if path:
                return {"action": "tool", "tool": "read_file", "args": {"path": path}, "reason": "Reading the requested file."}

        return {
            "action": "respond",
            "message": "I'm your local AI brain. I can search and read your files, organise them, remove duplicates, and remember things about your projects - all on this device. What would you like to do?",
        }

    # -- helpers -----------------------------------------------------------
    @staticmethod
    def _guess_query(user: str) -> str:
        text = re.sub(r"[^a-z0-9 ]", " ", user.lower())
        stop = {
            "find", "all", "the", "files", "file", "related", "to", "my", "me", "where", "is", "that",
            "search", "for", "look", "a", "an", "of", "on", "in", "please", "can", "you", "i", "worked",
            "last", "month", "project",
        }
        words = [w for w in text.split() if w and w not in stop]
        return words[0] if words else ""

    @staticmethod
    def _guess_path(user: str) -> str | None:
        match = re.search(r"(/[\w./ -]+\.\w+)", user)
        return match.group(1).strip() if match else None

    @staticmethod
    def _duplicate_groups(obs: str) -> list[dict[str, Any]]:
        return _result_for(obs, "find_duplicates").get("groups", [])

    def _pending_deletions(self, obs: str) -> list[str]:
        """Duplicates the scan flagged that we have not yet attempted to delete."""
        planned = [d for g in self._duplicate_groups(obs) for d in g.get("duplicates", [])]
        deleted = set(re.findall(r'"deleted": "([^"]+)"', obs))
        declined = set(re.findall(r"DECLINED by user: DELETE ([^\n]+?) -", obs))
        failed = set(re.findall(r'"path": "([^"]+)"[^{]*?"ok": false', obs))
        attempted = deleted | declined | failed
        return [p for p in planned if p not in attempted]

    def _duplicate_report(self, obs: str) -> str:
        deleted = re.findall(r'"deleted": "([^"]+)"', obs)
        declined = re.findall(r"DECLINED by user: DELETE ([^\n]+?) -", obs)
        parts = []
        if deleted:
            parts.append(f"Removed {len(deleted)} duplicate file(s): " + ", ".join(deleted) + ".")
        if declined:
            parts.append(f"Left {len(declined)} alone because you declined: " + ", ".join(declined) + ".")
        if not parts:
            parts.append("No duplicates were removed.")
        return " ".join(parts)

    @staticmethod
    def _found_pdfs(obs: str) -> list[str]:
        return re.findall(r'"path": "([^"]+\.pdf)"', obs)

    @staticmethod
    def _moved_files(obs: str) -> list[str]:
        return re.findall(r'"moved": "([^"]+)"', obs)

    def _pending_moves(self, obs: str) -> list[str]:
        found = [p for p in self._found_pdfs(obs) if not p.startswith("/Documents/PDF")]
        attempted = set(re.findall(r'"source": "([^"]+)"', obs)) | set(self._moved_files(obs))
        attempted |= set(re.findall(r"DECLINED by user: move_file\(source='([^']+)'", obs))
        attempted |= set(re.findall(r"move_file\(source='([^']+)'", obs))
        seen: list[str] = []
        for path in found:
            if path not in attempted and path not in seen:
                seen.append(path)
        return seen
