"""Protocol robustness against messy model output, and context budgeting."""

from __future__ import annotations

from brain.config import ContextConfig
from brain.context import ContextManager
from brain.memory.store import MemoryStore
from brain.protocol import SYSTEM_PROMPT, parse_decision
from brain.providers.base import extract_json
from brain.tools.file_tools import build_file_tools
from brain.tools.filesystem import VirtualFileSystem
from brain.tools.registry import ToolRegistry


# -- parsing ----------------------------------------------------------------


def test_clean_tool_call() -> None:
    d = parse_decision('{"action":"tool","tool":"search_files","args":{"query":"acme"},"reason":"look"}')
    assert d.action == "tool" and d.tool == "search_files" and d.args == {"query": "acme"}


def test_code_fenced_json_is_accepted() -> None:
    d = parse_decision('Sure!\n```json\n{"action":"respond","message":"hello"}\n```\nHope that helps.')
    assert d.action == "respond" and d.message == "hello"


def test_prose_wrapped_json_is_recovered() -> None:
    d = parse_decision('I think I should do this: {"action":"respond","message":"hi"} - done.')
    assert d.action == "respond" and d.message == "hi"


def test_alternative_key_names_are_tolerated() -> None:
    d = parse_decision('{"action":"tool_call","tool_name":"read_file","parameters":{"path":"/a"}}')
    assert d.action == "tool" and d.tool == "read_file" and d.args == {"path": "/a"}


def test_missing_action_is_inferred_from_shape() -> None:
    assert parse_decision('{"tool":"read_file","args":{"path":"/a"}}').action == "tool"
    assert parse_decision('{"message":"hello there"}').action == "respond"


def test_plain_prose_degrades_to_a_response() -> None:
    d = parse_decision("I could not think of any JSON, sorry.")
    assert d.action == "respond"
    assert d.parse_error is not None  # recorded, but not fatal


def test_empty_reply_is_an_error() -> None:
    assert parse_decision("").action == "error"


def test_tool_call_without_a_name_is_an_error() -> None:
    assert parse_decision('{"action":"tool","args":{}}').action == "error"


def test_remember_action() -> None:
    d = parse_decision('{"action":"remember","content":"user likes dosa","importance":0.9}')
    assert d.action == "remember" and d.importance == 0.9


def test_importance_is_clamped() -> None:
    assert parse_decision('{"action":"remember","content":"x","importance":8}').importance == 1.0


def test_extract_json_prefers_a_valid_object() -> None:
    assert extract_json('noise {"a": 1} noise') == {"a": 1}
    assert extract_json("no json at all") is None


# -- context ----------------------------------------------------------------


def _manager(**kw):
    store = MemoryStore(":memory:")
    tools = ToolRegistry(build_file_tools(VirtualFileSystem()))
    return store, ContextManager(store, tools, ContextConfig(**kw))


def test_context_contains_the_essentials() -> None:
    store, cm = _manager()
    built = cm.build("find my pdfs", SYSTEM_PROMPT)
    system = built.messages[0].content
    assert "AVAILABLE TOOLS" in system and "search_files" in system
    assert built.messages[-1].content == "find my pdfs"


def test_relevant_memory_is_injected() -> None:
    store, cm = _manager()
    store.remember("The user's main client is Acme Corp")
    store.remember("The user's favourite food is dosa")
    built = cm.build("who is my client?", SYSTEM_PROMPT)
    assert "Acme" in built.messages[0].content
    assert built.recalled_ids


def test_irrelevant_memory_is_left_out() -> None:
    store, cm = _manager()
    store.remember("The user's favourite food is dosa")
    built = cm.build("how many files are on this machine", SYSTEM_PROMPT)
    assert "dosa" not in built.messages[0].content


def test_conversation_history_is_included() -> None:
    store, cm = _manager()
    store.add_message("user", "hello there")
    store.add_message("assistant", "hi, how can I help?")
    built = cm.build("continue", SYSTEM_PROMPT)
    assert any("hi, how can I help?" in m.content for m in built.messages)


def test_budget_is_respected_and_tools_survive() -> None:
    """Even with a huge history, the tool list must stay in context."""
    store, cm = _manager(max_chars=4000)
    for i in range(60):
        store.add_message("user", f"message number {i} " + "x" * 300)
    built = cm.build("what now?", SYSTEM_PROMPT)
    assert built.total_chars <= 8000
    assert "AVAILABLE TOOLS" in built.messages[0].content


def test_observations_are_capped() -> None:
    store, cm = _manager(max_observations=3)
    built = cm.build("go on", SYSTEM_PROMPT, observations=[f"obs {i}" for i in range(10)])
    system = built.messages[0].content
    assert "obs 9" in system and "obs 0" not in system
