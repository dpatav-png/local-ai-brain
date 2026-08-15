"""Tools, the filesystem backends, and the sandbox boundary."""

from __future__ import annotations

import pytest

from brain.errors import ErrorCode
from brain.tools.base import Param, RiskLevel, Tool
from brain.tools.file_tools import build_file_tools
from brain.tools.filesystem import DEMO_TREE, RealFileSystem, VirtualFileSystem
from brain.tools.registry import ToolRegistry


@pytest.fixture()
def registry() -> ToolRegistry:
    return ToolRegistry(build_file_tools(VirtualFileSystem(DEMO_TREE)))


def test_search_by_extension(registry: ToolRegistry) -> None:
    res = registry.execute("search_files", {"extension": "pdf"})
    assert res.ok
    assert res.data["count"] == 3
    assert all(f["ext"] == ".pdf" for f in res.data["files"])


def test_search_by_content(registry: ToolRegistry) -> None:
    res = registry.execute("search_files", {"query": "acme", "content": True})
    assert res.ok and res.data["count"] > 0


def test_read_missing_file_returns_typed_error(registry: ToolRegistry) -> None:
    res = registry.execute("read_file", {"path": "/nope.pdf"})
    assert not res.ok
    assert res.error_code is ErrorCode.FILE_NOT_FOUND


def test_unknown_tool_suggests_a_close_match(registry: ToolRegistry) -> None:
    res = registry.execute("read_fil", {"path": "/x"})
    assert res.error_code is ErrorCode.UNKNOWN_TOOL
    assert "read_file" in (res.hint or "")


def test_missing_required_argument(registry: ToolRegistry) -> None:
    res = registry.execute("read_file", {})
    assert res.error_code is ErrorCode.INVALID_ARGUMENTS
    assert "path" in (res.error or "")


def test_arguments_are_coerced(registry: ToolRegistry) -> None:
    res = registry.execute("search_files", {"extension": "pdf", "limit": "2", "content": "false"})
    assert res.ok and res.data["count"] == 2


def test_move_then_verify_destination(registry: ToolRegistry) -> None:
    registry.execute("create_folder", {"path": "/Documents/PDF"})
    res = registry.execute("move_file", {"source": "/Downloads/contract_v2.pdf", "destination": "/Documents/PDF"})
    assert res.ok
    assert res.data["to"] == "/Documents/PDF/contract_v2.pdf"
    assert not registry.execute("read_file", {"path": "/Downloads/contract_v2.pdf"}).ok


def test_move_refuses_to_overwrite(registry: ToolRegistry) -> None:
    registry.execute("copy_file", {"source": "/Downloads/notes.txt", "destination": "/Downloads/copy.txt"})
    res = registry.execute("move_file", {"source": "/Downloads/notes.txt", "destination": "/Downloads/copy.txt"})
    assert res.error_code is ErrorCode.ALREADY_EXISTS


def test_create_existing_folder_errors(registry: ToolRegistry) -> None:
    registry.execute("create_folder", {"path": "/New"})
    assert registry.execute("create_folder", {"path": "/New"}).error_code is ErrorCode.ALREADY_EXISTS


def test_delete_non_empty_folder_is_refused(registry: ToolRegistry) -> None:
    res = registry.execute("delete_file", {"path": "/Downloads"})
    assert res.error_code is ErrorCode.INVALID_ARGUMENTS


def test_find_duplicates_groups_identical_files(registry: ToolRegistry) -> None:
    res = registry.execute("find_duplicates", {"path": "/Downloads"})
    assert res.ok
    assert res.data["duplicate_count"] == 2
    for group in res.data["groups"]:
        assert group["keep"] not in group["duplicates"]


def test_risk_levels_are_declared_in_code() -> None:
    tools = {t.name: t for t in build_file_tools(VirtualFileSystem())}
    assert tools["read_file"].risk is RiskLevel.LOW
    assert tools["delete_file"].risk is RiskLevel.CRITICAL
    assert tools["delete_file"].mutating is True
    assert tools["read_file"].mutating is False


def test_tool_never_raises_out_of_run() -> None:
    def boom() -> None:
        raise RuntimeError("kaboom")

    tool = Tool(name="boom", description="explodes", fn=boom)
    res = tool.run({})
    assert not res.ok and res.error_code is ErrorCode.TOOL_FAILED
    assert "kaboom" in (res.error or "")


def test_tool_description_lists_parameters() -> None:
    tool = Tool(
        name="demo", description="demo tool", fn=lambda x: x,
        params=[Param("x", "string", "the input")], risk=RiskLevel.MEDIUM,
    )
    text = tool.describe()
    assert "demo(x: string)" in text and "risk: medium" in text


# -- real filesystem sandbox ------------------------------------------------


def test_real_fs_blocks_path_escape(tmp_path) -> None:
    fs = RealFileSystem(tmp_path / "ws")
    tools = ToolRegistry(build_file_tools(fs))
    res = tools.execute("read_file", {"path": "../../../../etc/passwd"})
    assert res.error_code in (ErrorCode.OUT_OF_SANDBOX, ErrorCode.FILE_NOT_FOUND)
    assert "/etc/passwd" not in str(res.data)


def test_real_fs_round_trip(tmp_path) -> None:
    fs = RealFileSystem(tmp_path / "ws")
    tools = ToolRegistry(build_file_tools(fs))
    assert tools.execute("write_file", {"path": "/notes.txt", "content": "hello disk"}).ok
    assert tools.execute("read_file", {"path": "/notes.txt"}).data["content"] == "hello disk"
    assert tools.execute("create_folder", {"path": "/sub"}).ok
    assert tools.execute("move_file", {"source": "/notes.txt", "destination": "/sub"}).ok
    assert (tmp_path / "ws" / "sub" / "notes.txt").exists()


def test_real_fs_write_refuses_overwrite(tmp_path) -> None:
    fs = RealFileSystem(tmp_path / "ws")
    tools = ToolRegistry(build_file_tools(fs))
    tools.execute("write_file", {"path": "/a.txt", "content": "one"})
    assert tools.execute("write_file", {"path": "/a.txt", "content": "two"}).error_code is ErrorCode.ALREADY_EXISTS
    assert (tmp_path / "ws" / "a.txt").read_text() == "one"
