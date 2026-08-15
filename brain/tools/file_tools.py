"""The V0.1 tool set.

Every tool works identically against the virtual (simulated) filesystem and the
real sandboxed one, because both implement :class:`FileSystem`.
"""

from __future__ import annotations

import hashlib
import platform
from pathlib import PurePosixPath
from typing import Any

from ..errors import ErrorCode, ToolError
from .base import Param, RiskLevel, Tool
from .filesystem import FileSystem, VirtualFileSystem

MAX_READ_CHARS = 4000


def build_file_tools(fs: FileSystem) -> list[Tool]:
    """Create the standard file tools bound to a filesystem backend."""

    # -- search_files ------------------------------------------------------
    def search_files(
        query: str = "", path: str = "/", extension: str = "", limit: int = 50, content: bool = False
    ) -> dict[str, Any]:
        results = []
        q = query.lower().strip()
        ext = extension.lower().strip()
        if ext and not ext.startswith("."):
            ext = "." + ext
        for info in fs.walk(path):
            if ext and info.ext != ext:
                continue
            if q:
                name = PurePosixPath(info.path).name.lower()
                matched = q in name or q in info.path.lower()
                if not matched and content:
                    try:
                        matched = q in fs.read(info.path).lower()
                    except ToolError:
                        matched = False
                if not matched:
                    continue
            results.append(info.to_dict())
            if len(results) >= limit:
                break
        return {"count": len(results), "root": path, "files": results}

    # -- read_file ---------------------------------------------------------
    def read_file(path: str, max_chars: int = MAX_READ_CHARS) -> dict[str, Any]:
        text = fs.read(path)
        truncated = len(text) > max_chars
        return {
            "path": path,
            "content": text[:max_chars],
            "truncated": truncated,
            "chars": len(text),
        }

    # -- create_folder -----------------------------------------------------
    def create_folder(path: str) -> dict[str, Any]:
        fs.mkdir(path)
        return {"created": path}

    # -- move_file ---------------------------------------------------------
    def _final_destination(source: str, destination: str) -> str:
        """Where a file actually lands: moving into a folder keeps its name.

        Resolved *before* the operation, so verification checks the real file
        path rather than the (already existing) destination folder.
        """
        is_dir = bool(getattr(fs, "is_dir", lambda p: False)(destination))
        if is_dir:
            return str(PurePosixPath(destination) / PurePosixPath(source).name)
        return destination

    def move_file(source: str, destination: str) -> dict[str, Any]:
        final = _final_destination(source, destination)
        fs.move(source, destination)
        return {"moved": source, "to": final}

    # -- copy_file ---------------------------------------------------------
    def copy_file(source: str, destination: str) -> dict[str, Any]:
        final = _final_destination(source, destination)
        fs.copy(source, destination)
        return {"copied": source, "to": final}

    # -- delete_file -------------------------------------------------------
    def delete_file(path: str) -> dict[str, Any]:
        fs.delete(path)
        return {"deleted": path}

    # -- find_duplicates ---------------------------------------------------
    def find_duplicates(path: str = "/") -> dict[str, Any]:
        by_hash: dict[str, list[str]] = {}
        for info in fs.walk(path):
            try:
                digest = hashlib.blake2b(fs.read(info.path).encode("utf-8"), digest_size=16).hexdigest()
            except ToolError:
                continue
            by_hash.setdefault(digest, []).append(info.path)
        groups = [
            {"hash": h, "files": sorted(paths), "keep": sorted(paths)[0], "duplicates": sorted(paths)[1:]}
            for h, paths in by_hash.items()
            if len(paths) > 1
        ]
        return {"group_count": len(groups), "duplicate_count": sum(len(g["duplicates"]) for g in groups), "groups": groups}

    # -- get_system_info ---------------------------------------------------
    def get_system_info() -> dict[str, Any]:
        all_files = fs.walk("/")
        exts: dict[str, int] = {}
        for f in all_files:
            exts[f.ext or "(none)"] = exts.get(f.ext or "(none)", 0) + 1
        return {
            "os": platform.system(),
            "python": platform.python_version(),
            "filesystem": "simulated" if isinstance(fs, VirtualFileSystem) else "real (sandboxed)",
            "file_count": len(all_files),
            "total_bytes": sum(f.size for f in all_files),
            "extensions": dict(sorted(exts.items(), key=lambda kv: -kv[1])),
        }

    # -- list_folder -------------------------------------------------------
    def list_folder(path: str = "/") -> dict[str, Any]:
        entries = fs.list_dir(path)
        return {"path": path, "count": len(entries), "entries": [e.to_dict() for e in entries]}

    # -- write_file --------------------------------------------------------
    def write_file(path: str, content: str) -> dict[str, Any]:
        if fs.exists(path):
            raise ToolError(
                ErrorCode.ALREADY_EXISTS,
                f"{path} already exists",
                hint="Use a different name, or delete the existing file first.",
            )
        written = fs.write(path, content)
        return {"path": path, "bytes": written}

    return [
        Tool(
            name="search_files",
            description="Find files by name fragment, extension, or (optionally) content. Start here when the user refers to files vaguely.",
            fn=search_files,
            params=[
                Param("query", "string", "Text to match in the file name or path", required=False, default=""),
                Param("path", "string", "Folder to search under", required=False, default="/"),
                Param("extension", "string", "Filter by extension, e.g. 'pdf'", required=False, default=""),
                Param("limit", "integer", "Max results", required=False, default=50),
                Param("content", "boolean", "Also search inside file contents", required=False, default=False),
            ],
            risk=RiskLevel.LOW,
            summary_template="search for files matching '{query}'",
        ),
        Tool(
            name="list_folder",
            description="List the direct contents of a folder.",
            fn=list_folder,
            params=[Param("path", "string", "Folder path", required=False, default="/")],
            risk=RiskLevel.LOW,
            summary_template="list the contents of {path}",
        ),
        Tool(
            name="read_file",
            description="Read the text content of a file.",
            fn=read_file,
            params=[
                Param("path", "string", "File to read"),
                Param("max_chars", "integer", "Truncate after this many characters", required=False, default=MAX_READ_CHARS),
            ],
            risk=RiskLevel.LOW,
            summary_template="read {path}",
        ),
        Tool(
            name="find_duplicates",
            description="Detect byte-identical duplicate files, grouped, with a suggested file to keep.",
            fn=find_duplicates,
            params=[Param("path", "string", "Folder to scan", required=False, default="/")],
            risk=RiskLevel.LOW,
            summary_template="scan {path} for duplicate files",
        ),
        Tool(
            name="get_system_info",
            description="Summarise the environment: OS, file counts, extension breakdown.",
            fn=get_system_info,
            params=[],
            risk=RiskLevel.LOW,
            summary_template="read basic system information",
        ),
        Tool(
            name="create_folder",
            description="Create a new folder (parents are created automatically).",
            fn=create_folder,
            params=[Param("path", "string", "Folder path to create")],
            risk=RiskLevel.MEDIUM,
            mutating=True,
            summary_template="create the folder {path}",
        ),
        Tool(
            name="copy_file",
            description="Copy a file to a new location.",
            fn=copy_file,
            params=[Param("source", "string", "File to copy"), Param("destination", "string", "Destination path or folder")],
            risk=RiskLevel.MEDIUM,
            mutating=True,
            summary_template="copy {source} to {destination}",
        ),
        Tool(
            name="write_file",
            description="Create a new text file. Fails if the path already exists.",
            fn=write_file,
            params=[Param("path", "string", "File path"), Param("content", "string", "Text content")],
            risk=RiskLevel.HIGH,
            mutating=True,
            summary_template="write a new file at {path}",
        ),
        Tool(
            name="move_file",
            description="Move or rename a file.",
            fn=move_file,
            params=[Param("source", "string", "File to move"), Param("destination", "string", "Destination path or folder")],
            risk=RiskLevel.HIGH,
            mutating=True,
            summary_template="move {source} to {destination}",
        ),
        Tool(
            name="delete_file",
            description="Permanently delete a file or an empty folder.",
            fn=delete_file,
            params=[Param("path", "string", "Path to delete")],
            risk=RiskLevel.CRITICAL,
            mutating=True,
            summary_template="DELETE {path}",
        ),
    ]
