"""Filesystem backends.

V0.1 deliberately runs against a **simulated** filesystem so the brain can be
exercised - including destructive operations - without touching the user's real
data. :class:`RealFileSystem` implements the same interface and is sandboxed to
a single root, so promoting the brain to real files later is a one-line swap in
the app wiring, not a rewrite of the tools.
"""

from __future__ import annotations

import fnmatch
import shutil
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from ..errors import ErrorCode, ToolError


@dataclass
class FileInfo:
    path: str
    is_dir: bool
    size: int = 0
    modified: float = 0.0
    ext: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "type": "dir" if self.is_dir else "file",
            "size": self.size,
            "ext": self.ext,
            "modified": self.modified,
        }


class FileSystem(ABC):
    """Minimal FS surface the file tools depend on."""

    @abstractmethod
    def exists(self, path: str) -> bool: ...
    @abstractmethod
    def info(self, path: str) -> FileInfo: ...
    @abstractmethod
    def list_dir(self, path: str) -> list[FileInfo]: ...
    @abstractmethod
    def walk(self, root: str = "/") -> list[FileInfo]: ...
    @abstractmethod
    def read(self, path: str) -> str: ...
    @abstractmethod
    def write(self, path: str, content: str) -> int: ...
    @abstractmethod
    def mkdir(self, path: str) -> None: ...
    @abstractmethod
    def move(self, src: str, dst: str) -> None: ...
    @abstractmethod
    def copy(self, src: str, dst: str) -> None: ...
    @abstractmethod
    def delete(self, path: str) -> None: ...


def _norm(path: str) -> str:
    p = PurePosixPath("/" + str(path).replace("\\", "/").strip())
    parts: list[str] = []
    for part in p.parts[1:]:
        if part == ".":
            continue
        if part == "..":
            if parts:
                parts.pop()
            continue
        parts.append(part)
    return "/" + "/".join(parts)


class VirtualFileSystem(FileSystem):
    """In-memory filesystem used by the simulated tools."""

    def __init__(self, tree: dict[str, str] | None = None) -> None:
        self._files: dict[str, str] = {}
        self._dirs: set[str] = {"/"}
        self._mtimes: dict[str, float] = {}
        self._clock = time.time() - 86400 * 30
        for path, content in (tree or {}).items():
            self.write(path, content)

    # -- helpers -----------------------------------------------------------
    def _tick(self) -> float:
        self._clock += 3600
        return self._clock

    def _ensure_parents(self, path: str) -> None:
        parts = _norm(path).strip("/").split("/")
        for i in range(1, len(parts)):
            self._dirs.add("/" + "/".join(parts[:i]))

    def snapshot(self) -> dict[str, Any]:
        return {
            "files": dict(self._files),
            "dirs": sorted(self._dirs),
            "mtimes": dict(self._mtimes),
        }

    def restore(self, snap: dict[str, Any]) -> None:
        self._files = dict(snap["files"])
        self._dirs = set(snap["dirs"])
        self._mtimes = dict(snap["mtimes"])

    # -- FileSystem --------------------------------------------------------
    def exists(self, path: str) -> bool:
        p = _norm(path)
        return p in self._files or p in self._dirs

    def is_dir(self, path: str) -> bool:
        return _norm(path) in self._dirs

    def info(self, path: str) -> FileInfo:
        p = _norm(path)
        if p in self._dirs:
            return FileInfo(path=p, is_dir=True, modified=self._mtimes.get(p, self._clock))
        if p in self._files:
            content = self._files[p]
            return FileInfo(
                path=p,
                is_dir=False,
                size=len(content.encode("utf-8")),
                modified=self._mtimes.get(p, self._clock),
                ext=PurePosixPath(p).suffix.lower(),
            )
        raise ToolError(ErrorCode.FILE_NOT_FOUND, f"No such file or directory: {p}")

    def list_dir(self, path: str) -> list[FileInfo]:
        p = _norm(path)
        if p not in self._dirs:
            raise ToolError(ErrorCode.DIR_NOT_FOUND, f"No such directory: {p}")
        prefix = p.rstrip("/") + "/"
        seen: dict[str, FileInfo] = {}
        for d in self._dirs:
            if d.startswith(prefix) and "/" not in d[len(prefix) :] and d != p:
                seen[d] = self.info(d)
        for f in self._files:
            if f.startswith(prefix) and "/" not in f[len(prefix) :]:
                seen[f] = self.info(f)
        return sorted(seen.values(), key=lambda i: (not i.is_dir, i.path))

    def walk(self, root: str = "/") -> list[FileInfo]:
        r = _norm(root)
        prefix = "/" if r == "/" else r + "/"
        out = [self.info(f) for f in self._files if f.startswith(prefix) or r == "/"]
        return sorted(out, key=lambda i: i.path)

    def read(self, path: str) -> str:
        p = _norm(path)
        if p in self._dirs:
            raise ToolError(ErrorCode.INVALID_ARGUMENTS, f"{p} is a directory, not a file")
        if p not in self._files:
            raise ToolError(ErrorCode.FILE_NOT_FOUND, f"No such file: {p}")
        return self._files[p]

    def write(self, path: str, content: str) -> int:
        p = _norm(path)
        if p in self._dirs:
            raise ToolError(ErrorCode.INVALID_ARGUMENTS, f"{p} is a directory")
        self._ensure_parents(p)
        self._files[p] = content
        self._mtimes[p] = self._tick()
        return len(content.encode("utf-8"))

    def mkdir(self, path: str) -> None:
        p = _norm(path)
        if p in self._files:
            raise ToolError(ErrorCode.ALREADY_EXISTS, f"A file already exists at {p}")
        if p in self._dirs:
            raise ToolError(ErrorCode.ALREADY_EXISTS, f"Directory already exists: {p}")
        self._ensure_parents(p)
        self._dirs.add(p)
        self._mtimes[p] = self._tick()

    def move(self, src: str, dst: str) -> None:
        s, d = _norm(src), _norm(dst)
        if s not in self._files:
            raise ToolError(ErrorCode.FILE_NOT_FOUND, f"No such file: {s}")
        if d in self._dirs:
            d = _norm(f"{d}/{PurePosixPath(s).name}")
        if d in self._files:
            raise ToolError(ErrorCode.ALREADY_EXISTS, f"Destination already exists: {d}")
        self._ensure_parents(d)
        self._files[d] = self._files.pop(s)
        self._mtimes[d] = self._tick()
        self._mtimes.pop(s, None)

    def copy(self, src: str, dst: str) -> None:
        s, d = _norm(src), _norm(dst)
        if s not in self._files:
            raise ToolError(ErrorCode.FILE_NOT_FOUND, f"No such file: {s}")
        if d in self._dirs:
            d = _norm(f"{d}/{PurePosixPath(s).name}")
        if d in self._files:
            raise ToolError(ErrorCode.ALREADY_EXISTS, f"Destination already exists: {d}")
        self._ensure_parents(d)
        self._files[d] = self._files[s]
        self._mtimes[d] = self._tick()

    def delete(self, path: str) -> None:
        p = _norm(path)
        if p in self._files:
            del self._files[p]
            self._mtimes.pop(p, None)
            return
        if p in self._dirs:
            if any(f.startswith(p.rstrip("/") + "/") for f in self._files):
                raise ToolError(ErrorCode.INVALID_ARGUMENTS, f"Directory not empty: {p}")
            self._dirs.discard(p)
            return
        raise ToolError(ErrorCode.FILE_NOT_FOUND, f"No such file or directory: {p}")

    def glob(self, pattern: str, root: str = "/") -> list[FileInfo]:
        out = []
        for f in self._files:
            if fnmatch.fnmatch(f, pattern) or fnmatch.fnmatch(PurePosixPath(f).name, pattern):
                out.append(self.info(f))
        return sorted(out, key=lambda i: i.path)


class RealFileSystem(FileSystem):
    """Real disk access, hard-sandboxed to ``root``.

    Any path that escapes the root raises OUT_OF_SANDBOX - the model cannot
    talk its way past this, because resolution happens here, not in the prompt.
    """

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _resolve(self, path: str) -> Path:
        candidate = (self.root / _norm(path).lstrip("/")).resolve()
        if candidate != self.root and self.root not in candidate.parents:
            raise ToolError(
                ErrorCode.OUT_OF_SANDBOX,
                f"Path {path} is outside the permitted workspace",
                hint=f"Workspace root is {self.root}",
            )
        return candidate

    def _rel(self, p: Path) -> str:
        return "/" + str(p.relative_to(self.root)) if p != self.root else "/"

    def _info(self, p: Path) -> FileInfo:
        st = p.stat()
        return FileInfo(
            path=self._rel(p),
            is_dir=p.is_dir(),
            size=0 if p.is_dir() else st.st_size,
            modified=st.st_mtime,
            ext=p.suffix.lower(),
        )

    def exists(self, path: str) -> bool:
        return self._resolve(path).exists()

    def is_dir(self, path: str) -> bool:
        return self._resolve(path).is_dir()

    def info(self, path: str) -> FileInfo:
        p = self._resolve(path)
        if not p.exists():
            raise ToolError(ErrorCode.FILE_NOT_FOUND, f"No such file or directory: {path}")
        return self._info(p)

    def list_dir(self, path: str) -> list[FileInfo]:
        p = self._resolve(path)
        if not p.is_dir():
            raise ToolError(ErrorCode.DIR_NOT_FOUND, f"No such directory: {path}")
        return sorted((self._info(c) for c in p.iterdir()), key=lambda i: (not i.is_dir, i.path))

    def walk(self, root: str = "/") -> list[FileInfo]:
        p = self._resolve(root)
        return sorted((self._info(c) for c in p.rglob("*") if c.is_file()), key=lambda i: i.path)

    def read(self, path: str) -> str:
        p = self._resolve(path)
        if not p.exists():
            raise ToolError(ErrorCode.FILE_NOT_FOUND, f"No such file: {path}")
        if p.is_dir():
            raise ToolError(ErrorCode.INVALID_ARGUMENTS, f"{path} is a directory")
        try:
            return p.read_text(encoding="utf-8", errors="replace")
        except PermissionError as exc:
            raise ToolError(ErrorCode.PERMISSION_DENIED, str(exc)) from exc

    def write(self, path: str, content: str) -> int:
        p = self._resolve(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return len(content.encode("utf-8"))

    def mkdir(self, path: str) -> None:
        p = self._resolve(path)
        if p.exists():
            raise ToolError(ErrorCode.ALREADY_EXISTS, f"Already exists: {path}")
        p.mkdir(parents=True)

    def move(self, src: str, dst: str) -> None:
        s, d = self._resolve(src), self._resolve(dst)
        if not s.exists():
            raise ToolError(ErrorCode.FILE_NOT_FOUND, f"No such file: {src}")
        if d.is_dir():
            d = d / s.name
        if d.exists():
            raise ToolError(ErrorCode.ALREADY_EXISTS, f"Destination already exists: {dst}")
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(s), str(d))

    def copy(self, src: str, dst: str) -> None:
        s, d = self._resolve(src), self._resolve(dst)
        if not s.exists():
            raise ToolError(ErrorCode.FILE_NOT_FOUND, f"No such file: {src}")
        if d.is_dir():
            d = d / s.name
        if d.exists():
            raise ToolError(ErrorCode.ALREADY_EXISTS, f"Destination already exists: {dst}")
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(str(s), str(d))

    def delete(self, path: str) -> None:
        p = self._resolve(path)
        if not p.exists():
            raise ToolError(ErrorCode.FILE_NOT_FOUND, f"No such file or directory: {path}")
        if p.is_dir():
            try:
                p.rmdir()
            except OSError as exc:
                raise ToolError(ErrorCode.INVALID_ARGUMENTS, f"Directory not empty: {path}") from exc
        else:
            p.unlink()

    def glob(self, pattern: str, root: str = "/") -> list[FileInfo]:
        p = self._resolve(root)
        pat = pattern.lstrip("/")
        return sorted((self._info(c) for c in p.rglob(pat) if c.is_file()), key=lambda i: i.path)


DEMO_TREE: dict[str, str] = {
    "/Downloads/invoice_march.pdf": "Invoice March - Acme Corp - total 1200 USD",
    "/Downloads/invoice_march (1).pdf": "Invoice March - Acme Corp - total 1200 USD",
    "/Downloads/contract_v2.pdf": "Consulting contract version 2 for the Acme website project",
    "/Downloads/logo_draft.png": "binary-ish png placeholder",
    "/Downloads/notes.txt": "Random notes about the Acme website redesign and pricing",
    "/Downloads/screenshot_2026_01_11.png": "binary-ish png placeholder",
    "/Documents/business/acme_proposal.md": "# Acme Proposal\nWebsite redesign proposal for Acme Corp.",
    "/Documents/business/budget.csv": "item,cost\nhosting,120\ndesign,900",
    "/Documents/personal/recipes.txt": "Pasta, dal, upma",
    "/Projects/website/index.html": "<html><body>Acme</body></html>",
    "/Projects/website/README.md": "Acme website project. Client: Acme Corp. Started last month.",
}
