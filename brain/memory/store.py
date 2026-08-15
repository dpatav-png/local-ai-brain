"""Local memory store: SQLite on the user's disk, nothing else.

Four kinds of memory share one substrate:

* ``short_term``  - the current conversation (messages table)
* ``long_term``   - durable facts about the user and their projects
* ``semantic``    - anything searchable by meaning (vector recall)
* ``knowledge``   - chunks extracted from local documents

Long-term / knowledge entries are also semantically indexed, so "semantic
memory" is a *capability* of the store rather than a separate silo.
"""

from __future__ import annotations

import json
import sqlite3
import struct
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Literal

from .embeddings import EmbeddingModel, HashingEmbedding, cosine, tokenize

MemoryKind = Literal["long_term", "semantic", "knowledge"]

SCHEMA = """
CREATE TABLE IF NOT EXISTS messages (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    ts REAL NOT NULL,
    meta TEXT
);
CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, ts);

CREATE TABLE IF NOT EXISTS memories (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    content TEXT NOT NULL,
    source TEXT,
    tags TEXT,
    importance REAL NOT NULL DEFAULT 0.5,
    created_at REAL NOT NULL,
    last_used_at REAL,
    use_count INTEGER NOT NULL DEFAULT 0,
    embedding BLOB
);
CREATE INDEX IF NOT EXISTS idx_memories_kind ON memories(kind);

CREATE TABLE IF NOT EXISTS tasks (
    id TEXT PRIMARY KEY,
    goal TEXT NOT NULL,
    state TEXT NOT NULL,
    plan TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
"""


@dataclass
class MemoryRecord:
    content: str
    kind: MemoryKind = "long_term"
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    source: str | None = None
    tags: list[str] = field(default_factory=list)
    importance: float = 0.5
    created_at: float = field(default_factory=time.time)
    last_used_at: float | None = None
    use_count: int = 0
    score: float = 0.0  # populated by search

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "content": self.content,
            "source": self.source,
            "tags": self.tags,
            "importance": self.importance,
            "created_at": self.created_at,
            "score": round(self.score, 4),
        }


@dataclass
class StoredMessage:
    role: str
    content: str
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    session_id: str = "default"
    ts: float = field(default_factory=time.time)
    meta: dict[str, Any] = field(default_factory=dict)


def _pack(vec: list[float]) -> bytes:
    return struct.pack(f"{len(vec)}f", *vec)


def _unpack(blob: bytes | None) -> list[float]:
    if not blob:
        return []
    return list(struct.unpack(f"{len(blob) // 4}f", blob))


class MemoryStore:
    """All persistence for the brain. Local file, no network, ever."""

    def __init__(self, db_path: Path | str = ":memory:", embedder: EmbeddingModel | None = None) -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder or HashingEmbedding()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    # -- short-term memory -------------------------------------------------
    def add_message(self, role: str, content: str, session_id: str = "default", **meta: Any) -> StoredMessage:
        msg = StoredMessage(role=role, content=content, session_id=session_id, meta=meta)
        self._conn.execute(
            "INSERT INTO messages (id, session_id, role, content, ts, meta) VALUES (?,?,?,?,?,?)",
            (msg.id, msg.session_id, msg.role, msg.content, msg.ts, json.dumps(msg.meta)),
        )
        self._conn.commit()
        return msg

    def recent_messages(self, session_id: str = "default", limit: int = 20) -> list[StoredMessage]:
        rows = self._conn.execute(
            "SELECT * FROM messages WHERE session_id=? ORDER BY ts DESC LIMIT ?",
            (session_id, limit),
        ).fetchall()
        out = [
            StoredMessage(
                id=r["id"],
                session_id=r["session_id"],
                role=r["role"],
                content=r["content"],
                ts=r["ts"],
                meta=json.loads(r["meta"] or "{}"),
            )
            for r in rows
        ]
        out.reverse()
        return out

    def clear_session(self, session_id: str = "default") -> int:
        cur = self._conn.execute("DELETE FROM messages WHERE session_id=?", (session_id,))
        self._conn.commit()
        return cur.rowcount

    # -- long-term / semantic / knowledge memory ---------------------------
    def remember(
        self,
        content: str,
        kind: MemoryKind = "long_term",
        source: str | None = None,
        tags: Iterable[str] | None = None,
        importance: float = 0.5,
        dedupe: bool = True,
    ) -> MemoryRecord:
        content = content.strip()
        if dedupe:
            existing = self.search(content, limit=1, min_score=0.97, kinds=[kind])
            if existing:
                return existing[0]
        record = MemoryRecord(
            content=content, kind=kind, source=source, tags=list(tags or []), importance=importance
        )
        vec = self.embedder.encode(content)
        self._conn.execute(
            """INSERT INTO memories (id, kind, content, source, tags, importance, created_at, embedding)
               VALUES (?,?,?,?,?,?,?,?)""",
            (
                record.id,
                record.kind,
                record.content,
                record.source,
                json.dumps(record.tags),
                record.importance,
                record.created_at,
                _pack(vec),
            ),
        )
        self._conn.commit()
        return record

    def _row_to_record(self, row: sqlite3.Row) -> MemoryRecord:
        return MemoryRecord(
            id=row["id"],
            kind=row["kind"],
            content=row["content"],
            source=row["source"],
            tags=json.loads(row["tags"] or "[]"),
            importance=row["importance"],
            created_at=row["created_at"],
            last_used_at=row["last_used_at"],
            use_count=row["use_count"],
        )

    def search(
        self,
        query: str,
        limit: int = 5,
        min_score: float = 0.0,
        kinds: Iterable[str] | None = None,
        touch: bool = False,
    ) -> list[MemoryRecord]:
        """Hybrid recall: cosine similarity blended with keyword overlap.

        Pure vector search on a hashing embedder misses exact rare terms;
        keyword overlap catches those. The blend is more robust than either.
        """
        sql = "SELECT * FROM memories"
        params: list[Any] = []
        if kinds:
            kind_list = list(kinds)
            sql += f" WHERE kind IN ({','.join('?' * len(kind_list))})"
            params.extend(kind_list)
        rows = self._conn.execute(sql, params).fetchall()
        if not rows:
            return []

        qvec = self.embedder.encode(query)
        qtokens = set(tokenize(query))
        scored: list[MemoryRecord] = []
        now = time.time()
        for row in rows:
            record = self._row_to_record(row)
            sim = cosine(qvec, _unpack(row["embedding"]))
            ctokens = set(tokenize(record.content))
            overlap = len(qtokens & ctokens) / len(qtokens) if qtokens else 0.0
            # Recency is a gentle tiebreaker, not a driver (30-day half-life).
            age_days = max(0.0, (now - record.created_at) / 86400)
            recency = 0.5 ** (age_days / 30)
            record.score = 0.6 * sim + 0.4 * overlap + 0.05 * recency + 0.1 * record.importance
            if record.score >= min_score:
                scored.append(record)
        scored.sort(key=lambda r: r.score, reverse=True)
        top = scored[:limit]
        if touch and top:
            self._conn.executemany(
                "UPDATE memories SET last_used_at=?, use_count=use_count+1 WHERE id=?",
                [(now, r.id) for r in top],
            )
            self._conn.commit()
        return top

    def all_memories(self, kind: str | None = None, limit: int = 200) -> list[MemoryRecord]:
        if kind:
            rows = self._conn.execute(
                "SELECT * FROM memories WHERE kind=? ORDER BY created_at DESC LIMIT ?", (kind, limit)
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM memories ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [self._row_to_record(r) for r in rows]

    def forget(self, memory_id: str) -> bool:
        cur = self._conn.execute("DELETE FROM memories WHERE id=?", (memory_id,))
        self._conn.commit()
        return cur.rowcount > 0

    def count(self, kind: str | None = None) -> int:
        if kind:
            row = self._conn.execute("SELECT COUNT(*) c FROM memories WHERE kind=?", (kind,)).fetchone()
        else:
            row = self._conn.execute("SELECT COUNT(*) c FROM memories").fetchone()
        return int(row["c"])

    # -- task persistence --------------------------------------------------
    def save_task(self, task_id: str, goal: str, state: str, plan: dict[str, Any] | None = None) -> None:
        now = time.time()
        self._conn.execute(
            """INSERT INTO tasks (id, goal, state, plan, created_at, updated_at) VALUES (?,?,?,?,?,?)
               ON CONFLICT(id) DO UPDATE SET state=excluded.state, plan=excluded.plan, updated_at=excluded.updated_at""",
            (task_id, goal, state, json.dumps(plan or {}), now, now),
        )
        self._conn.commit()

    def get_task(self, task_id: str) -> dict[str, Any] | None:
        row = self._conn.execute("SELECT * FROM tasks WHERE id=?", (task_id,)).fetchone()
        if not row:
            return None
        return {
            "id": row["id"],
            "goal": row["goal"],
            "state": row["state"],
            "plan": json.loads(row["plan"] or "{}"),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }
