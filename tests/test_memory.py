"""Memory: short-term, long-term, semantic recall, persistence."""

from __future__ import annotations

import pytest

from brain.memory.embeddings import HashingEmbedding, cosine
from brain.memory.store import MemoryStore


@pytest.fixture()
def store() -> MemoryStore:
    s = MemoryStore(":memory:")
    yield s
    s.close()


def test_embeddings_are_normalised_and_deterministic() -> None:
    emb = HashingEmbedding(128)
    a, b = emb.encode("local ai brain"), emb.encode("local ai brain")
    assert a == b
    assert cosine(a, b) == pytest.approx(1.0, abs=1e-6)


def test_related_text_scores_above_unrelated() -> None:
    emb = HashingEmbedding(256)
    query = emb.encode("what project am I building")
    related = emb.encode("I am building a local AI computer agent project")
    unrelated = emb.encode("pasta recipe with tomatoes and basil")
    assert cosine(query, related) > cosine(query, unrelated)


def test_short_term_messages_round_trip(store: MemoryStore) -> None:
    store.add_message("user", "hello")
    store.add_message("assistant", "hi there")
    msgs = store.recent_messages()
    assert [m.role for m in msgs] == ["user", "assistant"]
    assert msgs[0].content == "hello"


def test_sessions_are_isolated(store: MemoryStore) -> None:
    store.add_message("user", "session one", session_id="a")
    store.add_message("user", "session two", session_id="b")
    assert len(store.recent_messages("a")) == 1
    assert store.recent_messages("b")[0].content == "session two"


def test_semantic_recall_finds_the_right_memory(store: MemoryStore) -> None:
    store.remember("The user is building a local AI computer agent")
    store.remember("The user's favourite food is dosa")
    store.remember("The user's main client is Acme Corp")

    hits = store.search("what project am I working on", limit=1)
    assert hits and "local AI computer agent" in hits[0].content

    hits = store.search("who is my client", limit=1)
    assert hits and "Acme" in hits[0].content


def test_remember_deduplicates(store: MemoryStore) -> None:
    a = store.remember("The user lives in Ratnagiri")
    b = store.remember("The user lives in Ratnagiri")
    assert a.id == b.id
    assert store.count() == 1


def test_forget_removes_a_memory(store: MemoryStore) -> None:
    rec = store.remember("temporary fact")
    assert store.forget(rec.id) is True
    assert store.count() == 0


def test_search_touch_updates_usage(store: MemoryStore) -> None:
    store.remember("The user is building a local AI agent")
    store.search("local AI agent", touch=True)
    assert store.all_memories()[0].use_count == 1


def test_memory_persists_across_reopen(tmp_path) -> None:
    db = tmp_path / "brain.db"
    s1 = MemoryStore(db)
    s1.remember("The user's main client is Acme Corp")
    s1.close()

    s2 = MemoryStore(db)
    hits = s2.search("who is my client", limit=1)
    assert hits and "Acme" in hits[0].content
    s2.close()


def test_kind_filtering(store: MemoryStore) -> None:
    store.remember("a durable fact", kind="long_term")
    store.remember("a document chunk", kind="knowledge")
    assert store.count("knowledge") == 1
    hits = store.search("document", kinds=["knowledge"])
    assert all(h.kind == "knowledge" for h in hits)


def test_task_state_persistence(store: MemoryStore) -> None:
    store.save_task("t1", "organise files", "EXECUTING", {"steps": []})
    store.save_task("t1", "organise files", "COMPLETED", {"steps": []})
    task = store.get_task("t1")
    assert task is not None and task["state"] == "COMPLETED"
