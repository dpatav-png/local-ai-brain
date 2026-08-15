"""HTTP API, including the asynchronous permission round-trip."""

from __future__ import annotations

import threading
import time

import pytest
from fastapi.testclient import TestClient

from brain.app import create_app
from brain.server import PermissionBroker, create_server


@pytest.fixture()
def client():
    broker = PermissionBroker()
    state = create_app(in_memory_db=True, approval_callback=broker.ask)
    with TestClient(create_server(state, broker)) as c:
        c.state = state  # type: ignore[attr-defined]
        c.broker = broker  # type: ignore[attr-defined]
        yield c


def test_index_is_served(client) -> None:
    res = client.get("/")
    assert res.status_code == 200
    assert "local" in res.text and "Permission required" in res.text


def test_status_reports_local_mode(client) -> None:
    body = client.get("/api/status").json()
    assert body["privacy_mode"] == "local"
    assert body["is_cloud"] is False
    assert "search_files" in body["tools"]


def test_chat_without_permissions(client) -> None:
    body = client.post("/api/chat", json={"message": "Remember that Acme is my client"}).json()
    assert body["state"] == "COMPLETED"
    assert client.get("/api/memories").json()["memories"]


def test_files_endpoint(client) -> None:
    files = client.get("/api/files").json()["files"]
    assert any(f["path"].endswith(".pdf") for f in files)


def test_mode_switch(client) -> None:
    assert client.post("/api/mode", json={"mode": "read_only"}).json()["mode"] == "read_only"
    assert client.post("/api/mode", json={"mode": "nonsense"}).status_code == 400


def test_answering_an_unknown_permission_is_404(client) -> None:
    assert client.post("/api/permission", json={"request_id": "nope", "approved": True}).status_code == 404


def test_permission_round_trip(client) -> None:
    """The agent thread blocks; the browser answers; the action proceeds."""
    result: dict = {}

    def chat() -> None:
        result["body"] = client.post("/api/chat", json={"message": "Move all PDFs into the Documents/PDF folder"}).json()

    thread = threading.Thread(target=chat, daemon=True)
    thread.start()

    approved = 0
    deadline = time.time() + 30
    while thread.is_alive() and time.time() < deadline:
        pending = list(client.broker.waiting.values())
        if pending:
            client.post("/api/permission", json={"request_id": pending[0].id, "approved": True})
            approved += 1
        else:
            time.sleep(0.02)
    thread.join(timeout=10)

    assert approved >= 4, "moving three PDFs plus a folder should prompt at least four times"
    body = result["body"]
    assert body["state"] == "COMPLETED"
    assert body["verification"]["passed"] is True
    assert len(client.state.filesystem.list_dir("/Documents/PDF")) == 3


def test_denial_through_the_api_changes_nothing(client) -> None:
    before = sorted(i.path for i in client.state.filesystem.walk("/"))
    result: dict = {}

    def chat() -> None:
        result["body"] = client.post("/api/chat", json={"message": "Clean up duplicates in my Downloads"}).json()

    thread = threading.Thread(target=chat, daemon=True)
    thread.start()
    deadline = time.time() + 30
    while thread.is_alive() and time.time() < deadline:
        pending = list(client.broker.waiting.values())
        if pending:
            client.post("/api/permission", json={"request_id": pending[0].id, "approved": False})
        else:
            time.sleep(0.02)
    thread.join(timeout=10)

    assert sorted(i.path for i in client.state.filesystem.walk("/")) == before
    assert "declined" in result["body"]["reply"].lower()


def test_audit_log_is_exposed(client) -> None:
    client.post("/api/chat", json={"message": "how many files are on this machine?"})
    assert client.get("/api/audit").json()["audit"]
