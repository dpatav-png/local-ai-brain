"""Local HTTP API + web UI for the brain.

Binds to the local machine and serves a single-page UI. Permission prompts are
resolved asynchronously: the agent thread blocks on a queue while the browser
shows the prompt, then the user's answer releases it.
"""

from __future__ import annotations

import asyncio
import json
import queue
import threading
from pathlib import Path
from typing import Any

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from .app import BrainApp, create_app
from .config import BrainConfig
from .permissions import Mode, PermissionRequest

STATIC_DIR = Path(__file__).parent / "static"


class ChatRequest(BaseModel):
    message: str
    session_id: str = "default"


class PermissionAnswer(BaseModel):
    request_id: str
    approved: bool
    remember: bool = False


class ModeRequest(BaseModel):
    mode: str


class PermissionBroker:
    """Bridges the synchronous agent loop and the asynchronous browser."""

    def __init__(self) -> None:
        self.waiting: dict[str, PermissionRequest] = {}
        self._answers: dict[str, queue.Queue] = {}
        self._lock = threading.Lock()
        self.listeners: list[asyncio.Queue] = []
        self.loop: asyncio.AbstractEventLoop | None = None

    def broadcast(self, payload: dict[str, Any]) -> None:
        if self.loop is None:
            return
        for listener in list(self.listeners):
            self.loop.call_soon_threadsafe(listener.put_nowait, payload)

    def ask(self, request: PermissionRequest) -> bool:
        """Called on the agent thread. Blocks until the browser answers."""
        answer_queue: queue.Queue = queue.Queue()
        with self._lock:
            self.waiting[request.id] = request
            self._answers[request.id] = answer_queue
        self.broadcast({"type": "permission_request", "request": request.to_dict()})
        try:
            approved = answer_queue.get(timeout=300)
        except queue.Empty:
            approved = False  # timing out must fail closed
        with self._lock:
            self.waiting.pop(request.id, None)
            self._answers.pop(request.id, None)
        self.broadcast({"type": "permission_resolved", "request_id": request.id, "approved": approved})
        return approved

    def answer(self, request_id: str, approved: bool) -> bool:
        with self._lock:
            q = self._answers.get(request_id)
        if q is None:
            return False
        q.put(approved)
        return True


def create_server(app_state: BrainApp | None = None, broker: PermissionBroker | None = None) -> FastAPI:
    broker = broker or PermissionBroker()
    state = app_state or create_app(approval_callback=broker.ask, in_memory_db=True)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        # The broker needs the running loop to push events to browsers from
        # the agent's worker thread.
        broker.loop = asyncio.get_running_loop()
        yield

    api = FastAPI(title="local-ai-brain", version="0.1.0", lifespan=lifespan)
    lock = threading.Lock()

    # Mirror every agent event to connected browsers.
    state.events.subscribe(lambda e: broker.broadcast({"type": "event", "event": e.to_dict()}))

    @api.get("/api/status")
    def status() -> dict[str, Any]:
        return state.status()

    @api.get("/api/files")
    def files() -> dict[str, Any]:
        return {"files": [i.to_dict() for i in state.filesystem.walk("/")]}

    @api.get("/api/memories")
    def memories() -> dict[str, Any]:
        return {"memories": [m.to_dict() for m in state.memory.all_memories()]}

    @api.delete("/api/memories/{memory_id}")
    def forget(memory_id: str) -> dict[str, Any]:
        return {"forgotten": state.memory.forget(memory_id)}

    @api.get("/api/audit")
    def audit() -> dict[str, Any]:
        return {"audit": state.permissions.audit_log[-100:]}

    @api.post("/api/mode")
    def set_mode(req: ModeRequest) -> dict[str, Any]:
        try:
            state.permissions.mode = Mode(req.mode)
        except ValueError as exc:
            raise HTTPException(400, f"unknown mode {req.mode}") from exc
        return {"mode": state.permissions.mode.value}

    @api.post("/api/permission")
    def answer_permission(ans: PermissionAnswer) -> dict[str, Any]:
        if ans.remember:
            pending = broker.waiting.get(ans.request_id)
            if pending:
                state.permissions.grant_for_session(pending.tool, ans.approved)
        if not broker.answer(ans.request_id, ans.approved):
            raise HTTPException(404, "no such pending request")
        return {"ok": True}

    @api.post("/api/chat")
    async def chat(req: ChatRequest) -> dict[str, Any]:
        if lock.locked():
            raise HTTPException(409, "the brain is already working on something")

        def run() -> dict[str, Any]:
            with lock:
                return state.agent.chat(req.message, req.session_id).to_dict()

        return await asyncio.to_thread(run)

    @api.get("/api/stream")
    async def stream() -> StreamingResponse:
        listener: asyncio.Queue = asyncio.Queue()
        broker.listeners.append(listener)

        async def gen():
            try:
                yield f"data: {json.dumps({'type': 'hello', 'status': state.status()})}\n\n"
                while True:
                    try:
                        payload = await asyncio.wait_for(listener.get(), timeout=20)
                        yield f"data: {json.dumps(payload, default=str)}\n\n"
                    except asyncio.TimeoutError:
                        yield ": keepalive\n\n"
            finally:
                if listener in broker.listeners:
                    broker.listeners.remove(listener)

        return StreamingResponse(
            gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @api.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    return api


def main() -> None:
    import argparse

    import uvicorn

    parser = argparse.ArgumentParser(prog="brain-server")
    parser.add_argument("--host", default="127.0.0.1", help="bind address (0.0.0.0 to expose on the network)")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--provider", choices=["mock", "ollama"])
    parser.add_argument("--real-files", action="store_true")
    args = parser.parse_args()

    config = BrainConfig.load()
    if args.provider:
        config.provider.kind = args.provider

    broker = PermissionBroker()
    state = create_app(
        config=config,
        approval_callback=broker.ask,
        simulated=not args.real_files,
        in_memory_db=True,
    )
    print(state.privacy_banner)
    uvicorn.run(create_server(state, broker), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
