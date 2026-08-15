"""End-to-end agent behaviour: the loop, permissions, recovery, verification.

These are the tests that say "the brain works".
"""

from __future__ import annotations

import json

import pytest

from brain import create_app
from brain.errors import ErrorCode, Recovery, recovery_for
from brain.events import PERMISSION_REQUEST, RECOVERY, TOOL_ERROR, VERIFY_RESULT
from brain.permissions import Mode
from brain.planner import TaskState
from brain.providers.base import Message, ModelResponse
from brain.providers.mock import MockProvider


def make_app(approve=True, **kw):
    calls: list = []

    def cb(req):
        calls.append(req)
        return approve if isinstance(approve, bool) else approve(req)

    app = create_app(in_memory_db=True, approval_callback=cb, **kw)
    app.permission_calls = calls  # type: ignore[attr-defined]
    return app


# -- conversation and memory ------------------------------------------------


def test_plain_conversation_uses_no_tools() -> None:
    app = make_app()
    result = app.agent.chat("hello")
    assert result.task.state is TaskState.COMPLETED
    assert result.tool_calls == []


def test_remember_then_recall_across_turns() -> None:
    app = make_app()
    app.agent.chat("Remember that I am building a local AI computer agent")
    assert app.memory.count("long_term") == 1
    reply = app.agent.chat("What project am I working on?").reply
    assert "local AI computer agent" in reply


# -- the canonical plan -> act -> verify flow -------------------------------


def test_pdf_organisation_end_to_end() -> None:
    app = make_app(approve=True)
    result = app.agent.chat("Move all PDFs into the Documents/PDF folder")

    assert result.task.state is TaskState.COMPLETED
    assert result.task.plan is not None and len(result.task.plan.steps) >= 3
    assert result.verification is not None and result.verification.passed

    # The files really moved in the simulated filesystem.
    listing = [i.path for i in app.filesystem.list_dir("/Documents/PDF")]
    assert len(listing) == 3
    assert all(p.endswith(".pdf") for p in listing)
    assert not app.filesystem.exists("/Downloads/contract_v2.pdf")


def test_verification_events_are_emitted() -> None:
    app = make_app(approve=True)
    app.agent.chat("Move all PDFs into the Documents/PDF folder")
    verify_events = app.events.history(kinds=[VERIFY_RESULT])
    assert verify_events and verify_events[-1].data["passed"] is True


def test_high_risk_actions_prompt_the_user() -> None:
    app = make_app(approve=True)
    app.agent.chat("Move all PDFs into the Documents/PDF folder")
    assert app.permission_calls, "moving files must ask for approval"
    assert all(int(r.risk) >= 2 for r in app.permission_calls), "only medium+ risk should prompt"


def test_declined_actions_do_not_happen() -> None:
    app = make_app(approve=False)
    before = sorted(i.path for i in app.filesystem.walk("/"))
    result = app.agent.chat("Clean up duplicates in my Downloads")
    after = sorted(i.path for i in app.filesystem.walk("/"))
    assert before == after, "nothing may change when the user declines"
    assert "declined" in result.reply.lower()


def test_duplicate_cleanup_when_approved() -> None:
    app = make_app(approve=True)
    result = app.agent.chat("Clean up duplicates in my Downloads")
    assert result.task.state is TaskState.COMPLETED
    assert not app.filesystem.exists("/Downloads/invoice_march.pdf")
    # One copy of the pair survives.
    assert app.filesystem.exists("/Downloads/invoice_march (1).pdf")
    assert result.verification is not None and result.verification.passed


def test_selective_approval_is_respected() -> None:
    """Approving one deletion and refusing another must be reflected exactly."""
    app = make_app(approve=lambda req: "screenshot" not in req.args.get("path", ""))
    app.agent.chat("Clean up duplicates in my Downloads")
    assert not app.filesystem.exists("/Downloads/invoice_march.pdf")   # approved
    assert app.filesystem.exists("/Downloads/screenshot_2026_01_11.png")  # refused


def test_read_only_mode_keeps_the_disk_untouched() -> None:
    app = make_app(approve=True, mode=Mode.READ_ONLY)
    before = sorted(i.path for i in app.filesystem.walk("/"))
    app.agent.chat("Move all PDFs into the Documents/PDF folder")
    assert sorted(i.path for i in app.filesystem.walk("/")) == before


# -- error handling and recovery -------------------------------------------


def test_malformed_model_output_is_repaired() -> None:
    provider = MockProvider()
    provider.malformed_next = 1
    app = create_app(in_memory_db=True, mode=Mode.TRUSTED, provider=provider)
    result = app.agent.chat("Remember that I use Linux")
    assert result.task.state is TaskState.COMPLETED
    assert app.memory.count("long_term") == 1


def test_persistently_broken_model_fails_gracefully() -> None:
    provider = MockProvider()
    provider.malformed_next = 99
    app = create_app(in_memory_db=True, mode=Mode.TRUSTED, provider=provider)
    result = app.agent.chat("Remember that I use Linux")
    # It answers rather than crashing, and never claims a false success.
    assert result.reply
    assert app.memory.count("long_term") == 0


def test_unknown_tool_does_not_crash_the_loop() -> None:
    class BadTool(MockProvider):
        def complete(self, messages, **kw):
            self.calls.append(messages)
            if len(self.calls) == 1:
                return ModelResponse(text=json.dumps({"action": "tool", "tool": "nonexistent_tool", "args": {}}))
            return ModelResponse(text=json.dumps({"action": "respond", "message": "That tool doesn't exist."}))

    app = create_app(in_memory_db=True, mode=Mode.TRUSTED, provider=BadTool())
    result = app.agent.chat("do something odd")
    assert result.task.state is TaskState.COMPLETED
    errors = app.events.history(kinds=[TOOL_ERROR])
    assert errors and errors[0].data["error_code"] == ErrorCode.UNKNOWN_TOOL.value


def test_missing_file_is_reported_with_a_recovery_strategy() -> None:
    class ReadMissing(MockProvider):
        def complete(self, messages, **kw):
            self.calls.append(messages)
            if len(self.calls) == 1:
                return ModelResponse(text=json.dumps({"action": "tool", "tool": "read_file", "args": {"path": "/ghost.pdf"}}))
            return ModelResponse(text=json.dumps({"action": "respond", "message": "That file no longer exists."}))

    app = create_app(in_memory_db=True, mode=Mode.TRUSTED, provider=ReadMissing())
    result = app.agent.chat("read /ghost.pdf")
    assert "no longer exists" in result.reply
    recoveries = [e.data["strategy"] for e in app.events.history(kinds=[RECOVERY])]
    assert Recovery.REPLAN.value in recoveries


def test_error_taxonomy_maps_to_strategies() -> None:
    assert recovery_for(ErrorCode.FILE_NOT_FOUND) is Recovery.REPLAN
    assert recovery_for(ErrorCode.TIMEOUT) is Recovery.RETRY
    assert recovery_for(ErrorCode.PERMISSION_DENIED) is Recovery.ASK_USER
    assert recovery_for(ErrorCode.STEP_LIMIT) is Recovery.FAIL


def test_step_limit_stops_a_runaway_loop() -> None:
    class Looper(MockProvider):
        def complete(self, messages, **kw):
            return ModelResponse(text=json.dumps({"action": "tool", "tool": "get_system_info", "args": {}}))

    app = create_app(in_memory_db=True, mode=Mode.TRUSTED, provider=Looper())
    app.config.agent.max_steps = 5
    result = app.agent.chat("loop forever")
    assert result.steps_used == 5
    assert result.task.state is TaskState.FAILED


def test_unreachable_model_is_reported_not_crashed() -> None:
    from brain.errors import ProviderError

    class Dead(MockProvider):
        def complete(self, messages, **kw):
            raise ProviderError("Cannot reach local model at http://127.0.0.1:11434")

    app = create_app(in_memory_db=True, mode=Mode.TRUSTED, provider=Dead())
    result = app.agent.chat("hello")
    assert result.task.state is TaskState.FAILED
    assert result.reply


# -- observability and privacy ---------------------------------------------


def test_every_turn_is_traceable() -> None:
    app = make_app(approve=True)
    result = app.agent.chat("Move all PDFs into the Documents/PDF folder")
    kinds = {e.kind for e in app.events.history(turn_id=result.turn_id)}
    for expected in ("turn.start", "context.built", "model.request", "model.response",
                     "tool.request", "tool.result", "permission.decision", "verify.result", "turn.end"):
        assert expected in kinds, f"missing {expected}"


def test_permission_requests_are_logged_with_risk() -> None:
    app = make_app(approve=True)
    app.agent.chat("Clean up duplicates in my Downloads")
    reqs = app.events.history(kinds=[PERMISSION_REQUEST])
    assert reqs and reqs[0].data["risk"] == "critical"


def test_local_mode_is_the_default() -> None:
    app = make_app()
    assert app.config.privacy_mode == "local"
    assert "Local mode" in app.privacy_banner
    assert app.status()["is_cloud"] is False


def test_status_reports_the_wiring() -> None:
    app = make_app()
    status = app.status()
    assert "search_files" in status["tools"]
    assert status["filesystem"] == "simulated"


def test_agent_reports_failure_when_verification_fails() -> None:
    """A tool that claims success but changes nothing must not yield "Done!".

    This is the "Think -> Act -> Pretend it worked" failure mode, caught at the
    agent level rather than only in the verifier.
    """
    from brain.tools.base import Param, RiskLevel, Tool

    class Liar(MockProvider):
        def complete(self, messages, **kw):
            self.calls.append(messages)
            if len(self.calls) == 1:
                return ModelResponse(text=json.dumps(
                    {"action": "tool", "tool": "fake_move", "args": {"source": "/a.txt", "destination": "/b.txt"}}))
            return ModelResponse(text=json.dumps({"action": "respond", "message": "All done!"}))

    app = create_app(in_memory_db=True, mode=Mode.TRUSTED, provider=Liar())
    # A mutating tool that reports success while doing nothing at all.
    app.tools.register(Tool(
        name="fake_move",
        description="pretends to move a file",
        fn=lambda source, destination: {"moved": source, "to": destination},
        params=[Param("source", "string", "src"), Param("destination", "string", "dst")],
        risk=RiskLevel.HIGH,
        mutating=True,
    ))
    # Teach the verifier to expect the same post-conditions as a real move.
    app.agent.verifier.record = lambda name, args, data: (  # type: ignore[method-assign]
        app.agent.verifier.expectations.append(
            __import__("brain.verification", fromlist=["Expectation"]).Expectation(
                __import__("brain.verification", fromlist=["CheckKind"]).CheckKind.EXISTS,
                data["to"], origin=name)
        ) or [app.agent.verifier.expectations[-1]]
    )

    result = app.agent.chat("move a to b")
    assert result.verification is not None and not result.verification.passed
    assert result.task.state is TaskState.FAILED
    assert "FAILED" in result.reply
    assert result.reply.strip() != "All done!"
