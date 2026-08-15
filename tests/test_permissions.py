"""The permission layer is the authority - not the model."""

from __future__ import annotations

import pytest

from brain.permissions import Decision, Mode, PermissionManager, Rule
from brain.tools.base import RiskLevel
from brain.tools.file_tools import build_file_tools
from brain.tools.filesystem import VirtualFileSystem


@pytest.fixture()
def tools() -> dict:
    return {t.name: t for t in build_file_tools(VirtualFileSystem())}


def test_low_risk_reads_are_auto_approved(tools) -> None:
    pm = PermissionManager()
    verdict, _ = pm.evaluate(tools["read_file"], {"path": "/a.txt"})
    assert verdict.decision is Decision.ALLOW


def test_destructive_actions_always_ask(tools) -> None:
    pm = PermissionManager()
    for name in ("delete_file", "move_file", "write_file"):
        verdict, _ = pm.evaluate(tools[name], {"path": "/a", "source": "/a", "destination": "/b", "content": ""})
        assert verdict.decision is Decision.ASK, name


def test_denied_without_an_approval_channel(tools) -> None:
    """No UI to ask means the action is refused, never silently allowed."""
    pm = PermissionManager(approval_callback=None)
    verdict = pm.check(tools["delete_file"], {"path": "/a.txt"})
    assert verdict.decision is Decision.DENY


def test_user_approval_is_honoured(tools) -> None:
    pm = PermissionManager(approval_callback=lambda req: True)
    assert pm.check(tools["delete_file"], {"path": "/a.txt"}).allowed


def test_user_refusal_is_honoured(tools) -> None:
    pm = PermissionManager(approval_callback=lambda req: False)
    assert not pm.check(tools["delete_file"], {"path": "/a.txt"}).allowed


def test_read_only_mode_blocks_all_mutations(tools) -> None:
    pm = PermissionManager(mode=Mode.READ_ONLY, approval_callback=lambda r: True)
    assert not pm.check(tools["delete_file"], {"path": "/a"}).allowed
    assert not pm.check(tools["create_folder"], {"path": "/a"}).allowed
    assert pm.check(tools["read_file"], {"path": "/a"}).allowed


def test_paranoid_mode_asks_even_for_low_risk_mutations(tools) -> None:
    pm = PermissionManager(mode=Mode.PARANOID)
    verdict, _ = pm.evaluate(tools["create_folder"], {"path": "/a"})
    assert verdict.decision is Decision.ASK


def test_rules_take_precedence_over_defaults(tools) -> None:
    pm = PermissionManager(rules=[Rule(tool_pattern="delete_file", path_pattern="/tmp/*", decision=Decision.ALLOW, note="tmp is disposable")])
    allowed, _ = pm.evaluate(tools["delete_file"], {"path": "/tmp/junk.txt"})
    asked, _ = pm.evaluate(tools["delete_file"], {"path": "/Documents/taxes.pdf"})
    assert allowed.decision is Decision.ALLOW
    assert asked.decision is Decision.ASK


def test_session_grant_stops_repeat_prompts(tools) -> None:
    calls = []
    pm = PermissionManager(approval_callback=lambda req: calls.append(req) or True)
    pm.check(tools["move_file"], {"source": "/a", "destination": "/b"})
    pm.grant_for_session("move_file", True)
    pm.check(tools["move_file"], {"source": "/c", "destination": "/d"})
    assert len(calls) == 1


def test_prompt_summary_is_human_readable(tools) -> None:
    _, request = PermissionManager().evaluate(tools["delete_file"], {"path": "/Downloads/dupe.pdf"})
    assert request.summary == "DELETE /Downloads/dupe.pdf"
    assert request.risk is RiskLevel.CRITICAL


def test_every_decision_is_audited(tools) -> None:
    pm = PermissionManager(approval_callback=lambda r: False)
    pm.check(tools["read_file"], {"path": "/a"})
    pm.check(tools["delete_file"], {"path": "/b"})
    assert len(pm.audit_log) == 2
    assert [e["decision"] for e in pm.audit_log] == ["allow", "deny"]


def test_model_cannot_escalate_its_own_risk_level(tools) -> None:
    """Risk comes from the tool definition; model-supplied args can't lower it."""
    pm = PermissionManager()
    verdict, request = pm.evaluate(tools["delete_file"], {"path": "/a", "risk": "low", "force": True})
    assert verdict.decision is Decision.ASK
    assert request.risk is RiskLevel.CRITICAL
