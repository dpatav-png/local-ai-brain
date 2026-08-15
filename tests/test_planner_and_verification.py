"""Task state machine, plan parsing, and the verification pass."""

from __future__ import annotations

import pytest

from brain.planner import Plan, Step, StepStatus, Task, TaskState, parse_plan
from brain.tools.file_tools import build_file_tools
from brain.tools.filesystem import DEMO_TREE, VirtualFileSystem
from brain.tools.registry import ToolRegistry
from brain.verification import CheckKind, Expectation, Verifier


# -- state machine ----------------------------------------------------------


def test_legal_lifecycle() -> None:
    task = Task(goal="organise files")
    assert task.state is TaskState.PENDING
    for state in (TaskState.PLANNING, TaskState.EXECUTING, TaskState.VERIFYING, TaskState.COMPLETED):
        task.transition(state)
    assert task.state is TaskState.COMPLETED
    assert len(task.history) == 4


def test_illegal_transition_is_rejected() -> None:
    task = Task(goal="x")
    task.transition(TaskState.PLANNING)
    task.transition(TaskState.EXECUTING)
    task.transition(TaskState.COMPLETED)
    with pytest.raises(ValueError):
        task.transition(TaskState.EXECUTING)


def test_permission_pause_and_resume() -> None:
    task = Task(goal="delete things")
    task.transition(TaskState.PLANNING)
    task.transition(TaskState.EXECUTING)
    task.transition(TaskState.WAITING_FOR_PERMISSION)
    task.transition(TaskState.EXECUTING)
    assert task.state is TaskState.EXECUTING


def test_terminal_states() -> None:
    assert TaskState.COMPLETED.terminal and TaskState.FAILED.terminal and TaskState.CANCELLED.terminal
    assert not TaskState.EXECUTING.terminal


# -- plan parsing -----------------------------------------------------------


def test_parse_plan_from_model_json() -> None:
    plan = parse_plan(
        {
            "goal": "Move PDFs",
            "rationale": "tidy up",
            "steps": [
                {"description": "find pdfs", "tool": "search_files", "args": {"extension": "pdf"}},
                {"description": "report", "tool": None},
            ],
            "success_criteria": ["all pdfs in /Documents/PDF"],
        },
        "fallback goal",
    )
    assert plan.goal == "Move PDFs"
    assert len(plan.steps) == 2
    assert plan.steps[0].tool == "search_files"
    assert plan.success_criteria == ["all pdfs in /Documents/PDF"]


def test_parse_plan_tolerates_plain_strings() -> None:
    plan = parse_plan({"steps": ["do a thing", "do another"]}, "goal")
    assert [s.description for s in plan.steps] == ["do a thing", "do another"]
    assert plan.goal == "goal"


def test_plan_progress_tracking() -> None:
    plan = Plan(goal="g", steps=[Step("a", "search_files"), Step("b", "move_file")])
    assert plan.next_step is not None and plan.next_step.description == "a"
    plan.steps[0].status = StepStatus.DONE
    assert plan.next_step.description == "b"
    plan.steps[1].status = StepStatus.DONE
    assert plan.complete and plan.next_step is None


# -- verification -----------------------------------------------------------


@pytest.fixture()
def env():
    fs = VirtualFileSystem(DEMO_TREE)
    return fs, ToolRegistry(build_file_tools(fs)), Verifier(fs)


def test_move_is_verified_at_both_ends(env) -> None:
    fs, tools, verifier = env
    tools.execute("create_folder", {"path": "/Documents/PDF"})
    res = tools.execute("move_file", {"source": "/Downloads/contract_v2.pdf", "destination": "/Documents/PDF"})
    verifier.record("move_file", res.args, res.data)
    report = verifier.verify_all()
    assert report.passed
    assert {c.expectation.kind for c in report.checks} == {CheckKind.EXISTS, CheckKind.NOT_EXISTS}


def test_verification_catches_a_lie(env) -> None:
    """The tool claimed success but the file isn't there - we must not report success."""
    fs, tools, verifier = env
    verifier.expectations.append(Expectation(CheckKind.EXISTS, "/Documents/PDF/ghost.pdf", origin="move_file"))
    report = verifier.verify_all()
    assert not report.passed
    assert "FAILED" in report.summary()


def test_verification_detects_a_file_that_should_be_gone(env) -> None:
    fs, tools, verifier = env
    verifier.expectations.append(Expectation(CheckKind.NOT_EXISTS, "/Downloads/notes.txt", origin="delete_file"))
    report = verifier.verify_all()
    assert not report.passed
    assert report.failures[0].observed == "still present"


def test_delete_verification_passes(env) -> None:
    fs, tools, verifier = env
    res = tools.execute("delete_file", {"path": "/Downloads/notes.txt"})
    verifier.record("delete_file", res.args, res.data)
    assert verifier.verify_all().passed


def test_copy_keeps_the_original(env) -> None:
    fs, tools, verifier = env
    res = tools.execute("copy_file", {"source": "/Downloads/notes.txt", "destination": "/Downloads/notes_copy.txt"})
    verifier.record("copy_file", res.args, res.data)
    report = verifier.verify_all()
    assert report.passed and len(report.checks) == 2


def test_no_expectations_means_nothing_to_verify(env) -> None:
    _, _, verifier = env
    assert verifier.verify_all().passed
    assert "Nothing to verify" in verifier.verify_all().summary()
