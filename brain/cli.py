"""Terminal interface for the local AI brain."""

from __future__ import annotations

import argparse
import sys

from .app import create_app
from .config import BrainConfig
from .events import PERMISSION_REQUEST, RECOVERY, TOOL_REQUEST, TOOL_RESULT, VERIFY_RESULT, Event
from .permissions import Mode, PermissionRequest

RESET, BOLD, DIM = "\033[0m", "\033[1m", "\033[2m"
GREEN, YELLOW, RED, BLUE, CYAN = "\033[32m", "\033[33m", "\033[31m", "\033[34m", "\033[36m"


def _ask(request: PermissionRequest) -> bool:
    risk_colour = {"low": GREEN, "medium": YELLOW, "high": YELLOW, "critical": RED}[request.risk.label]
    print()
    print(f"{risk_colour}{BOLD}  PERMISSION REQUEST{RESET}")
    print(f"  The agent wants to: {BOLD}{request.summary}{RESET}")
    print(f"  Risk: {risk_colour}{request.risk.label}{RESET}")
    if request.reason:
        print(f"  Why:  {request.reason}")
    while True:
        try:
            answer = input(f"  Approve? [{GREEN}y{RESET}/{RED}n{RESET}] ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            return False
        if answer in ("y", "yes"):
            return True
        if answer in ("n", "no", ""):
            return False


def _make_tracer(verbose: bool):
    def trace(event: Event) -> None:
        if event.kind == TOOL_REQUEST:
            print(f"{DIM}  -> {event.data['tool']}({event.data.get('args')}){RESET}")
            if reason := event.data.get("reason"):
                print(f"{DIM}     {reason}{RESET}")
        elif event.kind == TOOL_RESULT and verbose:
            print(f"{DIM}  <- ok in {event.data.get('duration_ms')}ms{RESET}")
        elif event.kind == "tool.error":
            print(f"{RED}  <- {event.data.get('error_code')}: {event.data.get('error')}{RESET}")
        elif event.kind == RECOVERY:
            print(f"{YELLOW}  ~ recovery: {event.data.get('strategy')} ({event.data.get('because','')}){RESET}")
        elif event.kind == VERIFY_RESULT:
            colour = GREEN if event.data.get("passed") else RED
            print(f"{colour}  ? verified {event.data['total'] - event.data['failed']}/{event.data['total']} checks{RESET}")

    return trace


BANNER = f"""{BOLD}local-ai-brain{RESET} v0.1 - a local-first AI computer agent
{DIM}Commands: /help /status /memory /plan /events /policy /reset /quit{RESET}"""

HELP = """
  /status   show provider, privacy mode and wiring
  /memory   list stored long-term memories
  /plan     show the plan from the last task
  /events   show the event trace of the last turn
  /policy   show the current permission policy
  /files    list the (simulated) filesystem
  /reset    clear this conversation
  /quit     exit
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="brain", description="Local AI brain (V0.1)")
    parser.add_argument("--provider", choices=["mock", "ollama"], help="which model backend to use")
    parser.add_argument("--model", help="model name for the ollama provider")
    parser.add_argument("--real-files", action="store_true", help="use the real sandboxed workspace instead of simulated files")
    parser.add_argument("--mode", choices=[m.value for m in Mode], default=Mode.NORMAL.value)
    parser.add_argument("--verbose", "-v", action="store_true")
    parser.add_argument("message", nargs="*", help="run a single message and exit")
    args = parser.parse_args(argv)

    config = BrainConfig.load()
    if args.provider:
        config.provider.kind = args.provider
    if args.model:
        config.provider.model = args.model

    app = create_app(
        config=config,
        approval_callback=_ask,
        mode=Mode(args.mode),
        simulated=not args.real_files,
    )
    app.events.subscribe(_make_tracer(args.verbose))

    def run(text: str) -> None:
        result = app.agent.chat(text)
        print(f"\n{CYAN}{BOLD}brain{RESET} {result.reply}\n")
        if args.verbose:
            print(f"{DIM}  [{result.task.state.value}, {result.steps_used} steps, {result.duration_ms:.0f}ms]{RESET}")

    if args.message:
        run(" ".join(args.message))
        return 0

    print(BANNER)
    print(f"{GREEN}{app.privacy_banner}{RESET}")
    status = app.status()
    if status["provider"] == "mock":
        print(f"{DIM}Using the offline mock brain (no local model reachable). Start Ollama and pass --provider ollama for real reasoning.{RESET}")
    print()

    while True:
        try:
            text = input(f"{BOLD}you{RESET} ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nbye")
            return 0
        if not text:
            continue
        if text in ("/quit", "/exit"):
            print("bye")
            return 0
        if text == "/help":
            print(HELP)
        elif text == "/status":
            for key, value in app.status().items():
                print(f"  {key}: {value}")
        elif text == "/memory":
            memories = app.memory.all_memories()
            if not memories:
                print(f"{DIM}  (nothing stored yet){RESET}")
            for m in memories:
                print(f"  [{m.kind}] {m.content}  {DIM}(importance {m.importance}){RESET}")
        elif text == "/plan":
            task = app.agent.tasks[-1] if app.agent.tasks else None
            print(task.plan.pretty() if task and task.plan else f"{DIM}  (no plan){RESET}")
        elif text == "/events":
            turns = [e for e in app.events.history() if e.kind == "turn.start"]
            turn_id = turns[-1].turn_id if turns else None
            for event in app.events.history(turn_id=turn_id):
                print(f"  {DIM}{event.kind:22}{RESET} {str(event.data)[:110]}")
        elif text == "/policy":
            for key, value in app.permissions.describe_policy().items():
                print(f"  {key}: {value}")
        elif text == "/files":
            for info in app.filesystem.walk("/"):
                print(f"  {info.path} {DIM}({info.size} bytes){RESET}")
        elif text == "/reset":
            app.memory.clear_session()
            print(f"{DIM}  conversation cleared (long-term memory kept){RESET}")
        else:
            run(text)


if __name__ == "__main__":
    sys.exit(main())
