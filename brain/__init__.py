"""local-ai-brain: a local-first AI computer agent.

V0.1 is the *brain*: conversation, memory, planning, tool calling, permissions,
error recovery and verification - running against simulated tools so the
reasoning core can be trusted before it is given real hands.
"""

__version__ = "0.1.0"

from .agent import Agent, TurnResult
from .app import BrainApp, create_app
from .config import BrainConfig
from .events import EventBus
from .permissions import Decision, Mode, PermissionManager
from .planner import Plan, Step, Task, TaskState

__all__ = [
    "Agent", "TurnResult", "BrainApp", "create_app", "BrainConfig", "EventBus",
    "PermissionManager", "Mode", "Decision", "Task", "TaskState", "Plan", "Step", "__version__",
]
