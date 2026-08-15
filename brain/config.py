"""Central configuration for the local AI brain.

Everything is local-by-default. Cloud usage must be turned on explicitly and is
always visible to the user through :attr:`BrainConfig.privacy_mode`.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

PrivacyMode = Literal["local", "cloud"]

DEFAULT_HOME = Path(os.environ.get("LOCAL_AI_BRAIN_HOME", Path.home() / ".local-ai-brain"))


@dataclass
class ProviderConfig:
    """Which model backend the brain reasons with."""

    #: ``mock`` = deterministic scripted brain (no model needed, used by tests
    #: and the offline demo). ``ollama`` = a real local model.
    kind: Literal["mock", "ollama"] = "mock"
    model: str = "qwen2.5:7b-instruct"
    base_url: str = "http://127.0.0.1:11434"
    temperature: float = 0.2
    #: Hard timeout for a single model call, in seconds.
    timeout_s: float = 120.0
    #: Set to True only for providers that send data off-device.
    is_cloud: bool = False


@dataclass
class MemoryConfig:
    embedding_dim: int = 256
    #: How many semantic memories the context manager may inject.
    max_recalled: int = 6
    #: Minimum cosine similarity for a memory to be considered relevant.
    min_similarity: float = 0.12


@dataclass
class ContextConfig:
    #: Rough character budget for the assembled prompt (cheap proxy for tokens).
    max_chars: int = 12000
    max_recent_messages: int = 12
    max_observations: int = 8


@dataclass
class AgentConfig:
    #: Safety valve: how many brain -> tool -> brain cycles a single turn may run.
    max_steps: int = 12
    #: How many times a single failing tool call may be retried.
    max_tool_retries: int = 2
    #: How many times the model may re-plan mid-task before we stop it.
    max_replans: int = 2


@dataclass
class BrainConfig:
    home: Path = field(default_factory=lambda: DEFAULT_HOME)
    provider: ProviderConfig = field(default_factory=ProviderConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    context: ContextConfig = field(default_factory=ContextConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    #: Root the simulated/real file tools are confined to. Nothing outside it
    #: can be read or written, no matter what the model asks for.
    workspace_root: Path | None = None

    def __post_init__(self) -> None:
        self.home = Path(self.home).expanduser()
        if self.workspace_root is None:
            self.workspace_root = self.home / "workspace"
        self.workspace_root = Path(self.workspace_root).expanduser()

    # -- derived paths -----------------------------------------------------
    @property
    def db_path(self) -> Path:
        return self.home / "brain.db"

    @property
    def log_path(self) -> Path:
        return self.home / "events.log.jsonl"

    @property
    def privacy_mode(self) -> PrivacyMode:
        """What the UI badge should show."""
        return "cloud" if self.provider.is_cloud else "local"

    @property
    def privacy_banner(self) -> str:
        if self.privacy_mode == "local":
            return "\U0001f512 Local mode - your data is staying on this device"
        return "\u2601\ufe0f Cloud model enabled - some information may leave this device"

    def ensure_dirs(self) -> None:
        self.home.mkdir(parents=True, exist_ok=True)
        assert self.workspace_root is not None
        self.workspace_root.mkdir(parents=True, exist_ok=True)

    # -- (de)serialisation -------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["home"] = str(self.home)
        data["workspace_root"] = str(self.workspace_root)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BrainConfig":
        data = dict(data)
        provider = ProviderConfig(**data.pop("provider", {}) or {})
        memory = MemoryConfig(**data.pop("memory", {}) or {})
        context = ContextConfig(**data.pop("context", {}) or {})
        agent = AgentConfig(**data.pop("agent", {}) or {})
        return cls(provider=provider, memory=memory, context=context, agent=agent, **data)

    @classmethod
    def load(cls, path: Path | None = None) -> "BrainConfig":
        """Load config from disk, falling back to defaults, then env overrides."""
        path = path or (DEFAULT_HOME / "config.json")
        cfg = cls()
        if path.exists():
            try:
                cfg = cls.from_dict(json.loads(path.read_text()))
            except (json.JSONDecodeError, TypeError, ValueError):
                # A corrupt config must never brick the agent.
                cfg = cls()
        kind = os.environ.get("LOCAL_AI_BRAIN_PROVIDER")
        if kind in ("mock", "ollama"):
            cfg.provider.kind = kind  # type: ignore[assignment]
        if model := os.environ.get("LOCAL_AI_BRAIN_MODEL"):
            cfg.provider.model = model
        if url := os.environ.get("OLLAMA_BASE_URL"):
            cfg.provider.base_url = url
        return cfg

    def save(self, path: Path | None = None) -> Path:
        path = path or (self.home / "config.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2))
        return path
