"""Composition root: builds a fully wired brain from config.

This is the only module that knows how all the pieces fit together, which is
what keeps every other component independently replaceable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from .agent import Agent
from .config import BrainConfig
from .context import ContextManager
from .errors import ProviderError
from .events import NOTICE, EventBus
from .memory.embeddings import HashingEmbedding
from .memory.store import MemoryStore
from .permissions import ApprovalCallback, Mode, PermissionManager
from .providers.base import AIProvider
from .providers.mock import MockProvider
from .tools.file_tools import build_file_tools
from .tools.filesystem import DEMO_TREE, FileSystem, RealFileSystem, VirtualFileSystem
from .tools.registry import ToolRegistry
from .verification import Verifier


def build_provider(config: BrainConfig, events: EventBus | None = None) -> AIProvider:
    """Instantiate the configured provider, falling back to mock if unreachable."""
    if config.provider.kind == "ollama":
        from .providers.ollama import OllamaProvider

        provider = OllamaProvider(
            model=config.provider.model,
            base_url=config.provider.base_url,
            temperature=config.provider.temperature,
            timeout_s=config.provider.timeout_s,
        )
        if provider.available():
            return provider
        if events:
            events.emit(
                NOTICE,
                message=f"Local model at {config.provider.base_url} is unreachable; using the offline mock brain.",
                level="warning",
            )
        return MockProvider()
    return MockProvider()


@dataclass
class BrainApp:
    """Everything a front-end needs, assembled."""

    config: BrainConfig
    agent: Agent
    events: EventBus
    memory: MemoryStore
    tools: ToolRegistry
    permissions: PermissionManager
    filesystem: FileSystem
    provider: AIProvider

    @property
    def privacy_banner(self) -> str:
        return self.config.privacy_banner

    def status(self) -> dict[str, Any]:
        return {
            "privacy_mode": self.config.privacy_mode,
            "privacy_banner": self.privacy_banner,
            "provider": self.provider.name,
            "model": self.config.provider.model if self.provider.name == "ollama" else "offline-mock",
            "provider_available": self.provider.available(),
            "is_cloud": self.provider.is_cloud,
            "filesystem": "simulated" if isinstance(self.filesystem, VirtualFileSystem) else "real (sandboxed)",
            "tools": self.tools.names(),
            "memory_counts": {
                "long_term": self.memory.count("long_term"),
                "semantic": self.memory.count("semantic"),
                "knowledge": self.memory.count("knowledge"),
            },
            "permissions": self.permissions.describe_policy(),
        }


def create_app(
    config: BrainConfig | None = None,
    approval_callback: ApprovalCallback | None = None,
    mode: Mode = Mode.NORMAL,
    simulated: bool = True,
    demo_data: bool = True,
    in_memory_db: bool = False,
    provider: AIProvider | None = None,
) -> BrainApp:
    config = config or BrainConfig.load()
    config.ensure_dirs()

    events = EventBus(log_path=config.log_path)
    memory = MemoryStore(
        ":memory:" if in_memory_db else config.db_path,
        embedder=HashingEmbedding(config.memory.embedding_dim),
    )

    filesystem: FileSystem
    if simulated:
        filesystem = VirtualFileSystem(DEMO_TREE if demo_data else None)
    else:
        filesystem = RealFileSystem(config.workspace_root)

    tools = ToolRegistry(build_file_tools(filesystem))
    permissions = PermissionManager(mode=mode, approval_callback=approval_callback)
    verifier = Verifier(filesystem)
    provider = provider or build_provider(config, events)
    config.provider.is_cloud = provider.is_cloud

    agent = Agent(
        provider=provider,
        memory=memory,
        tools=tools,
        permissions=permissions,
        verifier=verifier,
        config=config,
        events=events,
        context_manager=ContextManager(memory, tools, config.context, config.memory.min_similarity, config.memory.max_recalled),
    )
    return BrainApp(
        config=config,
        agent=agent,
        events=events,
        memory=memory,
        tools=tools,
        permissions=permissions,
        filesystem=filesystem,
        provider=provider,
    )
