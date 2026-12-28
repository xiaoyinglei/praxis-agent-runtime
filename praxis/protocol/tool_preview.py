"""Read-only facts about the tools proposed for a new model request."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from praxis.protocol.permission import PermissionMode
from praxis.protocol.tools import ToolSource


@dataclass(frozen=True, slots=True)
class ToolSelection:
    """One page of discovery results. Selection only affects the next request."""

    next_request: tuple[str, ...]
    already_available: tuple[str, ...]
    unmatched: tuple[str, ...]
    next_offset: int | None


@dataclass(frozen=True, slots=True)
class ToolAvailability:
    name: str
    source: ToolSource
    group: str | None
    published: bool
    reason: str
    revision: str | None


@dataclass(frozen=True, slots=True)
class McpServerPreview:
    name: str
    transport: str
    state: Literal["not_probed", "disabled"]


@dataclass(frozen=True, slots=True)
class ToolPreview:
    """Local definitions before model-specific limits, MCP discovery or target authorization."""

    tool_mode: str
    permission_mode: PermissionMode
    tools: tuple[ToolAvailability, ...]
    published: tuple[str, ...]
    openai_tool_bytes: int
    mcp_servers: tuple[McpServerPreview, ...]
    search: ToolSelection | None
    scope: Literal["offline_initial"] = "offline_initial"
