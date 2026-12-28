"""Shared runtime entry points for CLI, TUI, host, and the public Python SDK.

Use preview_tools for an offline view, open_connected_session for managed
model and MCP lifetimes, and open_session_controls for durable operations.
open_session is the lower-level builder for callers supplying their own adapters.
Direct adapter constructors leave endpoint and credential validation to the caller.
"""

from __future__ import annotations

import os
import stat
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

from praxis.adapters.browser_plugin.install import BrowserPluginError, BrowserPluginStatus, browser_plugin_store
from praxis.adapters.config.catalog import (
    available_catalog,
    bundled_catalog,
    catalog_entry,
    dollars_per_1m_to_micros,
)
from praxis.adapters.config.credentials import (
    credential_source,
    delete_web_search_credential,
    resolve_model_credential,
    resolve_web_search_credential,
    save_mcp_bearer,
    save_model_credential,
    save_web_search_credential,
    web_search_credential_source,
)
from praxis.adapters.config.store import (
    ConfigVersionConflict,
    ConnectionEntry,
    ModelConfigStore,
    ModelEntry,
)
from praxis.adapters.hooks.config import load_host_hooks
from praxis.adapters.mcp.config import (
    HttpServerConfig,
    McpServerConfig,
    StdioServerConfig,
    decide_mcp_config_trust,
    load_mcp_configs,
    mcp_config_write_path,
    resolve_mcp_config_path,
    validate_http_mcp_url,
)
from praxis.adapters.mcp.http_transport import mcp_bearer_provider
from praxis.adapters.mcp.manager import McpBundle, McpServerStatus
from praxis.adapters.mcp.names import normalize_mcp_name
from praxis.adapters.models.openai_compat import OpenAICompatAdapter
from praxis.adapters.models.probe import ProbeOutcome, probe_model
from praxis.adapters.models.scripted import ScriptedAdapter, load_scripted_responses, scripted_response_from_entry
from praxis.adapters.web.limits import WebLimits, load_web_limits, web_configuration_path
from praxis.adapters.web.search import (
    API_KEY_ENV_NAME,
    SEARCH_ENDPOINTS,
    SEARCH_PROVIDERS,
    WEB_SEARCH_PROVIDER_ENV,
    SearchProvider,
    SearchProviderConfig,
    load_web_search_config,
)
from praxis.composition import (
    build_session,
    channel_resume_ceiling,
    configured_approval_reviewer,
    connect_mcp_servers,
    login_mcp_oauth,
    model_adapter_for,
    open_channels,
    open_session_controls,
    preview_tools,
    resolve_declared_policy,
    resolve_resume_location,
    validate_model_spec,
)
from praxis.core.agents import SubagentManager
from praxis.core.approval_review import (
    ApprovalReviewer,
    ApprovalReviewRequest,
    ApprovalReviewResult,
    ModelApprovalReviewer,
)
from praxis.core.budget import (
    Admission,
    BudgetNode,
    BudgetTracker,
    UsageFacts,
    build_tree,
    exposure,
    fold_turn_facts,
    remaining,
)
from praxis.core.channels import Channels
from praxis.core.compaction import default_compact_limit
from praxis.core.compensation import UnresolvedCall, close_unresolved, unclosed_windows
from praxis.core.context import operator_tool_result
from praxis.core.events import Subscription
from praxis.core.host_jobs import HostJobs
from praxis.core.journal import journal_markdown
from praxis.core.locks import ThreadBusy
from praxis.core.memory import (
    MemoryConfigurationView,
    MemoryEntryView,
    MemoryExplanation,
    MemoryJobView,
    MemoryMutation,
    MemoryStateConflict,
    MemoryStatusView,
    configure_memory,
    delete_memory,
    edit_memory,
    explain_memory,
    read_memory_status,
    remember_memory,
)
from praxis.core.permission import apply_update
from praxis.core.planning import latest_plan
from praxis.core.session import ConversationBusy, ResumeNotConfirmed, Session
from praxis.core.statemachine import TurnStatus
from praxis.core.turn import ResumeAction, TurnResult
from praxis.core.verification import verification_check, verification_checks
from praxis.protocol.agents import (
    AGENT_TOOL_NAMES,
    ChildActiveError,
    ChildGrantError,
    ChildHandle,
    ChildLimitError,
    ChildStateLabel,
    ChildStatus,
    ChildSummary,
    SubagentSurface,
)
from praxis.protocol.attachments import MAX_ATTACHMENT_BYTES, AttachmentRef, ChatDraft
from praxis.protocol.budget import (
    MAX_CHILD_FRACTION,
    SUBAGENT_LIMITS_DEFAULT,
    UNLIMITED,
    Limits,
    limits_from_payload,
    limits_merge_grant,
    limits_payload,
)
from praxis.protocol.channel_delivery import CIRequest, PublicationRequest, ReviewObservation, ReviewRequest
from praxis.protocol.channels import (
    ChannelConflictError,
    ChannelForbiddenError,
    ChannelRegistration,
    OutboxState,
    ProviderError,
)
from praxis.protocol.completion import CompletionCI, CompletionPolicy, CompletionPublication
from praxis.protocol.delivery import DeliveryConflictError, DeliveryError, DeliveryPreview, DeliveryUnavailableError
from praxis.protocol.events import ModelOutputDelta, ModelOutputPreview
from praxis.protocol.host import HostJob, HostJobConflictError, HostJobInvalidError, HostJobState, HostOperation
from praxis.protocol.items import Item, ItemKind
from praxis.protocol.messages import ToolCall
from praxis.protocol.models import (
    CostMicros,
    ModelAdapter,
    ModelEvent,
    ModelReasoningDelta,
    ModelResponse,
    ModelSpec,
    ModelTextDelta,
    ModelToolCallDelta,
    Usage,
    assemble_model_events,
)
from praxis.protocol.operations import CancellationToken, CheckObservation
from praxis.protocol.permission import (
    PERMISSION_MODES,
    ApprovalSummary,
    PermissionMode,
    PermissionNotice,
    PermissionUpdate,
    ReadyApproval,
)
from praxis.protocol.plan import PlanSnapshot
from praxis.protocol.policy import NetworkRule, PathRule, PermissionPolicy, ToolRule
from praxis.protocol.session import SessionOptions
from praxis.protocol.skills import SkillCatalog, SkillManifest
from praxis.protocol.tool_preview import ToolPreview
from praxis.protocol.tools import ToolSource
from praxis.protocol.workspaces import CheckpointConflictError, CheckpointError, CheckpointPreview, WorkspaceCheckpoint
from praxis.store.artifacts import ArtifactStore
from praxis.store.log import Store
from praxis.store.turns import Turn
from praxis.store.verify import VerifyReport, verify_store
from praxis.tools.builtins.agent_tools import create_agent_tools
from praxis.tools.builtins.skills import create_invoke_skill_tool, load_skill_catalog

open_session = build_session


async def open_connected_session(
    workspace: Path, *, thread_id: str, options: SessionOptions,
    adapter: ModelAdapter | None = None, model: str | None = None, db_path: Path | None = None,
    policy: PermissionPolicy | None = None, mode: PermissionMode | None = None,
    resume_turn_id: str | None = None, job_ceiling: Callable[[], PermissionPolicy | None] | None = None,
    report: Callable[[McpBundle], None] | None = None,
) -> tuple[Session, McpBundle | None]:
    """Connect and transfer resource ownership to Session on the caller's loop.

    The host already owns recovery and memory. Channel authorization is read
    again during discovery, before any tool can be exposed.
    """
    def ceiling() -> PermissionPolicy | None:
        if job_ceiling is not None:
            return job_ceiling()
        if resume_turn_id is not None:
            return channel_resume_ceiling(workspace, db_path or workspace / ".praxis/praxis.sqlite", resume_turn_id)
        return None

    def authorize() -> None:
        ceiling()

    limit = ceiling()
    bundle = None
    if resolve_mcp_config_path(workspace) is not None:
        bundle = await connect_mcp_servers(
            workspace, policy=resolve_declared_policy(workspace, policy),
            ceilings=(limit,) if limit is not None else (),
            authorize_discovery=authorize if limit is not None else None,
        )
    try:
        if bundle is not None and report is not None:
            report(bundle)
        session = open_session(
            workspace,
            adapter,
            thread_id=thread_id,
            model=model,
            db_path=db_path,
            policy=policy,
            mode=mode,
            resume_turn_id=resume_turn_id,
            run_sweep=job_ceiling is None,
            consume_memory=job_ceiling is None,
            extra_tools=bundle.tools if bundle else (),
            integrations=(bundle,) if bundle else (),
            budget=options.budget,
            enable_memory=options.enable_memory,
            enable_delivery=options.enable_delivery,
            completion_policy=options.completion_policy,
            tool_mode=options.tool_mode,
            enable_program=options.enable_program,
        )
        return session, bundle
    except BaseException:
        if bundle is not None:
            await bundle.aclose()
        raise


class HistoryReader:
    """Read durable history without running recovery, discovery or migrations."""

    def __init__(self, store: Store) -> None:
        self._store = store

    def markdown(self, turn_id: str) -> str:
        """Export public task history, including observations before any compaction."""
        items = self._store.read_turn_items(turn_id)
        if not items:
            raise ValueError("unknown or empty Turn")
        return journal_markdown(items)

    def verify(self) -> VerifyReport:
        return verify_store(self._store)

    def items(self, thread_id: str, *, after_seq: int = 0) -> list[Item]:
        return self._store.read_items(thread_id, after_seq=after_seq)


@contextmanager
def open_reader(workspace: str | Path = ".", *, db_path: Path | None = None) -> Iterator[HistoryReader]:
    path = (db_path if db_path is not None else Path(workspace) / ".praxis" / "praxis.sqlite").resolve()
    if not path.is_file():
        raise FileNotFoundError(f"database does not exist: {path}")
    store = Store(path, read_only=True)
    try:
        yield HistoryReader(store)
    finally:
        store.close()


def read_channel_configuration(path: Path) -> bytes:
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as file:
        if not stat.S_ISREG(os.fstat(file.fileno()).st_mode):
            raise ValueError("channel config must be a regular file")
        data = file.read(262_145)
    if len(data) > 262_144:
        raise ValueError("channel config exceeds 256 KiB")
    return data

__all__ = [
    "AGENT_TOOL_NAMES",
    "API_KEY_ENV_NAME",
    "Admission",
    "ApprovalReviewRequest",
    "ApprovalReviewResult",
    "ApprovalReviewer",
    "ApprovalSummary",
    "ArtifactStore",
    "AttachmentRef",
    "BrowserPluginError",
    "BrowserPluginStatus",
    "BudgetNode",
    "BudgetTracker",
    "CIRequest",
    "CancellationToken",
    "ChannelConflictError",
    "ChannelForbiddenError",
    "ChannelRegistration",
    "Channels",
    "ChatDraft",
    "CheckObservation",
    "CheckpointConflictError",
    "CheckpointError",
    "CheckpointPreview",
    "ChildActiveError",
    "ChildGrantError",
    "ChildHandle",
    "ChildLimitError",
    "ChildStateLabel",
    "ChildStatus",
    "ChildSummary",
    "CompletionCI",
    "CompletionPolicy",
    "CompletionPublication",
    "ConfigVersionConflict",
    "ConnectionEntry",
    "ConversationBusy",
    "CostMicros",
    "DeliveryConflictError",
    "DeliveryError",
    "DeliveryPreview",
    "DeliveryUnavailableError",
    "HostJob",
    "HostJobConflictError",
    "HostJobInvalidError",
    "HostJobState",
    "HostJobs",
    "HostOperation",
    "HttpServerConfig",
    "Item",
    "ItemKind",
    "Limits",
    "MAX_ATTACHMENT_BYTES",
    "MAX_CHILD_FRACTION",
    "McpBundle",
    "McpServerConfig",
    "McpServerStatus",
    "MemoryConfigurationView",
    "MemoryEntryView",
    "MemoryExplanation",
    "MemoryJobView",
    "MemoryMutation",
    "MemoryStateConflict",
    "MemoryStatusView",
    "ModelApprovalReviewer",
    "ModelConfigStore",
    "ModelEntry",
    "ModelEvent",
    "ModelOutputDelta",
    "ModelOutputPreview",
    "ModelReasoningDelta",
    "ModelResponse",
    "ModelSpec",
    "ModelTextDelta",
    "ModelToolCallDelta",
    "NetworkRule",
    "OpenAICompatAdapter",
    "OutboxState",
    "PERMISSION_MODES",
    "PathRule",
    "PermissionMode",
    "PermissionNotice",
    "PermissionPolicy",
    "PermissionUpdate",
    "PlanSnapshot",
    "ProbeOutcome",
    "ProviderError",
    "PublicationRequest",
    "ReadyApproval",
    "ResumeAction",
    "ResumeNotConfirmed",
    "ReviewObservation",
    "ReviewRequest",
    "SEARCH_ENDPOINTS",
    "SEARCH_PROVIDERS",
    "SUBAGENT_LIMITS_DEFAULT",
    "ScriptedAdapter",
    "SearchProvider",
    "SearchProviderConfig",
    "Session",
    "SessionOptions",
    "SkillCatalog",
    "SkillManifest",
    "StdioServerConfig",
    "SubagentManager",
    "SubagentSurface",
    "Subscription",
    "ThreadBusy",
    "ToolCall",
    "ToolPreview",
    "ToolRule",
    "ToolSource",
    "Turn",
    "TurnResult",
    "TurnStatus",
    "UNLIMITED",
    "UnresolvedCall",
    "Usage",
    "UsageFacts",
    "VerifyReport",
    "WEB_SEARCH_PROVIDER_ENV",
    "WebLimits",
    "WorkspaceCheckpoint",
    "apply_update",
    "assemble_model_events",
    "available_catalog",
    "browser_plugin_store",
    "build_tree",
    "bundled_catalog",
    "catalog_entry",
    "channel_resume_ceiling",
    "close_unresolved",
    "configure_memory",
    "configured_approval_reviewer",
    "connect_mcp_servers",
    "create_agent_tools",
    "create_invoke_skill_tool",
    "credential_source",
    "decide_mcp_config_trust",
    "default_compact_limit",
    "delete_memory",
    "delete_web_search_credential",
    "dollars_per_1m_to_micros",
    "edit_memory",
    "explain_memory",
    "exposure",
    "fold_turn_facts",
    "latest_plan",
    "limits_from_payload",
    "limits_merge_grant",
    "limits_payload",
    "load_host_hooks",
    "load_mcp_configs",
    "load_scripted_responses",
    "load_skill_catalog",
    "load_web_limits",
    "load_web_search_config",
    "login_mcp_oauth",
    "mcp_bearer_provider",
    "mcp_config_write_path",
    "model_adapter_for",
    "normalize_mcp_name",
    "open_channels",
    "open_connected_session",
    "open_reader",
    "open_session",
    "open_session_controls",
    "operator_tool_result",
    "preview_tools",
    "probe_model",
    "read_channel_configuration",
    "read_memory_status",
    "remaining",
    "remember_memory",
    "resolve_declared_policy",
    "resolve_mcp_config_path",
    "resolve_model_credential",
    "resolve_resume_location",
    "resolve_web_search_credential",
    "save_mcp_bearer",
    "save_model_credential",
    "save_web_search_credential",
    "scripted_response_from_entry",
    "unclosed_windows",
    "validate_http_mcp_url",
    "validate_model_spec",
    "verification_check",
    "verification_checks",
    "web_configuration_path",
    "web_search_credential_source",
]
