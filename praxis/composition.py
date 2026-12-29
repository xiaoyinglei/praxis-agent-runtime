"""Build root and child sessions for the CLI, SDK and local host.

Workspace-bound tools and integration lifetimes are assembled here. The core
receives configured objects and does not import concrete tools or adapters.
"""

from __future__ import annotations

import asyncio
import contextlib
import importlib.util
import json
import logging
import os
import secrets
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from sqlite3 import Connection
from types import ModuleType
from typing import Any, Literal, NoReturn, cast
from urllib.parse import urlsplit

import httpx

from praxis.adapters.browser_plugin.install import browser_plugin_store
from praxis.adapters.channels.git_publication import GitPublication
from praxis.adapters.channels.providers import ProviderClient, parse_event
from praxis.adapters.config.credentials import (
    resolve_model_credential,
    resolve_web_search_credential,
)
from praxis.adapters.config.store import ModelConfigStore
from praxis.adapters.hooks.config import load_host_hooks
from praxis.adapters.hooks.runner import spawn_hook
from praxis.adapters.mcp.config import (
    HttpServerConfig,
    config_sha256,
    load_mcp_configs,
    preview_mcp_servers,
    resolve_mcp_config_path,
)
from praxis.adapters.mcp.manager import McpBundle
from praxis.adapters.mcp.manager import connect_mcp_servers as _connect_mcp_servers
from praxis.adapters.mcp.oauth import login as _login_mcp_oauth
from praxis.adapters.models.base import to_openai_tools
from praxis.adapters.models.ollama import OllamaAdapter
from praxis.adapters.models.openai_compat import OpenAICompatAdapter
from praxis.adapters.models.retry import classify_failure, make_retry_stream
from praxis.adapters.models.scripted import ScriptedAdapter
from praxis.adapters.models.tokenization import measure_request
from praxis.adapters.sandbox.base import probe_backend
from praxis.adapters.sandbox.compile import compile_sandbox, finalize_sandbox
from praxis.adapters.web.client import PublicHttpClient, PublicWebError
from praxis.adapters.web.limits import WebLimits, load_web_limits
from praxis.adapters.web.search import (
    SEARCH_ENDPOINTS,
    SearchProviderConfig,
    create_web_search_tools,
    load_web_search_config,
)
from praxis.adapters.web.tools import create_web_fetch_tools
from praxis.adapters.workspaces.checkpoints import ShadowCheckpoints
from praxis.adapters.workspaces.delivery import GitDelivery
from praxis.adapters.workspaces.git import GitWorktreeProvisioner
from praxis.core.agents import SubagentManager, sweep_child_workspaces, worker_limits
from praxis.core.approval_review import ApprovalReviewer, ModelApprovalReviewer
from praxis.core.budget import WEB_TOOL_NAMES
from praxis.core.bundles import BundleJournal
from praxis.core.channel_delivery import ChannelCI, ChannelReviews, Publication
from praxis.core.channels import Channels
from praxis.core.checkpoints import RewindJournal
from praxis.core.compaction import (
    SUMMARY_MAX_OUTPUT_TOKENS,
    SUMMARY_PROMPT_MAX_CHARS,
    default_compact_limit,
    default_summary_max_output_tokens,
    default_summary_prompt_max_chars,
    find_compacted_evidence,
)
from praxis.core.completion import CompletionEvidence, VerificationReceipt, evaluate_completion
from praxis.core.delivery import DeliveryJournal
from praxis.core.events import EventBus
from praxis.core.execution import (
    ExecutionIdentityError,
    ExecutionLocation,
    resolve_execution_location,
    resolve_execution_location_tx,
)
from praxis.core.locks import WorkspaceWriteLock, validate_thread_id
from praxis.core.memory import MemoryDriver, memory_scope_matches, read_memory_state
from praxis.core.permission import network_verdict, web_execution_verdict
from praxis.core.recovery import sweep, sweep_orphan_command_jobs
from praxis.core.session import AsyncCloser, Session, SessionModel, borrow_session_model
from praxis.core.tool_discovery import index_tools, step_tools, tool_revision, validate_discovery_input
from praxis.core.verification import verification_check, verification_checks
from praxis.process_identity import may_own_process, probe_process_group
from praxis.protocol.agents import (
    AGENT_ORCHESTRATION_NAMES,
    AGENT_TOOL_NAMES,
)
from praxis.protocol.budget import Limits
from praxis.protocol.budget_facts import BROWSER_TOOL_NAMES
from praxis.protocol.channel_delivery import (
    OPEN_PULL_REQUEST_TOOL,
    PREVIEW_PUBLICATION_TOOL,
    PUSH_DELIVERY_TOOL,
    REPLY_TO_REVIEW_TOOL,
    PublicationIntent,
    PublicationKind,
    PublicationRequest,
)
from praxis.protocol.channels import OutboxProvider
from praxis.protocol.completion import CompletionPolicy
from praxis.protocol.delivery import (
    APPLY_BUNDLE_TOOL,
    COMMIT_CHANGES_TOOL,
    INSPECT_BUNDLE_TOOL,
    PREVIEW_CHANGES_TOOL,
    VERIFY_CHANGES_TOOL,
    DeliveryCommitResult,
    DeliveryConflictError,
    DeliveryError,
)
from praxis.protocol.floor import command_jobs_dir, ensure_host_state_dir, host_private_paths
from praxis.protocol.hooks import HookOutcome, HookSetup, HookSpec
from praxis.protocol.json import JsonValue
from praxis.protocol.models import (
    REASONING_EFFORTS,
    CostMicros,
    ModelAdapter,
    ModelMessage,
    ModelSettings,
    ModelSpec,
    ReasoningEffort,
    WireRequest,
)
from praxis.protocol.permission import PERMISSION_MODES, PermissionContext, PermissionMode
from praxis.protocol.policy import (
    PathRule,
    PermissionPolicy,
    PolicyVerdict,
    ToolRule,
    network_decision,
    path_access,
    resolve_policy,
    url_host,
)
from praxis.protocol.retry import RetryPolicy
from praxis.protocol.sandbox import ProcessSignaler, ToolExecContext
from praxis.protocol.session import ModelIdentity, SessionOptions, TurnBinding
from praxis.protocol.skills import SkillCatalog
from praxis.protocol.tool_preview import ToolPreview
from praxis.protocol.tools import Tool, ToolEffect, ToolReturn, ToolSource
from praxis.protocol.workspaces import (
    REWIND_TOOL,
    ApplyResult,
    CheckpointError,
    WorkspaceCheckpoints,
    WorkspaceInspection,
    WorkspaceMode,
)
from praxis.store.artifacts import ArtifactStore
from praxis.store.channels import turn_source_tx
from praxis.store.log import Store, read_committed_command_result
from praxis.store.turns import Turn, first_turn_tx, get_turn, get_turn_tx
from praxis.tools.builtins.agent_tools import create_agent_tools
from praxis.tools.builtins.artifacts_tool import create_read_artifact_tool
from praxis.tools.builtins.child_env import child_env
from praxis.tools.builtins.command import create_bash_tool
from praxis.tools.builtins.command_sessions import (
    CommandSessionError,
    CommandSessions,
    create_manage_command_tool,
)
from praxis.tools.builtins.data import create_inspect_data_file_tool
from praxis.tools.builtins.delivery import (
    create_bundle_tools,
    create_commit_tools,
    create_publication_tools,
    create_rewind_tool,
    create_verify_tool,
)
from praxis.tools.builtins.filesystem import (
    create_list_files_tool,
    create_read_tool,
    create_write_tool,
)
from praxis.tools.builtins.memory_tools import create_read_memory_tool
from praxis.tools.builtins.patch import create_apply_patch_tool
from praxis.tools.builtins.planning import create_update_plan_tool
from praxis.tools.builtins.process import (
    command_recovery_claim,
    reclaim_scratch,
    registered_process,
    signal_group,
    signal_registered_group,
)
from praxis.tools.builtins.program import program_tool
from praxis.tools.builtins.read_access import is_read_denied, permission_sources, require_snapshot_access
from praxis.tools.builtins.search import create_search_text_tool
from praxis.tools.builtins.skills import (
    create_invoke_skill_tool,
    create_materialize_skill_asset_tool,
    load_skill_catalog,
)

logger = logging.getLogger(__name__)


def missing_credential_message(spec: ModelSpec) -> str:
    """Name the missing configuration and recovery steps without printing a credential."""
    head = f"no credential for model {spec.model_id!r} (provider {spec.provider})"
    if spec.api_key_env is None:
        return (
            f"{head}: no api_key_env configured; "
            f"register one with: agent models add {spec.model_id} --api-key-env <NAME>"
        )
    env = spec.api_key_env
    return (
        f"{head}: set environment variable {env} (export {env}=...), "
        f"or run: agent models login {spec.model_id}"
    )


def _adapter_for(
    spec: ModelSpec,
    api_key: str | None = None,
    *,
    http_client: httpx.AsyncClient | None = None,
) -> OpenAICompatAdapter | OllamaAdapter:
    """按 provider 的唯一分派点:openai-compatible 与 ollama 在此装配。

    ``scripted`` 永远由 CLI/测试显式注入(它没有远端配置可解析),这里明确拒绝;
    openai-compatible 缺 key 属于边界错误——凭据只经参数进入,适配器不回读环境。
    ``base_url`` 必须在构造期绝对化:注册表里的模型不允许悄悄回落到 SDK 默认端点。
    """
    if spec.provider == "ollama":
        return OllamaAdapter(spec, http_client=http_client)
    if spec.provider == "openai-compatible":
        if not spec.base_url:
            raise ValueError(
                f"provider openai-compatible requires base_url for model {spec.model_id!r}"
            )
        parsed = urlsplit(spec.base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError(
                "provider openai-compatible requires an absolute http(s) base_url, "
                f"got {spec.base_url!r}"
            )
        if api_key is None:
            raise ValueError(missing_credential_message(spec))
        return OpenAICompatAdapter(spec, api_key=api_key, http_client=http_client)
    raise ValueError(
        f"provider {spec.provider!r} must be injected explicitly (scripted), "
        "not constructed via composition"
    )


def model_adapter_for(
    spec: ModelSpec,
    api_key: str | None = None,
    *,
    http_client: httpx.AsyncClient | None = None,
) -> ModelAdapter:
    """Construct the provider selected by one registered model specification."""
    return _adapter_for(spec, api_key, http_client=http_client)


def validate_model_spec(spec: ModelSpec, api_key: str | None = None) -> None:
    """Validate a registration by building a request without sending it."""
    adapter = _adapter_for(spec, api_key)
    adapter.build_request(
        [ModelMessage(role="user", content="praxis model registration dry run")],
        (),
        ModelSettings(),
    )


def _temporary_spec_from_env() -> ModelSpec | None:
    """Read a temporary model only when the registry is empty."""
    model_id = os.environ.get("PRAXIS_MODEL_ID")
    if not model_id:
        return None
    return ModelSpec(
        model_id=model_id,
        provider="openai-compatible",
        base_url=os.environ.get("PRAXIS_BASE_URL") or None,
    )


def _adapter_and_spec_from_registry(
    model: str | None,
    *,
    config_store: ModelConfigStore | None = None,
    expected: ModelIdentity | None = None,
) -> tuple[ModelAdapter, ModelSpec]:
    """Resolve the selected model, its endpoint-bound credential and context settings together."""
    owned = config_store is None
    store = config_store if config_store is not None else ModelConfigStore()
    api_key = None
    try:
        spec = store.resolve_spec(model)
    except KeyError:
        temporary = _temporary_spec_from_env() if not store.list_models() else None
        if temporary is None or (model is not None and temporary.model_id != model):
            raise
        spec = temporary
        api_key = os.environ.get("PRAXIS_API_KEY") or None
    finally:
        if owned:
            store.close()
    if expected is not None and not expected.matches(ModelIdentity.from_spec(spec)):
        raise ValueError("resume model or endpoint changed, restore the original model configuration")
    if api_key is None and spec.api_key_env is not None:
        api_key = resolve_model_credential(spec.api_key_env, spec.base_url or "")
    return _adapter_for(spec, api_key), spec


def bind_model(
    adapter: ModelAdapter,
    *,
    reasoning_effort: ReasoningEffort | None = None,
    unit_costs: CostMicros | None = None,
) -> SessionModel:
    """Borrow an injected adapter. Its declared spec supplies both identity and limits."""
    declared = getattr(adapter, "spec", None)
    spec = declared if isinstance(declared, ModelSpec) else None
    return _bind_model(adapter, spec, reasoning_effort=reasoning_effort, unit_costs=unit_costs)


def _bind_model(
    adapter: ModelAdapter,
    spec: ModelSpec | None,
    *,
    reasoning_effort: ReasoningEffort | None = None,
    unit_costs: CostMicros | None = None,
    owned: bool = False,
) -> SessionModel:
    if reasoning_effort is not None and reasoning_effort not in REASONING_EFFORTS:
        raise ValueError(f"unknown reasoning effort: {reasoning_effort!r}")
    identity = ModelIdentity.from_spec(spec) if spec else None
    # Scripted subclasses can choose a different model when building the request.
    if spec is None and type(adapter) is ScriptedAdapter:
        identity = ModelIdentity(adapter.wire_model_id)
    compact_limit = default_compact_limit(spec) if spec else None
    # A derived zero means only compact at capacity. An explicit zero disables automatic compaction.
    if spec and spec.auto_compact_token_limit is None and compact_limit == 0:
        compact_limit = max(1, spec.context_window_tokens - spec.max_output_tokens)
    return SessionModel(
        adapter=adapter,
        owner=adapter if owned and isinstance(adapter, (OpenAICompatAdapter, OllamaAdapter)) else None,
        identity=identity,
        reasoning_effort=reasoning_effort,
        unit_costs=unit_costs if unit_costs is not None else (spec.cost if spec else None),
        retry_stream=make_retry_stream(policy=RetryPolicy(), clock=time.time, sleep=asyncio.sleep),
        classify_failure=classify_failure,
        measure_tokens=_measure_request_tokens,
        measure_budget_input=_measure_budget_input,
        compact_limit_tokens=compact_limit,
        context_window_tokens=spec.context_window_tokens if spec else None,
        max_output_tokens=spec.max_output_tokens if spec else None,
        summary_max_output_tokens=default_summary_max_output_tokens(spec) if spec else SUMMARY_MAX_OUTPUT_TOKENS,
        summary_prompt_max_chars=(
            default_summary_prompt_max_chars(spec, measured=True) if spec else SUMMARY_PROMPT_MAX_CHARS
        ),
    )


def model_from_spec(
    spec: ModelSpec, api_key: str | None, *, reasoning_effort: ReasoningEffort | None = None,
) -> SessionModel:
    """Open a provider selected by an application that has already resolved its credentials."""
    adapter = _adapter_for(spec, api_key)
    return _bind_model(adapter, spec, reasoning_effort=reasoning_effort, owned=True)


def _resolve_session_model(
    model: str | ModelAdapter | SessionModel | None,
    default_model: str | None,
    recorded: TurnBinding | None,
) -> SessionModel:
    """An explicit choice must match the Turn. Only an unbound alias uses the client's default."""
    expected = recorded.model if recorded else None
    if isinstance(model, str) or model is None:
        alias = model
        if alias is None:
            alias = expected.alias if expected and expected.alias else default_model
        adapter, spec = _adapter_and_spec_from_registry(alias, expected=expected)
        client = _bind_model(adapter, spec, owned=True)
    else:
        client = model if isinstance(model, SessionModel) else bind_model(model)
        if client.adapter is None:
            raise ValueError("an execution session requires a model adapter")
        if expected and not expected.matches(client.turn_identity()):
            raise ValueError("the injected adapter does not match the original model")
    return replace(client, reasoning_effort=recorded.reasoning_effort) if recorded else client


def configured_approval_reviewer(
    config_store: ModelConfigStore | None = None,
    *,
    model: str | None = None,
) -> ApprovalReviewer | None:
    """Select an independently configured registry model for automatic approval review."""
    model = (os.environ.get("PRAXIS_APPROVAL_MODEL", "") if model is None else model).strip()
    if not model:
        return None
    try:
        adapter, spec = _adapter_and_spec_from_registry(model, config_store=config_store)
    except (KeyError, OSError, ValueError):
        # A missing review model must not disable ordinary local execution.
        return None
    return ModelApprovalReviewer(adapter, unit_costs=spec.cost)


def _measure_request_tokens(req: WireRequest) -> int:
    """Measure the exact adapter request used by the capacity check."""
    return measure_request(req).count


def _measure_budget_input(req: WireRequest) -> tuple[int, str]:
    measured = measure_request(req)
    if measured.source != "heuristic":
        return measured.count, measured.source
    return len(req.serialized_json.encode("utf-8")), "utf8_bytes"


def make_web_authorizer(
    permissions_provider: Callable[[], PermissionContext],
) -> Callable[[str], None]:
    """Check the current network policy before every connection, redirect and subresource.

    A one-call grant covers its bound URL. A new target that requires approval
    stops the request and reports the host and verdict to the caller.
    """

    def authorize(url: str) -> None:
        verdict = web_execution_verdict(permissions_provider(), url)
        if verdict == "allow":
            return
        if verdict == "ask":
            raise PublicWebError("denied", f"approval required for {_web_url_host(url)}", verdict="ask")
        raise PublicWebError("denied", verdict="deny")

    return authorize


def _web_url_host(url: str) -> str:
    """Format a hostname for a denial message. Policy matching uses the original URL."""
    return url_host(url) or url


def _browser_renderer_factory(
    client: PublicHttpClient,
    authorize: Callable[[str], None],
    limits: WebLimits,
) -> Callable[[], Any] | None:
    """Use the official plugin only while it is enabled."""
    plugin = browser_plugin_store()
    if plugin.enabled_dependency_path() is None:
        return None

    def load_driver() -> ModuleType:
        path = plugin.enabled_dependency_path()
        if path is None:
            raise ImportError("The browser plugin is disabled.")
        runtime = importlib.import_module("praxis.adapters.browser_plugin.local")
        return cast("ModuleType", runtime.load_playwright(path))

    browser = importlib.import_module("praxis.adapters.web.browser")
    return lambda: browser.PageRenderer(
        client, authorize=authorize, limits=limits, signal_process_group=signal_group,
        channel="chrome", api_loader=load_driver,
    )


def _web_search_credential(cfg: SearchProviderConfig) -> str | None:
    """Resolve the provider and endpoint from the same live configuration."""
    return resolve_web_search_credential(cfg.api_key_env, SEARCH_ENDPOINTS[cfg.provider])


_ROOT_DELIVERY_TOOLS = frozenset(
    {
        REWIND_TOOL,
        APPLY_BUNDLE_TOOL,
        COMMIT_CHANGES_TOOL,
        INSPECT_BUNDLE_TOOL,
        PREVIEW_CHANGES_TOOL,
        VERIFY_CHANGES_TOOL,
        OPEN_PULL_REQUEST_TOOL,
        PREVIEW_PUBLICATION_TOOL,
        PUSH_DELIVERY_TOOL,
        REPLY_TO_REVIEW_TOOL,
    }
)


@dataclass(frozen=True, slots=True)
class WorkspaceAccess:
    """Effective grants bound to filesystem tools and their permission checks."""

    external_read_dirs: tuple[str, ...] = ()
    desktop_approval: bool = False
    persist_grants: bool = True

    @classmethod
    def for_desktop(
        cls, mode: PermissionMode, selected: Sequence[str], *, approval: bool,
    ) -> WorkspaceAccess:
        # A mode change that changes these roots also requires new tool handles.
        roots = ("/",) if approval and mode == "bypass" else tuple(selected)
        return cls(roots, approval)


_WORKSPACE_ONLY = WorkspaceAccess()


@dataclass(frozen=True, slots=True)
class _RegisteredTools:
    """Only built-in registrations can supply grants or a worker callback."""

    tools: Mapping[str, Tool]
    rules: tuple[ToolRule, ...] = ()
    builtins: bool = False
    worker_state: Callable[[Connection, Turn], tuple[int, int]] | None = None


@dataclass(slots=True)
class _WorkspaceTools:
    """Construct tools bound to one workspace. Bind the live session only after creation."""

    root: Path
    sessions: CommandSessions
    artifacts: ArtifactStore
    skills: SkillCatalog
    checkpoints: WorkspaceCheckpoints
    options: SessionOptions
    access: WorkspaceAccess = _WORKSPACE_ONLY
    session: Session = field(init=False, repr=False)
    manager: SubagentManager = field(init=False, repr=False)
    mcp: McpBundle | None = field(default=None, init=False)
    web_limits: WebLimits | None = field(default=None, init=False)
    web_client: PublicHttpClient | None = field(default=None, init=False)
    browser_group: tuple[Tool, ...] = field(default=(), init=False)
    browser_owner: AsyncCloser | None = field(default=None, init=False)

    async def aclose(self) -> None:
        """Stop child drivers before the parent releases shared integrations."""
        await self.manager.aclose()

    def _http_client(self) -> PublicHttpClient:
        if self.web_client is None:
            self.web_limits = load_web_limits()
            self.web_client = PublicHttpClient(
                authorize=make_web_authorizer(lambda: self.session.permissions),
                limits=self.web_limits,
            )
        return self.web_client

    def web_fetch(self) -> Tool:
        client = self._http_client()
        assert self.web_limits is not None
        authorize = make_web_authorizer(lambda: self.session.permissions)
        (fetch,) = create_web_fetch_tools(
            client,
            limits=self.web_limits,
            renderer_factory=_browser_renderer_factory(client, authorize, self.web_limits),
        )
        return fetch

    def web_search(self) -> Tool:
        (search,) = create_web_search_tools(
            self._http_client(),
            config_provider=load_web_search_config,
            credential_provider=_web_search_credential,
        )
        return search

    def read_artifact(self) -> Tool:
        return create_read_artifact_tool(
            self.artifacts,
            find_original=lambda turn_id, query: find_compacted_evidence(
                self.session.store,
                self.artifacts,
                self.session.thread_id,
                turn_id,
                query,
                include_live=True,
            ),
        )

    def _browser_tools(self) -> tuple[tuple[Tool, ...], AsyncCloser | None]:
        plugin = browser_plugin_store()
        if plugin.enabled_dependency_path() is None:
            return (), None
        browser = importlib.import_module("praxis.adapters.browser_plugin.tools")

        def save_screenshot(image: bytes) -> tuple[str, str]:
            digest = self.artifacts.put(image)
            return digest, str(self.root / ".praxis" / "artifacts" / digest[:2] / digest)

        def admit_shared_tab(url: str) -> None:
            if network_verdict(self.session.permissions, url) == "deny":
                raise PublicWebError("denied", "The selected tab is denied by the current network policy.")

        runtime = browser.BrowserTools(
            dependencies=plugin.enabled_dependency_path,
            authorize=make_web_authorizer(lambda: self.session.permissions),
            admit_shared_tab=admit_shared_tab,
            save_screenshot=save_screenshot,
        )
        return runtime.tools(), runtime

    def refresh_browser(self) -> tuple[tuple[Tool, ...], AsyncCloser | None]:
        tools, owner = self._browser_tools()
        return (self.web_fetch(), *tools), owner

    def worker_state(self, conn: Connection, turn: Turn) -> tuple[int, int]:
        return self.manager.worker_state(conn, turn)

    def spawn_child(
        self, *, workspace: Path, thread_id: str, limits: Limits,
        tool_subset: Sequence[Tool], workspace_mode: WorkspaceMode,
    ) -> Session:
        return build_child_session(
            parent=self.session, workspace=workspace, thread_id=thread_id, limits=limits,
            tool_subset=tool_subset, workspace_mode=workspace_mode,
        )

    def child_tools(self, subset: Sequence[Tool]) -> _RegisteredTools:
        """Rebind just the inherited built-ins. Extensions keep their original identity and order."""
        root_only = AGENT_TOOL_NAMES | _ROOT_DELIVERY_TOOLS | BROWSER_TOOL_NAMES
        selected = []
        for name, tool in index_tools(subset).items():
            if name in root_only:
                continue
            if tool.source == ToolSource.BUILTIN and name in _BUILTIN_FACTORIES:
                tool = _BUILTIN_FACTORIES[name](self)
            selected.append(tool)
        return _RegisteredTools(index_tools(selected))

    def _record_child_bundle(self, inspection: WorkspaceInspection, context: ToolExecContext) -> None:
        if context.turn_id is None or inspection.bundle_id is None:
            raise ValueError("child bundle inspection requires a recorded dispatch")
        with WorkspaceWriteLock(self.root) as lease:
            if not lease.try_acquire():
                raise ValueError("parent workspace is busy; inspect again after the writer finishes")
            if not _sweep_workspace_writers(self.sessions, lease.fd):
                raise ValueError("parent workspace has an unresolved writer")
            checkpoint = self.checkpoints.snapshot(lease.fd, trigger="pre_write", origin_id=secrets.token_hex(16))
        journal = BundleJournal(self.session.store, self.session.thread_id, self.root, self.artifacts)
        journal.record(context.turn_id, checkpoint.checkpoint_id, inspection, source_bundle=inspection.bundle_id)

    def base_registry(
        self,
        *,
        tools: Sequence[Tool] | None,
        extra_tools: Sequence[Tool],
        enable_subagents: bool,
        child: bool,
        unit_costs: CostMicros | None,
        mcp: McpBundle | None = None,
    ) -> _RegisteredTools:
        if tools is not None:
            selected = tuple(tools)
        else:
            selected = tuple(create(self) for create in _BUILTIN_FACTORIES.values())
            if not child:
                browser, self.browser_owner = self._browser_tools()
                fetch = next(t for t in selected if t.definition.name == "web_fetch")
                self.browser_group = (fetch, *browser)
                selected = (*selected, *browser)

        registry = [*selected, *extra_tools]
        if mcp is not None:
            registry.extend(mcp.tools)
            self.mcp = mcp
        grants: list[str] = []
        worker_state = None
        if enable_subagents:
            registry.extend(
                create_agent_tools(
                    lambda: self.manager,
                    cost_limit_available=unit_costs is not None and not unit_costs.is_zero,
                    record_bundle=self._record_child_bundle,
                )
            )
            grants.extend(sorted(AGENT_ORCHESTRATION_NAMES))
            worker_state = self.worker_state
        if self.options.enable_memory:
            registry.append(create_read_memory_tool(lambda: read_memory_state(self.session.store, workspace=self.root)))
            grants.append("read_memory")
        return _RegisteredTools(
            index_tools(registry),
            rules=tuple(ToolRule(pattern=name, decision="allow") for name in grants),
            builtins=tools is None,
            worker_state=worker_state,
        )

    def model_registry(
        self, base: _RegisteredTools, operators: Mapping[str, Tool],
    ) -> dict[str, Tool]:
        """Keep the exact same publication order in the offline preview and the first live request."""
        delivery = _model_delivery_tools(
            self.root, operators, enable_delivery=self.options.enable_delivery,
            enable_verification=base.builtins and base.worker_state is not None,
        )
        tools = [*base.tools.values(), *delivery]
        if self.options.enable_program:
            tools.append(program_tool(tool_revision(base.tools["inspect_data_file"])))
        return index_tools(tools)

    def bind_delivery_commands(
        self, registry: dict[str, Tool], store: Store, thread_id: str, provisioner: GitWorktreeProvisioner,
    ) -> None:
        """Attach the live bundle journal without changing the command definitions."""
        bundles = BundleJournal(store, thread_id, self.root, self.artifacts)
        for name in ("bash", "manage_command"):
            registry[name] = _command_bundle_tool(
                registry[name], self.root, self.checkpoints, provisioner, self.sessions, bundles, launch=name == "bash",
            )

    def effective_budget(self, budget: Limits, registry: Mapping[str, Tool]) -> Limits:
        """Explicit limits win. Web tools share the same settings as the budget ledger."""
        if not WEB_TOOL_NAMES.intersection(registry):
            return budget
        limits = self.web_limits or load_web_limits()
        return replace(
            budget,
            web_requests=budget.web_requests if budget.web_requests is not None else limits.turn_requests,
            browser_requests=(
                budget.browser_requests if budget.browser_requests is not None else limits.browser_requests
            ),
        )


# Preserve the public definition order. A child constructs only its inherited subset.
_BUILTIN_FACTORIES: Mapping[str, Callable[[_WorkspaceTools], Tool]] = {
    "read": lambda scope: create_read_tool(scope.root, external_read_dirs=scope.access.external_read_dirs),
    "write": lambda scope: create_write_tool(scope.root, allow_external=scope.access.desktop_approval),
    "bash": lambda scope: create_bash_tool(
        scope.root, sessions=scope.sessions, isolated=scope.options.enable_delivery,
    ),
    "manage_command": lambda scope: create_manage_command_tool(scope.sessions),
    "list_files": lambda scope: create_list_files_tool(scope.root, external_read_dirs=scope.access.external_read_dirs),
    "search_text": lambda scope: create_search_text_tool(scope.root),
    "inspect_data_file": lambda scope: create_inspect_data_file_tool(
        scope.root,
        external_read_dirs=scope.access.external_read_dirs,
    ),
    "apply_patch": lambda scope: create_apply_patch_tool(scope.root),
    "update_plan": lambda scope: create_update_plan_tool(),
    "read_artifact": _WorkspaceTools.read_artifact,
    "web_fetch": _WorkspaceTools.web_fetch,
    "web_search": _WorkspaceTools.web_search,
    "invoke_skill": lambda scope: create_invoke_skill_tool(scope.skills),
    "materialize_skill_asset": lambda scope: create_materialize_skill_asset_tool(scope.root),
}
_BUILTIN_TOOL_NAMES = frozenset(_BUILTIN_FACTORIES)


def _command_bundle_tool(
    tool: Tool, workspace: Path, checkpoints: WorkspaceCheckpoints, provisioner: GitWorktreeProvisioner,
    sessions: CommandSessions, bundles: BundleJournal, *, launch: bool,
) -> Tool:
    original_run = tool.run
    original_recover = tool.recover_result

    def with_receipt(result: ToolReturn, receipt: Mapping[str, JsonValue]) -> ToolReturn:
        fields = dict(result.output) if isinstance(result.output, Mapping) else {}
        fields.update(bundle_id=receipt["bundle_id"], bundle_paths=receipt["bundle_paths"])
        return replace(result, output=fields, evidence={**result.evidence, **receipt})

    def release(session_id: str) -> None:
        try:
            sessions.release_workspace(session_id)
        except (CommandSessionError, OSError):
            logger.warning("deferred cleanup for %s after recording its workspace bundle", session_id)

    async def run(args: Mapping[str, JsonValue], context: ToolExecContext) -> ToolReturn:
        permissions = context.permissions
        if launch:
            spec, checkpoint_id = context.sandbox, context.process_checkpoint_id
            if spec is None or checkpoint_id is None or permissions is None:
                raise ValueError("isolated command requires a sandbox and a recorded pre-write snapshot")
            scratch = Path(spec.scratch_dir).resolve()
            checkout = scratch / "checkout"
            with checkpoints.materialize(checkpoint_id, scratch=scratch) as copy:
                require_snapshot_access(permissions, workspace, copy)
                os.rename(copy, checkout)
            execution = replace(context, process_workspace=checkout)
            result = await cast("Awaitable[ToolReturn]", original_run(args, execution))
        else:
            result = await cast("Awaitable[ToolReturn]", original_run(args, context))
        session_id = result.evidence.get("session_id")
        if (
            (result.error and result.error.code == "command_session_lost")
            or not isinstance(session_id, str)
            or permissions is None
        ):
            return result
        try:
            prior = bundles.command_receipt(session_id)
            if prior is not None:
                release(session_id)
                return with_receipt(result, prior)
            dispatch = bundles.command_dispatch(session_id)
            if dispatch is None:
                return result
            candidate = sessions.retained_candidate(session_id)
            turn_id, checkpoint_id = dispatch
            if candidate is None or candidate[1] != checkpoint_id:
                return result
            retained_path, _, identity = candidate
            private = host_private_paths()
            sources = permission_sources(permissions, workspace, private_paths=private)
            with checkpoints.materialize(checkpoint_id) as baseline:
                inspection = provisioner.capture_bundle(
                    baseline, retained_path, candidate_identity=identity,
                    read_allowed=lambda path: not is_read_denied(sources, workspace / path, private_paths=private),
                )
            receipt = bundles.record(turn_id, checkpoint_id, inspection, session_id=session_id)
            release(session_id)
            return with_receipt(result, receipt)
        except (CheckpointError, CommandSessionError, DeliveryError, OSError, ValueError) as exc:
            fields = dict(result.output) if isinstance(result.output, Mapping) else {}
            fields["bundle_collection_pending"] = str(exc)
            return replace(result, output=fields, evidence={**result.evidence, "bundle_collection_pending": True})

    def recover(dispatch: str) -> ToolReturn | None:
        result = original_recover(dispatch) if original_recover is not None else None
        if result is None:
            return None
        session_id = "cmd_" + dispatch
        receipt = bundles.command_receipt(session_id)
        return result if receipt is None else with_receipt(result, receipt)

    return replace(tool, run=run, recover_result=recover if original_recover is not None else None)


@contextlib.asynccontextmanager
async def _register_host_hook(
    spec: HookSpec,
) -> AsyncIterator[tuple[asyncio.subprocess.Process, ProcessSignaler]]:
    ensure_host_state_dir()
    marker = command_jobs_dir() / f"hook_{secrets.token_hex(16)}.json"
    async with registered_process(
        spec.argv, cwd=Path(spec.directory), env={"PATH": os.defpath}, marker=marker, kind="hook",
        stdin=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
    ) as owned:
        yield owned.process, owned.signal


async def _spawn_host_hook(
    spec: HookSpec, request: Mapping[str, JsonValue]
) -> HookOutcome:
    """Use the registered process group for cancellation and cleanup."""
    return await spawn_hook(
        spec, request, kill_group=signal_group, registered_spawn=_register_host_hook,
    )


def _host_hook_setup(root: Path) -> HookSetup:
    """Bind the hook snapshot and the runner to the same absolute workspace."""
    specs = load_host_hooks(root.expanduser().resolve(), None)
    return HookSetup(specs=specs, spawn=_spawn_host_hook)


def resolve_declared_policy(root: Path, explicit: PermissionPolicy | None) -> PermissionPolicy:
    """Use the explicit policy, workspace declaration or built-in defaults, in order.

    MCP discovery and session creation share this loader. An invalid declaration
    must fail before exposing capabilities.
    """
    if explicit is not None:
        return explicit
    path = root / ".praxis" / "permissions.json"
    if not path.exists():
        return PermissionPolicy()
    try:
        return PermissionPolicy.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"cannot load policy file {path}: {exc}") from exc


async def connect_mcp_servers(
    workspace: Path,
    *,
    policy: PermissionPolicy | None = None,
    network_verdict_at_connect: Callable[[str], PolicyVerdict] | None = None,
    ceilings: tuple[PermissionPolicy, ...] = (),
    authorize_discovery: Callable[[], None] | None = None,
    refresh_catalog: bool = False,
) -> McpBundle:
    """Bind trusted MCP configuration, live network policy and sandboxed process launch.

    A matching HTTP catalog can publish descriptors without opening a connection.
    Cache misses require live discovery. The returned bundle owns all live clients.
    """
    root = workspace.resolve()
    initial = resolve_declared_policy(root, policy)
    resolved = resolve_policy(initial, root)
    declaration = root / ".praxis" / "permissions.json"
    had_declaration = declaration.exists()

    def live_verdict(url: str) -> PolicyVerdict:
        early = network_verdict_at_connect(url) if network_verdict_at_connect else network_decision(resolved, url)
        current = early
        if had_declaration or declaration.exists():
            current = network_decision(resolve_policy(resolve_declared_policy(root, None), root), url)
        if "deny" in (early, current):
            return "deny"
        return "ask" if "ask" in (early, current) else "allow"

    return await _connect_mcp_servers(
        root,
        policy=initial,
        sandbox_compiler=compile_sandbox,
        env_builder=child_env,
        network_verdict_at_connect=live_verdict,
        ceilings=ceilings,
        authorize_discovery=authorize_discovery,
        use_http_catalog=True,
        refresh_catalog=refresh_catalog,
    )


async def login_mcp_oauth(
    workspace: Path, name: str, *,
    policy: PermissionPolicy | None = None,
    redirect_handler: Callable[[str], Awaitable[None]] | None = None,
    timeout_seconds: float = 180.0,
) -> None:
    """Authorize a configured HTTP MCP server through an explicit human login."""
    root = workspace.resolve()
    path = resolve_mcp_config_path(root)
    if path is None:
        raise ValueError("MCP OAuth server is not configured")
    revision = config_sha256(path)
    config = next((entry for entry in load_mcp_configs(root, path) if entry.name == name), None)
    if not isinstance(config, HttpServerConfig) or not config.oauth:
        raise ValueError("MCP OAuth server must be configured and enabled")

    def authorize_io() -> None:
        if resolve_mcp_config_path(root) != path or config_sha256(path) != revision:
            raise ValueError("MCP OAuth configuration changed during login")

    def verdict(url: str) -> PolicyVerdict:
        selected = network_decision(resolve_policy(resolve_declared_policy(root, policy), root), url)
        if policy is None or not (root / ".praxis" / "permissions.json").exists():
            return selected
        current = network_decision(resolve_policy(resolve_declared_policy(root, None), root), url)
        if "deny" in (selected, current):
            return "deny"
        return "ask" if "ask" in (selected, current) else "allow"

    await _login_mcp_oauth(
        config, verdict, authorize_io=authorize_io, redirect_handler=redirect_handler, timeout_seconds=timeout_seconds,
    )


def _sweep_workspace_writers(owner: CommandSessions, descriptor: int) -> bool:
    route = owner.workspace_writer_route(descriptor)
    results = sweep_orphan_command_jobs(
        kill_group=signal_group, owner_identity=may_own_process, group_identity=probe_process_group,
        command_claim=command_recovery_claim, reclaim_scratch=reclaim_scratch,
        registered_signal=signal_registered_group,
        workspace_scopes=(owner.workspace_scope(), owner.workspace_scope(legacy=True)),
        writer_route=route,
    )
    inactive = all(result.state in ("killed", "stale") or result.writer_inactive for result in results)
    if inactive and route is not None:
        owner.clear_workspace_writer_route(descriptor)
    return inactive


def _checkpoint_is_current(
    checkpoints: WorkspaceCheckpoints, version: str, *, require_complete_tree: bool = False,
) -> bool:
    preview = checkpoints.preview(version)
    if require_complete_tree and preview.unsupported:
        return False
    return not (preview.changes or preview.conflicts or preview.directories_created or preview.directories_removed)


def _verification_preview_is_current(
    delivery: DeliveryJournal, version: str, *, commit: DeliveryCommitResult | None = None,
) -> bool:
    preview = delivery.recorded_preview(version)
    if delivery.current_preview_id(preview) == version:
        return True
    if commit is None:
        branch = preview.target_ref.removeprefix("refs/heads/")
        receipt = delivery.completion_commit(preview.source_turn_id, branch)
        commit = receipt[1] if receipt is not None else None
    return commit is not None and commit.intent.preview.preview_id == version


def _operator_tools(
    workspace: Path, store: Store, thread_id: str, checkpoints: WorkspaceCheckpoints, delivery: DeliveryJournal,
    artifacts: ArtifactStore, provisioner: GitWorktreeProvisioner,
) -> dict[str, Tool]:
    journal = RewindJournal(store, thread_id, workspace, checkpoints)
    bundles = BundleJournal(store, thread_id, workspace, artifacts)
    sessions = CommandSessions(workspace)

    def snapshot_current(context: ToolExecContext, source_turn_id: str | None) -> tuple[str, str]:
        if context.turn_id is None or context.dispatch_id is None:
            raise DeliveryConflictError("live verification requires a durable dispatch")
        if source_turn_id is not None:
            operator = get_turn(store, context.turn_id)
            source = get_turn(store, source_turn_id)
            if (
                operator is None or operator.binding.get("operator_tool") != VERIFY_CHANGES_TOOL
                or source is None or source.binding.get("operator_tool") is not None or source.thread_id != thread_id
                or resolve_execution_location(store, source).workspace != workspace
            ):
                raise DeliveryConflictError("verification source must be a model Turn in this workspace and thread")
        with WorkspaceWriteLock(workspace) as ownership:
            if not ownership.try_acquire() or not _sweep_workspace_writers(sessions, ownership.fd):
                raise DeliveryConflictError("workspace writers must settle before verification")
            checkpoint = checkpoints.snapshot(
                ownership.fd,
                trigger="verification",
                origin_id=context.dispatch_id,
            )
            if checkpoint.unsupported:
                paths = ", ".join(repr(path[:120]) for path in checkpoint.unsupported[:5])
                raise DeliveryConflictError(f"live verification cannot snapshot these workspace entries: {paths}")
        return checkpoint.checkpoint_id, source_turn_id or context.turn_id

    def bundle_targets(bundle_id: str) -> tuple[Path, ...]:
        paths = bundles.receipt(bundle_id, selected=True).get("bundle_paths")
        if not isinstance(paths, tuple) or not all(isinstance(path, str) for path in paths):
            raise DeliveryConflictError("workspace bundle paths are missing")
        result = tuple(workspace / cast(str, path) for path in paths)
        if any(not path.is_relative_to(workspace) or path == workspace or ".." in path.parts for path in result):
            raise DeliveryConflictError("workspace bundle contains an invalid path")
        return result

    def inspect_bundle(
        bundle_id: str, paths: tuple[str, ...] | None, context: ToolExecContext,
    ) -> Mapping[str, JsonValue]:
        if context.permissions is None or context.turn_id is None:
            raise DeliveryConflictError("workspace bundle inspection requires an authorized dispatch")
        raw, receipt = bundles.load(bundle_id)
        checkpoint = cast(str, receipt["checkpoint_id"])
        private = host_private_paths()
        sources = permission_sources(context.permissions, workspace, private_paths=private)
        with checkpoints.materialize(checkpoint) as baseline:
            inspection = provisioner.select_bundle(
                raw, baseline, paths=paths,
                read_allowed=lambda path: not is_read_denied(sources, workspace / path, private_paths=private),
            )
        if not inspection.paths:
            raise DeliveryConflictError("workspace bundle selection contains no changes")
        return bundles.record(context.turn_id, checkpoint, inspection, source_bundle=bundle_id)

    def apply_bundle(bundle_id: str, context: ToolExecContext) -> ApplyResult:
        if context.permissions is None or context.workspace_write_fd is None or context.resolved_use is None:
            raise DeliveryConflictError("workspace bundle application requires an authorized writer")
        selected = bundles.receipt(bundle_id, selected=True)
        raw, _ = bundles.load(bundle_id)
        expected = cast(Mapping[str, str | None], selected["preimages"])
        private = host_private_paths()
        sources = permission_sources(context.permissions, workspace, private_paths=private)
        paths = {target.value for target in context.resolved_use.targets if target.kind == "path"}
        if paths != {str(path) for path in bundle_targets(bundle_id)}:
            raise DeliveryConflictError("workspace bundle targets changed after approval")
        return provisioner.apply(
            workspace, raw, preimages=expected, workspace_fd=context.workspace_write_fd,
            write_allowed=lambda path: all(path_access(source, path, write=True) for source in sources),
            exact_targets=True,
        )

    bundle_tools = create_bundle_tools(inspect=inspect_bundle, targets=bundle_targets, apply=apply_bundle)
    rewind = create_rewind_tool(
        checkpoints, load_targets=journal.targets, record_intent=journal.record, find_intent=journal.recover,
    )
    commit_tools = create_commit_tools(
        preview=delivery.preview, source_targets=delivery.source_targets, commit_targets=delivery.targets,
        commit=delivery.commit, recover=delivery.recover,
    )

    git = GitPublication(child_env)
    publication = Publication(
        store, workspace, git.target, lambda root: resolve_declared_policy(root, None),
        ref_target=lambda root, ref: git.target(root, ref=ref),
        review=ChannelReviews(store, workspace, git.review_position).observe,
        repository_id=lambda root: GitDelivery(root).repository_id(),
        validate_branch=git.validate_branch,
    )

    def publication_preview(
        request: PublicationRequest, branch: str, commit_sha: str, context: ToolExecContext,
    ) -> Mapping[str, JsonValue]:
        repo_id = delivery.require_committed_ref(branch, commit_sha)
        draft = publication.prepare(
            request, thread_id=thread_id, managed_ref=f"refs/heads/{branch}", commit_sha=commit_sha,
            turn_id=context.turn_id, repository_id=repo_id,
        )
        return cast("Mapping[str, JsonValue]", draft)

    def publication_intent(operation_id: str, kind: PublicationKind) -> PublicationIntent:
        intent = publication.delivery_intent(operation_id, thread_id, kind)
        if delivery.require_committed_ref(intent.target.branch, intent.target.head_sha) != intent.repository_id:
            raise DeliveryConflictError("publication repository identity changed after preview")
        return intent

    def queue_publication(
        operation_id: str, kind: PublicationKind, context: ToolExecContext,
    ) -> Mapping[str, JsonValue]:
        if context.turn_id is None or context.dispatch_id is None:
            raise DeliveryConflictError("publication requires an approved dispatch")
        publication_intent(operation_id, kind)
        queued = publication.enqueue_approved(operation_id, context.turn_id, context.dispatch_id, kind)
        return cast("Mapping[str, JsonValue]", queued)

    publish_tools = create_publication_tools(
        prepare=publication_preview, intent_for=publication_intent, enqueue=queue_publication,
        recover=lambda dispatch, kind: cast(
            "Mapping[str, JsonValue] | None", publication.recover_dispatch(thread_id, dispatch, kind),
        ),
    )

    @contextlib.contextmanager
    def open_candidate(
        selector: str, version: str, bound_baseline: str | None, scratch: Path,
    ) -> Iterator[tuple[Path, str, str | None]]:
        if selector == "preview_id":
            preview = delivery.recorded_preview(version)
            if preview.tree is None:
                raise DeliveryConflictError("the verification preview has no candidate tree")
            with delivery.adapter.materialize(preview, scratch=scratch) as candidate:
                yield candidate, preview.tree, None
        elif selector in ("checkpoint_id", "current"):
            checkpoint = checkpoints.get(version) if selector == "current" else journal.owned_checkpoint(version)
            with checkpoints.materialize(version, scratch=scratch) as candidate:
                yield candidate, checkpoint.tree, version
        elif selector == "bundle_id":
            selected = bundles.receipt(version, selected=True)
            raw, _ = bundles.load(version)
            checkpoint_id = cast(str, selected["checkpoint_id"])
            if checkpoint_id != bound_baseline:
                raise DeliveryConflictError("workspace bundle baseline changed during authorization")
            checkpoint = checkpoints.get(checkpoint_id)
            with checkpoints.materialize(checkpoint_id, scratch=scratch) as candidate:
                preimages = cast(Mapping[str, str | None], selected["preimages"])
                applied = provisioner.apply(candidate, raw, preimages=preimages, exact_targets=True)
                if applied.conflicts:
                    raise DeliveryConflictError("bundle no longer matches the candidate checkpoint")
                yield candidate, checkpoint.tree, checkpoint_id
        else:
            raise DeliveryConflictError("select a delivery preview or checkpoint")

    def current_version(selector: str, version: str, baseline: str | None) -> str | None:
        try:
            if selector == "preview_id" and _verification_preview_is_current(delivery, version):
                return version
            if selector == "checkpoint_id" and journal.owned_checkpoint(version).trigger == "turn_review":
                # A review pins an immutable candidate. Later live edits do not change what was tested.
                return version
            if baseline is not None and _checkpoint_is_current(
                checkpoints, baseline, require_complete_tree=selector == "current",
            ):
                return version
        except (CheckpointError, DeliveryError, OSError):
            return None
        return None

    async def run_candidate(candidate: Path, command: str, timeout: int, context: ToolExecContext) -> ToolReturn:
        (candidate / ".praxis").mkdir(mode=0o700)
        runner = create_bash_tool(candidate, sessions=CommandSessions(candidate))
        with WorkspaceWriteLock(candidate) as ownership:
            if not ownership.try_acquire():
                raise OSError("isolated verification checkout is busy")
            return await cast(
                "Awaitable[ToolReturn]",
                runner.run(
                    {"command": command, "timeout_seconds": timeout},
                    replace(context, workspace_write_fd=ownership.fd),
                ),
            )

    verify = create_verify_tool(
        workspace, load_check=lambda name: verification_check(workspace, name),
        bundle_baseline=lambda version: cast(str, bundles.receipt(version, selected=True)["checkpoint_id"]),
        snapshot_current=snapshot_current,
        open_candidate=open_candidate, current_version=current_version, run_candidate=run_candidate,
        save_log=artifacts.put,
    )
    return index_tools((rewind, *commit_tools, *bundle_tools, verify, *publish_tools))


def open_session_controls(
    workspace: Path,
    *,
    thread_id: str,
    db_path: Path | None = None,
    policy: PermissionPolicy | None = None,
    mode: PermissionMode | None = None,
    read_only: bool = False,
) -> Session:
    """Open durable controls and local operator capabilities without a model adapter."""
    validate_thread_id(thread_id)
    root = workspace.resolve()
    candidate = db_path if db_path is not None else root / ".praxis" / "praxis.sqlite"
    declared = resolve_declared_policy(root, policy)
    if not read_only:
        candidate.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    store = Store(candidate, read_only=read_only)
    try:
        checkpoints = ShadowCheckpoints(root)
        sessions = CommandSessions(root)
        delivery = None if read_only else DeliveryJournal(store, thread_id, root, GitDelivery(root))
        artifacts = ArtifactStore(root / ".praxis" / "artifacts")
        sandbox = probe_backend()

        def permissions() -> PermissionContext:
            effective = resolve_declared_policy(root, policy)
            return PermissionContext(
                workspace=str(root), policy=effective, mode=mode or effective.approval, sandbox=sandbox,
            )

        return Session(
            store, EventBus(), root, SessionModel(), {},
            PermissionContext(workspace=str(root), policy=declared, mode=mode or declared.approval, sandbox=sandbox),
            thread_id, options=SessionOptions(),
            control_policy=lambda location: resolve_declared_policy(location, policy),
            checkpoints=checkpoints,
            operator_tools={} if delivery is None else _operator_tools(
                root, store, thread_id, checkpoints, delivery, artifacts, GitWorktreeProvisioner(child_env),
            ),
            operator_hooks=lambda: _host_hook_setup(root),
            reconcile_workspace_writers=lambda fd: _sweep_workspace_writers(sessions, fd),
            reload_permissions=permissions if policy is None else None,
            compile_sandbox=compile_sandbox, finalize_sandbox=finalize_sandbox, artifacts=artifacts,
            input_artifacts=artifacts,
        )
    except BaseException:
        store.close()
        raise


def open_channels(
    workspace: Path, *, db_path: Path | None = None, outbox_provider: OutboxProvider | None = None,
) -> Channels:
    root = workspace.resolve()
    db = (db_path if db_path is not None else root / ".praxis" / "praxis.sqlite").resolve()
    db.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    git = GitPublication(child_env)
    native = outbox_provider if isinstance(outbox_provider, ProviderClient) else ProviderClient(git=git)
    return Channels(
        root, Store(db),
        lambda thread_id: open_session_controls(root, thread_id=thread_id, db_path=db),
        parse_event,
        outbox_provider if outbox_provider is not None else native,
        ci_provider=native, publication_provider=native, git_target=git.target,
        git_ref_target=lambda location, ref: git.target(location, ref=ref),
        review_position=git.review_position,
        repository_id=lambda location: GitDelivery(location).repository_id(),
        validate_branch=git.validate_branch,
        policy=lambda location: resolve_declared_policy(location, None),
    )


def channel_resume_ceiling(workspace: Path, db_path: Path, turn_id: str) -> PermissionPolicy | None:
    """Reject revoked resume before CLI tool discovery, using its verified database."""
    store = Store(db_path, read_only=True)
    try:
        turn = get_turn(store, turn_id)
        if turn is None:
            raise ValueError("unknown resume turn")
        source = store.snapshot(lambda conn: turn_source_tx(conn, turn.binding, str(workspace), turn.thread_id))
        return source.registration.ceiling if source is not None else None
    finally:
        store.close()


def _session_origin(
    database: Path, turn_id: str | None, thread_id: str | None, *, read_only: bool = False,
) -> tuple[Turn, ExecutionLocation] | None:
    """Read binding and execution identity together. Only child threads inherit a location on a new Turn."""
    if (turn_id is None and thread_id is None) or not database.is_file():
        return None

    def read(conn: Connection) -> tuple[Turn, ExecutionLocation] | None:
        if turn_id is not None:
            turn = get_turn_tx(conn, turn_id)
        elif thread_id is not None:
            turn = first_turn_tx(conn, thread_id)
        else:
            return None
        if turn is None:
            return None
        if thread_id is not None and thread_id != turn.thread_id:
            raise ValueError(
                f"turn {turn_id!r} belongs to thread {turn.thread_id!r}, not {thread_id!r} (different thread)"
            )
        try:
            location = resolve_execution_location_tx(conn, turn, database)
        except ExecutionIdentityError:
            if turn_id is not None:
                raise
            # Leave an unresolvable thread available for diagnostic reads.
            return None
        if turn_id is None and location.child_assembly is None:
            return None
        validate_thread_id(location.thread_id)
        return turn, location

    with contextlib.closing(Store(database, read_only=read_only)) as probe:
        return probe.snapshot(read)


def resolve_resume_location(
    workspace: Path, turn_id: str, *, db_path: Path | None = None, thread_id: str | None = None
) -> ExecutionLocation:
    """Find the persisted execution location without assembling or sweeping a session."""
    candidate = db_path if db_path is not None else workspace / ".praxis" / "praxis.sqlite"
    origin = _session_origin(candidate, turn_id, thread_id, read_only=True)
    if origin is None:
        raise ValueError(f"unknown turn_id: {turn_id!r}")
    return origin[1]


def _child_writers_inactive(workspace: Path, descriptor: int) -> bool:
    return _sweep_workspace_writers(CommandSessions(workspace), descriptor)


def _recover_workspaces(
    root: Path,
    store: Store,
    provisioner: GitWorktreeProvisioner,
    *,
    run_sweep: bool,
) -> None:
    if run_sweep:
        try:
            sweep_child_workspaces(root, store, provisioner, _child_writers_inactive)
        except (OSError, RuntimeError, ValueError):
            logger.warning("managed child workspace sweep deferred", exc_info=True)

    try:
        orphan_summaries = sweep_orphan_command_jobs(
            kill_group=signal_group,
            owner_identity=may_own_process,
            group_identity=probe_process_group,
            command_claim=command_recovery_claim,
            reclaim_scratch=reclaim_scratch,
            registered_signal=signal_registered_group,
        )
    except Exception:  # noqa: BLE001 — 清扫不是会话可用性的前置条件
        logger.warning("orphan command job sweep failed", exc_info=True)
        orphan_summaries = ()
    if orphan_summaries:
        logger.info(
            "swept %d orphan command job marker(s): %s",
            len(orphan_summaries),
            ", ".join(f"{s.session_id}={s.state}" for s in orphan_summaries),
        )


def _completion_evaluator(
    root: Path,
    store: Store,
    resolved_thread: str,
    checkpoints: WorkspaceCheckpoints,
    delivery: DeliveryJournal,
) -> Callable[[str, CompletionPolicy, Sequence[str]], CompletionEvidence]:
    def current_check(receipt: VerificationReceipt, commit: DeliveryCommitResult | None) -> str | None:
        try:
            _, _, revision = verification_check(root, receipt.check)
            if receipt.check_revision != f"{receipt.check}:{revision}":
                return None
            if receipt.selector == "preview_id":
                if _verification_preview_is_current(delivery, receipt.version, commit=commit):
                    return f"git:{receipt.tree}"
                return None
            checkpoint = checkpoints.get(receipt.version)
            if (
                checkpoint.tree == receipt.tree
                and not checkpoint.unsupported
                and _checkpoint_is_current(checkpoints, receipt.version, require_complete_tree=True)
            ):
                return f"workspace:{checkpoint.tree}"
        except (CheckpointError, DeliveryError, OSError):
            return None
        return None

    def completion_evaluator(
        turn_id: str,
        requirements: CompletionPolicy,
        unknown: Sequence[str],
    ) -> CompletionEvidence:
        ci_checks = None
        if requirements.ci is not None:
            ci = ChannelCI(
                store,
                root,
                ProviderClient(git=GitPublication(child_env)),
                lambda location: resolve_declared_policy(location, None),
            )
            ci_checks = ci.checks
        return evaluate_completion(
            store,
            turn_id=turn_id,
            thread_id=resolved_thread,
            workspace=root,
            policy=requirements,
            delivery=delivery,
            current_check=current_check,
            ci_checks=ci_checks,
            unknown_calls=unknown,
        )

    return completion_evaluator


def _offline_delivery_tools(root: Path, *, enable_delivery: bool) -> dict[str, Tool]:
    """Build the same declarations without binding a database or Git actions."""

    def offline(*args: object, **kwargs: object) -> NoReturn:
        raise RuntimeError("offline tool definitions cannot execute")

    verify = create_verify_tool(
        root,
        load_check=offline,
        bundle_baseline=offline,
        snapshot_current=offline,
        open_candidate=offline,
        current_version=offline,
        run_candidate=offline,
        save_log=offline,
    )
    if not enable_delivery:
        return index_tools((verify,))
    return index_tools(
        (
            *create_commit_tools(
                preview=offline,
                source_targets=offline,
                commit_targets=offline,
                commit=offline,
                recover=offline,
            ),
            *create_bundle_tools(inspect=offline, targets=offline, apply=offline),
            verify,
            *create_publication_tools(prepare=offline, intent_for=offline, enqueue=offline, recover=offline),
        )
    )


def _model_delivery_tools(
    root: Path,
    operators: Mapping[str, Tool],
    *,
    enable_delivery: bool,
    enable_verification: bool,
) -> tuple[Tool, ...]:
    """Keep recovery and direct push operator-only. A configured check can stand alone."""
    if enable_delivery:
        return tuple(
            replace(tool, overflow_group="delivery", search_hint="verify changes, bundles, git publication 交付")
            for name, tool in operators.items()
            if name not in (REWIND_TOOL, PUSH_DELIVERY_TOOL)
        )
    if not enable_verification:
        return ()
    try:
        names = verification_checks(root)
    except DeliveryError:
        return ()
    if not names:
        return ()
    verify = operators[VERIFY_CHANGES_TOOL]
    description = verify.definition.description + " Configured checks: " + json.dumps(names[:32])
    return (replace(verify, definition=replace(verify.definition, description=description)),)


async def preview_tools(
    workspace: str | Path = ".",
    *,
    policy: PermissionPolicy | None = None,
    mode: PermissionMode | None = None,
    options: SessionOptions | None = None,
    query: str | None = None,
    limit: int = 5,
    offset: int = 0,
) -> ToolPreview:
    """Propose a fresh local tool set. No model, credentials, database, MCP connection or dispatch."""
    if options is not None and not isinstance(options, SessionOptions):
        raise TypeError("options must be SessionOptions")
    if mode is not None and mode not in PERMISSION_MODES:
        raise ValueError("unknown permission mode")
    if query is None and (offset != 0 or limit != 5):
        raise ValueError("limit and offset require a query")
    if query is not None:
        args = validate_discovery_input({"query": query, "offset": offset, "limit": limit})
        offset, limit = cast(int, args["offset"]), cast(int, args["limit"])

    settings = options or SessionOptions()
    root = Path(workspace).resolve()
    if not root.is_dir():
        raise ValueError("workspace must be an existing directory")
    declared = resolve_declared_policy(root, policy)
    servers = preview_mcp_servers(root)
    assembly = _WorkspaceTools(
        root,
        CommandSessions(root),
        ArtifactStore(root / ".praxis" / "artifacts"),
        load_skill_catalog(root),
        ShadowCheckpoints(root),
        options=settings,
    )
    try:
        base = assembly.base_registry(
            tools=None,
            extra_tools=(),
            enable_subagents=True,
            child=False,
            unit_costs=None,
        )
        operators = _offline_delivery_tools(root, enable_delivery=settings.enable_delivery)
        registry = assembly.model_registry(base, operators)
        permissions = PermissionContext(
            workspace=str(root),
            policy=declared,
            mode=mode or declared.approval,
            session_rules=base.rules,
        )
        tools = step_tools(registry, permissions, settings.tool_mode)
        definitions = [tool.definition for tool in tools.candidate_tools]
        encoded = json.dumps(to_openai_tools(definitions), ensure_ascii=False, separators=(",", ":")).encode()
        search = tools.search.page(query, offset=offset, limit=limit) if query is not None and tools.search else None
        return ToolPreview(
            tool_mode=settings.tool_mode,
            permission_mode=permissions.mode,
            tools=tools.describe(),
            published=tuple(definition.name for definition in definitions),
            openai_tool_bytes=len(encoded),
            mcp_servers=servers,
            search=search,
        )
    finally:
        async with contextlib.AsyncExitStack() as resources:
            resources.push_async_callback(assembly.sessions.aclose)
            if assembly.web_client is not None:
                resources.push_async_callback(assembly.web_client.aclose)
            if assembly.browser_owner is not None:
                resources.push_async_callback(assembly.browser_owner.aclose)


@dataclass(frozen=True, slots=True)
class _SessionPermissions:
    current: PermissionContext
    reload: Callable[[], PermissionContext] | None
    reload_host: Callable[[], PermissionContext]
    child_mode: WorkspaceMode | None


@dataclass(slots=True)
class _SessionWorkspace:
    """Live workspace resources. Until a Session takes them, assembly owns the store."""

    store: Store
    bus: EventBus
    provisioner: GitWorktreeProvisioner
    tools: _WorkspaceTools
    hooks: HookSetup
    memory: MemoryDriver | None

    def permissions(
        self,
        policy: PermissionPolicy | None,
        mode: PermissionMode | None,
        registry: _RegisteredTools,
        *,
        child_mode: WorkspaceMode | None = None,
        inherited: tuple[PermissionPolicy, ...] = (),
    ) -> _SessionPermissions:
        root = self.tools.root
        sandbox = probe_backend()

        def load(*, host: bool = False) -> PermissionContext:
            # A host must re-read workspace policy even when the caller supplied a ceiling.
            declared = resolve_declared_policy(root, None if host else policy)
            ceilings = (*inherited, policy) if host and policy is not None else inherited
            if child_mode is not None:
                ceilings = _child_ceilings(
                    parent_policy=declared,
                    parent_ceilings=ceilings,
                    tool_subset=tuple(registry.tools.values()),
                    workspace_mode=child_mode,
                )
            return PermissionContext(
                workspace=str(root),
                policy=declared,
                mode=mode if mode is not None else declared.approval,
                sandbox=sandbox,
                ceilings=ceilings,
                session_rules=registry.rules,
                external_read_dirs=self.tools.access.external_read_dirs,
                desktop_approval=self.tools.access.desktop_approval,
            )

        return _SessionPermissions(load(), load if policy is None else None, lambda: load(host=True), child_mode)

    def start(
        self,
        thread_id: str | None,
        client: SessionModel,
        base: _RegisteredTools,
        permissions: _SessionPermissions,
        *,
        reviewer: ApprovalReviewer | None,
        subagent_limits: Mapping[str, int] | None = None,
    ) -> Session:
        store, assembly = self.store, self.tools
        root = assembly.root
        thread = thread_id if thread_id is not None else store.create_thread()
        store.ensure_thread(thread)
        options = assembly.options
        options = replace(options, budget=assembly.effective_budget(options.budget, base.tools))
        artifacts = assembly.artifacts if "read_artifact" in base.tools else None
        delivery = DeliveryJournal(store, thread, root, GitDelivery(root))
        operators = _operator_tools(
            root, store, thread, assembly.checkpoints, delivery, assembly.artifacts, self.provisioner,
        )
        registry = assembly.model_registry(base, operators)
        if options.enable_delivery and base.builtins:
            assembly.bind_delivery_commands(registry, store, thread, self.provisioner)

        needs_manager = base.worker_state is not None or self.memory is not None
        # Child drivers must stop before any borrowed integrations or provider are released.
        owners = (
            assembly if needs_manager else None,
            assembly.mcp, assembly.browser_owner, assembly.web_client, client.owner,
        )
        session = Session(
            store, self.bus, root, client, registry, permissions.current, thread,
            options=options,
            approval_reviewer=reviewer,
            compile_sandbox=compile_sandbox,
            finalize_sandbox=finalize_sandbox,
            artifacts=artifacts,
            input_artifacts=assembly.artifacts,
            command_sessions=assembly.sessions,
            hooks=self.hooks,
            skills_catalog=assembly.skills,
            integrations=tuple(owner for owner in owners if owner is not None),
            browser_tools_factory=assembly.refresh_browser if assembly.browser_group else None,
            browser_tools=assembly.browser_group,
            browser_integration=assembly.browser_owner,
            child_session_factory=assembly.spawn_child,
            subagent_limits=subagent_limits,
            worker_state=base.worker_state,
            persist_always=assembly.access.persist_grants and permissions.child_mode != "read_only",
            child_workspace_mode=permissions.child_mode,
            memory=self.memory,
            reload_permissions=permissions.reload,
            reload_host_permissions=permissions.reload_host,
            reconcile_workspace_writers=lambda fd: _sweep_workspace_writers(assembly.sessions, fd),
            checkpoints=assembly.checkpoints,
            operator_tools=operators,
            completion_evaluator=_completion_evaluator(root, store, thread, assembly.checkpoints, delivery),
        )
        assembly.session = session
        if needs_manager:
            assembly.manager = SubagentManager(
                parent=session,
                store=store,
                provisioner=self.provisioner,
                limits_cfg=subagent_limits if subagent_limits is not None else {},
                output_reserve=client.max_output_tokens,
                reconcile_workspace_writers=_child_writers_inactive,
                save_bundle=artifacts.put if artifacts is not None else None,
            )
        return session


@contextlib.contextmanager
def _open_workspace(
    root: Path,
    db_path: Path | None,
    options: SessionOptions,
    *,
    role: Literal["standalone", "host", "job", "child"],
    hooks: HookSetup | None = None,
    skills: SkillCatalog | None = None,
    access: WorkspaceAccess = _WORKSPACE_ONLY,
) -> Iterator[_SessionWorkspace]:
    # Reject invalid host configuration before recovery can alter durable state.
    hook_setup = hooks if hooks is not None else _host_hook_setup(root)
    catalog = skills if skills is not None else load_skill_catalog(root)
    praxis_dir = root / ".praxis"
    praxis_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    store = Store(db_path if db_path is not None else praxis_dir / "praxis.sqlite")
    try:
        if options.enable_memory and not memory_scope_matches(store, root):
            options = replace(options, enable_memory=False)
        bus = EventBus()
        if role == "standalone":
            sweep(store, bus, root)
        provisioner = GitWorktreeProvisioner(child_env)
        _recover_workspaces(root, store, provisioner, run_sweep=role == "standalone")
        sessions = CommandSessions(
            root, dispatch_db_path=store.db_path, dispatch_result=read_committed_command_result,
        )
        assembly = _WorkspaceTools(
            root, sessions, ArtifactStore(praxis_dir / "artifacts"), catalog,
            ShadowCheckpoints(root), options=options,
            access=access,
        )
        memory = None
        if options.enable_memory and role in ("standalone", "host"):
            memory = MemoryDriver(store=store, manager_provider=lambda: assembly.manager)
        yield _SessionWorkspace(store, bus, provisioner, assembly, hook_setup, memory)
    except BaseException:
        store.close()
        raise


def build_session(
    workspace: Path,
    model: str | ModelAdapter | SessionModel | None = None,
    *,
    thread_id: str | None = None,
    db_path: Path | None = None,
    resume_turn_id: str | None = None,
    options: SessionOptions | None = None,
    default_model: str | None = None,
    policy: PermissionPolicy | None = None,
    mode: PermissionMode | None = None,
    approval_reviewer: ApprovalReviewer | Literal["configured"] | None = "configured",
    tools: Sequence[Tool] | None = None,
    extra_tools: Sequence[Tool] = (),
    mcp: McpBundle | None = None,
    enable_subagents: bool | None = None,
    subagent_limits: Mapping[str, int] | None = None,
    hooks: HookSetup | None = None,
    skills_catalog: SkillCatalog | None = None,
    access: WorkspaceAccess = _WORKSPACE_ONLY,
    role: Literal["standalone", "host", "job"] = "standalone",
) -> Session:
    """Build a foreground session, a host's memory session or one of its jobs.

    An alias opens a provider owned by the session. An injected adapter is
    borrowed. A pre-bound model carries its own limits and ownership.
    SessionOptions supplies the budget and execution settings. Explicit tools
    replace the defaults. Extra tools are borrowed, an MCP bundle is owned.

    Standalone sessions own recovery. The host has already recovered the database
    and runs the only memory consumer. A job may read memory without driving it.
    Only persisted execution facts can turn a reopened thread into a child.
    """
    if options is None:
        options = SessionOptions()
    elif not isinstance(options, SessionOptions):
        raise TypeError("options must be SessionOptions")
    if role not in ("standalone", "host", "job"):
        raise ValueError(f"unknown session role: {role!r}")
    if thread_id is not None:
        validate_thread_id(thread_id)
    if mode is not None and mode not in PERMISSION_MODES:
        raise ValueError(f"unknown permission mode: {mode!r} (expected {'/'.join(PERMISSION_MODES)})")
    root = Path(workspace).resolve()
    database = db_path or root / ".praxis" / "praxis.sqlite"
    child_mode = None
    model_binding = None
    maintenance = False
    origin = _session_origin(database, resume_turn_id, thread_id)
    if origin is not None:
        turn, location = origin
        root, database, thread_id = location.workspace, location.db_path, location.thread_id
        child_mode = location.child_assembly.workspace_mode if location.child_assembly else None
        recorded = TurnBinding.from_mapping(turn.binding)
        if resume_turn_id is not None and "operator_tool" not in turn.binding:
            model_binding = recorded
            options = recorded.restore_options(options, memory_available=role != "job" or options.enable_memory)
        else:
            options = replace(options, tool_mode=recorded.tool_mode or "full")
        maintenance = turn.binding.get("memory_maintenance") is True
        subagent_limits = worker_limits(subagent_limits, turn.binding)
        if recorded.enable_subagents is not None:
            enable_subagents = recorded.enable_subagents

    if options.enable_program and (tools is not None or child_mode is not None or maintenance):
        raise ValueError("program execution requires a host built-in registry")
    if child_mode is not None:
        enable_subagents = False
        options = replace(options, enable_memory=False, enable_delivery=False, completion_policy=None)
        if maintenance and tools is None:
            tools = ()
    elif options.completion_policy and options.completion_policy.integrate_write_children:
        enable_subagents = True
    elif enable_subagents is None:
        enable_subagents = tools is None

    client = _resolve_session_model(model, default_model, model_binding)
    reviewer = configured_approval_reviewer() if approval_reviewer == "configured" else approval_reviewer
    with _open_workspace(
        root, database, options, role=role, hooks=hooks, skills=skills_catalog, access=access,
    ) as runtime:
        base = runtime.tools.base_registry(
            tools=tools, extra_tools=extra_tools, enable_subagents=enable_subagents,
            child=child_mode is not None, unit_costs=client.unit_costs, mcp=mcp,
        )
        permissions = runtime.permissions(policy, mode, base, child_mode=child_mode)
        return runtime.start(
            thread_id, client, base, permissions, reviewer=reviewer,
            subagent_limits=subagent_limits,
        )


_READ_ONLY_DENIED_EFFECTS: frozenset[ToolEffect] = frozenset({ToolEffect.WRITE_WORKSPACE, ToolEffect.DESTRUCTIVE})


def _child_ceilings(
    *,
    parent_policy: PermissionPolicy,
    parent_ceilings: Sequence[PermissionPolicy],
    tool_subset: Sequence[Tool],
    workspace_mode: WorkspaceMode,
) -> tuple[PermissionPolicy, ...]:
    """Preserve read and network access. Deny writes in policy and in the read-only sandbox."""
    ceilings = list(parent_ceilings)
    if workspace_mode == "read_only":
        denied = tuple(
            ToolRule(pattern=tool.definition.name, decision="deny")
            for tool in tool_subset
            if tool.static_effects & _READ_ONLY_DENIED_EFFECTS
        )
        read_preserving = tuple(
            PathRule(path=rule.path, access="read" if rule.access == "write" else rule.access)
            for rule in parent_policy.filesystem
        )
        if parent_policy.profile == "trusted-local":
            read_preserving = (PathRule(path="/", access="read"), *read_preserving)
        ceilings.append(
            PermissionPolicy(
                profile="read-only",
                tools=denied,
                filesystem=read_preserving,
                network=parent_policy.network,
            )
        )
    return tuple(ceilings)


def build_child_session(
    *,
    parent: Session,
    workspace: Path,
    thread_id: str,
    limits: Limits,
    tool_subset: Sequence[Tool],
    workspace_mode: WorkspaceMode = "read_only",
) -> Session:
    """Rebind workspace tools and share the parent model and store.

    A read-only child shares the parent workspace, so its persistent grants
    stay in memory. A write child has its own isolated worktree.
    """
    validate_thread_id(thread_id)
    options = SessionOptions(tool_mode=parent.tool_mode, budget=limits)
    client = borrow_session_model(parent)
    inherited = parent.permissions
    with _open_workspace(workspace.resolve(), parent.store.db_path, options, role="child") as runtime:
        registry = runtime.tools.child_tools(tool_subset)
        permissions = runtime.permissions(
            inherited.policy, inherited.mode, registry,
            child_mode=workspace_mode, inherited=inherited.ceilings,
        )
        return runtime.start(
            thread_id, client, registry, permissions, reviewer=configured_approval_reviewer(),
        )
