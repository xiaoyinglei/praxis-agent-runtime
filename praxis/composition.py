"""Praxis 唯一组合根(设计 §4.1;CI 规则 7:Session 构造只允许出现在本文件)。

build_session 把分层组件装配成一个可用会话,顺序即依赖序:
建 ``.praxis/`` 目录 → Store(单写者线程) → EventBus → **sweep**(打开即收编
崩溃遗留的 running turn → interrupted,§5.8;活执行者持锁,Sweep 跳过,绝不误伤)
→ **CommandSessions + 孤儿命令进程组清扫**(Task 15:同一实例注入 bash 与
manage_command;marker 清扫结果只记日志) → 默认内置工具(read/write/bash/
manage_command/list_files/search_text/inspect_data_file/apply_patch/
update_plan/read_artifact/web_fetch/web_search/invoke_skill/
materialize_skill_asset = 14 builtin;顺序稳定,可由 tools 参数整体替换)
→ PermissionContext(``probe_backend()`` 真实沙箱探测)→ 线程 ensure/create →
Session(注入 ``compile_sandbox``/``finalize_sandbox``、后台会话收尾面与唯一
重试机制 ``retry_stream``——core 经结构签名消费,不 import adapters)。

thread_id 是外部输入且直接参与 lockfile 命名:在这里(边界)先验拒绝空串、路径
分隔符、NUL 与 ``..`` 成分——locks.py 会再拦一次,但边界拒绝让错误在碰文件系统
与建库之前发生(fail early at the boundary)。

任何装配失败都要关掉已建的 Store,绝不留写者线程。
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
from dataclasses import dataclass, replace
from pathlib import Path
from types import ModuleType
from typing import Any, cast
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
from praxis.adapters.mcp.config import HttpServerConfig, config_sha256, load_mcp_configs, resolve_mcp_config_path
from praxis.adapters.mcp.manager import McpBundle
from praxis.adapters.mcp.manager import connect_mcp_servers as _connect_mcp_servers
from praxis.adapters.mcp.oauth import login as _login_mcp_oauth
from praxis.adapters.models.ollama import OllamaAdapter
from praxis.adapters.models.openai_compat import OpenAICompatAdapter
from praxis.adapters.models.retry import classify_failure, make_retry_stream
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
from praxis.core.agents import SubagentManager, sweep_child_workspaces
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
from praxis.core.execution import ExecutionIdentityError, ExecutionLocation, resolve_execution_location
from praxis.core.locks import WorkspaceWriteLock, validate_thread_id
from praxis.core.memory import MemoryDriver, memory_scope_matches, read_memory_state
from praxis.core.permission import network_verdict, web_execution_verdict
from praxis.core.recovery import sweep, sweep_orphan_command_jobs
from praxis.core.session import AsyncCloser, Session
from praxis.core.verification import verification_check, verification_checks
from praxis.process_identity import may_own_process, probe_process_group
from praxis.protocol.agents import (
    AGENT_ORCHESTRATION_NAMES,
    AGENT_TOOL_NAMES,
    ChildAssembly,
)
from praxis.protocol.budget import UNLIMITED, Limits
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
from praxis.protocol.completion import CompletionPolicy, completion_from_binding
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
from praxis.protocol.session import SessionOptions
from praxis.protocol.skills import SkillCatalog
from praxis.protocol.tools import Tool, ToolContentBlock, ToolEffect, ToolResult, ToolSource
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
from praxis.store.turns import get_turn, list_turns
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
from praxis.tools.builtins.read_access import is_read_denied, permission_sources, require_snapshot_access
from praxis.tools.builtins.search import create_search_text_tool
from praxis.tools.builtins.skills import (
    create_invoke_skill_tool,
    create_materialize_skill_asset_tool,
    load_skill_catalog,
)

logger = logging.getLogger(__name__)


def missing_credential_message(spec: ModelSpec) -> str:
    """缺凭据的唯一文案产地(D6/R-T6-6):模型/provider、环境变量名、下一步。

    只拼配置事实(spec 里的变量名,绝不是值),因此 ``models add`` 的干跑、
    ``build_session`` 与 ``models check`` 的报错天然同源。``api_key_env`` 未配置时
    如实说明并指向 ``models add --api-key-env``;否则给出 export 与 keychain 两条
    出路。凭据值永远不进入消息。
    """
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
) -> ModelAdapter:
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
    """公开的 provider 分派入口(R-T6-2):cli/sdk 只经这里构造模型适配器。

    唯一实现在 ``_adapter_for``;本函数只是可被 sdk re-export 的稳定名字,
    不引入第二条分派路径。
    """
    return _adapter_for(spec, api_key, http_client=http_client)


def validate_model_spec(spec: ModelSpec, api_key: str | None = None) -> None:
    """``agent models add`` 的写前干跑(R-T6-1):只 build_request,不发网络。

    走与运行期完全相同的 adapter 构造 + ``build_request``,因此越界
    ``provider_options``、坏 ``base_url``、缺凭据等问题在写库之前暴露;
    ``ollama`` 无凭据是正常形态(provider 本身没有凭据概念)。
    """
    adapter = _adapter_for(spec, api_key)
    adapter.build_request(
        [ModelMessage(role="user", content="praxis model registration dry run")],
        (),
        ModelSettings(),
    )


def _temporary_spec_from_env(base_url: str | None) -> ModelSpec | None:
    """未注册临时模型逃生门(仅构造一个 ModelSpec,不是第二装配入口)。

    ``PRAXIS_MODEL_ID`` 是开关,``PRAXIS_BASE_URL`` 提供端点;凭据值由
    ``PRAXIS_API_KEY`` 在调用方直接交给 ``_adapter_for``。只要注册库里有模型,
    就不会走到这里——逃生门只服务"零注册"的临时运行。
    """
    model_id = os.environ.get("PRAXIS_MODEL_ID")
    if not model_id:
        return None
    return ModelSpec(
        model_id=model_id,
        provider="openai-compatible",
        base_url=base_url or os.environ.get("PRAXIS_BASE_URL") or None,
    )


def _adapter_and_spec_from_registry(
    model: str | None,
    config_store: ModelConfigStore | None,
    *,
    api_key_override: str | None = None,
) -> tuple[ModelAdapter, ModelSpec]:
    """从全局配置库解析 ModelSpec 并交给唯一分派点(R-T6-2)。

    自建的 store 在解析完即关闭(CLI 单次调用);调用方注入的 store 由其自己
    管理生命周期。返回 spec 是为了让组合根计算自动压缩阈值(D15)——
    ModelSpec 只在这里可解析,core 不接触配置库。
    """
    owned = config_store is None
    store = config_store if config_store is not None else ModelConfigStore()
    try:
        spec = store.resolve_spec(model)
    except KeyError:
        temporary = _temporary_spec_from_env(None) if not store.list_models() else None
        if temporary is None or (model is not None and temporary.model_id != model):
            raise
        api_key = api_key_override or os.environ.get("PRAXIS_API_KEY") or None
        return _adapter_for(temporary, api_key), temporary
    finally:
        if owned:
            store.close()
    api_key = api_key_override
    if api_key is None and spec.api_key_env is not None:
        api_key = resolve_model_credential(spec.api_key_env, spec.base_url or "")
    return _adapter_for(spec, api_key), spec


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
        adapter, spec = _adapter_and_spec_from_registry(model, config_store)
    except (KeyError, OSError, ValueError):
        # A missing review model must not disable ordinary local execution.
        return None
    return ModelApprovalReviewer(adapter, unit_costs=spec.cost)


def _measure_request_tokens(req: WireRequest) -> int:
    """D2 唯一测量入口的注入形式(core 不得 import adapters)。"""
    return measure_request(req).count


def _measure_budget_input(req: WireRequest) -> tuple[int, str]:
    measured = measure_request(req)
    if measured.source != "heuristic":
        return measured.count, measured.source
    return len(req.serialized_json.encode("utf-8")), "utf8_bytes"


def make_web_authorizer(
    permissions_provider: Callable[[], PermissionContext],
) -> Callable[[str], None]:
    """T10 公共 web 客户端的 authorize 回调生产点(唯一组合根;T12 注入)。

    ``permissions_provider`` 每次调用都重新取 live 权限上下文——绝不缓存策略
    快照:session 中途授权后,下一次/下一跳立刻按新策略裁决。裁决与 decide
    第 1/2/6 步共用网络规则裁决。一次工具审批只覆盖该次调用绑定的 URL。

    契约(T10 authorize:任意异常原样传播、先于 validate/connect):
    - allow ⇒ 返回 None;
    - ask ⇒ raise ``PublicWebError("denied", "approval required for <host>", verdict="ask")``
      ——逐跳/子资源是**执行期检查点**:ask 不再被无视放行,而是中止本次请求
      并指向 NetworkRule 授权路径;初始 URL 的 ask 由 decide 正常暂停审批;
    - deny ⇒ raise ``PublicWebError("denied", verdict="deny")``。
    ``verdict`` 机器字段(T14)供浏览器子资源闸分别计数 blocked_ask/blocked_deny。
    URL 原样交给 ``network_verdict``(归一化完全由 protocol.policy 承担);
    闭包内不再改写/重解析待裁决的 URL 串。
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
    """仅用于拒绝对话文案的主机名(R-T11-4 唯一归一化;不参与规则匹配)。"""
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
    """R-T13-1:provider 与 endpoint 取自**同一个 live cfg**,原子绑定。"""
    return resolve_web_search_credential(cfg.api_key_env, SEARCH_ENDPOINTS[cfg.provider])


# R-T8-1:子工具重构识别的 builtin 名集(与 _default_tools 稳定序同源,
# test_default_table3b 钉序)。集合外的名字(MCP extra/测试玩具)保留父实例
# ——它们不是根绑定的 builtin 工厂产物,无重绑语义。
_BUILTIN_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "read",
        "write",
        "bash",
        "manage_command",
        "list_files",
        "search_text",
        "inspect_data_file",
        "apply_patch",
        "update_plan",
        "read_artifact",
        "web_fetch",
        "web_search",
        "invoke_skill",
        "materialize_skill_asset",
    }
)
_ROOT_DELIVERY_TOOLS = frozenset({
    REWIND_TOOL, APPLY_BUNDLE_TOOL, COMMIT_CHANGES_TOOL, INSPECT_BUNDLE_TOOL, PREVIEW_CHANGES_TOOL,
    VERIFY_CHANGES_TOOL, OPEN_PULL_REQUEST_TOOL, PREVIEW_PUBLICATION_TOOL, PUSH_DELIVERY_TOOL, REPLY_TO_REVIEW_TOOL,
})


def _default_tools(
    root: Path,
    sessions: CommandSessions,
    artifact_store: ArtifactStore,
    skills_catalog: SkillCatalog,
    session_holder: list[Session],
    limits: WebLimits,
    store: Store,
    *,
    isolated_commands: bool = False,
    external_read_dirs: tuple[str, ...] = (),
    desktop_approval: bool = False,
) -> tuple[tuple[Tool, ...], PublicHttpClient]:
    """T20 默认工具表(14 builtin)与配套 web client。

    顺序是稳定契约(测试钉死)。web client 与 web_fetch/web_search 共用**同一**
    ``WebLimits`` 与**同一** authorize 闭包;authorize 经 ``session.permissions``
    读取 live 权限(与 T11/T12 同一单源,不缓存策略快照)。``session_holder``
    是延迟绑定:Session 在工具表之后构造,填充后权限更新立即可见(web 工具只
    在 submit 内被调用)。``limits`` 由 build_session 加载一次传入(T15:同一
    份配置既钳逐请求硬上限,又经 Q8 折进 root Limits 默认——不二次读文件)。

    web_search 的 ``config_provider`` 每次调用现读宿主 web.json(live),
    凭据面按 R-T13-1 由 cfg 原子解析。``tools=`` 整体替换时本函数不执行
    ——不构造 web client、不装渲染器,保持替换路径廉价(capability coupling
    先例:没有 web 工具就不需要 web 能力)。
    """
    authorize = make_web_authorizer(lambda: session_holder[0].permissions)
    client = PublicHttpClient(authorize=authorize, limits=limits)
    tools: tuple[Tool, ...] = (
        create_read_tool(root, external_read_dirs=external_read_dirs),
        create_write_tool(root, allow_external=desktop_approval),
        create_bash_tool(root, sessions=sessions, isolated=isolated_commands),
        create_manage_command_tool(sessions),
        create_list_files_tool(root, external_read_dirs=external_read_dirs),
        create_search_text_tool(root),
        create_inspect_data_file_tool(root, external_read_dirs=external_read_dirs),
        create_apply_patch_tool(root),
        create_update_plan_tool(),
        create_read_artifact_tool(
            artifact_store, find_original=lambda turn_id, query: find_compacted_evidence(
                store, artifact_store, session_holder[0].thread_id, turn_id, query, include_live=True,
            ),
        ),
        *create_web_fetch_tools(
            client,
            limits=limits,
            renderer_factory=_browser_renderer_factory(client, authorize, limits),
        ),
        *create_web_search_tools(
            client,
            config_provider=load_web_search_config,
            credential_provider=_web_search_credential,
        ),
        create_invoke_skill_tool(skills_catalog),
        create_materialize_skill_asset_tool(root),
    )
    return tools, client


def _command_bundle_tool(
    tool: Tool, workspace: Path, checkpoints: WorkspaceCheckpoints, provisioner: GitWorktreeProvisioner,
    sessions: CommandSessions, bundles: BundleJournal, *, launch: bool,
) -> Tool:
    original_run = tool.run
    original_recover = tool.recover_result

    def with_receipt(result: ToolResult, receipt: Mapping[str, JsonValue]) -> ToolResult:
        count = len(cast(tuple[str, ...], receipt["bundle_paths"]))
        label = f"Workspace bundle {receipt['bundle_id']} for {count} paths."
        evidence = ToolContentBlock("text", {"text": label})
        return replace(result, content=(*result.content, evidence), metadata={**result.metadata, **receipt})

    def release(session_id: str) -> None:
        try:
            sessions.release_workspace(session_id)
        except (CommandSessionError, OSError):
            logger.warning("deferred cleanup for %s after recording its workspace bundle", session_id)

    async def run(args: Mapping[str, JsonValue], context: ToolExecContext) -> ToolResult:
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
            result = await cast("Awaitable[ToolResult]", original_run(args, execution))
        else:
            result = await cast("Awaitable[ToolResult]", original_run(args, context))
        session_id = result.metadata.get("session_id")
        if not isinstance(session_id, str) or permissions is None:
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
            evidence = ToolContentBlock("text", {"text": f"Workspace bundle collection is pending: {exc}"})
            return replace(result, content=(*result.content, evidence), metadata={
                **result.metadata, "bundle_collection_pending": True,
            })

    def recover(dispatch: str) -> ToolResult | None:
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
    """T4 runner 的生产绑定:整组 SIGKILL 语义由 injected signal_group 提供。"""
    return await spawn_hook(
        spec, request, kill_group=signal_group, registered_spawn=_register_host_hook,
    )


def _host_hook_setup(root: Path) -> HookSetup:
    """装配 Host command hook(T5):workspace 一律以已 resolve 的绝对路径进入。

    T3 留档的相对路径角落在此收口——``load_host_hooks`` 的快照与真实
    工作区必须同源。``spawn`` 只做机制;阀门/结算在 core 管道。
    """
    specs = load_host_hooks(root.expanduser().resolve(), None)
    return HookSetup(specs=specs, spawn=_spawn_host_hook)


def resolve_declared_policy(root: Path, explicit: PermissionPolicy | None) -> PermissionPolicy:
    """policy 来源序(Task 8):显式参数 > ``.praxis/permissions.json`` > 默认。

    文件是策略**声明**(always 授权由 Session 原子写合并于此);坏文件/坏 JSON
    一律 ValueError 边界拒绝,绝不静默回退默认(fail early at the boundary;
    pydantic strict 的 ValidationError 就是 ValueError 的子类)。

    T19:名字转正——MCP connect 的声明快照与 ``build_session`` 必须来自**同一
    加载实现**;宿主(CLI)先取快照,再同时交给 connect 与 open_session。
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
) -> McpBundle:
    """MCP eager connect 的公开装配入口(T19;sdk/CLI 只经这里)。

    本函数是 ``adapters.mcp.manager.connect_mcp_servers`` 的**唯一绑定点**:
    ``sandbox_compiler`` 与 ``env_builder``(``child_env`` 的唯一实现)在这里
    注入,adapters 层因此不 import tools(R-T15-7)。``policy`` 是
    ``resolve_declared_policy`` 的声明快照;``None`` 表示调用方未声明。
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


class _SubagentManagerCloser:
    """T6 ③:manager.aclose 挂 Session 收尾链的延迟绑定 AsyncCloser。

    manager 需要 parent=Session 引用,只能在 Session 构造之后创建;工具表与
    integrations 却先于 Session 装配——经 holder 闭包延迟委托(与 web
    authorizer 的 session_holder 同先例)。收尾序上它排在 integrations 最前:
    先收敛子 driver(子可能闭包父的 web client/MCP 能力),再关共享能力。
    """

    def __init__(self, holder: list[SubagentManager]) -> None:
        self._holder = holder

    async def aclose(self) -> None:
        if self._holder:
            await self._holder[0].aclose()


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
        if context.turn_id is None or context.dispatch_item_id is None:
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
                ownership.fd, trigger="verification", origin_id=context.dispatch_item_id,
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
        if context.turn_id is None or context.dispatch_item_id is None:
            raise DeliveryConflictError("publication requires an approved dispatch")
        publication_intent(operation_id, kind)
        queued = publication.enqueue_approved(operation_id, context.turn_id, context.dispatch_item_id, kind)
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

    async def run_candidate(candidate: Path, command: str, timeout: int, context: ToolExecContext) -> ToolResult:
        (candidate / ".praxis").mkdir(mode=0o700)
        runner = create_bash_tool(candidate, sessions=CommandSessions(candidate))
        with WorkspaceWriteLock(candidate) as ownership:
            if not ownership.try_acquire():
                raise OSError("isolated verification checkout is busy")
            return await cast("Awaitable[ToolResult]", runner.run(
                {"command": command, "timeout_seconds": timeout}, replace(context, workspace_write_fd=ownership.fd),
            ))

    verify = create_verify_tool(
        workspace, load_check=lambda name: verification_check(workspace, name),
        bundle_baseline=lambda version: cast(str, bundles.receipt(version, selected=True)["checkpoint_id"]),
        snapshot_current=snapshot_current,
        open_candidate=open_candidate, current_version=current_version, run_candidate=run_candidate,
        save_log=artifacts.put,
    )
    return {tool.definition.name: tool for tool in (rewind, *commit_tools, *bundle_tools, verify, *publish_tools)}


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
            store, EventBus(), root, None, {},
            PermissionContext(workspace=str(root), policy=declared, mode=mode or declared.approval, sandbox=sandbox),
            thread_id, control_policy=lambda location: resolve_declared_policy(location, policy),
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


def resolve_resume_location(
    workspace: Path, turn_id: str, *, db_path: Path | None = None, thread_id: str | None = None
) -> ExecutionLocation:
    """Find the persisted execution location without assembling or sweeping a session."""
    candidate = db_path if db_path is not None else workspace / ".praxis" / "praxis.sqlite"
    if not candidate.is_file():
        raise ValueError(f"unknown turn_id: {turn_id!r}")
    probe = Store(candidate, read_only=True)
    try:
        turn = get_turn(probe, turn_id)
        if turn is None:
            raise ValueError(f"unknown turn_id: {turn_id!r}")
        if thread_id is not None and thread_id != turn.thread_id:
            raise ValueError(f"turn {turn_id!r} belongs to thread {turn.thread_id!r}, not {thread_id!r}")
        location = resolve_execution_location(probe, turn)
        validate_thread_id(location.thread_id)
        return location
    finally:
        probe.close()


@dataclass(frozen=True, slots=True)
class _ChildSpawn:
    """Assembly input for a child whose allocation has yet to be committed."""

    workspace_mode: WorkspaceMode
    model_spec: ModelSpec | None = None


def build_session(
    workspace: Path,
    adapter: ModelAdapter | None = None,
    *,
    model: str | None = None,
    config_store: ModelConfigStore | None = None,
    policy: PermissionPolicy | None = None,
    mode: PermissionMode | None = None,
    thread_id: str | None = None,
    tools: Sequence[Tool] | None = None,
    max_steps: int | None = None,
    budget: Limits = UNLIMITED,
    hooks: HookSetup | None = None,
    skills_catalog: SkillCatalog | None = None,
    extra_tools: Sequence[Tool] = (),
    tool_mode: str = "auto",
    integrations: Sequence[AsyncCloser] = (),
    db_path: Path | None = None,
    unit_costs: CostMicros | None = None,
    ceilings: Sequence[PermissionPolicy] = (),
    run_sweep: bool = True,
    enable_subagents: bool | None = None,
    subagent_limits: Mapping[str, int] | None = None,
    persist_always: bool = True,
    parent_tools: Mapping[str, Tool] | None = None,
    enable_memory: bool = False,
    enable_delivery: bool = False,
    completion_policy: CompletionPolicy | Mapping[str, object] | None = None,
    consume_memory: bool = True,
    resume_turn_id: str | None = None,
    reasoning_effort: ReasoningEffort | None = None,
    approval_reviewer: ApprovalReviewer | None = None,
    approval_review_model: str | None = None,
    model_api_key: str | None = None,
    external_read_dirs: tuple[str, ...] = (),
    desktop_approval: bool = False,
    _child_spawn: _ChildSpawn | None = None,
) -> Session:
    """装配一个 Session:唯一组合根。CLI/TUI/host 一律经 sdk.open_session 走到这里。

    ``adapter is None`` 时从全局配置库解析:``ModelConfigStore.resolve_spec`` →
    ``resolve_model_credential`` → ``_adapter_for``(设计 §5.15;R-T6-2)。显式
    ``adapter``(测试/``--scripted``)完全绕过注册库。未注册临时模型只能经
    ``PRAXIS_MODEL_ID/PRAXIS_API_KEY/PRAXIS_BASE_URL`` 构造一个 ModelSpec,
    适配器仍然只由 ``_adapter_for`` 装配——不是第二装配入口。

    Task 8 入口:policy 见 resolve_declared_policy 来源序;mode 来源序 = 显式参数 >
    policy.approval,正交于策略(C5:bypass 只活在运行上下文,永不进 policy、
    永不落盘;切换 mode 不触碰任何策略规则),非法值边界拒绝。

    artifact 外部化与回读能力耦合:``tools`` 整体替换后的工具表里没有
    ``read_artifact`` 时,**不**注入 ArtifactStore,管道自动退回旧字节截断
    语义——不会给模型一个无法回读的指针。

    skill 目录(§5.14):``skills_catalog=None``(缺省)⇒ 本组合根从 workspace
    双根调用 ``load_skill_catalog``(PROJECT 上溯 + ``$SKILL_PATH``);显式参数
    (测试)完全绕过文件系统扫描。空目录是常态,注入步骤在 core 里自然恒等——
    不设 ``SKILLS_ENABLED`` 开关。composition 可 import tools,core 不可。

    T19:``extra_tools``(MCP 投影)并入默认/显式工具表,任何**名字冲突**都在
    这里边界拒绝(跨 server 同名也在 merge 处暴露,T18 交接);``integrations``
    (MCP bundle)注入 Session,``close()/aclose()`` 在 command_sessions 之后、
    store 之前收尾。

    T20:默认表 14 builtin(web_fetch/web_search/invoke_skill/
    materialize_skill_asset 在此装配)。web 面与 Session 同源:client 的
    authorize 闭包读 live ``session.permissions``;``tools`` 整体替换时**不**
    构造 web client、不装渲染器(capability coupling:没有 web 工具就没有 web
    能力,替换路径保持廉价)。web client 自身作为 integration 收尾。

    阶段4 T3(R-T3-4):``budget`` 是 root limits(缺省 UNLIMITED = 不 enforce,
    历史路径零扰动),经 Session 写进 turn binding;``unit_costs`` 从注册库
    解析出的 ModelSpec.cost **取一次**注入——显式 adapter(测试/--scripted)
    没有可解析的 spec → None,cost 限额生效时由 admit_dispatch fail-closed
    (pricing_unavailable)兜底。core 不 import adapters/config,与
    measure_tokens 注入同纪律。

    阶段4 T15(Q8 默认生效):工具表含 web 工具族(``WEB_TOOL_NAMES``)时,
    ``budget`` 的 web_requests/browser_requests None 维折入
    ``WebLimits.turn_requests/browser_requests``(默认 32/64,旧
    check_web_budget 默认行为 parity);显式维优先,宿主 web.json 可调。
    折叠后的 limits 经 Session 写进 turn binding,web dispatch gate
    (core.pipeline)据此准入;子 Session 的 grant 由份额公式从父剩余切出,
    逐维有界,折叠对子天然 no-op。无 web 工具的替换表不读 web 配置不折叠
    (T20 capability coupling 保持)。

    阶段4 T5(子代理装配,全部尾部默认零扰动):
    - ``db_path``:Store 库文件位置覆盖(缺省 workspace/.praxis/praxis.sqlite)。
      子 Session 与父**同库**(§5.13)——write 子工作区是独立目录时仍指向父库;
    - ``unit_costs``:显式单价覆盖(子继承父单价;缺省从 ModelSpec.cost 解析);
    - ``ceilings``:权限上限策略(只否决永不授权;read_only 子的 WRITE/
      DESTRUCTIVE 拒绝经此注入,与父 live policy 取交集);
    - 恒注入 ``child_session_factory`` 闭包(经 session_holder 延迟绑定,
      与 web authorizer 同先例)——SubagentManager 经它构造子 Session,
      内部仍调 build_child_session → build_session(Session 构造唯一点不破);
    - ``run_sweep=False``:跳过打开即清扫(子 Session 构造用——同库已由父
      打开时 sweep 覆盖;见 build_child_session 的锁文件族说明)。

    子代理工具面:
    - 标准根会话默认启用子代理。``tools=`` 整体替换时须显式启用。
      子会话不挂编排工具。启用时在表尾追加 agent 五件套(重名边界拒绝),
      并自动附加四件编排的 **session 域 ToolRule allow**(预算份额+子限额
      才是闸门;allow 只活在内存,绝不进 always 落盘);integrate 是
      DESTRUCTIVE,显式审批不可豁免(S5)。SubagentManager 在 Session 之后
      构造(parent 引用),经 holder 闭包绑定工具面,并经
      ``_SubagentManagerCloser`` 挂进收尾链(integrations 最前);
    - ``subagent_limits``:max_concurrent/max_depth/max_total 覆盖(缺省
      SUBAGENT_LIMITS_DEFAULT;未知键/负值边界拒绝,manager 同纪律);
    - ``persist_always=False``:always 授权只改内存不落盘(read_only 子
      共享父工作区,写父 permissions.json 即泄漏——㉖ 收口)。

    阶段4 T11(memory 装配,尾部默认零扰动):
    - ``enable_memory``(缺省 False):注入记忆导航与 read_memory，根 Turn 终态入队。
      ``consume_memory=False`` 时由宿主消费，会话按显式开关启用记忆。
      消费会话注入 MemoryDriver，维护子 Turn 经同一个 manager.spawn 执行。
      子 Session 不继承本开关。

    阶段4 T8(R-T8-1,尾部默认零扰动):
    - ``parent_tools``:子装配专用——给定父工具表时,builtin 按**本会话
      工作区根**经既有工厂重构(子的 CommandSessions/ArtifactStore/skills/
      web authorizer 全绑子自身),非 builtin(MCP/玩具)保留父实例,agent
      五件排除(depth 门);``tools=`` 显式整体替换仍最优先。write 子因此
      可经生产 write/bash/patch 写自身 worktree(落点已迁出地板私有集,
      见 protocol.floor.host_worktrees_dir);read_only 子同根重构,写否决
      仍由 read-only ceiling 承重。
    """
    selected_completion = (
        CompletionPolicy.model_validate(dict(completion_policy))
        if isinstance(completion_policy, Mapping) else completion_policy
    )
    # The SDK spelling and the CLI flag both configure the persisted step budget.
    if max_steps is not None:
        if budget.steps is not None and budget.steps != max_steps:
            raise ValueError("max_steps conflicts with budget.steps")
        budget = replace(budget, steps=max_steps)
    options = SessionOptions(budget, enable_memory, enable_delivery, selected_completion, tool_mode)
    enable_delivery = options.enable_delivery
    if enable_subagents is None:
        enable_subagents = tools is None and parent_tools is None
    enable_subagents = enable_subagents or (
        selected_completion is not None and selected_completion.integrate_write_children
    )
    if thread_id is not None:
        validate_thread_id(thread_id)
    if reasoning_effort is not None and reasoning_effort not in REASONING_EFFORTS:
        raise ValueError(f"unknown reasoning effort: {reasoning_effort!r}")
    if mode is not None and mode not in PERMISSION_MODES:
        raise ValueError(f"unknown permission mode: {mode!r} (expected {'/'.join(PERMISSION_MODES)})")
    if approval_reviewer is None:
        approval_reviewer = configured_approval_reviewer(config_store, model=approval_review_model)
    root = Path(workspace).resolve()
    if desktop_approval and mode == "bypass":
        external_read_dirs = ("/",)
    # R-FINAL-C1 / R-FINAL-I2:resume 入口经 resume_turn_id 读回 turn binding,
    # 重建跨进程存活的装配身份——子身份(workspace_mode/工作区根/父库路由/
    # read_only 收窄)与 memory 启用态。spawn 把这些事实钉进 binding(agents.py),
    # 这里经 build_child_session 等价装配重建(ceiling 共用 _child_ceilings,
    # Session 构造唯一点不破)。None = 普通 open/run/chat,零扰动。
    child_assembly: ChildAssembly | None = None
    resume_maintenance = False
    if resume_turn_id is not None or (thread_id is not None and _child_spawn is None):
        candidate_db = db_path if db_path is not None else root / ".praxis" / "praxis.sqlite"
        if candidate_db.exists():
            probe = Store(candidate_db)
            try:
                if resume_turn_id is not None:
                    resume_turn = get_turn(probe, resume_turn_id)
                else:
                    history = list_turns(probe, thread_id=thread_id)
                    resume_turn = history[0] if history else None
                if resume_turn is not None:
                    alias = resume_turn.binding.get("model_alias")
                    if resume_turn_id is not None and model is None and isinstance(alias, str):
                        model = alias
                    try:
                        location = resolve_execution_location(probe, resume_turn)
                    except ExecutionIdentityError:
                        if resume_turn_id is not None:
                            raise
                        # Leave an unresolvable thread available for diagnostic reads.
                    else:
                        child_assembly = location.child_assembly
                        if child_assembly is not None or resume_turn_id is not None:
                            if thread_id is not None and thread_id != location.thread_id:
                                raise ValueError(
                                    f"turn {resume_turn.turn_id!r} belongs to thread {location.thread_id!r}, "
                                    f"not {thread_id!r} (different thread)"
                                )
                            root = location.workspace
                            db_path = location.db_path
                            thread_id = location.thread_id
                            validate_thread_id(thread_id)
                            tool_mode = str(resume_turn.binding.get("tool_mode", "full"))
                            resume_maintenance = resume_turn.binding.get("memory_maintenance") is True
                            enable_delivery = enable_delivery or resume_turn.binding.get("enable_delivery") is True
                            stored_completion = completion_from_binding(resume_turn.binding)
                            if "enable_subagents" in resume_turn.binding:
                                enable_subagents = resume_turn.binding["enable_subagents"] is True
                            enable_subagents = enable_subagents or (
                                stored_completion is not None and stored_completion.integrate_write_children
                            )
                            if (
                                consume_memory
                                and child_assembly is None
                                and resume_turn.binding.get("enable_memory") is True
                            ):
                                enable_memory = True
            finally:
                probe.close()
    owns_adapter = adapter is None
    resolved_spec: ModelSpec | None
    if adapter is None:
        adapter, resolved_spec = _adapter_and_spec_from_registry(
            model, config_store, api_key_override=model_api_key,
        )
    else:
        # A child borrows the parent's client and inherits its context limits.
        # Only the session that constructed the adapter may close it.
        resolved_spec = _child_spawn.model_spec if _child_spawn is not None else None
    compact_limit_tokens = (
        default_compact_limit(resolved_spec) if resolved_spec is not None else None
    )
    # A derived zero means there is no room for the normal reserve. Trigger
    # only at hard capacity. An explicit zero still disables automatic work.
    if resolved_spec and resolved_spec.auto_compact_token_limit is None and compact_limit_tokens == 0:
        compact_limit_tokens = max(1, resolved_spec.context_window_tokens - resolved_spec.max_output_tokens)
    # R-T3-4:单价只在这里取一次(spec.cost 全零 = 未配置计价,admit 判据
    # 对 cost 限额 fail-closed);显式 adapter 无 spec → None。
    # T5:显式 unit_costs 参数优先(子 Session 继承父单价,不重解析注册库)。
    spec_unit_costs = resolved_spec.cost if resolved_spec is not None else None
    effective_unit_costs = unit_costs if unit_costs is not None else spec_unit_costs
    summary_max_output_tokens = (
        default_summary_max_output_tokens(resolved_spec)
        if resolved_spec is not None
        else SUMMARY_MAX_OUTPUT_TOKENS
    )
    # K-4:摘要请求正文上限也按模型上下文窗口推导——小窗口本地模型上 16k
    # 字符的常量上限会让摘要请求被 provider 拒收(静默不压缩)。
    summary_prompt_max_chars = (
        default_summary_prompt_max_chars(resolved_spec, measured=True)
        if resolved_spec is not None
        else SUMMARY_PROMPT_MAX_CHARS
    )
    child_workspace_mode = _child_spawn.workspace_mode if _child_spawn is not None else None
    if child_assembly is not None:
        child_workspace_mode = child_assembly.workspace_mode
        enable_memory = False
    if child_workspace_mode is not None:
        enable_subagents = False
        enable_delivery = False
    # T5:默认从 Host 配置装配 command hooks(显式 hooks 参数=测试路径,完全
    # 绕过加载)。workspace 传已 resolve 的绝对路径(T3 相对路径角落收口)。
    hook_setup = hooks if hooks is not None else _host_hook_setup(root)
    # §5.14:skill 目录缺省从 workspace 双根装载;显式参数(测试)绕过 fs 扫描。
    # 默认开启、空目录自然恒等——不需要 SKILLS_ENABLED 总开关。
    resolved_skills = (
        skills_catalog if skills_catalog is not None else load_skill_catalog(root)
    )
    praxis_dir = root / ".praxis"
    praxis_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    # T5 同库纪律:db_path 缺省 = 本工作区会话库;子 Session 经父 Store.db_path
    # 注入同一库文件(独立目录 ≠ 独立库)。
    store = Store(db_path if db_path is not None else praxis_dir / "praxis.sqlite")
    try:
        enable_memory = enable_memory and memory_scope_matches(store, root)
        owns_memory_driver = enable_memory and consume_memory
        bus = EventBus()
        if run_sweep:
            sweep(store, bus, root)
        # Task 15:后台命令会话注册表(一次实例化,注入 bash 与 manage_command)。
        sessions = CommandSessions(
            root, dispatch_db_path=store.db_path, dispatch_result=read_committed_command_result,
        )
        def child_writers_inactive(workspace: Path, descriptor: int) -> bool:
            return _sweep_workspace_writers(CommandSessions(workspace), descriptor)

        provisioner = GitWorktreeProvisioner(child_env)
        checkpoints = ShadowCheckpoints(root)
        if run_sweep:
            try:
                sweep_child_workspaces(root, store, provisioner, child_writers_inactive)
            except (OSError, RuntimeError, ValueError):
                logger.warning("managed child workspace sweep deferred", exc_info=True)

        # 崩溃遗留的命令进程组清扫:结果只记日志,不影响会话可用性(函数自身不抛,
        # 这里再加一层边界围栏,保证任何清扫意外都不会让会话打不开)。
        try:
            orphan_summaries = sweep_orphan_command_jobs(
                kill_group=signal_group, owner_identity=may_own_process, group_identity=probe_process_group,
                command_claim=command_recovery_claim, reclaim_scratch=reclaim_scratch,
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
        # 内容寻址 artifact 目录(D10):.praxis 是地板,模型只能经 read_artifact 回读。
        artifact_store = ArtifactStore(praxis_dir / "artifacts")
        # T20:web 工具需要 web client;authorize 经 session_holder 延迟绑定到
        # live ``session.permissions``。tools 整体替换 ⇒ 两个都不构造。
        session_holder: list[Session] = []
        web_client: PublicHttpClient | None = None
        # T15(Q8):web_limits 与 web client 同源装配(默认表路径加载一次);
        # 替换路径仅在工具表含 web 工具族时补加载(capability coupling 保持:
        # 没有 web 工具就不读 web 配置,T20 钉死)。折叠点在 tool_map 定型后。
        web_limits: WebLimits | None = None
        if tools is not None:
            tool_seq = tools
        elif child_assembly is not None and resume_maintenance:
            # R-FINAL-C1:memory 维护子 tool-free parity(spawn 时 tool_subset=())。
            tool_seq = ()
        elif parent_tools is not None:
            # R-T8-1(i):子工具表 = 按**子工作区根**重构的 builtin(经既有
            # _default_tools 工厂:子的 sessions/artifacts/skills/web authorizer
            # 全部绑子自身)+ 父非 builtin 实例(MCP extra/测试玩具),减 agent
            # 五件(depth 结构门)。父工具实例根绑父仓,直接复用会让 write 子
            # 永远写不了自身 worktree(阻断(a));read_only 子同根重构,收窄
            # 仍由 ceiling 承重。wanted 为空 ⇒ 不构造默认表/web client
            # (capability coupling:替换路径保持廉价)。
            local_only = AGENT_TOOL_NAMES | _ROOT_DELIVERY_TOOLS | BROWSER_TOOL_NAMES
            wanted = [name for name in parent_tools if name not in local_only]
            rebuilt: dict[str, Tool] = {}
            if any(name in _BUILTIN_TOOL_NAMES for name in wanted):
                web_limits = load_web_limits()
                default_seq, web_client = _default_tools(
                    root, sessions, artifact_store, resolved_skills, session_holder, web_limits, store
                )
                rebuilt = {tool.definition.name: tool for tool in default_seq}
            tool_seq = tuple(
                rebuilt[name] if name in rebuilt else parent_tools[name] for name in wanted
            )
        else:
            web_limits = load_web_limits()
            tool_seq, web_client = _default_tools(
                root, sessions, artifact_store, resolved_skills, session_holder, web_limits, store,
                isolated_commands=enable_delivery, external_read_dirs=external_read_dirs,
                desktop_approval=desktop_approval,
            )
        def build_browser_tools() -> tuple[tuple[Tool, ...], AsyncCloser | None]:
            browser_plugin = browser_plugin_store()
            if browser_plugin.enabled_dependency_path() is None:
                return (), None
            browser_tools = importlib.import_module("praxis.adapters.browser_plugin.tools")

            def save_screenshot(image: bytes) -> tuple[str, str]:
                digest = artifact_store.put(image)
                return digest, str(praxis_dir / "artifacts" / digest[:2] / digest)

            def admit_shared_tab(url: str) -> None:
                if network_verdict(session_holder[0].permissions, url) == "deny":
                    raise PublicWebError("denied", "The selected tab is denied by the current network policy.")

            browser_runtime = browser_tools.BrowserTools(
                dependencies=browser_plugin.enabled_dependency_path,
                authorize=make_web_authorizer(lambda: session_holder[0].permissions),
                admit_shared_tab=admit_shared_tab,
                save_screenshot=save_screenshot,
            )
            return browser_runtime.tools(), browser_runtime

        has_browser_group = child_workspace_mode is None and tools is None and parent_tools is None and any(
            tool.definition.name == "web_fetch" for tool in tool_seq
        )
        browser_seq, browser_integration = build_browser_tools() if has_browser_group else ((), None)
        tool_seq = (*tool_seq, *browser_seq)
        tool_map: dict[str, Tool] = {tool.definition.name: tool for tool in tool_seq}

        def refresh_browser_group() -> tuple[tuple[Tool, ...], AsyncCloser | None]:
            assert web_client is not None and web_limits is not None
            browser_group, owner = build_browser_tools()
            authorize = make_web_authorizer(lambda: session_holder[0].permissions)
            fetch = create_web_fetch_tools(
                web_client, limits=web_limits, renderer_factory=_browser_renderer_factory(
                    web_client, authorize, web_limits,
                ),
            )
            return (*fetch, *browser_group), owner

        browser_group = (tool_map["web_fetch"], *browser_seq) if has_browser_group else ()
        # T19:MCP 工具在仓库边界并入;任何重名都是装配错误(extra↔builtin 或
        # 跨 server canonical 名冲突)。先查后写,错误点名字与双方来源,绝不
        # 静默覆盖(覆盖会让一个 server 的工具永远不可达)。
        for extra in extra_tools:
            name = extra.definition.name
            existing = tool_map.get(name)
            if existing is not None:
                origin = (
                    "a built-in/configured tool of the same name"
                    if existing.source is ToolSource.BUILTIN
                    else "another extra tool (two MCP servers expose the same name)"
                )
                raise ValueError(
                    f"tool name {name!r} from extra tools collides with {origin}"
                )
            tool_map[name] = extra
        if "discover_tools" in tool_map:
            raise ValueError("discover_tools is reserved for tool discovery")
        # T6:agent 五件套(enable_subagents=True)。manager 需要 parent=Session
        # 引用,只能在 Session 之后构造——工具面经 holder 闭包延迟绑定(与
        # web authorizer 的 session_holder 同先例)。重名与 extra_tools 同纪律。
        manager_holder: list[SubagentManager] = []
        agent_session_rules: tuple[ToolRule, ...] = ()
        if enable_subagents:
            for agent_name in sorted(AGENT_TOOL_NAMES):
                if agent_name in tool_map:
                    raise ValueError(
                        f"tool name {agent_name!r} collides with enable_subagents agent tools"
                    )
            def record_child_bundle(inspection: WorkspaceInspection, context: ToolExecContext) -> None:
                if context.turn_id is None or inspection.bundle_id is None:
                    raise ValueError("child bundle inspection requires a recorded dispatch")
                with WorkspaceWriteLock(root) as lease:
                    if not lease.try_acquire():
                        raise ValueError("parent workspace is busy; inspect again after the writer finishes")
                    if not _sweep_workspace_writers(sessions, lease.fd):
                        raise ValueError("parent workspace has an unresolved writer")
                    checkpoint = checkpoints.snapshot(lease.fd, trigger="pre_write", origin_id=secrets.token_hex(16))
                journal = BundleJournal(store, session_holder[0].thread_id, root, artifact_store)
                journal.record(
                    context.turn_id, checkpoint.checkpoint_id, inspection, source_bundle=inspection.bundle_id,
                )

            for agent_tool in create_agent_tools(
                lambda: manager_holder[0],
                cost_limit_available=effective_unit_costs is not None and not effective_unit_costs.is_zero,
                record_bundle=record_child_bundle,
            ):
                tool_map[agent_tool.definition.name] = agent_tool
            # 四件编排的 session 域 allow:预算份额+子限额才是闸门(有意差异,
            # 对照表钉死)。session_rules 只活在内存——always 落盘(base ⊕
            # always_rules)绝不带上它们;显式 policy deny 仍跨源最严胜出。
            agent_session_rules = tuple(
                ToolRule(pattern=agent_name, decision="allow")
                for agent_name in sorted(AGENT_ORCHESTRATION_NAMES)
            )
        # T12(R-PF-7):read_memory 是普通只读工具。state 读取缝在此绑定
        # (tools 不 import core/store)——每次调用现读当前 committed state。
        # session 域 allow 与 read/list_files 同姿态(内存域,绝不进 always 落盘);
        # 工具 effects={} 且无 targets,policy-grant 本也会放行,这里的显式
        # allow 只是让授权意图可审计、与编排 allow 同一机制。
        memory_session_rules: tuple[ToolRule, ...] = ()
        if enable_memory:
            if "read_memory" in tool_map:
                raise ValueError(
                    "tool name 'read_memory' collides with the enable_memory memory tool"
                )
            tool_map["read_memory"] = create_read_memory_tool(
                lambda: read_memory_state(store, workspace=root)
            )
            memory_session_rules = (ToolRule(pattern="read_memory", decision="allow"),)
        # T15(Q8):web turn 预算默认兑现——工具表含 web 工具族时,把
        # WebLimits.turn_requests/browser_requests(默认 32/64,旧
        # check_web_budget 默认行为 parity)折进 root Limits 的 None 维;
        # 显式 budget 维优先,宿主 web.json 可调大调小。gate 按工具名判 web
        # 维(core.pipeline),与工具表来源无关——替换表里的 web_fetch 玩具
        # 同样受默认配额约束。无 web 工具 ⇒ 不读配置不折叠(T20 capability
        # coupling 保持)。子 Session 的 grant 逐维有界,折叠天然 no-op。
        if web_limits is None and any(name in tool_map for name in WEB_TOOL_NAMES):
            web_limits = load_web_limits()
        effective_budget = (
            budget
            if web_limits is None
            else Limits(
                tokens=budget.tokens,
                cost_micros=budget.cost_micros,
                steps=budget.steps,
                web_requests=(
                    budget.web_requests
                    if budget.web_requests is not None
                    else web_limits.turn_requests
                ),
                browser_requests=(
                    budget.browser_requests
                    if budget.browser_requests is not None
                    else web_limits.browser_requests
                ),
            )
        )
        # 外部化与回读能力耦合:工具表被整体替换且没有 read_artifact 时,
        # 不注入 artifacts——否则模型只会拿到打不开的指针,比旧字节截断更差。
        effective_artifacts = artifact_store if "read_artifact" in tool_map else None
        effective_policy = resolve_declared_policy(root, policy)
        effective_mode: PermissionMode = mode if mode is not None else effective_policy.approval
        # R-FINAL-C1:子 resume 经 _child_ceilings 重建 read_only 收窄(与 spawn
        # 同一构造点)。read_only 子工作区=父工作区 → effective_policy 即父声明
        # 策略(ceiling 的读保留/网络继承基线);write 子工作区独立 → 加载子自身
        # 声明(含其 always 落盘)。persist_always 同 spawn 口径(read_only=False)。
        effective_ceilings = tuple(ceilings)
        effective_persist_always = persist_always
        if child_workspace_mode is not None:
            effective_ceilings = _child_ceilings(
                parent_policy=effective_policy,
                parent_ceilings=ceilings,
                tool_subset=tuple(tool_map.values()),
                workspace_mode=child_workspace_mode,
            )
            effective_persist_always = child_workspace_mode != "read_only"
        permissions = PermissionContext(
            workspace=str(root),
            policy=effective_policy,
            mode=effective_mode,
            # 真实探测:darwin seatbelt;其他平台不可用 → decide 第 7 步对
            # EXECUTE_PROCESS fail-closed deny(bwrap 延后,D2/D7)。
            sandbox=probe_backend(),
            # T5:ceiling 只否决永不授权(read_only 子的收窄经此与父策略取交集)。
            ceilings=effective_ceilings,
            # T6/T12:编排与 memory 只读工具的 session 域 allow(仅内存域)。
            session_rules=(*agent_session_rules, *memory_session_rules),
            external_read_dirs=external_read_dirs,
            desktop_approval=desktop_approval,
        )
        def reload_permissions(*, host: bool = False) -> PermissionContext:
            declared = resolve_declared_policy(root, None)
            current_ceilings = tuple(ceilings)
            if host and policy is not None:
                current_ceilings = (*current_ceilings, policy)
            if child_workspace_mode is not None:
                current_ceilings = _child_ceilings(
                    parent_policy=declared,
                    parent_ceilings=current_ceilings,
                    tool_subset=tuple(tool_map.values()),
                    workspace_mode=child_workspace_mode,
                )
            return replace(
                permissions,
                policy=declared,
                mode=mode if mode is not None else declared.approval,
                ceilings=current_ceilings,
            )

        resolved_thread = thread_id if thread_id is not None else store.create_thread()
        store.ensure_thread(resolved_thread)
        # T20:web client 是 Session 的 integration(aclose 在 command_sessions
        # 之后、store 之前;与 MCP bundle 同一条收尾链)。
        # T6 ③:manager 收尾排在 integrations 最前——先收敛子 driver,再关
        # 子可能闭包引用的共享能力(web client/MCP bundle),最后 store。
        effective_integrations: tuple[AsyncCloser, ...] = (
            ((_SubagentManagerCloser(manager_holder),) if (enable_subagents or owns_memory_driver) else ())
            + tuple(integrations)
            + ((browser_integration,) if browser_integration is not None else ())
            + ((web_client,) if web_client is not None else ())
            + ((adapter,) if owns_adapter and isinstance(adapter, (OpenAICompatAdapter, OllamaAdapter))
               else ())
        )
        # T11(Q6):memory driver 先于 Session 构造(不依赖 Session 引用;
        # manager 经 holder 延迟绑定,与 web authorizer 同先例)。
        memory_driver = (
            MemoryDriver(store=store, manager_provider=lambda: manager_holder[0]) if owns_memory_driver else None
        )

        def _child_session_factory(
            *,
            workspace: Path,
            thread_id: str,
            limits: Limits,
            tool_subset: Sequence[Tool],
            workspace_mode: WorkspaceMode,
        ) -> Session:
            # T5:parent 经 session_holder 延迟绑定(与 web authorizer 同先例);
            # 内部仍调 build_child_session → build_session,构造唯一点不破。
            return build_child_session(
                parent=session_holder[0],
                workspace=workspace,
                thread_id=thread_id,
                limits=limits,
                tool_subset=tool_subset,
                workspace_mode=workspace_mode,
                model_spec=resolved_spec,
            )

        delivery = DeliveryJournal(store, resolved_thread, root, GitDelivery(root))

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
                    checkpoint.tree == receipt.tree and not checkpoint.unsupported
                    and _checkpoint_is_current(checkpoints, receipt.version, require_complete_tree=True)
                ):
                    return f"workspace:{checkpoint.tree}"
            except (CheckpointError, DeliveryError, OSError):
                return None
            return None

        def completion_evaluator(
            turn_id: str, requirements: CompletionPolicy, unknown: Sequence[str],
        ) -> CompletionEvidence:
            ci_checks = None
            if requirements.ci is not None:
                ci = ChannelCI(
                    store, root, ProviderClient(git=GitPublication(child_env)),
                    lambda location: resolve_declared_policy(location, None),
                )
                ci_checks = ci.checks
            return evaluate_completion(
                store, turn_id=turn_id, thread_id=resolved_thread, workspace=root, policy=requirements,
                delivery=delivery, current_check=current_check, ci_checks=ci_checks, unknown_calls=unknown,
            )

        operator_tools = _operator_tools(
            root, store, resolved_thread, checkpoints, delivery, artifact_store, provisioner,
        )
        if enable_subagents and not enable_delivery and tools is None:
            # A configured parent check can verify an integration without
            # enabling publication, commit tools or isolated command bundles.
            try:
                names = verification_checks(root)
            except DeliveryError:
                names = ()
            if names:
                if VERIFY_CHANGES_TOOL in tool_map:
                    raise ValueError(f"tool name {VERIFY_CHANGES_TOOL!r} collides with the local verification tool")
                verify = operator_tools[VERIFY_CHANGES_TOOL]
                description = verify.definition.description + " Configured checks: " + json.dumps(names[:32])
                tool_map[VERIFY_CHANGES_TOOL] = replace(verify, definition=replace(
                    verify.definition, description=description,
                ))
        if enable_delivery:
            bundles = BundleJournal(store, resolved_thread, root, artifact_store)
            if tools is None and parent_tools is None:
                for name in ("bash", "manage_command"):
                    if name in tool_map:
                        tool_map[name] = _command_bundle_tool(
                            tool_map[name], root, checkpoints, provisioner, sessions, bundles,
                            launch=name != "manage_command",
                        )
            for name, tool in operator_tools.items():
                if name in (REWIND_TOOL, PUSH_DELIVERY_TOOL):
                    continue
                if name in tool_map:
                    raise ValueError(f"tool name {name!r} collides with the local delivery tool")
                tool_map[name] = tool
        session = Session(
            store,
            bus,
            root,
            adapter,
            tool_map,
            permissions,
            resolved_thread,
            reasoning_effort=reasoning_effort,
            model_alias=resolved_spec.model_id if resolved_spec is not None else None,
            approval_reviewer=approval_reviewer,
            compile_sandbox=compile_sandbox,
            finalize_sandbox=finalize_sandbox,
            # 唯一重试机制在此绑定:真实时钟 + asyncio.sleep;core 只见结构签名。
            retry_stream=make_retry_stream(
                policy=RetryPolicy(), clock=time.time, sleep=asyncio.sleep
            ),
            artifacts=effective_artifacts,
            input_artifacts=artifact_store,
            compact_limit_tokens=compact_limit_tokens,
            measure_tokens=_measure_request_tokens,
            context_window_tokens=resolved_spec.context_window_tokens if resolved_spec is not None else None,
            measure_budget_input=_measure_budget_input,
            classify_model_failure=classify_failure,
            summary_max_output_tokens=summary_max_output_tokens,
            summary_prompt_max_chars=summary_prompt_max_chars,
            command_sessions=sessions,
            hooks=hook_setup,
            skills_catalog=resolved_skills,
            integrations=effective_integrations,
            browser_tools_factory=refresh_browser_group if has_browser_group else None,
            browser_tools=browser_group,
            browser_integration=browser_integration,
            budget=effective_budget,
            unit_costs=effective_unit_costs,
            child_session_factory=_child_session_factory,
            worker_state=(
                (lambda conn, turn: manager_holder[0].worker_state(conn, turn)) if enable_subagents else None
            ),
            persist_always=effective_persist_always,
            child_workspace_mode=child_workspace_mode,
            memory=memory_driver,
            enable_memory=enable_memory,
            reload_permissions=reload_permissions if policy is None else None,
            reload_host_permissions=lambda: reload_permissions(host=True),
            reconcile_workspace_writers=lambda fd: _sweep_workspace_writers(sessions, fd),
            checkpoints=checkpoints,
            operator_tools=operator_tools,
            enable_delivery=enable_delivery,
            tool_mode=tool_mode,
            completion_policy=selected_completion,
            completion_evaluator=completion_evaluator,
        )
        # T6:manager 此刻才有 parent 引用;holder 填充后工具面与收尾链同时
        # 生效(工具只在 submit 内被调用,与 web authorizer 同延迟绑定纪律)。
        # T11:enable_memory 同样需要 manager——maintenance turn 走唯一 spawn
        # 原语(source="memory");agent 工具面仍仅 enable_subagents 挂载。
        if enable_subagents or owns_memory_driver:
            # T7:write 子隔离由 git worktree 快照承载;child_env 唯一实现在此
            # 注入(adapters 不 import tools,R-T15-7)。
            manager_holder.append(
                SubagentManager(
                    parent=session, store=store, provisioner=provisioner,
                    limits_cfg=subagent_limits if subagent_limits is not None else {},
                    output_reserve=resolved_spec.max_output_tokens if resolved_spec is not None else None,
                    reconcile_workspace_writers=child_writers_inactive,
                    save_bundle=effective_artifacts.put if effective_artifacts is not None else None,
                )
            )
        # 延迟绑定完成:此后 web authorize 闭包读到的就是 live 权限上下文
        # (Session.update_permission 替换 _permissions,property 每次现取)。
        session_holder.append(session)
        return session
    except BaseException:
        store.close()
        raise


# read_only 子拒绝的副作用维(brief §5.13:intersection + 拒 WRITE/DESTRUCTIVE)。
_READ_ONLY_DENIED_EFFECTS: frozenset[ToolEffect] = frozenset(
    {ToolEffect.WRITE_WORKSPACE, ToolEffect.DESTRUCTIVE}
)


def _child_ceilings(
    *,
    parent_policy: PermissionPolicy,
    parent_ceilings: Sequence[PermissionPolicy],
    tool_subset: Sequence[Tool],
    workspace_mode: WorkspaceMode,
) -> tuple[PermissionPolicy, ...]:
    """子权限上限的唯一构造点(R-FINAL-C1:spawn 与 resume 共用,无第二套)。

    read_only 子追加一个 ``profile="read-only"`` ceiling(恒追加,与工具表组成
    无关),承载两层否决:
    (a) **沙箱写路径否决(承重层,R-T5-6)**:compile_sandbox 的 allow_write
        逐 ceiling AND ``path_access(write=True)``;read-only profile 在规则
        匹配之前即拒写 → bash(EXECUTE_PROCESS)的沙箱工作区写路径关闭;
    (b) 工具规则 deny(纵深防御):对 tool_subset 中声明 WRITE_WORKSPACE/
        DESTRUCTIVE 的工具逐名 ToolRule deny(dispatch 前拒,先于 bypass)。
    **R-T5-8**:ceiling 只否决写——父 filesystem 读授权逐条保留(write 降 read,
    deny 原样),网络策略显式继承,trusted-local 的 "/" 读基线一并继承。
    write 子不加收窄(隔离由 worktree 供给)。父 ceilings 一并继承。
    """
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
    model_spec: ModelSpec | None = None,
) -> Session:
    """子 Session 工厂(阶段4 T5;内部仍调 build_session——构造唯一点不破)。

    R-T8-1(i):子工具表经 ``parent_tools`` 通道按子工作区根重构 builtin
    (read_only 子根=父工作区,write 子根=worktree),非 builtin 保留父实例;
    depth 结构门(减 agent 五件)在 build_session 子装配分支与 manager 双侧
    保持。

    装配纪律:
    - **同库**(§5.13):Store 经 ``parent.store.db_path`` 指向父库文件——
      write 子的独立工作区目录不等于独立库;子 items 写自己的 thread;
    - 适配器/单价继承父(生产适配器无状态可共享;子的 cost 限额与父同单价);
    - 权限 = 父 live policy ∩ read_only 收窄:``workspace_mode="read_only"``
      时追加一个 ``profile="read-only"`` ceiling(恒追加,与工具表组成无关),
      承载两层否决:
      (a) **沙箱写路径否决(承重层,R-T5-6)**:compile_sandbox 的 allow_write
      逐 ceiling AND ``path_access(write=True)``;read-only profile 在规则
      匹配之前即拒写 → bash(EXECUTE_PROCESS,无 path target,工具规则/地板
      全不触)的沙箱工作区写路径关闭。注意不可用 ``PathRule(root,"read")``
      表达——resolve 的 profile 基线同路径生成 write 规则,_ACCESS_ORDER
      同特异性取 write,read 规则被吸收;profile 形态才是有效否决;
      (b) 工具规则 deny(纵深防御):对 tool_subset 中声明 WRITE_WORKSPACE/
      DESTRUCTIVE 的工具逐名 ToolRule deny(dispatch 前拒,先于 bypass)。
      **R-T5-8 精化(T6):ceiling 只否决写路径**——网络策略显式继承父
      (默认 NetworkPolicy(ask) 会把子的网络拖到 ask/deny,非预期收窄),
      父 filesystem 的读授权逐条保留(write 规则降为 read:读范围不变,
      写由 profile 全否;deny 规则原样),trusted-local 的 "/" 读基线一并
      继承。子的网络决策/外部读授权因此与父完全一致。
      父 ceilings 一并继承。write 子不加收窄(其隔离由 T7 worktree 供给);
    - **㉖ always 落盘隔离(T6)**:read_only 子共享父工作区——子的 always
      授权若落盘会写父 ``.praxis/permissions.json``(泄漏)。裁决:read_only
      子 ``persist_always=False``——always 只在子内存生效(子 lifetime),
      经 ``always_memory_only`` PermissionNotice 如实披露;write 子工作区
      独立,落盘天然隔离到自己的文件,保持 True;
    - ``workspace_mode`` 是 brief 签名之外的尾部默认参数(read_only 缺省):
      收窄判据需要它,既有签名调用零破坏。

    ``run_sweep=False``:spawn 已持有父会话，打开子 Session 不需要再次清扫共享库。
    从外部打开子 turn 时，build_session 会从持久身份恢复库和根工作区，再执行清扫。

    T5 留档的 permissions.json always 泄漏面已由本任务(㉖)收口:read_only
    子 persist_always=False,见 docstring。
    """
    return build_session(
        workspace,
        parent.adapter,
        tool_mode=parent.tool_mode,
        thread_id=thread_id,
        # R-T8-1(i):不再复用父工具实例(根绑父仓)——builtin 按子工作区根
        # 重构,非 builtin 保留;tool_subset 仍供上方 read_only ceiling 判据。
        parent_tools={tool.definition.name: tool for tool in tool_subset},
        policy=parent.permissions.policy,
        mode=parent.permissions.mode,
        budget=limits,
        unit_costs=parent.unit_costs,
        ceilings=parent.permissions.ceilings,
        db_path=parent.store.db_path,
        run_sweep=False,
        _child_spawn=_ChildSpawn(workspace_mode, model_spec),
    )
