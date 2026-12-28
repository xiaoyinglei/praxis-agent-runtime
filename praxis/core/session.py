"""Own execution and durable controls for a single Thread.

A fresh submission records the user input before running. Resume claims the
same Thread and Turn, validates operator decisions, then re-enters eligible
declarations through the tool pipeline. Completed receipts and uncertain
effects stay in the event log. Controls can be issued by another client.
"""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from functools import partial
from pathlib import Path
from sqlite3 import Connection
from types import MappingProxyType
from typing import Any, Literal, Protocol, cast
from uuid import uuid4

from praxis.core.agents import (
    ChildSessionFactory,
    cancel_turn,
    cascade_for_tx,
    children_summary,
    wait_for_child_activity,
    worker_limits,
)
from praxis.core.approval_review import (
    ApprovalReviewer,
    ApprovalReviewRequest,
    ApprovalReviewResult,
    ModelApprovalReviewer,
)
from praxis.core.approvals import (
    consume_decision,
    current_pause,
    decision_for_request,
    matches_window,
    ready_approvals,
    record_decision,
    validate_request_tx,
)
from praxis.core.budget import BudgetInputMeasure, BudgetTracker, close_model_claims
from praxis.core.checkpoints import checkpoint_payload, preview_entry, read_checkpoint
from praxis.core.compaction import SUMMARY_MAX_OUTPUT_TOKENS, SUMMARY_PROMPT_MAX_CHARS
from praxis.core.compensation import (
    close_unresolved,
    settlement_outcome,
    text_result_entry,
    unclosed_windows,
)
from praxis.core.compensation import unknown_tool_results as _unknown_results
from praxis.core.completion import CompletionEvidence, completion_instructions
from praxis.core.context import operator_tool_result, to_messages
from praxis.core.context_window import ContextWindow
from praxis.core.delivery import attributed_file_edits, dispatch_results, read_delivery_preview, review_coverage
from praxis.core.events import EventBus, Subscription
from praxis.core.execution import (
    ExecutionLocation,
    resolve_execution_location,
    resolve_execution_location_tx,
    standard_database_workspace,
    workspace_identity,
)
from praxis.core.locks import ThreadBusy, ThreadExecutionLock, WorkspaceWriteLock, thread_execution_lock
from praxis.core.memory import MemoryDriver, MemorySnapshot, enqueue_memory_job, read_memory_snapshot
from praxis.core.permission import apply_update, extend_policy
from praxis.core.pipeline import Receipt, SandboxCompiler, SandboxFinalizer, tool_result_entry
from praxis.core.recovery import mark_interrupted, sweep
from praxis.core.resolutions import RESOLUTION_PAUSES, pending_resolutions, resolve_entries, restore_original
from praxis.core.results import compare_verified_workspace, project_result, read_result_tx, with_verification
from praxis.core.statemachine import TurnStatus, transition
from praxis.core.tool_discovery import (
    DISCOVER,
    index_tools,
    matches_published_revision,
    registration,
    restore_step_tools,
)
from praxis.core.turn import (
    TurnDeps,
    TurnResult,
    TurnState,
    pending_stop_hooks,
    run_turn,
)
from praxis.protocol.agents import ROOT_WORKSPACE_KEY
from praxis.protocol.attachments import (
    ATTACHMENTS_KEY,
    DRAFT_REVISION_KEY,
    AttachmentRef,
    ChatDraft,
    attachment_ref,
    attachment_text,
    draft_job_key,
    read_attachments,
    validate_attachments,
)
from praxis.protocol.budget import (
    BUDGET_CONTENTION_REASON,
    EXTENSION_KEYS,
    UNLIMITED,
    Limits,
    limits_from_payload,
    limits_payload,
)
from praxis.protocol.channel_delivery import (
    OPEN_PULL_REQUEST_TOOL,
    PREVIEW_PUBLICATION_TOOL,
    PUSH_DELIVERY_TOOL,
    REPLY_TO_REVIEW_TOOL,
    PublicationRequest,
)
from praxis.protocol.channels import CHANNEL_INPUT_KEY, ChannelForbiddenError
from praxis.protocol.completion import (
    COMPLETION_POLICY_KEY,
    COMPLETION_RETRY_REASONS,
    CompletionPolicy,
    completion_from_binding,
)
from praxis.protocol.delivery import (
    APPLY_BUNDLE_TOOL,
    COMMIT_CHANGES_TOOL,
    INSPECT_BUNDLE_TOOL,
    PREVIEW_CHANGES_TOOL,
    VERIFY_CHANGES_TOOL,
    DeliveryConflictError,
    DeliveryPreview,
    DeliveryUnavailableError,
    FileImage,
)
from praxis.protocol.hooks import HookSetup
from praxis.protocol.items import Item, ItemKind
from praxis.protocol.json import JsonValue, canonical_json
from praxis.protocol.models import (
    REASONING_EFFORTS,
    CostMicros,
    ModelAdapter,
    ModelSettings,
    ReasoningEffort,
    WireRequest,
    usage_payload,
)
from praxis.protocol.permission import (
    APPROVAL_MODE_KEY,
    PERMISSION_MODES,
    PermissionContext,
    PermissionMode,
    PermissionNotice,
    PermissionUpdate,
    ReadyApproval,
)
from praxis.protocol.policy import PermissionPolicy
from praxis.protocol.retry import ModelDispatchRefusedError, ModelFailure, RetryingStream
from praxis.protocol.skills import MAX_SKILL_NAME_CHARS, SkillCatalog
from praxis.protocol.tools import BoundCall, ResultStatus, Tool, ToolTarget
from praxis.protocol.workspaces import (
    REWIND_TOOL,
    CheckpointError,
    CheckpointPreview,
    TurnReviewFile,
    WorkspaceCheckpoint,
    WorkspaceCheckpoints,
    WorkspaceMode,
)
from praxis.store.approval_state import (
    first_approval_decision_tx,
    has_approval_steering_tx,
    read_approval_pause_tx,
    read_approval_reviews_tx,
    read_approval_steering_tx,
)
from praxis.store.artifacts import ArtifactStore
from praxis.store.channels import check_source_revision_tx, eligible_channel_items_tx, turn_source_tx
from praxis.store.host import find_job_tx, job_payload_tx
from praxis.store.log import (
    ItemEntry,
    Store,
    append_items_tx,
    last_control_seq_tx,
    read_receipt_turn_tx,
    read_thread_items_tx,
    read_turn_items_tx,
    turn_tail_seq_tx,
)
from praxis.store.tool_records import snapshot
from praxis.store.turns import (
    Turn,
    create_turn_tx,
    get_turn,
    get_turn_tx,
    last_status_reason_tx,
    last_status_seq_tx,
    latest_turn_tx,
    list_turns,
    list_turns_tx,
    read_thread_admission_tx,
)
from praxis.store.verify import VerifyReport, verify_store

logger = logging.getLogger(__name__)

_RECONCILE_OUTCOMES = frozenset({"ok", "failed"})

# 阶段4 T6(㉖):read_only 子的 always 不落盘(共享父工作区,写父文件即泄漏)——
# 授权只在子内存生效。
_ALWAYS_MEMORY_ONLY_KIND = "always_memory_only"
_ALWAYS_MEMORY_ONLY_TEXT = (
    "this child session's always grant lives in memory only (child lifetime); "
    "the parent workspace permissions.json is never modified"
)

class ConversationBusy(RuntimeError):  # noqa: N818 — 设计 §5.8/plan 钉死的名字
    """该 thread 的执行锁被另一执行者持有:submit/resume 拒绝排队(§5.8)。"""


class ResumeNotConfirmed(RuntimeError):  # noqa: N818 — 设计 §5.2 守卫钉死的名字
    """interrupted turn 未经人工确认(confirm=True)不得续跑(§5.2 守卫)。"""


class ApprovalSnapshotChangedError(ValueError):
    """Approval facts changed while preparing a write. Re-read before retrying."""


class AsyncCloser(Protocol):
    """composition 注入的异步收尾面(Task 15/T19;core 不 import 具体实现)。

    ``CommandSessions.aclose()`` 与 T19 ``McpBundle.aclose()`` 均结构匹配。
    Session 只经这个协议触达后台命令会话与 MCP integrations:取消在跑命令、
    删除 marker、关闭 MCP owner task/沙箱产物——不留活口。
    """

    async def aclose(self) -> None: ...


# Task 15 名字保留为同一协议的别名(不新增第二 closer 协议;T19 ruling)。
CommandSessionsCloser = AsyncCloser


# ---------------------------------------------------------------------------
# item 读取助手(全部面向"本 turn 的完整 item 列表",纯函数)
# ---------------------------------------------------------------------------


def validate_budget_extension(turn_id: str, extend: Mapping[str, int]) -> None:
    """budget extend 校验(R-T3-3:在 transition 之前调用,失败零写入)。

    维度名必须是 Limits 的合法字段(``Limits(**extend)`` 对未知键抛 TypeError,
    不另写第二份维度名单);值只接受非负 int——负值拒绝(预算只增不减,与
    ``_fold_extensions`` 的读端忽略负增量同向),bool 不是计数拒绝,0 合法
    (无操作增量,续跑后仍耗尽则如实再 PAUSED)。
    """
    try:
        Limits(**extend)
    except TypeError as exc:
        raise ValueError(f"unknown budget dimension in extend for turn {turn_id!r}: {exc}") from exc
    for name, value in extend.items():
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(
                f"budget extend {name!r} for turn {turn_id!r} must be a non-negative integer, got {value!r}"
            )


# ---------------------------------------------------------------------------
# 策略声明落盘(原子写:同目录 tmp + os.replace,与 filesystem 内置工具同语义;
# 不跨层借 tools.builtins 的私有助手——ACI 各层自有实现,R6-4)
# ---------------------------------------------------------------------------


def _atomic_write_text(path: Path, content: str) -> None:
    tmp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        tmp.write_text(content, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Session
# ---------------------------------------------------------------------------


class Session:
    """一个 thread 的会话门面:提交/续跑/转向/查询。构造只允许 composition.py。"""

    def __init__(
        self,
        store: Store,
        bus: EventBus,
        workspace: Path,
        adapter: ModelAdapter | None,
        tools: Mapping[str, Tool],
        permissions: PermissionContext,
        thread_id: str,
        system_prompt: str | None = None,
        compile_sandbox: SandboxCompiler | None = None,
        finalize_sandbox: SandboxFinalizer | None = None,
        retry_stream: RetryingStream | None = None,
        artifacts: ArtifactStore | None = None,
        input_artifacts: ArtifactStore | None = None,
        compact_limit_tokens: int | None = None,
        measure_tokens: Callable[[WireRequest], int] | None = None,
        context_window_tokens: int | None = None,
        measure_budget_input: BudgetInputMeasure | None = None,
        classify_model_failure: Callable[[BaseException], ModelFailure] | None = None,
        summary_max_output_tokens: int = SUMMARY_MAX_OUTPUT_TOKENS,
        summary_prompt_max_chars: int = SUMMARY_PROMPT_MAX_CHARS,
        command_sessions: AsyncCloser | None = None,
        hooks: HookSetup | None = None,
        skills_catalog: SkillCatalog | None = None,
        integrations: Sequence[AsyncCloser] = (),
        browser_tools_factory: Callable[[], tuple[tuple[Tool, ...], AsyncCloser | None]] | None = None,
        browser_tools: tuple[Tool, ...] = (),
        browser_integration: AsyncCloser | None = None,
        budget: Limits = UNLIMITED,
        unit_costs: CostMicros | None = None,
        child_session_factory: ChildSessionFactory | None = None,
        subagent_limits: Mapping[str, int] | None = None,
        worker_state: Callable[[Connection, Turn], tuple[int, int]] | None = None,
        persist_always: bool = True,
        memory: MemoryDriver | None = None,
        enable_memory: bool = False,
        child_workspace_mode: WorkspaceMode | None = None,
        control_policy: Callable[[Path], PermissionPolicy] | None = None,
        reload_permissions: Callable[[], PermissionContext] | None = None,
        reload_host_permissions: Callable[[], PermissionContext] | None = None,
        reconcile_workspace_writers: Callable[[int], bool] | None = None,
        checkpoints: WorkspaceCheckpoints | None = None,
        operator_tools: Mapping[str, Tool] | None = None,
        operator_hooks: Callable[[], HookSetup | None] | None = None,
        enable_delivery: bool = False,
        completion_policy: CompletionPolicy | None = None,
        completion_evaluator: Callable[[str, CompletionPolicy, Sequence[str]], CompletionEvidence] | None = None,
        reasoning_effort: ReasoningEffort | None = None,
        model_alias: str | None = None,
        approval_reviewer: ApprovalReviewer | None = None,
        tool_mode: str = "auto",
    ) -> None:
        self._store = store
        self._input_artifacts = input_artifacts
        self._bus = bus
        self._workspace = Path(workspace)
        self._adapter = adapter
        self._reasoning_effort = reasoning_effort
        self._model_alias = model_alias
        self._approval_reviewer = approval_reviewer
        self._control_policy = control_policy
        self._reload_permissions = reload_permissions
        self._reload_host_permissions = reload_host_permissions
        self._reconcile_workspace_writers = reconcile_workspace_writers
        self._checkpoints = checkpoints
        self._operator_tools = dict(operator_tools or {})
        self._operator_hooks = operator_hooks
        self._delivery_enabled = enable_delivery
        self._tool_mode = tool_mode
        self._completion_policy = completion_policy
        self._completion_evaluator = completion_evaluator
        self._tools = dict(tools)
        self._permissions = permissions
        self._permission_mode_override: PermissionMode | None = None
        self._permission_mode_epoch = 0
        # R13:base = composition 载入/构造的策略声明(live policy 之前)。
        # session/once 更新会扩展 live policy(仅内存生效)但绝不进 base;
        # always 落盘 = base ⊕ always_rules 折叠,杜绝 session 授权静默升级。
        self._base_policy = permissions.policy
        self._declared_revision = permissions.policy.revision
        self._thread_id = thread_id
        self._context_window = ContextWindow(thread_id)
        self._system_prompt = system_prompt
        self._compile_sandbox = compile_sandbox
        self._finalize_sandbox = finalize_sandbox
        self._retry_stream = retry_stream
        self._artifacts = artifacts
        self._compact_limit_tokens = compact_limit_tokens
        self._measure_tokens = measure_tokens
        self._context_window_tokens = context_window_tokens
        self._measure_budget_input = measure_budget_input
        self._classify_model_failure = classify_model_failure
        self._summary_max_output_tokens = summary_max_output_tokens
        self._summary_prompt_max_chars = summary_prompt_max_chars
        self._command_sessions = command_sessions
        # T19:宿主装配的异步收尾面(MCP bundle 等);close/aclose 统一收尾。
        self._integrations = tuple(integrations)
        self._browser_tools_factory = browser_tools_factory
        self._browser_tools = browser_tools
        self._browser_integration = browser_integration
        self._hooks = hooks
        # None = 不注入 skill 目录(既有测试/单测路径);composition 注入 loader 产出。
        self._skills_catalog = skills_catalog
        # 阶段4 T3:root limits 进 turn binding;unit_costs 由 composition 从
        # ModelSpec.cost 取一次注入(R-T3-4;None = 无单价,cost 限额生效时
        # admit_dispatch fail-closed pricing_unavailable)。
        self._budget = budget
        self._unit_costs = unit_costs
        self._budget_binding_warned = False
        # 阶段4 T5:子 Session 工厂(composition 注入,内部仍调 build_session——
        # Session 构造唯一点不破)。None = 未装配(单测直构路径),spawn 明确拒绝。
        self._child_session_factory = child_session_factory
        self._subagent_limits = worker_limits(subagent_limits)
        self._worker_state = worker_state
        self._child_workspace_mode = child_workspace_mode
        # 阶段4 T6(㉖):read_only 子共享父工作区——always 落盘会写父
        # permissions.json(泄漏)。composition 对 read_only 子置 False:
        # always 授权只在子内存生效(子 lifetime),经 PermissionNotice 披露。
        self._persist_always = persist_always
        # T4 cancel 快速路径:_execute 持锁期间登记本进程执行 task 与归属 turn;
        # request_cancel 命中即注入取消("signalled"),否则仅落 item("queued")。
        self._active_task: asyncio.Task[Any] | None = None
        self._active_turn_id: str | None = None
        # Hosted turns can read memory while the detached host owns the driver.
        self._memory_enabled = enable_memory or memory is not None
        self._memory = memory

    # -- 身份与生命周期 -------------------------------------------------------

    @property
    def thread_id(self) -> str:
        return self._thread_id

    # -- 只读装配面(阶段4 T5:子代理原语经公开属性触达,不跨模块取私有)------

    @property
    def workspace(self) -> Path:
        """本会话的工作区根(read_only 子共享它;write 子经 provisioner 另建)。"""
        return self._workspace

    @property
    def adapter(self) -> ModelAdapter:
        """模型适配器(子 Session 复用同一实例——生产适配器无状态可共享)。"""
        if self._adapter is None:
            raise ValueError("a control-only session cannot execute or change permissions")
        return self._adapter

    @property
    def tools(self) -> Mapping[str, Tool]:
        """Registered tools, including any that are currently hidden from the model."""
        return MappingProxyType(self._tools)

    @property
    def model_alias(self) -> str | None:
        """The configured model name for new turns in this session."""
        return self._model_alias

    @property
    def skills(self) -> SkillCatalog:
        return self._skills_catalog if self._skills_catalog is not None else SkillCatalog(())

    @property
    def tool_mode(self) -> str:
        return self._tool_mode

    def replace_capability_tools(
        self, previous: Sequence[Tool], replacement: Sequence[Tool], *,
        owner: AsyncCloser | None = None, skills: SkillCatalog | None = None,
    ) -> None:
        """Swap a capability's tools between executions without changing session permissions."""
        with self._claim_thread():
            previous_names = set()
            for tool in previous:
                name = tool.definition.name
                if self._tools.get(name) is not tool:
                    raise ValueError(f"cannot replace a stale capability tool {name!r}")
                previous_names.add(name)
            new_tools = index_tools(replacement)
            for name in new_tools:
                if name in self._tools and name not in previous_names:
                    raise ValueError(f"capability tool name {name!r} is already in use")
            selected = {
                name: new_tools.pop(name, value) for name, value in self._tools.items()
                if name not in previous_names or name in new_tools
            }
            selected.update(new_tools)
            self._tools = selected
            if owner is not None:
                self._integrations = (*self._integrations, owner)
            if skills is not None:
                self._skills_catalog = skills

    async def retire_capability_owner(self, owner: AsyncCloser) -> None:
        await owner.aclose()
        self._integrations = tuple(value for value in self._integrations if value is not owner)

    async def refresh_browser_tools(self) -> None:
        factory = self._browser_tools_factory
        if factory is None:
            raise ValueError("browser plugin tools are unavailable on this Session")
        previous = self._browser_integration
        tools, owner = factory()
        try:
            self.replace_capability_tools(self._browser_tools, tools, owner=owner)
        except BaseException:
            if owner is not None:
                await owner.aclose()
            raise
        self._browser_tools, self._browser_integration = tools, owner
        if previous is not None:
            await self.retire_capability_owner(previous)

    @property
    def store(self) -> Store:
        """本会话的 Store(子代理同库:composition 经 db_path 绑定同一库文件)。"""
        return self._store

    @property
    def unit_costs(self) -> CostMicros | None:
        """composition 注入的单价(子继承同一单价;None = 未配置计价)。"""
        return self._unit_costs

    @property
    def active_turn_id(self) -> str | None:
        """本进程正在执行的 turn(_execute 持锁期间登记;spawn 的父 turn 判据)。"""
        return self._active_turn_id

    @property
    def child_session_factory(self) -> ChildSessionFactory | None:
        """composition 注入的子 Session 工厂(None = 未装配)。"""
        return self._child_session_factory

    @property
    def permissions(self) -> PermissionContext:
        """当前 live 权限上下文的只读快照。

        composition 的 web authorizer 经它读取**实时**策略(每次调用重新取,
        绝不缓存快照):session 中途授权后,下一跳/下一次请求立刻按新策略裁决。
        """
        return self._permissions

    def subscribe(self, *, model_preview: bool = False) -> Subscription:
        """订阅本会话的事件总线(UI 提示通道,§5.6;事件非事实,item 日志才是)。"""
        return self._bus.subscribe(model_preview=model_preview)

    def wake_host_memory(self) -> None:
        """Let a detached host wake this Session's memory consumer when due."""
        if self._memory is not None:
            self._memory.kick_host()

    async def aclose(self) -> None:
        """异步收尾:**command_sessions → integrations → store**(顺序钉死)。

        MCP owner task 活在连接它的 loop 里,必须在 loop 关闭前 await 收尾;
        CLI 的 ``finally: await session.aclose()`` 走这里。单条收尾失败只记日志
        (mirror command_sessions tolerance),绝不让一个坏 integration 挡住其余
        收尾或 store 关闭。
        """
        try:
            await self._close_runtime()
        finally:
            self._store.close()

    async def close_foreground(self, result: TurnResult, *, timeout: float = 60.0) -> TurnResult:
        """Close a one-shot client without immediately abandoning workers at an approval.

        No parent lock or approval is held while children finish. Refresh the
        roster after teardown so the operator can see any interrupted workers.
        """
        try:
            try:
                if result.status == TurnStatus.PAUSED and result.reason == "approval_required":
                    loop = asyncio.get_running_loop()
                    deadline = loop.time() + min(60.0, timeout)
                    while (remaining := deadline - loop.time()) > 0:
                        children = await wait_for_child_activity(
                            self._store, self._thread_id, result.turn_id, timeout=remaining,
                        )
                        if not any(child.state == "running" for child in children):
                            break
            finally:
                await self._close_runtime()
            return replace(result, children_summary=children_summary(self._store, self._thread_id, result.turn_id))
        finally:
            self._store.close()

    async def _close_runtime(self) -> None:
        if self._memory is not None:
            await self._memory.aclose()
        sessions = self._command_sessions
        if sessions is not None:
            try:
                await sessions.aclose()
            except Exception:  # noqa: BLE001 — 收尾容忍(与既有 close 语义一致)
                logger.warning("command sessions teardown failed", exc_info=True)
        for integration in self._integrations:
            try:
                await integration.aclose()
            except Exception:  # noqa: BLE001 — 一个 integration 不得阻塞其余收尾
                logger.warning("session integration teardown failed", exc_info=True)

    def close(self) -> None:
        """同步收尾;EventBus 无持久资源,不另设关闭。

        Task 15/T19:先走后台命令会话与 integrations 收尾(取消在跑会话、删
        marker、关闭 MCP 连接),最后关 store。同步 API 在无运行中事件循环时用
        ``asyncio.run``;若被异步宿主调用,交给当前循环(store 仍立即关闭——
        集成本身不依赖 store,T19 测试钉住这一顺序)。
        """
        if self._memory is not None:
            self._memory.cancel()
        if self._command_sessions is None and not self._integrations:
            self._store.close()
            return
        try:
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                asyncio.run(self._close_runtime())
            else:
                asyncio.ensure_future(self._close_runtime())
        finally:
            # 修复轮 #5:closer 抛 BaseException(如 KeyboardInterrupt)时也绝不
            # 让写者线程成为孤儿——store.close 必须执行。
            self._store.close()

    # -- 权限更新(Task 8:once/session/always;设计 §5.3/§5.12;裁决 R6)-----

    def update_permission(
        self, update: PermissionUpdate, *, persist: bool = True
    ) -> PermissionNotice | None:
        """权限更新的会话级唯一入口:经 apply_update 纯代数落地,always 同批落盘。

        once/session 只改内存(once 由 _execute 在下一批结束时清除;session
        永不落盘)。always 额外落盘,R13:写的是 base 声明 ⊕ always_rules
        折叠(非 live policy——后者还含 session 扩展,直 dump 会静默升级
        session→always),原子写 ``.praxis/permissions.json``——该文件即策略
        声明,composition 下次打开时按"显式参数 > 文件 > 默认"加载。
        ㉖(T6):``persist_always=False``(read_only 子)时 always 只改内存,
        绝不写共享的父文件;返回 ``always_memory_only`` 披露。

        T15:``persist=False`` 跳过本条落盘(内存 apply 与披露序逐字不变)——
        ``_apply_permission_updates`` 据此把整批 always 折叠成批尾**单次**
        ``_persist_policy``(落盘失败整批回滚,无内存/文件分叉)。单条公开调用
        缺省 ``persist=True``,内部序(apply → 落盘 → 披露)保持。

        NetworkRule 同时用于 Web URL 和显式声明的命令网络目的地。
        """
        _ = self.adapter
        self._permissions = apply_update(self._permissions, update)
        memory_only: PermissionNotice | None = None
        if update.destination == "always":
            if self._persist_always and persist:
                self._persist_policy()
            elif not self._persist_always:
                # ㉖:read_only 子不写父 permissions.json——内存生效+如实披露。
                memory_only = PermissionNotice(
                    kind=_ALWAYS_MEMORY_ONLY_KIND, text=_ALWAYS_MEMORY_ONLY_TEXT
                )
        return memory_only

    def _persist_policy(self) -> None:
        """R13 落盘真值 = base 声明 ⊕ always_rules 顺序折叠;session/once 绝不上盘。

        直接 dump live policy 会把 session 授权静默升级为 always(R6 的
        session 扩展只该活在内存)——违反 D10。base(composition 载入的声明)
        叠加 always_rules 记录层(存在正是为此)才是文件该写的内容;每条折叠
        经 extend_policy 重验(R11),mode 不进 policy(C5,approval 域只有
        on-request/never)。原子写:同目录 tmp + os.replace。
        """
        persisted = self._base_policy
        for rule in self._permissions.always_rules:
            persisted = extend_policy(persisted, rule)
        praxis_dir = self._workspace / ".praxis"
        praxis_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write_text(praxis_dir / "permissions.json", persisted.model_dump_json(indent=2))
        self._declared_revision = persisted.revision

    def _changed_declared_permissions(self) -> PermissionContext | None:
        if self._reload_permissions is None:
            return None
        current = self._reload_permissions()
        return current if current.policy.revision != self._declared_revision else None

    def _refresh_permissions(self, *, preserve_ceilings: bool = False) -> None:
        current = self._changed_declared_permissions()
        if current is not None:
            # External declaration changes invalidate grants from the superseded revision.
            if preserve_ceilings:
                retained = tuple(ceiling for ceiling in self._permissions.ceilings if ceiling not in current.ceilings)
                current = replace(current, ceilings=(*current.ceilings, *retained))
            if self._permission_mode_override is not None:
                current = replace(current, mode=self._permission_mode_override)
            self._permissions = current
            self._base_policy = current.policy
            self._declared_revision = current.policy.revision

    def set_permission_mode(self, mode: str, *, at_next_dispatch: bool = False) -> PermissionMode:
        """Change the session mode. A live change is read by the next tool decision."""
        if mode not in PERMISSION_MODES:
            raise ValueError(f"unknown permission mode; choose {', '.join(PERMISSION_MODES)}")
        if at_next_dispatch and mode not in ("ask", "on-request"):
            raise ValueError("only manual and on-request modes can change during a Turn")
        if at_next_dispatch and self._permissions.desktop_approval and self._permissions.mode == "bypass":
            raise ValueError("full access can change after the current Turn ends")
        if self._adapter is None and not (at_next_dispatch and self._active_task is not None):
            raise ValueError("permission mode changes require a foreground execution session")
        if self._active_task is not None and not at_next_dispatch:
            raise ConversationBusy("permission mode cannot change during an active Turn")
        selected = mode
        self._permission_mode_override = selected
        if selected != self._permissions.mode:
            self._permission_mode_epoch += 1
            self._permissions = replace(self._permissions, mode=selected)
        return selected

    def _approval_mode_changed(self, item: Item) -> bool:
        recorded = item.payload.get(APPROVAL_MODE_KEY)
        if recorded is None:
            return self._permission_mode_override is not None
        return recorded != self._permissions.mode

    @contextmanager
    def host_permissions(
        self, ownership: ThreadExecutionLock, ceiling: PermissionPolicy | None,
    ) -> Iterator[Callable[[], None]]:
        """Scope fresh permissions to one job and allow a post-commit refresh."""
        load = self._reload_host_permissions
        if load is None:
            raise RuntimeError("session has no trusted host permission loader")

        def refresh() -> None:
            ownership.check(self._workspace, self._thread_id)
            current = load()
            if ceiling is not None:
                current = replace(current, ceilings=(*current.ceilings, ceiling))
            self._permissions = current

        previous = self._permissions
        try:
            refresh()
            yield refresh
        finally:
            self._permissions = previous

    def _approval_policy(self, workspace: Path) -> PermissionPolicy:
        if self._control_policy is not None:
            return self._control_policy(workspace)
        if workspace != self._workspace:
            raise ValueError(f"approval belongs to a different execution workspace: {workspace}")
        return (self._changed_declared_permissions() or self._permissions).policy

    # -- 审批流携带的权限更新(resume 的可选面)------------------------------

    def _validate_permission_updates(
        self, updates: Sequence[PermissionUpdate]
    ) -> PermissionContext:
        """对全部更新做一次纯代数折叠预验:任何非法 grant 在 transition 前抛出。

        与 ``update_permission`` 走同一 ``apply_update`` 代数(R11 完整重验),
        只算不提交——要么整批合法,要么零写入。
        """
        probe = self._permissions
        for update in updates:
            probe = apply_update(probe, update)
        return probe

    def _apply_permission_updates(
        self, updates: Sequence[PermissionUpdate]
    ) -> tuple[PermissionNotice, ...]:
        """T15 批量化:全量预验 → 逐条内存 apply → always 折叠**批尾单次落盘**。

        - 预验经既有 ``_validate_permission_updates``(纯代数,与 resume 的
          transition 前预验同一实现;此处幂等复核,直调路径也全覆盖)——批中
          任何一条非法 ⇒ 整批零内存变更零落盘;
        - 逐条 ``update_permission(persist=False)``:内存 apply 与授权范围披露
          逐条收集,落盘全部推迟;
        - 批内有 always 且 ``persist_always=True`` ⇒ 单次 ``_persist_policy``
          (base ⊕ 全部 always_rules 折叠,与逐条落盘终态等价,写次数 1);
        - **失败回滚零分叉**:落盘 IO 失败(OSError)→ 内存 ctx 还原到调用前
          (身份级),异常原样上抛——绝不留下"内存已放宽、文件没记住"。
          调用序上 transition(RUNNING) 先于本方法(resume 钉死的序),IO 失败
          留下的 RUNNING 孤儿由下次 open_session 的 sweep 收编 interrupted
          (与崩溃同一条收敛路径)。空输入 = 空元组,零预验零落盘。
        """
        if not updates:
            return ()
        self._validate_permission_updates(updates)
        before = self._permissions
        notices: list[PermissionNotice] = []
        for update in updates:
            notice = self.update_permission(update, persist=False)
            if notice is not None:
                notices.append(notice)
        if self._persist_always and any(update.destination == "always" for update in updates):
            try:
                self._persist_policy()
            except OSError:
                self._permissions = before
                raise
        return tuple(notices)

    # -- submit ---------------------------------------------------------------

    def claim_execution(self, turn_id: str | None = None) -> ThreadExecutionLock:
        """Claim this assembled thread without waiting; the caller closes the handle."""
        if turn_id is None:
            _ = self.adapter
        else:
            self._turn_tools(self._execution_turn(turn_id))
        return self._claim_thread()

    def _claim_thread(self) -> ThreadExecutionLock:
        try:
            return thread_execution_lock(self._workspace, self._thread_id)
        except ThreadBusy as exc:
            raise ConversationBusy(
                f"thread {self._thread_id!r} is executing elsewhere; try again later"
            ) from exc

    def _execution_turn(self, turn_id: str) -> Turn:
        turn = get_turn(self._store, turn_id)
        if turn is None:
            raise ValueError(f"unknown turn_id: {turn_id!r}")
        if turn.thread_id != self._thread_id:
            raise ValueError(
                f"turn {turn_id!r} belongs to thread {turn.thread_id!r}, not this session's "
                f"thread {self._thread_id!r} (different thread)"
            )
        location = resolve_execution_location(self._store, turn)
        if location.workspace != self._workspace.resolve():
            raise ValueError(
                f"turn {turn_id!r} executes in workspace {location.workspace}; "
                "open the session with resume_turn_id to restore its identity"
            )
        if location.child_assembly is not None:
            mode = location.child_assembly.workspace_mode
            read_only_assembled = not self._persist_always and any(
                policy.profile == "read-only" for policy in self._permissions.ceilings
            )
            if mode != self._child_workspace_mode or (mode == "read_only" and not read_only_assembled):
                raise ValueError(f"session must be reopened to restore child identity for turn {turn_id!r}")
        return turn

    async def submit(
        self, text: str, *, turn_id: str | None = None, attachments: Sequence[AttachmentRef] = (),
    ) -> TurnResult:
        """Claim execution before appending the user message or creating a turn."""
        with self.claim_execution(turn_id) as ownership:
            return await self.submit_owned(text, turn_id, ownership, attachments=attachments)

    def add_attachment(self, name: str, data: bytes) -> AttachmentRef:
        """Store operator-selected, supported text under its SHA-256 reference."""
        ref = attachment_ref(name, data)
        if self._input_artifacts is None:
            raise ValueError("attachment storage is unavailable")
        self._input_artifacts.put(data)
        return ref

    def attachment_content(self, ref: AttachmentRef) -> str:
        data = (
            self._input_artifacts.get(ref.digest, max_bytes=ref.size)
            if self._input_artifacts is not None else None
        )
        if data is None:
            raise ValueError(f"attachment {ref.name!r} is missing or unreadable ({ref.digest})")
        return attachment_text(ref, data)

    def _input_entry(
        self, text: str, attachments: Sequence[AttachmentRef], *,
        draft_revision: int | None = None, skill: str | None = None, share_browser: bool = False,
    ) -> ItemEntry:
        payload: dict[str, JsonValue] = {"text": text}
        refs = validate_attachments(attachments)
        if refs:
            for ref in refs:
                self.attachment_content(ref)
            payload[ATTACHMENTS_KEY] = tuple(ref.payload() for ref in refs)
        if draft_revision is not None:
            payload[DRAFT_REVISION_KEY] = draft_revision
        if skill is not None:
            payload["selected_skill"] = skill
        if share_browser:
            payload["share_browser"] = True
        return ItemEntry(ItemKind.USER_MESSAGE, payload)

    def _draft_item_tx(self, conn: Connection) -> Item | None:
        items = read_thread_items_tx(
            conn, self._thread_id, kinds=(ItemKind.CHAT_DRAFT,), limit=1, newest_first=True,
        )
        return items[0] if items else None

    def _draft_tx(
        self, conn: Connection, revision: int | None = None, *, include_completed: bool = False,
    ) -> ChatDraft | None:
        if revision is None:
            item = self._draft_item_tx(conn)
        else:
            items = read_thread_items_tx(
                conn, self._thread_id, after_seq=revision - 1, before_seq=revision + 1,
                kinds=(ItemKind.CHAT_DRAFT,), limit=1,
            )
            item = items[0] if items else None
        if item is None or not isinstance(text := item.payload.get("text"), str):
            return None
        refs = read_attachments(item.payload.get(ATTACHMENTS_KEY, ()))
        raw_skill = item.payload.get("selected_skill")
        skill = raw_skill if isinstance(raw_skill, str) else None
        share_browser = item.payload.get("share_browser") is True
        if not text and not refs and skill is None and not share_browser:
            return None
        submitted = conn.execute(
            "SELECT t.turn_id, t.status FROM items AS i JOIN turns AS t"
            " ON t.turn_id=i.turn_id AND t.thread_id=i.thread_id"
            " WHERE i.thread_id=? AND i.kind=? AND json_extract(i.payload, '$.draft_revision')=?"
            " ORDER BY i.seq DESC LIMIT 1",
            (self._thread_id, ItemKind.USER_MESSAGE, item.seq),
        ).fetchone()
        if submitted is None:
            if revision is None:
                job = find_job_tx(conn, draft_job_key(self._thread_id, item.seq))
                if (
                    job is not None and job.state in ("queued", "accepted") and job.operation == "start"
                    and job.thread_id == self._thread_id and job.workspace == str(self._workspace)
                    and job_payload_tx(conn, job.job_id) == canonical_json({DRAFT_REVISION_KEY: item.seq})
                ):
                    return ChatDraft(
                        text, refs, item.seq, turn_status="queued", skill=skill, share_browser=share_browser,
                    )
            return ChatDraft(text, refs, item.seq, skill=skill, share_browser=share_browser)
        if submitted["status"] == TurnStatus.COMPLETED and not include_completed:
            return None
        return ChatDraft(text, refs, item.seq, submitted["turn_id"], submitted["status"], skill, share_browser)

    def draft(self) -> ChatDraft | None:
        """Read the current editable or submitted draft and its durable Turn link."""
        return self._store.snapshot(self._draft_tx)

    def draft_snapshot(self) -> tuple[int, ChatDraft | None]:
        """Read the editor cursor even when its latest revision was consumed or cleared."""
        def snapshot(conn: Connection) -> tuple[int, ChatDraft | None]:
            draft = self._draft_tx(conn, include_completed=True)
            if draft is not None:
                return draft.revision, draft
            item = self._draft_item_tx(conn)
            return (item.seq if item is not None else 0), None

        return self._store.snapshot(snapshot)

    def save_draft(
        self, text: str, attachments: Sequence[AttachmentRef] = (), *,
        expected_revision: int | None = None, skill: str | None = None, share_browser: bool = False,
    ) -> ChatDraft:
        """Save editor contents, optionally checking the revision the editor observed."""
        if not isinstance(text, str) or len(text.encode("utf-8")) > 131_072:
            raise ValueError("draft text must be UTF-8 and at most 128 KiB")
        refs = validate_attachments(attachments)
        for ref in refs:
            self.attachment_content(ref)
        payload: dict[str, JsonValue] = {
            "text": text, ATTACHMENTS_KEY: tuple(ref.payload() for ref in refs),
        }
        if skill is not None:
            if not isinstance(skill, str) or not 0 < len(skill) <= MAX_SKILL_NAME_CHARS:
                raise ValueError("invalid selected skill name")
            payload["selected_skill"] = skill
        if share_browser:
            payload["share_browser"] = True
        entry = ItemEntry(ItemKind.CHAT_DRAFT, payload)

        def write(conn: Connection) -> ChatDraft:
            previous = self._draft_item_tx(conn)
            if expected_revision is not None and expected_revision != (previous.seq if previous is not None else 0):
                raise ValueError("draft revision changed")
            saved, = append_items_tx(conn, self._thread_id, None, [entry])
            return ChatDraft(text, refs, saved.seq, skill=skill, share_browser=share_browser)

        return self._store.transact(write)

    def draft_input(self, expected_revision: int, *, queued: bool = False) -> ItemEntry:
        """Resolve the exact draft snapshot and check its attachments for admission."""
        if type(expected_revision) is not int or expected_revision < 1:
            raise ValueError("draft revision must be a positive integer")
        draft = (
            self._store.snapshot(lambda conn: self._draft_tx(conn, expected_revision))
            if queued else self.draft()
        )
        if draft is None or draft.revision != expected_revision or not (draft.text or draft.attachments):
            raise ValueError("draft revision changed or was completed")
        if not draft.editable:
            raise ValueError(f"Draft belongs to Turn {draft.turn_id}. Use resume to continue it.")
        return self._input_entry(draft.text, draft.attachments, draft_revision=draft.revision,
                                 skill=draft.skill, share_browser=draft.share_browser)

    async def submit_draft(self, expected_revision: int) -> TurnResult:
        with self.claim_execution() as ownership:
            message = self.draft_input(expected_revision)
            binding = self.submission_binding(ownership)

            def admit(conn: Connection) -> str:
                draft = self._draft_tx(conn)
                if draft is None or draft.revision != expected_revision or not draft.editable:
                    raise ValueError("draft revision changed before submission")
                return self.create_submission_tx(conn, message, binding, ownership)

            turn_id = self._store.transact(admit)
            if self._memory is not None:
                self._memory.kick()
            return await self.drive_owned(turn_id, ownership)

    async def run_operation(self, tool_name: str, arguments: Mapping[str, JsonValue]) -> TurnResult:
        """Run an explicitly supported human operation through the tool pipeline."""
        if tool_name not in self._operator_tools:
            raise ValueError(f"operator operation {tool_name!r} is unavailable")
        call_id = uuid4().hex
        declaration = ItemEntry(
            ItemKind.OPERATOR_REQUEST,
            {
                "tool_calls": ({"type": "tool_call", "call_id": call_id, "name": tool_name, "input": arguments},),
            },
        )
        binding: dict[str, JsonValue] = {ROOT_WORKSPACE_KEY: str(self._workspace), "operator_tool": tool_name}
        binding["workspace_identity"] = workspace_identity(self._workspace)
        with self._claim_thread() as ownership:
            turn_id, seq = self._store.transact(
                lambda conn: self._create_submission(conn, declaration, binding, ownership),
            )
            call = BoundCall(call_id, tool_name, arguments, declaration_seq=seq)
            return await self._execute(turn_id, (), ownership, initial_call=call)

    def _turn_tools(self, turn: Turn) -> Mapping[str, Tool]:
        operator = turn.binding.get("operator_tool")
        if operator is None:
            _ = self.adapter
            return self._tools
        if not isinstance(operator, str) or operator not in self._operator_tools:
            raise ValueError(f"operator operation {operator!r} is unavailable")
        return {operator: self._operator_tools[operator]}

    def resume_requires_reassembly(self, turn_id: str) -> bool:
        """Identify a persisted model Turn whose runtime differs from this client."""
        turn = self._execution_turn(turn_id)
        if turn.binding.get("operator_tool") is not None:
            return False
        requirements = completion_from_binding(turn.binding)
        requires_children = requirements is not None and requirements.integrate_write_children
        recorded_children = turn.binding.get("enable_subagents")
        return (
            (turn.binding.get("enable_delivery") is True) != self._delivery_enabled
            or turn.binding.get("tool_mode", "full") != self._tool_mode
            or (turn.binding.get("enable_memory") is True) != self._memory_enabled
            or requires_children and "integrate_child_workspace" not in self._tools
            or isinstance(recorded_children, bool) and recorded_children != ("spawn_subagent" in self._tools)
        )

    async def submit_owned(
        self, text: str, turn_id: str | None, ownership: ThreadExecutionLock,
        *, attachments: Sequence[AttachmentRef] = (),
    ) -> TurnResult:
        """Submit under the caller's claim, or adopt the turn atomically created by spawn."""
        _ = self.adapter
        ownership.check(self._workspace, self._thread_id)
        message = self._input_entry(text, attachments)
        if turn_id is None:
            binding = self.submission_binding(ownership)
            turn_id = self._store.transact(lambda conn: self.create_submission_tx(conn, message, binding, ownership))
        else:
            self._check_adoptable(turn_id)
            self._store.append_items(self._thread_id, turn_id, [message])
        if self._memory is not None:
            self._memory.kick()
        return await self._execute(turn_id, (), ownership)

    def _check_adoptable(self, turn_id: str) -> Turn:
        turn = self._execution_turn(turn_id)
        if turn.status != TurnStatus.RUNNING.value:
            raise ValueError(f"cannot adopt turn {turn_id!r} in status {turn.status!r}")
        return turn

    async def drive_owned(self, turn_id: str, ownership: ThreadExecutionLock) -> TurnResult:
        """Drive an admitted turn whose initial user input is already durable."""
        _ = self.adapter
        ownership.check(self._workspace, self._thread_id)
        turn = self._check_adoptable(turn_id)
        calls = (
            self._classify_and_prepare(turn_id, self._turn_tools(turn))
            if turn.binding.get("selected_skill") is not None or turn.binding.get("share_browser") else ()
        )
        return await self._execute(turn_id, calls, ownership)

    def check_root_thread_tx(self, conn: Connection) -> bool:
        """Validate the execution workspace and return whether this thread has a running turn."""
        workspace = str(self._workspace)
        db_path = self._store.db_path.resolve()
        legacy_workspace = standard_database_workspace(db_path)
        facts = read_thread_admission_tx(conn, self._thread_id, workspace)
        if facts.child_thread:
            raise ValueError(f"cannot submit a new root turn on child thread {self._thread_id!r}")
        if facts.missing_workspace and legacy_workspace is None:
            raise ValueError(f"legacy custom database {db_path} has no verified root workspace")
        if facts.different_workspace or (facts.missing_workspace and legacy_workspace != self._workspace):
            raise ValueError(f"thread {self._thread_id!r} has a conflicting execution workspace")
        return facts.running

    def submission_binding(self, ownership: ThreadExecutionLock) -> dict[str, JsonValue]:
        """Prepare root metadata under the claim, in the caller's adapter context."""
        ownership.check(self._workspace, self._thread_id)
        binding: dict[str, JsonValue] = {"model": self._model_id(), ROOT_WORKSPACE_KEY: str(self._workspace)}
        binding["workspace_identity"] = workspace_identity(self._workspace)
        if self._permissions.desktop_approval and self._permissions.mode == "bypass":
            binding["workbench_full_access"] = True
        if self._model_alias is not None:
            binding["model_alias"] = self._model_alias
        if self._reasoning_effort is not None:
            binding["reasoning_effort"] = self._reasoning_effort
        budget_payload = limits_payload(self._budget)
        if budget_payload:
            binding["budget"] = budget_payload
        if self._memory_enabled:
            binding["enable_memory"] = True
        if "code_execution" in self._tools and self._tools["code_execution"].program_versions:
            binding["enable_program"] = True
        binding["tool_mode"] = self._tool_mode
        binding["subagent_limits"] = dict(self._subagent_limits)
        binding["enable_subagents"] = "spawn_subagent" in self._tools
        if self._delivery_enabled:
            binding["enable_delivery"] = True
        if self._completion_policy is not None:
            binding[COMPLETION_POLICY_KEY] = self._completion_policy.model_dump(mode="python")
        return binding

    def create_submission_tx(
        self, conn: Connection, message: ItemEntry, binding: Mapping[str, JsonValue], ownership: ThreadExecutionLock,
    ) -> str:
        """Write the initial turn and its input inside the transaction owning admission."""
        return self._create_submission(conn, message, binding, ownership)[0]

    def _create_submission(
        self, conn: Connection, message: ItemEntry, binding: Mapping[str, JsonValue], ownership: ThreadExecutionLock,
    ) -> tuple[str, int]:
        ownership.check(self._workspace, self._thread_id)
        # Custom DB callers can use different lock directories. Compare the
        # canonical workspace in SQLite before either initial write is visible.
        if self.check_root_thread_tx(conn):
            raise ConversationBusy(f"thread {self._thread_id!r} already has a running turn")
        turn_id = uuid4().hex
        entries = [message]
        skill = message.payload.get("selected_skill")
        selected_tools: list[JsonValue] = []
        if message.kind == ItemKind.USER_MESSAGE and isinstance(skill, str):
            manifest = self.skills.get(skill)
            if manifest is None or manifest.disable_model_invocation or "invoke_skill" not in self._tools:
                raise ValueError(f"skill {skill!r} is unavailable for invocation")
            selected_tools.append(
                {"type": "tool_call", "call_id": uuid4().hex, "name": "invoke_skill", "input": {"name": skill}}
            )
            binding = {**binding, "selected_skill": skill}
        if message.kind == ItemKind.USER_MESSAGE and message.payload.get("share_browser") is True:
            if "browser_share" not in self._tools:
                raise ValueError("enable the browser plugin before sharing a tab")
            selected_tools.append({"type": "tool_call", "call_id": uuid4().hex, "name": "browser_share", "input": {}})
            binding = {**binding, "share_browser": True}
        if selected_tools:
            source = "selected_skill" if not binding.get("share_browser") else (
                "selected_skill_and_browser" if len(selected_tools) > 1 else "selected_browser"
            )
            entries.append(ItemEntry(
                ItemKind.OPERATOR_REQUEST, {"source": source, "tool_calls": tuple(selected_tools)},
            ))
        if entries[-1].kind == ItemKind.OPERATOR_REQUEST:
            registry = self._operator_tools if message.kind == ItemKind.OPERATOR_REQUEST else self._tools
            calls = entries[-1].payload["tool_calls"]
            assert isinstance(calls, tuple)
            versions: dict[str, JsonValue] = {}
            for block in calls:
                assert isinstance(block, Mapping) and isinstance(name := block["name"], str)
                tool = registry[name]
                versions[name] = snapshot(conn, registration(tool))
                if tool.config_snapshot is not None:
                    snapshot(conn, tool.config_snapshot)
            through = conn.execute(
                "SELECT coalesce(max(seq),0) FROM items WHERE thread_id=?", (self._thread_id,)
            ).fetchone()[0]
            request: dict[str, JsonValue] = {
                "through_seq": through + len(entries) - 1,
                "tool_versions": versions,
                "instruction_versions": {},
            }
            entries[-1] = ItemEntry(ItemKind.OPERATOR_REQUEST, {**entries[-1].payload, "request": request})
        entry, *_ = append_items_tx(conn, self._thread_id, turn_id, entries)
        create_turn_tx(conn, turn_id=turn_id, thread_id=self._thread_id, binding=binding)
        return turn_id, entry.seq

    # -- resume ---------------------------------------------------------------

    async def resume(
        self,
        turn_id: str,
        *,
        confirm: bool = False,
        approval: Mapping[str, Literal["allow", "deny"]] | None = None,
        reconcile: Mapping[str, Literal["ok", "failed"]] | None = None,
        resolutions: Mapping[str, str] | None = None,
        permission_updates: Sequence[PermissionUpdate] = (),
        extend: Mapping[str, int] | None = None,
    ) -> TurnResult:
        """续跑 interrupted/paused turn——审批决策以 item 为事实显式落库,
        授权建议经 ``permission_updates`` update 通道落地(两者不混写)。

        ``permission_updates`` 是审批流里人类**显式选择**的建议落地(例如 URL
        ask 的域级 NetworkRule):先纯代数预验(零写入),再逐条内存 apply、
        always 批尾单次落盘(T15;落盘失败整批回滚),产生的授权范围披露收集进
        TurnResult.notices 供 CLI 打印。审批本身仍是 once 决策——绝不因批准
        一次调用而自动放宽权限。

        ``extend``(阶段4 T3)是预算增量(Limits 维度名 → 非负 int):写一条
        ``budget_extension`` item 折叠进本 turn limits,然后走同一续跑路径。
        budget_exhausted 的 PAUSED 可只给 extend(无需 approval/reconcile);
        校验(维度名/非负 int)与 approval/reconcile 同纪律——全部在 transition
        之前,失败零写入零 transition(R-T3-3)。
        """
        # Resolve persisted identity before touching a lockfile. The owner re-reads
        # state afterwards so a competitor cannot use this pre-claim snapshot.
        turn = self._execution_turn(turn_id)
        operator = turn.binding.get("operator_tool")
        if isinstance(operator, str) and operator in self._operator_tools and turn.status == TurnStatus.RUNNING:
            sweep(self._store, self._bus, self._workspace)
        with self.claim_execution(turn_id) as ownership:
            return await self.resume_owned(
                turn_id, ownership, confirm=confirm, approval=approval, reconcile=reconcile, resolutions=resolutions,
                permission_updates=permission_updates, extend=extend,
            )

    async def resume_owned(
        self,
        turn_id: str,
        ownership: ThreadExecutionLock,
        *,
        confirm: bool = False,
        approval: Mapping[str, Literal["allow", "deny"]] | None = None,
        reconcile: Mapping[str, Literal["ok", "failed"]] | None = None,
        resolutions: Mapping[str, str] | None = None,
        permission_updates: Sequence[PermissionUpdate] = (),
        extend: Mapping[str, int] | None = None,
        approval_request_seq: int | None = None,
        approval_pause_seq: int | None = None,
        prepare_admission: Callable[[Connection, Turn], None] | None = None,
        refresh_admitted_permissions: Callable[[], None] | None = None,
    ) -> TurnResult:
        """Admit a resume under the caller's execution claim, then drive its Turn."""
        bare = not any((
            confirm, approval, reconcile, resolutions, permission_updates, extend,
            approval_request_seq, approval_pause_seq,
        ))
        if bare and self._approval_reviewer is not None and prepare_admission is None:
            ownership.check(self._workspace, self._thread_id)
            self._execution_turn(turn_id)
            if self._review_candidate(turn_id) is not None:
                return await self._continue_reviews(self.result(turn_id), ownership)
        with ExitStack() as claims:
            if resolutions:
                if confirm or reconcile or approval or extend or permission_updates or approval_request_seq is not None:
                    raise ValueError("resolve pending operations separately at a current pause")
                write_lock = claims.enter_context(WorkspaceWriteLock(self._workspace))
                if not write_lock.try_acquire():
                    raise ConversationBusy("workspace is busy, refresh pending actions")
            calls, notices = self._prepare_resume_owned(
                turn_id, ownership, confirm=confirm, approval=approval, reconcile=reconcile, resolutions=resolutions,
                write_fd=write_lock.fd if resolutions else None,
                permission_updates=permission_updates, extend=extend, approval_request_seq=approval_request_seq,
                approval_pause_seq=approval_pause_seq, prepare_admission=prepare_admission,
                refresh_admitted_permissions=refresh_admitted_permissions,
            )
        result = await self._execute(turn_id, calls, ownership)
        return replace(result, notices=notices) if notices else result

    def _prepare_resume_owned(
        self,
        turn_id: str,
        ownership: ThreadExecutionLock,
        *,
        write_fd: int | None = None,
        confirm: bool = False,
        approval: Mapping[str, Literal["allow", "deny"]] | None = None,
        reconcile: Mapping[str, Literal["ok", "failed"]] | None = None,
        resolutions: Mapping[str, str] | None = None,
        permission_updates: Sequence[PermissionUpdate] = (),
        extend: Mapping[str, int] | None = None,
        approval_request_seq: int | None = None,
        approval_pause_seq: int | None = None,
        prepare_admission: Callable[[Connection, Turn], None] | None = None,
        refresh_admitted_permissions: Callable[[], None] | None = None,
    ) -> tuple[Sequence[BoundCall], tuple[PermissionNotice, ...]]:
        """Resume using a claim. A durable approval requires both observed cursor values.

        Host admission runs inside the transition, using the locked host permission scope.
        Permission updates are reserved for the direct resume path.
        """
        ownership.check(self._workspace, self._thread_id)
        turn = self._execution_turn(turn_id)
        # An intact manifest with damaged primary records cannot justify
        # replaying writes or consuming a pending approval.
        self._context_window = ContextWindow(self._thread_id)
        self._store.snapshot(lambda conn: self._context_window.advance(conn, turn_id))
        tools = self._turn_tools(turn)
        status = TurnStatus(turn.status)
        source = self._store.snapshot(
            lambda conn: turn_source_tx(conn, turn.binding, str(self._workspace), self._thread_id)
        )
        durable = approval_request_seq is not None or approval_pause_seq is not None
        if durable and (
            type(approval_request_seq) is not int or type(approval_pause_seq) is not int
            or approval or reconcile or resolutions or extend or permission_updates
        ):
            raise ValueError("durable approval resume requires only request and pause sequences")
        retry_completion = False
        retry_mode = False
        retry_policy = False
        if status is TurnStatus.INTERRUPTED:
            if not confirm:
                raise ResumeNotConfirmed(
                    f"turn {turn_id!r} is interrupted; resume requires confirm=True (design §5.2)"
                )
            if approval or durable:
                raise ValueError("approval requires a current approval pause")
        elif status is TurnStatus.PAUSED:
            if not approval and not reconcile and not resolutions and not extend and not durable:
                reason = self._store.snapshot(lambda conn: last_status_reason_tx(conn, turn))
                retry_completion = reason in COMPLETION_RETRY_REASONS
                if reason == "approval_required":
                    pause = self._store.snapshot(lambda conn: current_pause(read_approval_pause_tx(conn, turn_id)))
                    self._refresh_permissions(preserve_ceilings=True)
                    retry_mode = pause is not None and any(self._approval_mode_changed(item) for item in pause[1])
                    retry_policy = pause is not None and any(
                        item.payload.get("policy_revision") != self._permissions.policy.revision for item in pause[1]
                    )
                if not (retry_completion or retry_mode or retry_policy or reason == BUDGET_CONTENTION_REASON):
                    raise ValueError("paused turn needs approval or reconcile (or extend to add budget)")
        elif status is TurnStatus.RUNNING:
            raise ValueError(f"turn {turn_id!r} is still running; not resumable")
        else:
            raise ValueError(f"turn {turn_id!r} is {status.value}; terminal turns are not resumable")

        if (prepare_admission is None) != (refresh_admitted_permissions is None):
            raise ValueError("host resume requires admission and a post-commit permission refresh")
        if prepare_admission is not None and permission_updates:
            raise ValueError("host resume cannot apply permission updates")
        reconcile_entries = self._reconcile_entries(turn_id, reconcile) if reconcile else []
        restore: tuple[str, ItemEntry] | None = None
        if resolutions:
            observed = self._store.read_turn_items(turn_id)
            reconcile_entries = resolve_entries(
                pending_resolutions(observed, pending_stop_hooks(observed), self._workspace, self._store.db_path),
                resolutions,
            )
            if "restore_original" in resolutions.values():
                if len(resolutions) != 1 or write_fd is None:
                    raise ValueError("restore one original file at a time")
                if self._reconcile_workspace_writers and not self._reconcile_workspace_writers(write_fd):
                    raise ConversationBusy("workspace has an active writer")
                receipt, = reconcile_entries
                dispatch_id = str(receipt.payload["dispatch_id"])
                restore = dispatch_id, receipt
                reconcile_entries = [
                    ItemEntry(
                        ItemKind.WRITE_RESTORE,
                        {
                            "dispatch_id": dispatch_id,
                            "resolution_id": next(iter(resolutions)),
                        },
                    )
                ]
        if extend:
            validate_budget_extension(turn_id, extend)
        extend_entry = self._budget_extension_entry(extend) if extend else None

        if prepare_admission is None:
            self._refresh_permissions()
        # Preview the explicitly selected grant batch, without applying it or touching disk.
        before_revision = self._permissions.policy.revision
        effective_revision = self._validate_permission_updates(permission_updates).policy.revision
        def approval_snapshot(conn: Connection) -> tuple[list[Item], int]:
            items = read_approval_pause_tx(conn, turn_id)
            pause = current_pause(items)
            if pause is not None:
                ready = {work.request_seq for work in ready_approvals(turn, items)}
                for request in pause[1]:
                    if request.seq in ready or str(request.payload.get("call_id")) in (approval or {}):
                        validate_request_tx(conn, request)
            return items, turn_tail_seq_tx(conn, turn_id)

        items, approval_tail = self._store.snapshot(approval_snapshot) if status is TurnStatus.PAUSED else ([], 0)

        def prepare(conn: Connection, current: Turn) -> None:
            if resolutions and observed[-1].seq != turn_tail_seq_tx(conn, turn_id):
                raise ValueError("stale resolution, refresh the pending actions")
            if source is not None:
                check_source_revision_tx(conn, source.registration.source.source_id, source.workspace, source.revision)
            if current.status != status:
                raise ValueError(f"turn {turn_id!r} changed status before resume")
            if prepare_admission is not None:
                prepare_admission(conn, current)
            if status is TurnStatus.PAUSED:
                self._check_approval_snapshot(conn, turn_id, approval_tail)
                self._prepare_approval_resume(
                    conn, current, items, approval or {}, before_revision, effective_revision,
                    approval_request_seq, approval_pause_seq,
                )
            entries = [*reconcile_entries]
            if extend_entry is not None:
                entries.append(extend_entry)
            if entries:
                append_items_tx(conn, self._thread_id, turn_id, entries)

        reason = (
            "resume_confirmed" if status is TurnStatus.INTERRUPTED else
            "reconciled" if reconcile or resolutions else
            "approval_decided" if approval or durable else
            "approval_mode_changed" if retry_mode else
            "approval_policy_changed" if retry_policy else
            "completion_recheck" if retry_completion else "budget_extended"
        )
        transition(self._store, self._bus, turn_id, TurnStatus.RUNNING, reason=reason, prepare=prepare)
        try:
            if refresh_admitted_permissions is not None:
                refresh_admitted_permissions()

            # A decision for an explicit grant batch is bound to its resulting revision.
            # If applying the batch fails, no action is dispatched and no success notice is written.
            notices = self._apply_permission_updates(permission_updates)
            notices = tuple(
                replace(notice, event_id=uuid4().hex) for notice in notices
            )
            if notices:
                self._store.append_items(self._thread_id, turn_id, [
                    ItemEntry(kind=ItemKind.PERMISSION_NOTICE, payload={
                        "kind": notice.kind, "text": notice.text, "event_id": notice.event_id,
                    })
                    for notice in notices
                ])
            if restore is not None and write_fd is not None:
                dispatch_id, receipt = restore
                limits = self._permissions.ceilings
                if source is not None:
                    limits = (*limits, source.registration.ceiling)
                restore_original(
                    observed, dispatch_id, tools, self._workspace,
                    replace(self._permissions, ceilings=limits), write_fd,
                )
                self._store.append_items(self._thread_id, turn_id, [receipt])
            return self._classify_and_prepare(turn_id, tools, interrupted=status is TurnStatus.INTERRUPTED), notices
        except Exception as exc:
            mark_interrupted(self._store, self._bus, turn_id, f"resume_setup_error:{type(exc).__name__}")
            raise

    def _prepare_approval_resume(
        self,
        conn: Connection,
        turn: Turn,
        items: Sequence[Item],
        approval: Mapping[str, str],
        before_revision: str,
        effective_revision: str,
        expected_request: int | None,
        expected_pause: int | None,
    ) -> None:
        pause = current_pause(items)
        if pause is None:
            if approval or expected_request is not None:
                raise ValueError("turn is not at an approval pause")
            return
        pause_seq, requests = pause
        ready = {work.request_seq for work in ready_approvals(turn, items)}
        if expected_request is not None and (expected_pause != pause_seq or expected_request not in ready):
            raise ValueError("stale approval work: request does not belong to the current pause")

        selected: dict[int, str] = {}
        for call_id, verdict in approval.items():
            matches = [item for item in requests if item.payload.get("call_id") == call_id]
            if len(matches) != 1:
                raise ValueError(f"no approval_request for unique call {call_id!r} in turn {turn.turn_id!r}")
            if verdict not in ("allow", "deny"):
                raise ValueError(f"approval verdict must be allow/deny, got {verdict!r}")
            selected[matches[0].seq] = verdict

        if ready or selected:
            location = resolve_execution_location_tx(conn, turn, self._store.db_path)
            if location.workspace != self._workspace:
                raise ValueError("approval work has a different execution workspace")
        for request in requests:
            requested_verdict = selected.get(request.seq)
            mode_changed = self._approval_mode_changed(request)
            stale = mode_changed or request.payload.get("policy_revision") != before_revision
            if requested_verdict is None and request.seq not in ready and not stale:
                continue
            existing = decision_for_request(items, request.seq)
            if existing is not None:
                window = cast("int", request.payload["declaration_seq"])
                if (
                    not matches_window(existing, str(request.payload["call_id"]), window)
                    or existing.payload.get("input_hash") != request.payload["input_hash"]
                    or existing.payload.get("pause_seq") != pause_seq
                ):
                    raise ValueError("approval decision does not match its request")
                stale = stale or existing.payload.get("policy_revision") != effective_revision
            if stale and effective_revision != before_revision:
                raise ValueError("permission updates require a current approval revision")
            decision_seq = existing.seq if existing is not None else None
            if requested_verdict is not None and (existing is not None or not stale):
                decision_seq = record_decision(
                    conn, turn, request, pause_seq, requested_verdict, effective_revision, existing,
                )
            mode_recheck = (
                mode_changed and existing is None and requested_verdict is None
                and request.payload.get("policy_revision") == before_revision
                and request.payload.get(APPROVAL_MODE_KEY) in ("ask", "on-request")
                and self._permissions.mode in ("ask", "on-request")
            )
            outcome: Literal["mode_recheck", "stale_revision", "accepted"] = (
                "mode_recheck" if mode_recheck else "stale_revision" if stale else "accepted"
            )
            consume_decision(conn, turn, request, pause_seq, decision_seq, outcome=outcome)

    @staticmethod
    def _budget_extension_entry(extend: Mapping[str, int]) -> ItemEntry:
        return ItemEntry(kind=ItemKind.BUDGET_EXTENSION, payload={EXTENSION_KEYS[0]: dict(extend)})

    def _reconcile_entries(
        self, turn_id: str, reconcile: Mapping[str, Literal["ok", "failed"]],
    ) -> list[ItemEntry]:
        items = self._store.read_turn_items(turn_id)
        conditional = {i.item_id for i in items if i.kind == ItemKind.TOOL_DISPATCH and "recovery" in i.payload}
        targets: dict[str, list[tuple[int, str, str | None, int]]] = {}
        for call_id, results in _unknown_results(items).items():
            for window_seq, item in results:
                name = item.payload.get("name")
                if isinstance(name, str):
                    dispatch_id = item.payload.get("dispatch_id")
                    targets.setdefault(call_id, []).append(
                        (
                            window_seq,
                            name,
                            dispatch_id if isinstance(dispatch_id, str) else None,
                            item.seq,
                        )
                    )
        entries: list[ItemEntry] = []
        stop_hooks = pending_stop_hooks(items)
        for call_id, outcome in reconcile.items():
            if outcome not in _RECONCILE_OUTCOMES:
                raise ValueError(f"reconcile outcome must be ok/failed, got {outcome!r}")
            matches = targets.get(call_id, [])
            if (hook := stop_hooks.get(call_id)) is not None:
                if matches:
                    raise ValueError(f"reconcile target {call_id!r} is ambiguous in turn {turn_id!r}")
                entries.append(ItemEntry(ItemKind.HOOK_INVOCATION, {
                    "invocation_id": call_id, "hook": hook, "event": "Stop", "phase": "settled",
                    "status": "allowed" if outcome == "ok" else "blocked", "source": "operator",
                    "feedback": f"reconciled by user: {outcome}",
                }))
                continue
            if not matches:
                raise ValueError(f"reconcile target {call_id!r} not found in turn {turn_id!r} unresolved windows")
            if len(matches) != 1:
                raise ValueError(f"reconcile target {call_id!r} is ambiguous in turn {turn_id!r}")
            window_seq, tool_name, dispatch_item_id, resolves_seq = matches[0]
            if dispatch_item_id in conditional:
                raise ValueError("conditional write requires its exact resolution ID")
            status = ResultStatus.OK if outcome == "ok" else ResultStatus.ERROR
            text = f"reconciled by user: {outcome}"
            entries.append(
                text_result_entry(
                    call_id,
                    tool_name,
                    status,
                    text,
                    {"reconciled": True},
                    declaration_seq=window_seq,
                    dispatch_item_id=dispatch_item_id,
                    resolves_seq=resolves_seq,
                )
            )
        return entries

    def _classify_and_prepare(
        self, turn_id: str, tools: Mapping[str, Tool], *, interrupted: bool = False
    ) -> list[BoundCall]:
        """Reclaim durable receipts and queue eligible calls under their original declaration."""
        items = self._store.read_turn_items(turn_id)
        resume_calls: list[BoundCall] = []
        entries: list[ItemEntry] = []
        dispatches = {item.item_id: item for item in items if item.kind == ItemKind.TOOL_DISPATCH}
        started = {
            value
            for item in items
            if item.kind == ItemKind.WRITE_STARTED and isinstance(value := item.payload.get("dispatch_id"), str)
        }
        declarations = {
            item.seq: item for item in items if item.kind in (ItemKind.MODEL_RESPONSE, ItemKind.OPERATOR_REQUEST)
        }
        program_windows = {i.seq for i in items if i.kind == ItemKind.PROGRAM_REQUEST}
        for pending in unclosed_windows(items, tools):
            call = pending.call
            if pending.declaration_seq in program_windows:
                status, text = settlement_outcome(pending.started, text_for="interrupted")
                entries.append(
                    text_result_entry(
                        call.call_id,
                        call.name,
                        status,
                        text,
                        {},
                        declaration_seq=pending.declaration_seq,
                        dispatch_item_id=pending.dispatch_item_id,
                    )
                )
                continue
            declaration = declarations.get(pending.declaration_seq)
            raw_basis = declaration.payload.get("request") if declaration else None
            basis = raw_basis if isinstance(raw_basis, Mapping) else None
            if declaration and isinstance(context := declaration.payload.get("context"), Mapping) and basis:
                basis = {**context, **basis}
            tool = tools.get(call.name)
            if declaration and call.name == DISCOVER:
                mode = str(self._execution_turn(turn_id).binding.get("tool_mode", "full"))
                step = restore_step_tools(tools, self._permissions, mode, basis)
                tool = step.tools_by_name.get(call.name)
            if declaration and (basis is None or tool is None or not matches_published_revision(basis, tool)):
                status, _ = settlement_outcome(pending.started, text_for="interrupted")
                entries.append(text_result_entry(
                    call.call_id, call.name, status, "Tool definition changed. Check the current catalog.",
                    {"reason": "request_changed"}, declaration_seq=pending.declaration_seq,
                    dispatch_item_id=pending.dispatch_item_id,
                ))
                continue
            if pending.dispatch_item_id and tool is not None and tool.recover_result is not None:
                recovered = tool.recover_result(pending.dispatch_item_id)
                if recovered is not None:
                    entries.append(
                        tool_result_entry(
                            Receipt.bind(call, recovered),
                            declaration_seq=pending.declaration_seq,
                            dispatch_item_id=pending.dispatch_item_id,
                        )
                    )
                    continue
            dispatch = dispatches.get(pending.dispatch_item_id or "")
            intent = dispatch.payload.get("recovery") if dispatch else None
            # Only a versioned dispatch can prove the runner has not started.
            if (
                dispatch is not None and dispatch.item_id not in started
                and tool is not None and tool.prepare_write is not None
                and isinstance(intent, Mapping) and intent.get("kind") == "conditional_file"
                and type(intent.get("v")) is int and intent["v"] == 1
            ):
                resume_calls.append(
                    BoundCall(
                        call.call_id,
                        call.name,
                        call.input,
                        pending.declaration_seq,
                        retry_of=dispatch,
                        request=basis,
                    )
                )
            elif not pending.started and not interrupted:
                resume_calls.append(
                    BoundCall(
                        call.call_id,
                        call.name,
                        call.input,
                        pending.declaration_seq,
                        request=basis,
                    )
                )
            else:
                status, text = settlement_outcome(pending.started, text_for="interrupted")
                entries.append(text_result_entry(
                    call.call_id, call.name, status, text, {}, declaration_seq=pending.declaration_seq,
                    dispatch_item_id=pending.dispatch_item_id,
                ))
        if entries:
            self._store.append_items(self._thread_id, turn_id, entries)
        return resume_calls

    # -- steering(§5.8:append-only,不取执行锁)-----------------------------

    def steer(self, text: str, *, expected_turn_id: str | None = None) -> None:
        """Append input for the expected current turn or use the legacy thread-wide input."""
        if expected_turn_id is None:
            self._store.append_items(
                self._thread_id, None, [ItemEntry(kind=ItemKind.STEERING, payload={"text": text})]
            )
            return
        self._store.transact(lambda conn: self.steer_tx(conn, text, expected_turn_id=expected_turn_id))

    def steer_tx(
        self, conn: Connection, text: str, *, expected_turn_id: str, channel_input_id: str | None = None,
    ) -> None:
        """Append exact-turn input in an existing control transaction."""
        current = (
            latest_turn_tx(conn, self._thread_id, status=TurnStatus.RUNNING)
            or latest_turn_tx(conn, self._thread_id)
        )
        if (
            current is None or current.turn_id != expected_turn_id
            or current.status not in (TurnStatus.RUNNING, TurnStatus.PAUSED)
        ):
            raise ValueError(f"stale expected turn {expected_turn_id!r}: turn is no longer active")
        payload: dict[str, JsonValue] = {"text": text}
        if channel_input_id is None:
            resolve_execution_location_tx(conn, current, self._store.db_path)
        else:
            self.check_root_thread_tx(conn)
            payload[CHANNEL_INPUT_KEY] = channel_input_id
        append_items_tx(conn, self._thread_id, current.turn_id, [ItemEntry(ItemKind.STEERING, payload)])

    def _control_turn(self, conn: Connection, turn_id: str) -> Turn:
        turn = get_turn_tx(conn, turn_id)
        if turn is None:
            raise ValueError(f"unknown turn_id: {turn_id!r}")
        if turn.thread_id != self._thread_id:
            raise ValueError(
                f"turn {turn_id!r} belongs to thread {turn.thread_id!r}, not this session's "
                f"thread {self._thread_id!r} (different thread)"
            )
        return turn

    def record_approval(
        self, turn_id: str, request_seq: int, verdict: Literal["allow", "deny"],
    ) -> int:
        """Persist a decision for the exact request. Return the decision's thread sequence."""
        if type(request_seq) is not int or request_seq < 1:
            raise ValueError("approval request sequence must be a positive integer")

        if verdict not in ("allow", "deny"):
            raise ValueError(f"approval verdict must be allow/deny, got {verdict!r}")
        def read_request(conn: Connection) -> tuple[int, ExecutionLocation, Item | None, Item | None, int]:
            turn = self._control_turn(conn, turn_id)
            location = resolve_execution_location_tx(conn, turn, self._store.db_path)
            tail = turn_tail_seq_tx(conn, turn_id)
            existing = first_approval_decision_tx(conn, turn_id, request_seq)
            if existing is not None:
                return tail, location, existing, None, 0
            pause = current_pause(read_approval_pause_tx(conn, turn_id))
            if turn.status != TurnStatus.PAUSED or pause is None:
                raise ValueError("turn is not at an approval pause")
            pause_seq, requests = pause
            request = next((item for item in requests if item.seq == request_seq), None)
            if request is None:
                raise ValueError(f"stale approval request {request_seq}: request is outside the current pause")
            validate_request_tx(conn, request)
            return tail, location, None, request, pause_seq

        for attempt in range(4):
            tail, location, existing, request, pause_seq = self._store.snapshot(read_request)
            revision = self._approval_policy(location.workspace).revision if request is not None else ""
            try:
                return self._store.transact(partial(
                    self._commit_approval, turn_id=turn_id, tail=tail, existing=existing,
                    request=request, pause_seq=pause_seq, verdict=verdict,
                    location=location, revision=revision,
                ))
            except ApprovalSnapshotChangedError:
                if attempt == 3:
                    raise
        raise AssertionError("unreachable approval retry")

    def _commit_approval(
        self, conn: Connection, turn_id: str, tail: int, existing: Item | None,
        request: Item | None, pause_seq: int, verdict: str, location: ExecutionLocation, revision: str,
    ) -> int:
        turn = self._control_turn(conn, turn_id)
        self._check_approval_snapshot(conn, turn_id, tail)
        if resolve_execution_location_tx(conn, turn, self._store.db_path) != location:
            raise ApprovalSnapshotChangedError("approval execution identity changed while preparing the write")
        if existing is not None:
            if existing.payload.get("decision") != verdict:
                raise ValueError(
                    f"approval conflict: request {existing.payload['request_seq']} already has a different verdict"
                )
            return existing.seq
        assert request is not None
        if turn.status != TurnStatus.PAUSED:
            raise ApprovalSnapshotChangedError("turn is no longer paused")
        if request.payload.get("policy_revision") != revision:
            raise ValueError(f"stale approval request {request.seq}: policy revision changed")
        return record_decision(conn, turn, request, pause_seq, verdict, revision, existing)

    @staticmethod
    def _check_approval_snapshot(conn: Connection, turn_id: str, tail: int) -> None:
        if turn_tail_seq_tx(conn, turn_id) != tail:
            raise ApprovalSnapshotChangedError("approval facts changed while preparing the write")

    def ready_approvals(self) -> tuple[ReadyApproval, ...]:
        """Discover recorded decisions for this thread's current pauses after any restart."""
        return self._store.snapshot(lambda conn: tuple(
            work
            for turn in list_turns_tx(conn, thread_id=self._thread_id, status=TurnStatus.PAUSED)
            for work in ready_approvals(turn, read_approval_pause_tx(conn, turn.turn_id))
        ))

    # -- cancel(T4:append-only,不取执行锁;收敛归执行者)-------------------

    def request_cancel(self, turn_id: str) -> str:
        """Request cancellation and settle idle Turns under the execution lock."""
        return cancel_turn(
            self._store, self._bus, self._workspace, self._thread_id, turn_id, parent_turn_id=None,
            task=self._active_task if self._active_turn_id == turn_id else None,
        )

    # -- 查询 ------------------------------------------------------------------

    def recover_interrupted(self) -> list[str]:
        """Mark dead executions using the same thread claims as SDK open."""
        return sweep(self._store, self._bus, self._workspace)

    def status_seq(self, turn_id: str) -> int | None:
        """Read the durable epoch of the current status in one snapshot."""
        def read(conn: Connection) -> int | None:
            return last_status_seq_tx(conn, self._control_turn(conn, turn_id))

        return self._store.snapshot(read)

    def model_response_count(self, turn_id: str) -> int:
        """Return scripted dispatch progress from committed model responses."""
        def read(conn: Connection) -> int:
            self._control_turn(conn, turn_id)
            row = conn.execute(
                "SELECT COUNT(*) FROM items WHERE turn_id = ? AND kind = ?", (turn_id, ItemKind.MODEL_RESPONSE),
            ).fetchone()
            return int(row[0])

        return self._store.snapshot(read)

    def status(self, turn_id: str) -> Turn:
        turn = get_turn(self._store, turn_id)
        if turn is None:
            raise ValueError(f"unknown turn_id: {turn_id!r}")
        return turn

    def result(self, turn_id: str, *, compare_workspace: bool = False) -> TurnResult:
        """重建历史结论。显式请求时另行比较当前文件，避免订阅轮询反复扫描工作区。"""
        turn, items, children, receipts = self._store.snapshot(lambda conn: read_result_tx(conn, turn_id))
        result = project_result(
            turn, items, self._workspace, self._store.db_path, policy_revision=self._permissions.policy.revision,
            approval_mode_changed=self._approval_mode_changed,
            children=children, receipts=receipts,
        )
        if (compare_workspace and result.verification == "passed" and result.verification_proof_ids
                and self._checkpoints is not None
                and turn.thread_id == self._thread_id):
            try:
                if resolve_execution_location(self._store, turn).workspace == self._workspace:
                    proof_id = result.verification_proof_ids[0]
                    if not any(item.item_id == proof_id for item in items):
                        items = self._store.snapshot(lambda conn: read_receipt_turn_tx(conn, turn.thread_id, proof_id))
                        receipts = ()
                    return compare_verified_workspace(result, receipts or tuple(dispatch_results(items)),
                                                      self._checkpoints)
            except (CheckpointError, OSError, ValueError):
                # A missing historical snapshot cannot invalidate the recorded verdict.
                return result
        return result

    # -- 只读日志/turn 面(RULING R14:CLI 的 log/verify/status 经 sdk 触达)------

    def messages(self) -> list[dict[str, object]]:
        """Public conversation blocks, excluding private runtime facts and program calls."""
        return [message.to_dict() for message in to_messages(self.items())]

    def items(self, *, after_seq: int = 0, limit: int | None = None) -> list[Item]:
        """Replay thread items after a durable cursor in ascending order."""
        return self._store.read_items(self._thread_id, after_seq=after_seq, limit=limit)

    def recent_items(self, *, limit: int, before_seq: int | None = None) -> list[Item]:
        """Read a bounded history page in display order."""
        if limit < 1 or before_seq is not None and before_seq < 1:
            raise ValueError("history requires a positive limit and cursor")
        return self._store.snapshot(lambda conn: list(reversed(read_thread_items_tx(
            conn, self._thread_id, before_seq=before_seq, limit=limit, newest_first=True,
        ))))

    def turn_history(self, turn_id: str, *, before_seq: int, limit: int) -> list[Item]:
        """Read a Turn's opening item and a bounded recent prefix before the replay page."""
        if limit < 1 or before_seq < 1:
            raise ValueError("turn history requires a positive limit and cursor")

        def read(conn: Connection) -> list[Item]:
            self._control_turn(conn, turn_id)
            opening = read_thread_items_tx(conn, self._thread_id, turn_id=turn_id, before_seq=before_seq, limit=1)
            tail = read_thread_items_tx(
                conn, self._thread_id, turn_id=turn_id, before_seq=before_seq, newest_first=True, limit=limit,
            )
            if opening and tail and opening[0].seq < tail[-1].seq:
                tail.append(opening[0])
            return list(reversed(tail))

        return self._store.snapshot(read)

    def read_items_after(self, thread_id: str, seq: int) -> list[Item]:
        """Replay durable thread items in ascending sequence, exclusive of the cursor."""
        return self._store.read_items(thread_id, after_seq=seq)

    def turns(self) -> list[Turn]:
        """本 thread 的 turn 快照列表(创建序);纯读。"""
        return list_turns(self._store, thread_id=self._thread_id)

    def recent_turns(self, *, limit: int, status: str | None = None) -> list[Turn]:
        """Read a bounded page of the most recently created Turns."""
        if limit < 1:
            raise ValueError("Turn history requires a positive limit")
        return self._store.snapshot(lambda conn: list_turns_tx(
            conn, thread_id=self._thread_id, status=status, latest_limit=limit,
        ))

    def unsubscribe(self, sub: Subscription) -> None:
        self._bus.unsubscribe(sub)

    def checkpoints(self) -> tuple[WorkspaceCheckpoint, ...]:
        """List durable checkpoint receipts belonging to this thread."""
        return tuple(
            checkpoint
            for item in self.items()
            if item.kind in (ItemKind.TOOL_DISPATCH, ItemKind.REWIND_INTENT)
            if (checkpoint := read_checkpoint(item.payload.get("checkpoint"))) is not None
        )

    def review_checkpoint(self, turn_id: str) -> WorkspaceCheckpoint | None:
        """Return the immutable review snapshot recorded for a model Turn in this thread."""
        for item in reversed(self._store.read_turn_items(turn_id)):
            if item.thread_id == self._thread_id and item.kind == ItemKind.TURN_REVIEW:
                return read_checkpoint(item.payload.get("checkpoint"))
        return None

    def review_turn(self, turn_id: str) -> tuple[WorkspaceCheckpoint | None, list[TurnReviewFile], bool]:
        """Pin the reviewed workspace and return only edits backed by this Turn's file receipts."""
        turn = self.status(turn_id)
        if (
            turn.thread_id != self._thread_id or turn.binding.get("operator_tool") is not None
            or resolve_execution_location(self._store, turn).workspace != self._workspace
            or turn.status not in (TurnStatus.COMPLETED, TurnStatus.FAILED, TurnStatus.CANCELLED)
        ):
            raise CheckpointError("review requires a settled model Turn in this workspace and thread")
        checkpoints = self._checkpoints
        if checkpoints is None:
            raise CheckpointError("checkpoint storage is unavailable")
        items = self._store.read_turn_items(turn_id)
        edits = {path: edit for path, edit in attributed_file_edits(items, self._workspace).items()
                 if edit[1] != edit[2]}
        possible_other_edits = review_coverage(items) != "exact"
        if not edits:
            return None, [], possible_other_edits
        if len(edits) > 80:
            raise CheckpointError("turn review supports up to 80 changed files")

        def inspect(checkpoint: WorkspaceCheckpoint) -> list[TurnReviewFile]:
            baselines: dict[str, dict[str, FileImage | None]] = {}
            for path, (dispatch, before, _) in edits.items():
                baseline = read_checkpoint(dispatch.payload.get("checkpoint"))
                if baseline is None:
                    raise CheckpointError(f"the original contents were not recorded for {path!r}")
                baselines.setdefault(baseline.checkpoint_id, {})[path] = before
            before_contents = {
                path: content for version, files in baselines.items()
                for path, content in checkpoints.file_contents(version, files, max_bytes=64_000).items()
            }
            after_contents = checkpoints.file_contents(
                checkpoint.checkpoint_id, {path: after for path, (_, _, after) in edits.items()}, max_bytes=64_000,
            )
            return [
                TurnReviewFile(
                    path, before_contents[path], after_contents[path],
                    before[1] if before else None, after[1] if after else None,
                )
                for path, (_, before, after) in sorted(edits.items())
            ]

        saved = self.review_checkpoint(turn_id)
        if saved is not None:
            return saved, inspect(saved), possible_other_edits
        with WorkspaceWriteLock(self._workspace) as ownership:
            if not ownership.try_acquire():
                raise CheckpointError("workspace writers must settle before review")
            if self._reconcile_workspace_writers is not None and not self._reconcile_workspace_writers(ownership.fd):
                raise CheckpointError("workspace writers must settle before review")
            saved = self.review_checkpoint(turn_id)
            if saved is None:
                saved = checkpoints.snapshot(ownership.fd, trigger="turn_review", origin_id=turn_id)
                files = inspect(saved)
                self._store.append_items(self._thread_id, turn_id, [
                    ItemEntry(ItemKind.TURN_REVIEW, {"checkpoint": checkpoint_payload(saved)}),
                ])
                return saved, files, possible_other_edits
        return saved, inspect(saved), possible_other_edits

    async def checkpoint_preview(self, checkpoint_id: str) -> CheckpointPreview:
        """Preview file changes against a checkpoint in this thread."""
        if not any(checkpoint.checkpoint_id == checkpoint_id for checkpoint in self.checkpoints()):
            raise CheckpointError("checkpoint does not belong to this thread")
        if self._checkpoints is None:
            raise CheckpointError("checkpoint storage is unavailable")
        preview = await asyncio.to_thread(self._checkpoints.preview, checkpoint_id)
        if REWIND_TOOL in self._operator_tools:
            self._store.append_items(self._thread_id, None, [preview_entry(self._workspace, preview)])
        return preview

    async def rewind(self, checkpoint_id: str, *, expected_preview_id: str) -> TurnResult:
        """Request an approved rewind using a preview previously saved by this thread."""
        return await self.run_operation(REWIND_TOOL, {
            "checkpoint_id": checkpoint_id, "preview_id": expected_preview_id,
        })

    async def commit_preview(self, source_turn_id: str, branch_name: str, message: str) -> DeliveryPreview:
        """Build and record a Git preview from this thread's attributed file changes."""
        if PREVIEW_CHANGES_TOOL not in self._operator_tools:
            raise DeliveryUnavailableError("local delivery is unavailable in this session")
        result = await self.run_operation(PREVIEW_CHANGES_TOOL, {
            "source_turn_id": source_turn_id, "branch_name": branch_name, "message": message,
        })
        if result.status != TurnStatus.COMPLETED:
            detail = result.output or result.reason or result.status.value
            raise DeliveryConflictError(f"delivery preview turn {result.turn_id}: {detail}")
        receipt = operator_tool_result(self._store.read_turn_items(result.turn_id), PREVIEW_CHANGES_TOOL)
        preview = read_delivery_preview(receipt.payload.get("evidence")) if receipt is not None else None
        if preview is None:
            raise DeliveryUnavailableError("committed preview evidence is unavailable")
        return preview

    async def commit(self, message: str, branch_name: str, *, expected_preview_id: str) -> TurnResult:
        """Request an explicitly approved commit of the recorded preview."""
        return await self.run_operation(COMMIT_CHANGES_TOOL, {
            "message": message, "branch_name": branch_name, "preview_id": expected_preview_id,
        })

    async def inspect_workspace_bundle(self, bundle_id: str, *, paths: Sequence[str] | None = None) -> TurnResult:
        """Preview a recorded bundle, optionally narrowing its path selection."""
        arguments: dict[str, JsonValue] = {"bundle_id": bundle_id}
        if paths is not None:
            arguments["paths"] = tuple(paths)
        return await self.run_operation(INSPECT_BUNDLE_TOOL, arguments)

    async def apply_workspace_bundle(self, bundle_id: str) -> TurnResult:
        """Request approval to apply an inspected bundle to the live workspace."""
        return await self.run_operation(APPLY_BUNDLE_TOOL, {"bundle_id": bundle_id})

    async def verify_changes(
        self, check: str, *, preview_id: str | None = None, checkpoint_id: str | None = None,
        bundle_id: str | None = None, current: bool = False, source_turn_id: str | None = None,
    ) -> TurnResult:
        """Run a configured check against one local version, including a fresh workspace snapshot."""
        version: dict[str, JsonValue] = {
            key: value for key, value in (
                ("preview_id", preview_id), ("checkpoint_id", checkpoint_id), ("bundle_id", bundle_id),
            ) if value is not None
        }
        if current:
            version["current"] = True
        if len(version) != 1:
            raise ValueError("select one current snapshot, delivery preview, checkpoint, or bundle")
        if source_turn_id is not None:
            if not current:
                raise ValueError("a verification source Turn requires current=True")
            version["source_turn_id"] = source_turn_id
        return await self.run_operation(VERIFY_CHANGES_TOOL, {"check": check, **version})

    async def publication_preview(
        self, request: PublicationRequest, *, branch: str, commit_sha: str,
    ) -> TurnResult:
        """Pin a channel publication draft to a local delivery already committed by this thread."""
        return await self.run_operation(PREVIEW_PUBLICATION_TOOL, {
            "request": cast(JsonValue, request.model_dump(mode="json")),
            "branch": branch, "commit_sha": commit_sha,
        })

    async def open_pull_request(self, preview_id: str) -> TurnResult:
        """Request explicit approval for the selected pull request preview."""
        return await self.run_operation(OPEN_PULL_REQUEST_TOOL, {"preview_id": preview_id})

    async def push_delivery(self, preview_id: str) -> TurnResult:
        """Request explicit approval for the selected push preview."""
        return await self.run_operation(PUSH_DELIVERY_TOOL, {"preview_id": preview_id})

    async def reply_to_review(self, preview_id: str) -> TurnResult:
        """Request explicit approval for a reply tied to a verified review anchor."""
        return await self.run_operation(REPLY_TO_REVIEW_TOOL, {"preview_id": preview_id})

    def verify(self) -> VerifyReport:
        """对本会话所属 store 做只读校验扫描(offline verify,永不修复)。"""
        return verify_store(self._store)

    # -- 内部执行入口 ----------------------------------------------------------

    def turn_budget_limits(self, turn_id: str) -> Limits:
        """turn binding → root limits(R-T3-2 读端容错;公开供 T5 manager 取父限额)。

        键缺失/None → UNLIMITED(历史 turn 零扰动);畸形值 → UNLIMITED 并
        emit 一次性诊断——写方是我们自己(submit/composition/spawn),读端
        fail-open 符合 §5.1 纪律:一条坏 binding 绝不炸既有 turn。
        """
        turn = get_turn(self._store, turn_id)
        raw = turn.binding.get("budget") if turn is not None else None
        if raw is None:
            return UNLIMITED
        if isinstance(raw, Mapping):
            try:
                return limits_from_payload(raw)
            except (TypeError, ValueError):
                pass
        if not self._budget_binding_warned:
            self._budget_binding_warned = True
            logger.warning(
                "turn %s has malformed budget binding %r; treating as UNLIMITED (fail-open)",
                turn_id,
                raw,
            )
        return UNLIMITED

    def _review_candidate(self, turn_id: str) -> tuple[int, Item] | None:
        pause = self._store.snapshot(lambda conn: current_pause(read_approval_pause_tx(conn, turn_id)))
        if pause is None or self._permissions.mode != "on-request":
            return None
        pause_seq, requests = pause
        request = next((request for request in requests if request.payload.get("reviewable") is True), None)
        if request is None or self._approval_mode_changed(request):
            return None
        return pause_seq, request

    async def _execute(
        self,
        turn_id: str,
        resume_calls: Sequence[BoundCall],
        ownership: ThreadExecutionLock,
        *,
        initial_call: BoundCall | None = None,
    ) -> TurnResult:
        result = await self._execute_once(turn_id, resume_calls, ownership, initial_call=initial_call)
        if self._approval_reviewer is None:
            return result
        return await self._continue_reviews(result, ownership)

    async def _continue_reviews(self, result: TurnResult, ownership: ThreadExecutionLock) -> TurnResult:
        turn_id = result.turn_id
        while result.status is TurnStatus.PAUSED and result.reason == "approval_required":
            candidate = self._review_candidate(turn_id)
            if candidate is None:
                break
            pause_seq, request = candidate
            reviewed = await self._review_approval(turn_id, pause_seq, request)
            result = self.result(turn_id)
            if result.status is not TurnStatus.PAUSED:
                return result
            changed = (
                self._approval_mode_changed(request)
                or request.payload.get("policy_revision") != self._permissions.policy.revision
            )
            if changed:
                calls, notices = self._prepare_resume_owned(turn_id, ownership)
                result = await self._execute_once(turn_id, calls, ownership)
                if notices:
                    result = replace(result, notices=notices)
                continue
            if not reviewed:
                return result
            ready = next((
                work for work in self.ready_approvals()
                if work.turn_id == turn_id and work.request_seq == request.seq and work.pause_seq == pause_seq
            ), None)
            if ready is None:
                return self.result(turn_id)
            calls, notices = self._prepare_resume_owned(
                turn_id, ownership, approval_request_seq=ready.request_seq, approval_pause_seq=ready.pause_seq,
            )
            result = await self._execute_once(turn_id, calls, ownership)
            if notices:
                result = replace(result, notices=notices)
        return result

    async def _review_approval(self, turn_id: str, pause_seq: int, request: Item) -> bool:
        """Run a single durable review without holding a workspace writer or database transaction."""
        reviewer = self._approval_reviewer
        assert reviewer is not None

        def review_snapshot(conn: Connection) -> tuple[Item | None, list[Item], list[Item]]:
            return (
                first_approval_decision_tx(conn, turn_id, request.seq),
                read_approval_reviews_tx(conn, turn_id, request.seq),
                read_thread_items_tx(conn, self._thread_id, turn_id=turn_id, kinds=(ItemKind.USER_MESSAGE,), limit=1),
            )

        existing, prior, users = self._store.snapshot(review_snapshot)
        if existing is not None:
            return True
        # Old builds recorded an immediate handoff when they ran out of reviews.
        # That event alone is not a model review of this request.
        if prior:
            first = prior[0].payload
            if (first.get("phase") == "finished" and first.get("verdict") == "human"
                    and first.get("reason") == "Automatic review limit reached for this turn."):
                prior = prior[1:]
        if any(item.payload.get("phase") == "finished" for item in prior):
            return False

        mode_epoch = self._permission_mode_epoch
        authorization_seq = request.seq
        identity: dict[str, JsonValue] = {
            "request_seq": request.seq, "pause_seq": pause_seq, "call_id": request.payload["call_id"],
        }

        def cancelled(conn: Connection) -> bool:
            return last_control_seq_tx(conn, turn_id, ItemKind.CANCEL_REQUEST) > pause_seq

        def finish(result: ApprovalReviewResult) -> bool:
            self._refresh_permissions(preserve_ceilings=True)
            def commit(conn: Connection) -> bool:
                turn = self._control_turn(conn, turn_id)
                current = read_approval_pause_tx(conn, turn_id)
                if turn.status != TurnStatus.PAUSED or current_pause(current) != (pause_seq, (request,)):
                    return False
                first = decision_for_request(current, request.seq)
                cancellation_pending = cancelled(conn)
                applicable = (
                    self._permission_mode_epoch == mode_epoch
                    and self._permissions.mode == "on-request" and not self._approval_mode_changed(request)
                    and request.payload.get("policy_revision") == self._permissions.policy.revision
                    and not cancellation_pending and first is None
                )
                updated_input = has_approval_steering_tx(conn, self._thread_id, turn_id, authorization_seq)
                outcome = "human" if applicable and updated_input else result.decision if applicable else "superseded"
                reason = "User instructions changed during automatic review." if updated_input else result.reason
                payload: dict[str, JsonValue] = {
                    **identity, "phase": "finished", "verdict": outcome, "reason": reason[:500],
                }
                if result.model is not None:
                    payload["model"] = result.model
                if result.usage is not None:
                    payload["usage"] = usage_payload(result.usage)
                review_item, = append_items_tx(conn, self._thread_id, turn_id, [
                    ItemEntry(ItemKind.APPROVAL_REVIEW, payload)
                ])
                decision = result.decision
                if applicable and not updated_input and decision in ("allow", "deny"):
                    validate_request_tx(conn, request)
                    record_decision(
                        conn, turn, request, pause_seq, decision, self._permissions.policy.revision,
                        None, source="model", review_seq=review_item.seq, authorization_seq=authorization_seq,
                    )
                    return True
                return first is not None and not cancellation_pending
            return self._store.transact(commit)

        if prior:
            return finish(ApprovalReviewResult("human", "Automatic review was interrupted."))

        user = users[0] if users else None
        user_text = user.payload.get("text") if user is not None else None
        if not isinstance(user_text, str) or user is None:
            return finish(ApprovalReviewResult("human", "Automatic review needs a user request."))
        steering = self._store.snapshot(lambda conn: eligible_channel_items_tx(
            conn, read_approval_steering_tx(conn, self._thread_id, turn_id, user.seq),
            str(self._workspace), self._thread_id, active_turn_id=turn_id,
        ))
        window_seq = request.payload["declaration_seq"]
        if type(window_seq) is int and any(item.seq > window_seq for item in steering):
            return finish(ApprovalReviewResult("human", "User instructions changed after this tool was proposed."))
        user_messages = [user_text, *(str(item.payload["text"]) for item in steering)]
        arguments = cast("Mapping[str, JsonValue]", request.payload["input"])
        targets = cast("Sequence[Mapping[str, str]]", request.payload["targets"])
        scope = ApprovalReviewRequest(
            user_request="\n\n".join(user_messages),
            tool_name=str(request.payload["name"]),
            arguments=arguments,
            effects=cast("tuple[str, ...]", request.payload["effects"]),
            targets=tuple(ToolTarget(kind=target["kind"], value=target["value"]) for target in targets),
            reason=str(cast("Mapping[str,JsonValue]", request.payload["permission"])["reason"]),
        )

        def start(conn: Connection) -> int | None:
            self._control_turn(conn, turn_id)
            current = read_approval_pause_tx(conn, turn_id)
            if current_pause(current) != (pause_seq, (request,)) or decision_for_request(current, request.seq):
                return None
            if cancelled(conn):
                return None
            validate_request_tx(conn, request)
            started, = append_items_tx(conn, self._thread_id, turn_id, [
                ItemEntry(ItemKind.APPROVAL_REVIEW, {**identity, "phase": "started"})
            ])
            return started.seq

        def settle_cancel(*, started: bool) -> None:
            def settle(conn: Connection, _turn: Turn) -> None:
                items = read_turn_items_tx(conn, turn_id)
                closed, _ = close_unresolved(items, self._tools, text_for="cancelled")
                closed.extend(close_model_claims(items))
                if started:
                    closed.append(ItemEntry(ItemKind.APPROVAL_REVIEW, {
                        **identity, "phase": "finished", "verdict": "superseded", "reason": "Turn cancelled.",
                    }))
                append_items_tx(conn, self._thread_id, turn_id, closed)
                cascade_for_tx(conn, self._thread_id, turn_id)
            transition(
                self._store, self._bus, turn_id, TurnStatus.CANCELLED,
                reason="cancelled_by_user", prepare=settle,
            )

        def control_state(conn: Connection, observed_tail: int | None = None) -> tuple[int, bool, bool]:
            latest = turn_tail_seq_tx(conn, turn_id)
            if observed_tail == latest:
                return latest, False, False
            return (
                latest, cancelled(conn),
                first_approval_decision_tx(conn, turn_id, request.seq) is not None,
            )

        tail = self._store.transact(start)
        if tail is None:
            _, cancellation_pending, decided = self._store.snapshot(control_state)
            if cancellation_pending:
                settle_cancel(started=False)
                return False
            return decided

        budget = BudgetTracker(
            store=self._store, thread_id=self._thread_id, turn_id=turn_id,
            root_limits=self.turn_budget_limits(turn_id), unit_costs=self._unit_costs,
            measure_input=self._measure_budget_input, approval_review=True,
            review_unit_costs=reviewer.unit_costs if isinstance(reviewer, ModelApprovalReviewer) else None,
        )

        def authorize_dispatch(conn: Connection) -> None:
            current = read_approval_pause_tx(conn, turn_id)
            if (
                current_pause(current) != (pause_seq, (request,))
                or decision_for_request(current, request.seq) is not None
                or self._permission_mode_epoch != mode_epoch
                or request.payload.get("policy_revision") != self._permissions.policy.revision
                or has_approval_steering_tx(conn, self._thread_id, turn_id, authorization_seq)
            ):
                raise PermissionError("Automatic approval conditions changed before review.")

        async def run_review() -> ApprovalReviewResult:
            claim_id: str | None = None

            def reserve(wire: WireRequest | None) -> None:
                nonlocal claim_id
                self._refresh_permissions(preserve_ceilings=True)
                claim_id = budget.start_model(wire, authorize_dispatch=authorize_dispatch)

            try:
                if isinstance(reviewer, ModelApprovalReviewer):
                    reviewed = await reviewer.review(scope, before_dispatch=reserve)
                else:
                    reserve(None)
                    reviewed = await reviewer.review(scope)
                if claim_id is not None and reviewed.usage is not None:
                    budget.settle_model(claim_id, reviewed.usage, ())
                    claim_id = None
                return reviewed
            except ModelDispatchRefusedError as exc:
                return ApprovalReviewResult("human", f"Automatic review budget denied: {exc.dimension or exc.reason}.")
            except PermissionError:
                return ApprovalReviewResult("human", "Automatic approval conditions changed before review.")
            finally:
                if claim_id is not None:
                    budget.fail_model(claim_id)

        task = asyncio.create_task(run_review())
        try:
            while not task.done():
                await asyncio.wait((task,), timeout=0.1)
                if self._permission_mode_epoch != mode_epoch:
                    return finish(ApprovalReviewResult("human", "Automatic review was superseded."))
                latest, cancellation_pending, decided = self._store.snapshot(partial(control_state, observed_tail=tail))
                if latest == tail:
                    continue
                tail = latest
                if cancellation_pending:
                    settle_cancel(started=True)
                    return False
                if decided:
                    return finish(ApprovalReviewResult("human", "Automatic review was superseded."))
            try:
                result = task.result()
            except Exception:
                result = ApprovalReviewResult("human", "Automatic review failed.")
            return finish(result)
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    async def _execute_once(
        self,
        turn_id: str,
        resume_calls: Sequence[BoundCall],
        ownership: ThreadExecutionLock,
        *,
        initial_call: BoundCall | None = None,
    ) -> TurnResult:
        """Drive run_turn under the caller's existing thread lock.

        BudgetTracker 恒注入(UNLIMITED 时 admit 恒放行,行为零扰动):
        root limits 取 turn binding,unit_costs 取 composition 注入(R-T3-4);
        child_reader 缺省 = store.read_items(build_tree 的生产默认,T5 子分配
        经同一 reader 读子线程事实)。
        """
        ownership.check(self._workspace, self._thread_id)
        turn = self._execution_turn(turn_id)
        tools = self._turn_tools(turn)
        operator = turn.binding.get("operator_tool")
        hooks = self._operator_hooks() if operator is not None and self._operator_hooks is not None else self._hooks
        completion_policy = completion_from_binding(turn.binding) if operator is None else None
        evaluator = self._completion_evaluator

        def completion_evidence(unknown: Sequence[str]) -> CompletionEvidence:
            if evaluator is None or completion_policy is None:
                raise RuntimeError("completion evidence is unavailable for this turn")
            return evaluator(turn_id, completion_policy, unknown)
        def memory_navigation() -> MemorySnapshot | None:
            try:
                return read_memory_snapshot(self._store, workspace=self._workspace)
            except Exception:  # noqa: BLE001 — memory 是增强面,turn 可用性优先
                logger.warning("memory navigation snapshot unavailable", exc_info=True)
                return None

        def refresh_dispatch_permissions() -> PermissionContext:
            self._refresh_permissions(preserve_ceilings=True)
            return self._permissions

        system_prompt = self._system_prompt or ""
        if completion_policy is not None:
            system_prompt += "\n\n" + completion_instructions(completion_policy, turn_id)
        effort = turn.binding.get("reasoning_effort")
        deps = TurnDeps(
            classify_failure=self._classify_model_failure,
            command_status=getattr(self._command_sessions, "peek_status", None),
            store=self._store,
            bus=self._bus,
            adapter=None if isinstance(operator, str) else self.adapter,
            tools=tools,
            permissions=self._permissions,
            workspace=self._workspace,
            system_prompt=system_prompt,
            use_agent_instructions=self._system_prompt is None,
            worker_state=self._worker_state,
            worker_mode=self._child_workspace_mode,
            model_settings=ModelSettings(reasoning_effort=(
                effort if effort in REASONING_EFFORTS else None
            )),
            compile_sandbox=self._compile_sandbox,
            finalize_sandbox=self._finalize_sandbox,
            refresh_permissions=refresh_dispatch_permissions,
            reconcile_workspace_writers=self._reconcile_workspace_writers,
            checkpoints=self._checkpoints,
            retry_stream=self._retry_stream,
            artifacts=self._artifacts,
            attachment_content=self.attachment_content,
            compact_limit_tokens=self._compact_limit_tokens,
            measure_tokens=self._measure_tokens,
            context_window_tokens=self._context_window_tokens,
            context_window=self._context_window,
            summary_max_output_tokens=self._summary_max_output_tokens,
            summary_prompt_max_chars=self._summary_prompt_max_chars,
            hooks=hooks,
            skills_catalog=self._skills_catalog if "invoke_skill" in self._tools else None,
            memory_navigation=(
                memory_navigation if self._memory_enabled and operator is None and "read_memory" in self._tools
                else None
            ),
            operator_tool=operator if isinstance(operator, str) else None,
            delivery_enabled=turn.binding.get("enable_delivery") is True,
            tool_mode=str(turn.binding.get("tool_mode", "full")),
            cancel_children_tx=cascade_for_tx,
            completion_evidence=completion_evidence if completion_policy is not None else None,
            budget=BudgetTracker(
                store=self._store,
                thread_id=self._thread_id,
                turn_id=turn_id,
                root_limits=self.turn_budget_limits(turn_id),
                unit_costs=self._unit_costs,
                measure_input=self._measure_budget_input,
                classify_failure=self._classify_model_failure,
            ),
        )
        # A direct SDK resume and the host share the persisted ceiling.
        original_ceilings = self._permissions.ceilings
        try:
            source = self._store.snapshot(
                lambda conn: turn_source_tx(conn, turn.binding, str(self._workspace), self._thread_id),
            )
        except ChannelForbiddenError:
            # The driver records the revoked outcome before any model or tool use.
            source = None
        if source is not None:
            ceiling = source.registration.ceiling
            if ceiling not in original_ceilings:
                self._permissions = replace(self._permissions, ceilings=(*original_ceilings, ceiling))
                deps = replace(deps, permissions=self._permissions)
        # request_cancel uses the active task for the current process only.
        self._active_turn_id = turn_id
        self._active_task = asyncio.current_task()
        try:
            result = await run_turn(
                deps, TurnState(turn_id, self._thread_id), resume_calls=resume_calls, initial_call=initial_call,
            )
        finally:
            self._active_task = None
            self._active_turn_id = None
            # R6-4:once 授权是调用域——本执行批结束即清除,绝不下渗后续批。
            if self._permissions.once_rules or self._permissions.ceilings != original_ceilings:
                self._permissions = replace(self._permissions, once_rules=(), ceilings=original_ceilings)
        recorded, items, children, receipts = self._store.snapshot(lambda conn: read_result_tx(conn, turn_id))
        if children:
            result = replace(result, children_summary=children)
        if result.status == TurnStatus.PAUSED and result.reason in RESOLUTION_PAUSES:
            result = replace(result, pending_resolutions=pending_resolutions(
                items, pending_stop_hooks(items), self._workspace, self._store.db_path,
            ))
        result = with_verification(result, recorded, items, receipts)
        # A hosted root can enqueue; the resident host owns its consumer.
        if self._memory_enabled and operator is None and result.status in (
            TurnStatus.COMPLETED,
            TurnStatus.FAILED,
            TurnStatus.CANCELLED,
        ):
            enqueue_memory_job(self._store)
            if self._memory is not None:
                self._memory.kick()
        return result

    def _model_id(self) -> str:
        """turn binding 的 model 标识:经公开 build_request 探针取 WireRequest.model
        (纯构建零副作用;探不到/为空 → "unknown",不触网不耗剧本)。"""
        try:
            model = self.adapter.build_request((), (), ModelSettings()).model
        except Exception:  # noqa: BLE001 — binding 标注尽力而为,失败绝不阻断提交
            return "unknown"
        return model or "unknown"
