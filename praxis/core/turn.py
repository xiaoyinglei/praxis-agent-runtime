"""Run a persisted Turn through model requests, tools, and completion checks.

The caller owns the execution lock. Committed model responses declare tools,
and the pipeline records dispatch and outcome under the declaration window.
An interruption releases ownership while keeping unresolved work and evidence.
A durable cancellation request and a terminal outcome settle open windows.
"""

from __future__ import annotations

import asyncio
import math
import time
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from sqlite3 import Connection
from typing import Literal, cast
from uuid import uuid4

from praxis.core.approvals import pending_approval_summaries
from praxis.core.budget import Admission, BudgetTracker, close_model_claims, fold_turn_facts
from praxis.core.compaction import (
    SUMMARY_MAX_OUTPUT_TOKENS,
    SUMMARY_PROMPT_MAX_CHARS,
    CompactionOutcome,
    maybe_compact,
)
from praxis.core.compensation import close_unresolved, unclosed_windows, unknown_tool_results
from praxis.core.completion import CompletionEvidence, evaluate_completion
from praxis.core.context import (
    append_memory_navigation,
    append_skill_catalog,
    build_context,
    elide_old_tool_outputs,
    operator_tool_result,
    to_messages,
    tool_result_text,
)
from praxis.core.context_window import ContextWindow
from praxis.core.events import EventBus
from praxis.core.memory import MemorySnapshot
from praxis.core.pipeline import ExecCtx, SandboxCompiler, SandboxFinalizer, execute_batch, settle_hook
from praxis.core.planning import retained_plan_message
from praxis.core.recovery import mark_interrupted
from praxis.core.statemachine import TurnStatus, transition
from praxis.protocol.agents import ChildSummary
from praxis.protocol.attachments import AttachmentRef
from praxis.protocol.channels import ChannelForbiddenError
from praxis.protocol.events import ModelOutputDelta, ModelOutputPreview, ModelResponseReceived, ModelRetried
from praxis.protocol.hooks import HookSetup, HookSpec, fold_hook_items, hook_invocation_id, stop_hook_request
from praxis.protocol.items import Item, ItemKind
from praxis.protocol.json import JsonValue
from praxis.protocol.models import (
    ModelAdapter,
    ModelEvent,
    ModelMessage,
    ModelReasoningDelta,
    ModelResponse,
    ModelSettings,
    ModelTextDelta,
    ModelToolCall,
    ModelToolCallDelta,
    Usage,
    WireRequest,
    assemble_model_events,
    collect_events,
    usage_payload,
)
from praxis.protocol.permission import ApprovalSummary, PermissionContext, PermissionNotice
from praxis.protocol.retry import (
    AttemptOutcome,
    AttemptRecord,
    ModelDispatchRefusedError,
    ModelUnavailableError,
    RetryAtSource,
    RetryingStream,
    clock_floor,
    proven_not_sent,
)
from praxis.protocol.skills import SkillCatalog
from praxis.protocol.tools import ResultStatus, Tool, ToolCall, ToolResult, args_digest
from praxis.protocol.workspaces import WorkspaceCheckpoints
from praxis.store.approval_state import read_approval_pause_tx
from praxis.store.artifacts import ArtifactStore
from praxis.store.channels import check_source_revision_tx, eligible_channel_items_tx, turn_source_tx
from praxis.store.log import (
    ItemEntry,
    Store,
    append_items_tx,
    change_token_tx,
    latest_turn_plan_item_tx,
    read_thread_items_tx,
    read_turn_items_tx,
    turn_has_item_tx,
)
from praxis.store.turns import Turn, get_turn

_CONTENT_PREVIEW_CHARS = 200
_UNKNOWN_TOOL_ERROR_CODE = "unknown_tool"


# ---------------------------------------------------------------------------
# 依赖与循环状态(注入式:core 不认识具体 adapter/tool 实现)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TurnDeps:
    """一次 run_turn 所需的全部注入依赖:管道环境 + 模型适配 + 提示与预算。

    compile_sandbox/finalize_sandbox 透传至 ExecCtx(Task 7 沙箱接线);
    缺省 None = 无沙箱(单测路径),生产 composition 恒注入。
    """

    store: Store
    bus: EventBus
    adapter: ModelAdapter | None
    tools: Mapping[str, Tool]
    permissions: PermissionContext
    workspace: Path
    system_prompt: str
    max_steps: int = 50
    compile_sandbox: SandboxCompiler | None = None
    finalize_sandbox: SandboxFinalizer | None = None
    # None = 工具结果不外部化(单测路径);生产 composition 注入 ArtifactStore。
    artifacts: ArtifactStore | None = None
    attachment_content: Callable[[AttachmentRef], str] | None = None
    # None = 不重试(ScriptedAdapter/单测路径);生产 composition 注入真实机制。
    # 只有注入时才有 model_attempt 事实账——无重试机制就没有第二个账本。
    retry_stream: RetryingStream | None = None
    # None = 不自动压缩(单测/ScriptedAdapter 路径);生产 composition 按 ModelSpec
    # 计算并注入。0 同样视为关闭(预算耗尽)。
    compact_limit_tokens: int | None = None
    # D2 唯一测量入口(measure_request)的注入形式:praxis_core_purity 禁止
    # core import adapters,由 composition 绑定。压缩阈值判定只走这一份数据。
    measure_tokens: Callable[[WireRequest], int] | None = None
    context_window_tokens: int | None = None
    context_window: ContextWindow | None = None
    # 摘要请求输出预算;composition 按 min(2048, spec.max_output_tokens) 注入。
    summary_max_output_tokens: int = SUMMARY_MAX_OUTPUT_TOKENS
    # 摘要请求正文上限(K-4);composition 按上下文窗口推导后注入。
    summary_prompt_max_chars: int = SUMMARY_PROMPT_MAX_CHARS
    # None = 不接 hook(单测路径);生产 composition 装配 Host hook 并注入。
    hooks: HookSetup | None = None
    # None/空目录 = 恒等路径(既有 scripted/单测 item 序列零变化);生产
    # composition 注入 loader 产出的 catalog。目录只经 append_skill_catalog
    # 这一个纯函数步骤进入本轮消息组装(§5.14/R-T7-1)。
    skills_catalog: SkillCatalog | None = None
    # Production resolves memory settings before building each model request.
    memory_navigation: MemorySnapshot | Callable[[], MemorySnapshot | None] | None = None
    # None = 无预算(单测路径零扰动);生产 Session._execute 恒注入 BudgetTracker。
    # 步边界 refresh → admit_dispatch;耗尽 → PAUSED(budget_exhausted /
    # pricing_unavailable),可 resume+extend 续跑(阶段4 T3)。
    budget: BudgetTracker | None = None
    refresh_permissions: Callable[[], PermissionContext] | None = None
    reconcile_workspace_writers: Callable[[int], bool] | None = None
    checkpoints: WorkspaceCheckpoints | None = None
    operator_tool: str | None = None
    delivery_enabled: bool = False
    cancel_children_tx: Callable[[Connection, str, str], int] | None = None
    completion_evidence: Callable[[Sequence[str]], CompletionEvidence] | None = None
    model_settings: ModelSettings = ModelSettings()


@dataclass
class TurnState:
    """显式可变循环状态:steps 跨 pause/resume 累计(R-PF-4,阶段4 T3)。

    run_turn 入口把 steps 置为 ``fold_turn_facts`` 的声明轮数(tool_calls 非空
    的 model_response 条数);每完成一轮"请求+全部工具"再 +1。重放轮没有新的
    model_response 事实,由进程内自增补计——两者相加与旧"每次运行总自增量"
    逐值一致,但基数不再每次 run_turn 从 0 计。
    """

    turn_id: str
    thread_id: str
    steps: int = 0


# ---------------------------------------------------------------------------
# 结果形状(无映射层,B15)
# ---------------------------------------------------------------------------


class ResumeAction(StrEnum):
    CONFIRM = "confirm"
    APPROVE = "approve"
    RECONCILE = "reconcile"
    EXTEND_BUDGET = "extend_budget"
    RETRY = "retry"


@dataclass(frozen=True)
class TurnResult:
    """run_turn 的终结结果:status 即 TurnStatus,reason 即状态机的 reason。

    ``notices`` 是本次续跑**落地权限更新**时的如实披露(如 NetworkRule 授权
    使 bash 命令网络 fail-closed 的 D9 提示);空元组 = 无披露,既有构造零改动。
    ``budget_dimension``(R-T3-6,尾部默认零破坏)只在 reason=="budget_exhausted"
    时填耗尽维名,供 CLI 点名对应补预算出路;其余结局恒 None。
    ``children_summary``(阶段4 T5,尾部默认零破坏)是 Session._execute 完成后
    并入的本 turn 子代理状态注记(children 注册表 = child_allocation items
    折叠);无子代理恒空元组。
    """

    turn_id: str
    status: TurnStatus
    output: str
    reason: str | None
    pending_approvals: tuple[ApprovalSummary, ...] = ()
    unknown_calls: tuple[str, ...] = ()
    notices: tuple[PermissionNotice, ...] = ()
    budget_dimension: str | None = None
    children_summary: tuple[ChildSummary, ...] = ()


    @property
    def resume_actions(self) -> tuple[ResumeAction, ...]:
        """Return the controls applicable to this result, independently of its cause."""
        if self.status is TurnStatus.INTERRUPTED:
            return (ResumeAction.CONFIRM,)
        if self.status is not TurnStatus.PAUSED:
            return ()
        if self.reason == "approval_required":
            return (ResumeAction.APPROVE,)
        if self.reason in ("outcome_unknown", "stop_hook_unresolved"):
            return (ResumeAction.RECONCILE,)
        if self.reason == "budget_exhausted":
            return (ResumeAction.EXTEND_BUDGET,)
        return (ResumeAction.RETRY,)

# ---------------------------------------------------------------------------
# 内部件:item 写入、摘要收集、未知工具登记
# ---------------------------------------------------------------------------


def _exec_ctx(
    deps: TurnDeps, state: TurnState, *, authorize_dispatch: Callable[[Connection], None] | None = None,
) -> ExecCtx:
    return ExecCtx(
        store=deps.store,
        bus=deps.bus,
        workspace=deps.workspace,
        tools=deps.tools,
        permissions=deps.permissions,
        turn_id=state.turn_id,
        thread_id=state.thread_id,
        policy_revision=deps.permissions.policy.revision,
        compile_sandbox=deps.compile_sandbox,
        finalize_sandbox=deps.finalize_sandbox,
        artifacts=deps.artifacts,
        hooks=deps.hooks,
        budget=deps.budget,
        authorize_dispatch=authorize_dispatch,
        refresh_permissions=deps.refresh_permissions,
        reconcile_workspace_writers=deps.reconcile_workspace_writers,
        checkpoints=deps.checkpoints,
        delivery_enabled=deps.delivery_enabled,
    )


def _model_call(call: ModelToolCall, window_seq: int | None = None) -> ToolCall:
    """模型路径调用一律携带声明窗口(审批绑定键,Task 14);None 仅限直调域。"""
    return ToolCall(
        tool_call_id=call.call_id, tool_name=call.name, arguments=call.arguments, window_seq=window_seq
    )


def _model_response_entry(
    resp: ModelResponse, *, reject_calls: bool = False, completion_input_seq: int | None = None,
    reasoning_scope: str | None = None,
) -> ItemEntry:
    """payload 约定(Task 14/recovery 消费,勿漂移):tool_calls 条目为
    {call_id, name, arguments},arguments 缺席即 {}——to_messages 按同一形状重建。
    reasoning 是独立键，可按来源回传给要求此字段的提供商。"""
    calls: tuple[JsonValue, ...] = tuple(
        {"call_id": c.call_id, "name": c.name, "arguments": c.arguments} for c in resp.tool_calls
    )
    payload: dict[str, JsonValue] = {
        "content": resp.content,
        "tool_calls": () if reject_calls else calls,
        # H-1:D2 契约的完整 usage(source/cached/reasoning 不再丢)。
        "usage": usage_payload(resp.usage),
        "finish_reason": resp.finish_reason,
        "reasoning": resp.reasoning,
    }
    if reject_calls:
        payload["rejected_tool_calls"] = calls
    if reasoning_scope is not None:
        payload["reasoning_scope"] = reasoning_scope
    if completion_input_seq is not None:
        payload["completion_input_seq"] = completion_input_seq
    return ItemEntry(kind=ItemKind.MODEL_RESPONSE, payload=payload)


def _epoch_value(value: object) -> float | None:
    """JSON 数字 → 有限 epoch;bool 不算数字(JSON true/false 常被误读)。"""
    if type(value) is int:
        return float(value)
    if type(value) is float and math.isfinite(value):
        return value
    return None


def _attempt_records_from_items(items: Sequence[Item]) -> list[AttemptRecord]:
    """从本 turn 的 item 重建尝试记录(畸形 payload fail-open 跳过)。

    调用方传入本 turn 的 item 序列(``item.turn_id == turn_id``);本函数只
    认识 kind,对未知/畸形 payload 一律跳过——读路径不因一条坏记录炸 turn。
    ``model_attempt`` 是 append-only 事实,重试机制与 clock floor 都只读它,
    因此跨进程重启无需第二本调度账(B27 在结构上消亡)。
    """
    records: list[AttemptRecord] = []
    for item in items:
        if item.kind != ItemKind.MODEL_ATTEMPT:
            continue
        payload = item.payload
        attempt = payload.get("attempt")
        kind = payload.get("kind")
        retry_at = payload.get("retry_at")
        dispatched_at = _epoch_value(payload.get("dispatched_at"))
        output_started = payload.get("output_started")
        outcome = payload.get("outcome")
        source = payload.get("retry_at_source")
        if type(attempt) is not int or attempt < 0:
            continue
        if not isinstance(kind, str) or not kind:
            continue
        if not isinstance(outcome, str) or outcome not in ("ok", "failed"):
            continue
        if type(output_started) is not bool or dispatched_at is None:
            continue
        retry_value = None if retry_at is None else _epoch_value(retry_at)
        if retry_at is not None and retry_value is None:
            continue
        if source not in (None, "retry_after", "backoff"):
            continue
        records.append(
            AttemptRecord(
                attempt=attempt,
                kind=kind,
                retry_at=retry_value,
                dispatched_at=dispatched_at,
                output_started=output_started,
                outcome=cast(AttemptOutcome, outcome),
                retry_at_source=cast(RetryAtSource | None, source),
            )
        )
    return records


def _model_attempt_entry(record: AttemptRecord) -> ItemEntry:
    """一条尝试事实的 item 形状(与 _attempt_records_from_items 严格互为逆)。"""
    payload: dict[str, JsonValue] = {
        "attempt": record.attempt,
        "kind": record.kind,
        "retry_at": record.retry_at,
        "dispatched_at": record.dispatched_at,
        "output_started": record.output_started,
        "outcome": record.outcome,
        "retry_at_source": record.retry_at_source,
    }
    return ItemEntry(kind=ItemKind.MODEL_ATTEMPT, payload=payload)


def _persist_attempts(
    deps: TurnDeps, state: TurnState, attempts: Sequence[AttemptRecord], start_index: int
) -> None:
    """把机制新追加的尝试记录写成 model_attempt item,并 emit 重试提示。

    只写 ``start_index`` 之后的新记录:历史记录来自本 turn 已落库的 item,
    重写会产生重复账。写入是纯 INSERT(store 不变量),事件永不阻塞。
    """
    new_records = list(attempts[start_index:])
    if not new_records:
        return
    deps.store.append_items(
        state.thread_id, state.turn_id, [_model_attempt_entry(record) for record in new_records]
    )
    for record in new_records:
        if record.outcome == "failed" and record.retry_at is not None:
            deps.bus.emit(
                ModelRetried(
                    turn_id=state.turn_id,
                    attempt=record.attempt,
                    kind=record.kind,
                    retry_at=record.retry_at,
                )
            )


def _emit_output_deltas(deps: TurnDeps, state: TurnState, events: Sequence[ModelEvent]) -> None:
    """最终成功那次尝试的增量按序 emit 一次;失败尝试的帧从不出现。"""
    for event in events:
        if isinstance(event, ModelTextDelta) and event.text:
            deps.bus.emit(ModelOutputDelta(turn_id=state.turn_id, kind="text", text=event.text))
        elif isinstance(event, ModelReasoningDelta) and event.text:
            deps.bus.emit(
                ModelOutputDelta(turn_id=state.turn_id, kind="reasoning", text=event.text)
            )
        elif isinstance(event, ModelToolCallDelta) and event.arguments_fragment:
            deps.bus.emit(
                ModelOutputDelta(
                    turn_id=state.turn_id, kind="tool_arguments", text=event.arguments_fragment
                )
            )


def _note_unknown(result: ToolResult, unknown_calls: list[str]) -> None:
    """未知工具已由 pipeline 落 error result 并回流给模型;这里只为上层收集展示面。"""
    if result.status is ResultStatus.ERROR and result.error_code == _UNKNOWN_TOOL_ERROR_CODE:
        unknown_calls.append(result.tool_call_id)


def _collect_pending_approvals(deps: TurnDeps, turn_id: str) -> tuple[ApprovalSummary, ...]:
    """Project the currently paused request and its exact decision facts."""
    permissions = deps.refresh_permissions() if deps.refresh_permissions is not None else deps.permissions
    return pending_approval_summaries(
        deps.store.snapshot(lambda conn: read_approval_pause_tx(conn, turn_id)),
        policy_revision=permissions.policy.revision,
    )


def _cancel_requested(items: Sequence[Item], turn_id: str) -> bool:
    """cancel_request 收敛判据(T4):日志里已有本 turn 的取消事实。

    与 steering 同缝——item 日志是唯一事实源,任何进程 append 都算数;
    turn_id 严格归属(取消是 per-turn 事实,不是 thread 级广播)。
    """
    return any(item.kind == ItemKind.CANCEL_REQUEST and item.turn_id == turn_id for item in items)


class _TerminalCancelledError(RuntimeError):
    """A cancellation reached the terminal transaction before its status write."""


class _TerminalSteeredError(RuntimeError):
    """New steering must reach the model before this candidate can finish."""


class _CompletionEvidenceChangedError(RuntimeError):
    """The ledger changed while completion proofs were being evaluated."""


def _has_steering_tx(conn: Connection, deps: TurnDeps, state: TurnState, after_seq: int) -> bool:
    incoming = read_thread_items_tx(conn, state.thread_id, after_seq=after_seq, kinds=(ItemKind.STEERING,))
    return any(
        item.turn_id in (None, state.turn_id)
        for item in eligible_channel_items_tx(
            conn, incoming, str(deps.workspace), state.thread_id, active_turn_id=state.turn_id,
        )
    )


def _finish_turn(
    deps: TurnDeps, state: TurnState, status: TurnStatus, reason: str,
    output: str, unknown_calls: Sequence[str], *, steering_after: int | None = None,
    evidence_token: tuple[int, int] | None = None,
) -> TurnResult:
    """Close tool and model windows in the same transaction as the terminal status."""
    closed_unknown: list[str] = []

    def settle(conn: Connection, turn: Turn) -> None:
        items = read_turn_items_tx(conn, turn.turn_id)
        if status is not TurnStatus.CANCELLED and _cancel_requested(items, turn.turn_id):
            raise _TerminalCancelledError
        if steering_after is not None and _has_steering_tx(conn, deps, state, steering_after):
            raise _TerminalSteeredError
        if evidence_token is not None and change_token_tx(conn) != evidence_token:
            raise _CompletionEvidenceChangedError
        text_for: Literal["cancelled", "failed", "interrupted"] = (
            "cancelled" if status is TurnStatus.CANCELLED
            else "failed" if status is TurnStatus.FAILED else "interrupted"
        )
        entries, unknown = close_unresolved(items, deps.tools, text_for=text_for)
        entries.extend(close_model_claims(items))
        if entries:
            append_items_tx(conn, turn.thread_id, turn.turn_id, entries)
        if deps.cancel_children_tx is not None and status in (TurnStatus.FAILED, TurnStatus.CANCELLED):
            deps.cancel_children_tx(conn, turn.thread_id, turn.turn_id)
        closed_unknown.extend((*unknown, *unknown_tool_results(items), *pending_stop_hooks(items)))

    try:
        transition(deps.store, deps.bus, state.turn_id, status, reason=reason, prepare=settle)
    except _TerminalCancelledError:
        return _converge_cancelled(deps, state, output, unknown_calls)
    return TurnResult(
        state.turn_id, status, output, reason,
        unknown_calls=tuple(dict.fromkeys((*unknown_calls, *closed_unknown))),
    )


def _converge_cancelled(
    deps: TurnDeps, state: TurnState, output: str, unknown_calls: Sequence[str],
) -> TurnResult:
    return _finish_turn(deps, state, TurnStatus.CANCELLED, "cancelled_by_user", output, unknown_calls)


def _interrupt_turn(
    deps: TurnDeps, state: TurnState, reason: str, output: str, unknown_calls: Sequence[str],
) -> TurnResult:
    def check_cancellation(conn: Connection, turn: Turn) -> None:
        if turn_has_item_tx(conn, turn.turn_id, ItemKind.CANCEL_REQUEST):
            raise _TerminalCancelledError

    try:
        mark_interrupted(deps.store, deps.bus, state.turn_id, reason, prepare=check_cancellation)
    except _TerminalCancelledError:
        return _converge_cancelled(deps, state, output, unknown_calls)
    return TurnResult(state.turn_id, TurnStatus.INTERRUPTED, output, reason, unknown_calls=tuple(unknown_calls))


def _reconciliation_pause(
    deps: TurnDeps, state: TurnState, output: str, items: Sequence[Item],
) -> TurnResult | None:
    unknown = unknown_tool_results(items)
    if not unknown:
        return None
    transition(deps.store, deps.bus, state.turn_id, TurnStatus.PAUSED, reason="outcome_unknown")
    return TurnResult(state.turn_id, TurnStatus.PAUSED, output, "outcome_unknown", unknown_calls=tuple(unknown))


def _budget_paused(
    deps: TurnDeps,
    state: TurnState,
    admission: Admission,
    output: str,
    unknown_calls: Sequence[str],
) -> TurnResult:
    """A pre-wire refusal pauses a resumable turn and ends a bounded maintenance attempt."""
    turn = get_turn(deps.store, state.turn_id)
    maintenance = turn is not None and turn.binding.get("memory_maintenance") is True and not deps.tools
    status = TurnStatus.FAILED if maintenance else TurnStatus.PAUSED
    if status is TurnStatus.FAILED:
        return _finish_turn(deps, state, status, admission.reason, output, unknown_calls)
    transition(deps.store, deps.bus, state.turn_id, status, reason=admission.reason)
    return TurnResult(
        turn_id=state.turn_id,
        status=status,
        output=output,
        reason=admission.reason,
        pending_approvals=(),
        unknown_calls=tuple(unknown_calls),
        budget_dimension=admission.dimension if admission.reason == "budget_exhausted" else None,
    )


def _paused_result(
    deps: TurnDeps, state: TurnState, output: str, unknown_calls: Sequence[str]
) -> TurnResult:
    return TurnResult(
        turn_id=state.turn_id,
        status=TurnStatus.PAUSED,
        output=output,
        reason="approval_required",
        pending_approvals=_collect_pending_approvals(deps, state.turn_id),
        unknown_calls=tuple(unknown_calls),
    )


def pending_stop_hooks(items: Sequence[Item]) -> dict[str, str]:
    """Return native Stop invocations that require a human outcome receipt."""
    pending: dict[str, str] = {}
    for item in reversed(items):
        if item.kind != ItemKind.HOOK_INVOCATION or item.payload.get("event") != "Stop":
            continue
        invocation_id, name = item.payload.get("invocation_id"), item.payload.get("hook")
        if not isinstance(invocation_id, str) or not isinstance(name, str) or invocation_id in pending:
            continue
        receipt = fold_hook_items(items, invocation_id)
        if receipt is not None and receipt.status not in ("allowed", "blocked"):
            pending[invocation_id] = name
    return pending


def _pending_response(items: Sequence[Item]) -> tuple[int, int, str] | None:
    """Read the last complete model candidate that has not been continued."""
    for item in reversed(items):
        if item.kind == ItemKind.COMPLETION_FEEDBACK:
            return None
        if item.kind == ItemKind.MODEL_RESPONSE:
            seen, answer = item.payload.get("completion_input_seq"), item.payload.get("content")
            if type(seen) is int and isinstance(answer, str):
                return item.seq, seen, answer
            return None
    return None


def _completion_pause(
    deps: TurnDeps, state: TurnState, reason: str, answer: str, unknown: Sequence[str] = (),
) -> TurnResult:
    def prepare(conn: Connection, turn: Turn) -> None:
        items = read_turn_items_tx(conn, turn.turn_id)
        if _cancel_requested(items, state.turn_id):
            raise _TerminalCancelledError
        if reason == "outcome_unknown":
            entries, _ = close_unresolved(items, deps.tools, text_for="interrupted")
            if entries:
                append_items_tx(conn, turn.thread_id, turn.turn_id, entries)

    try:
        transition(deps.store, deps.bus, state.turn_id, TurnStatus.PAUSED, reason=reason, prepare=prepare)
    except _TerminalCancelledError:
        return _converge_cancelled(deps, state, answer, unknown)
    return TurnResult(state.turn_id, TurnStatus.PAUSED, answer, reason, unknown_calls=tuple(unknown))


def _continue_candidate(
    deps: TurnDeps, state: TurnState, items: Sequence[Item], response_seq: int,
    answer: str, *, reason: str, digest: str, text: str | None = None,
) -> TurnResult | None:
    if reason != "steering" and any(
        item.kind == ItemKind.COMPLETION_FEEDBACK and item.payload.get("digest") == digest
        for item in items
    ):
        return _completion_pause(deps, state, "completion_blocked", answer)
    payload: dict[str, JsonValue] = {"response_seq": response_seq, "reason": reason, "digest": digest}
    if text is not None:
        payload["text"] = text
    feedback = ItemEntry(ItemKind.COMPLETION_FEEDBACK, payload)
    if deps.budget is not None:
        admission = deps.budget.commit_completion_step(feedback)
        if admission.reason == "cancel_requested":
            return _converge_cancelled(deps, state, answer, ())
        if not admission.allowed:
            return _budget_paused(deps, state, admission, answer, ())
    else:
        deps.store.append_items(state.thread_id, state.turn_id, [feedback])
    state.steps += 1
    if state.steps >= deps.max_steps:
        return _finish_turn(deps, state, TurnStatus.FAILED, "step_limit_exceeded", answer, ())
    return None


def _stop_invocations(
    specs: Sequence[HookSpec], state: TurnState, response_seq: int, evidence: CompletionEvidence,
) -> tuple[tuple[HookSpec, str], ...]:
    return tuple((
        spec,
        hook_invocation_id(state.turn_id, "Stop", spec.name, args_digest({
            "response_seq": response_seq, "hook_revision": spec.revision, "evidence": evidence.digest,
        })),
    ) for spec in specs)


async def _complete_candidate(
    deps: TurnDeps, state: TurnState, ctx: ExecCtx, *, response_seq: int, seen_input: int, answer: str,
    reported_unknown: Sequence[str],
) -> TurnResult | None:
    items = deps.store.read_turn_items(state.turn_id)
    if _cancel_requested(items, state.turn_id):
        return _converge_cancelled(deps, state, answer, ())
    unresolved = pending_stop_hooks(items)
    if unresolved:
        return _completion_pause(deps, state, "stop_hook_unresolved", answer, tuple(unresolved))
    def steered() -> bool:
        return deps.store.snapshot(lambda conn: _has_steering_tx(conn, deps, state, seen_input))

    if steered():
        return _continue_candidate(deps, state, items, response_seq, answer, reason="steering", digest="")
    unknown = tuple(dict.fromkeys((
        *unknown_tool_results(items),
        *(entry.call.call_id for entry in unclosed_windows(items, deps.tools) if entry.started),
    )))
    if unknown:
        return _completion_pause(deps, state, "outcome_unknown", answer, unknown)

    def evaluate() -> CompletionEvidence:
        if deps.completion_evidence is not None:
            return deps.completion_evidence(())
        return evaluate_completion(
            deps.store, turn_id=state.turn_id, thread_id=state.thread_id, workspace=deps.workspace, policy=None,
        )

    hooks = deps.hooks
    specs = tuple(spec for spec in hooks.specs if spec.event == "Stop") if hooks is not None else ()
    evidence = evaluate()
    invocations = _stop_invocations(specs, state, response_seq, evidence)
    candidates = [
        item for item in reversed(items)
        if item.kind == ItemKind.COMPLETION_CANDIDATE and item.payload.get("response_seq") == response_seq
    ]
    prior = candidates[0] if candidates else None
    recorded = (prior.payload.get("digest"), prior.payload.get("hooks")) if prior is not None else None

    def candidate_version(observed: CompletionEvidence) -> str:
        return observed.version or args_digest({"response_seq": response_seq, "evidence": observed.digest})

    def record(observed: CompletionEvidence, planned: tuple[str, ...]) -> None:
        nonlocal recorded
        if recorded == (observed.digest, planned):
            return
        deps.store.append_items(state.thread_id, state.turn_id, [ItemEntry(ItemKind.COMPLETION_CANDIDATE, {
            "response_seq": response_seq, "seen_input": seen_input, "hooks": planned, **observed.payload(),
            "version": candidate_version(observed),
        })])
        recorded = observed.digest, planned

    def handle_blockers(observed: CompletionEvidence) -> TurnResult | None:
        record(observed, ())
        dispositions = {blocker.disposition for blocker in observed.blockers}
        if "fail" in dispositions:
            return _finish_turn(deps, state, TurnStatus.FAILED, "completion_requirements_failed", answer, ())
        if "reconcile" in dispositions or "continue" not in dispositions:
            return _completion_pause(deps, state, "completion_waiting", answer)
        detail = "\n".join(
            f"- {blocker.code} ({blocker.subject})" for blocker in observed.blockers
            if blocker.disposition == "continue"
        )
        return _continue_candidate(
            deps, state, items, response_seq, answer, reason="completion_requirements", digest=observed.digest,
            text=f"Completion requirements still need evidence.\n{detail}",
        )

    if evidence.blockers:
        return handle_blockers(evidence)
    planned = tuple(invocation for _, invocation in invocations)
    prior_plan = next((item for item in candidates if item.payload.get("hooks")), None)
    if prior_plan is not None and (
        prior_plan.payload.get("digest"), prior_plan.payload.get("hooks")
    ) != (evidence.digest, planned):
        return _continue_candidate(
            deps, state, items, response_seq, answer, reason="completion_changed", digest=evidence.digest,
            text="Completion evidence or the Stop hook changed. Review the current candidate before finishing.",
        )
    if specs or deps.completion_evidence is not None:
        record(evidence, planned)

    if hooks is not None:
        def prepare_stop(conn: Connection) -> None:
            if _cancel_requested(read_turn_items_tx(conn, state.turn_id), state.turn_id):
                raise _TerminalCancelledError
            if _has_steering_tx(conn, deps, state, seen_input):
                raise _TerminalSteeredError
            if ctx.authorize_dispatch is not None:
                ctx.authorize_dispatch(conn)

        active = any(
            item.kind == ItemKind.HOOK_INVOCATION and item.payload.get("event") == "Stop"
            and item.payload.get("status") == "blocked" for item in items
        )
        request = stop_hook_request(
            state.turn_id, answer, candidate_version(evidence), stop_hook_active=active,
        )
        for spec, invocation in invocations:
            latest = deps.store.read_turn_items(state.turn_id)
            if _cancel_requested(latest, state.turn_id):
                return _converge_cancelled(deps, state, answer, ())
            if steered():
                return _continue_candidate(deps, state, latest, response_seq, answer, reason="steering", digest="")
            try:
                outcome = await settle_hook(ctx, hooks, spec, request, invocation, latest, prepare_start=prepare_stop)
            except _TerminalCancelledError:
                return _converge_cancelled(deps, state, answer, ())
            except _TerminalSteeredError:
                return _continue_candidate(deps, state, latest, response_seq, answer, reason="steering", digest="")
            if outcome.status == "blocked":
                digest = args_digest({
                    "evidence": evidence.digest, "hook": spec.name, "revision": spec.revision,
                    "feedback": " ".join(outcome.feedback.split()),
                })
                return _continue_candidate(
                    deps, state, items, response_seq, answer, reason="stop_hook_blocked", digest=digest,
                    text=f"Stop hook {spec.name} requested another step.\n{outcome.feedback}".rstrip(),
                )
            if outcome.status != "allowed":
                return _completion_pause(deps, state, "stop_hook_unresolved", answer, (invocation,))
    # Live checks can inspect Git and the filesystem outside SQLite. Capture the
    # ledger generation before those reads and seal it under the terminal writer lock.
    for _ in range(3):
        token = deps.store.snapshot(change_token_tx) if deps.completion_evidence is not None else None
        current = evaluate()
        if current.blockers:
            return handle_blockers(current)
        if current.digest != evidence.digest:
            return _continue_candidate(
                deps, state, items, response_seq, answer, reason="completion_changed", digest=current.digest,
                text="Completion evidence changed during final checks. Recheck the current version.",
            )
        try:
            return _finish_turn(
                deps, state, TurnStatus.COMPLETED, "model_finished", answer, reported_unknown,
                steering_after=seen_input, evidence_token=token,
            )
        except _TerminalSteeredError:
            return _continue_candidate(deps, state, items, response_seq, answer, reason="steering", digest="")
        except _CompletionEvidenceChangedError:
            continue
    return _completion_pause(deps, state, "completion_waiting", answer)


# ---------------------------------------------------------------------------
# 循环本体
# ---------------------------------------------------------------------------


async def run_turn(
    deps: TurnDeps,
    state: TurnState,
    *,
    resume_calls: Sequence[ToolCall] = (),
    initial_call: ToolCall | None = None,
) -> TurnResult:
    """执行(或重入)一个 turn 直到终结。前置约定:回合状态为 RUNNING(会话层保证)。

    结局诸途,全部经状态机唯一入口写入且 reason 真实:
    model_finished / approval_required / budget_exhausted / pricing_unavailable /
    step_limit_exceeded / cancelled_by_user / ``<异常类型>: <消息>``。

    预算双闸(R-T3-1):``deps.budget`` 的树维度耗尽 → PAUSED(约定预算,
    可 resume+extend 续跑);``max_steps`` 硬护栏 → FAILED(失控防御)。
    护栏基数 = fold 声明轮数 + 本次重放轮自增(R-PF-4),跨 pause/resume 累计。
    """
    unknown_calls: list[str] = []
    last_content = ""
    # R-T3-7:保护尾豁免是**逐次 dispatch** 参数(旧 ensure_token_headroom 的
    # allow_protected 每次现算,从不锁存整 turn)。continuation 旗标一次性:
    # 压缩成功置位,下一次 admit 消费即复位——豁免只及紧随压缩的那次续作。
    compaction_continuation = False
    compacted_input_size: int | None = None
    turn = get_turn(deps.store, state.turn_id)
    window = deps.context_window if deps.context_window is not None else ContextWindow(state.thread_id)

    def live_context(conn: Connection) -> tuple[list[Item], list[Item], int, bool, Item | None]:
        authorize_channel(conn)
        raw, through = window.advance(conn, state.turn_id)
        eligible = eligible_channel_items_tx(
            conn, raw, str(deps.workspace), state.thread_id, active_turn_id=state.turn_id, is_context_window=True,
        )
        return (raw, eligible, through, turn_has_item_tx(conn, state.turn_id, ItemKind.CANCEL_REQUEST),
                latest_turn_plan_item_tx(conn, state.turn_id))

    try:
        source = (
            deps.store.snapshot(lambda conn: turn_source_tx(conn, turn.binding, str(deps.workspace), state.thread_id))
            if turn is not None else None
        )
        channel_bound = source is not None

        def authorize_channel(conn: Connection) -> None:
            if source is not None:
                check_source_revision_tx(conn, source.registration.source.source_id, source.workspace, source.revision)

        ctx = _exec_ctx(deps, state, authorize_dispatch=authorize_channel if channel_bound else None)

        def verify_channel() -> None:
            if channel_bound:
                deps.store.snapshot(authorize_channel)

        # R-PF-4:steps 初值 = fold 声明轮数(重放轮无新 model_response 事实,
        # 由步序 6 的进程内自增补计)——跨 pause/resume 累计自此成立。
        turn_items = deps.store.read_turn_items(state.turn_id)
        if _cancel_requested(turn_items, state.turn_id):
            return _converge_cancelled(deps, state, "", unknown_calls)
        state.steps = fold_turn_facts(turn_items, unit_costs=None).steps
        for prior in reversed(turn_items):
            if prior.kind == ItemKind.MODEL_RESPONSE and isinstance(text := prior.payload.get("content"), str):
                last_content = text
                break
        # Resume the original window through the same permission and dispatch path.
        waiting_for_receipts = bool(unknown_tool_results(turn_items))
        if initial_call is not None:
            (result,) = await execute_batch((initial_call,), ctx, verify_authority=verify_channel)
            if result.status is ResultStatus.PAUSED:
                return _paused_result(deps, state, last_content, unknown_calls)
            _note_unknown(result, unknown_calls)
        for result in await execute_batch(
            resume_calls, ctx, verify_authority=verify_channel, reconciliation_pending=waiting_for_receipts,
        ):
            if result.status is ResultStatus.PAUSED:
                return _paused_result(deps, state, last_content, unknown_calls)
            _note_unknown(result, unknown_calls)
        if deps.operator_tool is not None:
            items = deps.store.read_turn_items(state.turn_id)
            if _cancel_requested(items, state.turn_id):
                return _converge_cancelled(deps, state, last_content, unknown_calls)
            receipt = operator_tool_result(items, deps.operator_tool)
            payload = receipt.payload if receipt is not None else {}
            tool_status = payload.get("status")
            status = TurnStatus.COMPLETED if tool_status == ResultStatus.OK else TurnStatus.FAILED
            error = payload.get("error_code")
            reason = "operation_finished" if status == TurnStatus.COMPLETED else (
                error if isinstance(error, str) else "operation_incomplete"
            )
            if tool_status == ResultStatus.OUTCOME_UNKNOWN:
                status = TurnStatus.PAUSED
                reason = "outcome_unknown"
                call_id = payload.get("call_id")
                if isinstance(call_id, str):
                    unknown_calls.append(call_id)
            if status is not TurnStatus.PAUSED:
                return _finish_turn(deps, state, status, reason, tool_result_text(payload), unknown_calls)
            transition(deps.store, deps.bus, state.turn_id, status, reason=reason)
            return TurnResult(
                state.turn_id, status, tool_result_text(payload), reason, unknown_calls=tuple(unknown_calls),
            )
        if waiting_for_receipts or resume_calls:
            turn_items = deps.store.read_turn_items(state.turn_id)
            if paused := _reconciliation_pause(deps, state, last_content, turn_items):
                return paused
        adapter = deps.adapter
        if adapter is None:
            raise RuntimeError("model is unavailable for this turn")
        pending = _pending_response(deps.store.read_turn_items(state.turn_id))
        if pending is not None:
            response_seq, seen_input, last_content = pending
            resumed = await _complete_candidate(
                deps, state, ctx, response_seq=response_seq, seen_input=seen_input, answer=last_content,
                reported_unknown=unknown_calls,
            )
            if resumed is not None:
                return resumed
        attempts = _attempt_records_from_items(turn_items)
        while True:
            raw_window, items, observed_seq, cancelled, plan_item = deps.store.snapshot(live_context)
            # T4:cancel_request 与 steering 同缝——步边界读到取消事实即收敛
            # (全组清算 + CANCELLED),不再请求模型。跨进程取消在此生效。
            if cancelled:
                return _converge_cancelled(deps, state, last_content, unknown_calls)
            if state.steps >= deps.max_steps:
                return _finish_turn(deps, state, TurnStatus.FAILED, "step_limit_exceeded", last_content, unknown_calls)
            visible = elide_old_tool_outputs(build_context(items, active_turn_id=state.turn_id))
            messages = [
                ModelMessage(role="system", content=deps.system_prompt),
                # D11 读侧固定链:先按 boundary 折叠,再省略旧工具输出,最后投影。
                *to_messages(
                    visible,
                    attachment_content=deps.attachment_content,
                ),
            ]
            if saved_plan := retained_plan_message(plan_item, visible):
                messages.append(saved_plan)
            # R-T7-1:skill 目录注入是本轮消息组装的**唯一** application point。
            # 同一份 enriched messages 既进 build_request,也进下面的压缩判定
            # (measure_request 测的就是真实出站体,不存在阈值盲区)。
            if deps.skills_catalog is not None:
                messages = list(append_skill_catalog(messages, deps.skills_catalog))
            # T12:memory 导航同纪律——append_skill_catalog 之后的唯一注入点。
            navigation = deps.memory_navigation
            if callable(navigation):
                navigation = navigation()
            if navigation is not None:
                messages = list(append_memory_navigation(messages, navigation))
            definitions = [tool.definition for tool in deps.tools.values()]
            # 步序 3:构建请求 → 补全 → 落 model_response item → emit 预览事件。
            req = adapter.build_request(messages, definitions, deps.model_settings)
            # Compact again as the Turn grows. Before a single dispatch, retry
            # compaction only for a hard overflow and only after actual progress.
            compact_limit = deps.compact_limit_tokens
            window_limit = deps.context_window_tokens
            measured_tokens: int | None = None
            if (compact_limit or window_limit) and deps.measure_tokens is not None:
                measured_tokens = deps.measure_tokens(req)
            over_hard = (
                measured_tokens is not None and window_limit is not None
                and measured_tokens + req.max_output_tokens > window_limit
            )
            use_tail = compaction_continuation
            compaction_continuation = False
            if (
                compact_limit and measured_tokens is not None and (measured_tokens > compact_limit or over_hard)
                and (compacted_input_size is None or (over_hard and measured_tokens < compacted_input_size))
            ):
                compacted_input_size = measured_tokens
                verify_channel()
                outcome = await maybe_compact(
                    store=deps.store,
                    adapter=adapter,
                    thread_id=state.thread_id,
                    turn_id=state.turn_id,
                    items=items,
                    limit_tokens=min(compact_limit, max(0, window_limit - req.max_output_tokens))
                    if window_limit is not None else compact_limit,
                    summary_max_output_tokens=deps.summary_max_output_tokens,
                    summary_prompt_max_chars=deps.summary_prompt_max_chars,
                    measure_tokens=deps.measure_tokens,
                    request=req,
                    measured_tokens=measured_tokens,
                    budget=deps.budget,
                    authorize_dispatch=authorize_channel if channel_bound else None,
                    attachment_content=deps.attachment_content,
                    model_settings=deps.model_settings,
                    source_window=raw_window,
                    source_through_seq=observed_seq,
                    artifacts=deps.artifacts,
                    context_window_tokens=window_limit,
                )
                if isinstance(outcome, CompactionOutcome) and outcome.compacted:
                    compaction_continuation = True  # 豁免只及下一次 admit(续作)
                    continue
                if outcome is None:
                    # An empty or failed summary may already have consumed the
                    # frame seen by the original sampling request.
                    req = adapter.build_request(messages, definitions, deps.model_settings)
            if over_hard:
                return _interrupt_turn(deps, state, "context_window_exceeded", last_content, unknown_calls)
            compacted_input_size = None
            # core 只走流式(D1);complete() 也由同一条 stream 装配派生。
            # 重试机制由 composition 以结构签名注入:core 不认识
            # openai/httpx,只认识"给工厂、已有尝试、clock floor,拿回事件"。
            # 每次适配器调用各记一个派发时刻,成功记录用它作为 dispatched_at。
            dispatched_at = 0.0
            claim_id: str | None = None
            preview_attempt = ""

            async def preview_stream(request: WireRequest, attempt: str) -> AsyncIterator[ModelEvent]:
                live = deps.bus.previews_requested
                prompt_tokens = (
                    deps.measure_tokens(request) if live and deps.measure_tokens is not None
                    else request.prompt_tokens
                )
                initial = Usage(prompt_tokens, 0, source="estimated") if prompt_tokens is not None else None
                deps.bus.emit(ModelOutputPreview(state.turn_id, attempt, "start", usage=initial))
                completed = False
                output_bytes = reasoning_bytes = 0
                last_activity: Literal["reasoning", "tool_arguments", "answering"] | None = None
                next_update = 0.0
                try:
                    async for frame in adapter.stream(request):
                        if live and isinstance(frame, (ModelTextDelta, ModelReasoningDelta, ModelToolCallDelta)):
                            activity: Literal["reasoning", "tool_arguments", "answering"]
                            if isinstance(frame, ModelReasoningDelta):
                                activity = "reasoning"
                                size = len(frame.text.encode("utf-8"))
                                reasoning_bytes += size
                            elif isinstance(frame, ModelToolCallDelta):
                                activity = "tool_arguments"
                                size = len((frame.name_fragment + frame.arguments_fragment).encode("utf-8"))
                            else:
                                activity = "answering"
                                size = len(frame.text.encode("utf-8"))
                            output_bytes += size
                            now = time.monotonic()
                            if size and (activity != last_activity or now >= next_update):
                                estimated = Usage(
                                    prompt_tokens or 0, (output_bytes + 3) // 4,
                                    reasoning_tokens=(reasoning_bytes + 3) // 4, source="estimated",
                                ) if prompt_tokens is not None else None
                                deps.bus.emit(ModelOutputPreview(
                                    state.turn_id, attempt, "progress", activity=activity, usage=estimated,
                                ))
                                last_activity = activity
                                next_update = now + 0.2
                        if isinstance(frame, ModelTextDelta) and frame.text:
                            deps.bus.emit(ModelOutputPreview(state.turn_id, attempt, "text", frame.text))
                        yield frame
                    completed = True
                finally:
                    if not completed:
                        deps.bus.emit(ModelOutputPreview(state.turn_id, attempt, "discard"))

            start_index = len(attempts)

            def settle_failure(previous: AttemptRecord) -> None:
                nonlocal claim_id, start_index
                if claim_id is not None and deps.budget is not None:
                    deps.budget.fail_model(claim_id, not_sent=proven_not_sent(previous))
                    claim_id = None
                _persist_attempts(deps, state, attempts, start_index)
                start_index = len(attempts)

            def stream_factory(
                req: WireRequest = req,
                use_tail: bool = use_tail,
            ) -> AsyncIterator[ModelEvent]:
                nonlocal claim_id, dispatched_at, preview_attempt
                if deps.budget is not None:
                    claim_id = deps.budget.start_model(
                        req, use_tail=use_tail and not dispatched_at,
                        authorize_dispatch=authorize_channel if channel_bound else None,
                    )
                else:
                    verify_channel()
                dispatched_at = time.time()
                preview_attempt = uuid4().hex
                return preview_stream(req, preview_attempt)

            if deps.retry_stream is None:
                # 单测/ScriptedAdapter 路径:不重试,也不产生尝试账(没有机制
                # 就没有第二本账);事件仍按同一形状 emit,UI 面不分支。
                try:
                    events = await collect_events(stream_factory())
                except Exception as exc:
                    if deps.budget is not None:
                        deps.budget.fail_model_exception(claim_id, exc)
                    raise
            else:
                floor = clock_floor(attempts, time.time())
                try:
                    if deps.budget is None:
                        events = await deps.retry_stream(stream_factory, attempts, floor)
                    else:
                        events = await deps.retry_stream(stream_factory, attempts, floor, on_failure=settle_failure)
                except Exception:
                    # 最终失败也要落一条 model_attempt(否则失败尝试从账上消失)。
                    _persist_attempts(deps, state, attempts, start_index)
                    raise
                output_started = any(
                    isinstance(event, (ModelTextDelta, ModelReasoningDelta, ModelToolCallDelta))
                    for event in events
                )
                attempts.append(
                    AttemptRecord(
                        attempt=len(attempts),
                        kind="ok",
                        retry_at=None,
                        dispatched_at=dispatched_at or time.time(),
                        output_started=output_started,
                        outcome="ok",
                    )
                )
                _persist_attempts(deps, state, attempts, start_index)
            resp = assemble_model_events(events)
            _emit_output_deltas(deps, state, events)
            last_content = resp.content
            # A declaration window owns one call per ID. Keep malformed declarations
            # for audit without opening a window or dispatching any of the calls.
            duplicate_calls = len({call.call_id for call in resp.tool_calls}) != len(resp.tool_calls)
            # Task 14:返回即所写(B12)——model_response 的 seq 就是本轮工具
            # 调用的声明窗口,审批 request/decision 按它绑定。
            seen_input = observed_seq
            entries = [_model_response_entry(
                resp, reject_calls=duplicate_calls,
                completion_input_seq=seen_input if not resp.tool_calls else None,
                reasoning_scope=req.reasoning_scope,
            )]
            appended = (
                deps.budget.settle_model(claim_id, resp.usage, entries)
                if deps.budget is not None else deps.store.append_items(state.thread_id, state.turn_id, entries)
            )
            window_seq = appended[0].seq
            deps.bus.emit(ModelOutputPreview(
                state.turn_id, preview_attempt, "commit", response_seq=window_seq, usage=resp.usage,
            ))
            deps.bus.emit(
                ModelResponseReceived(
                    turn_id=state.turn_id,
                    content_preview=resp.content[:_CONTENT_PREVIEW_CHARS],
                )
            )
            if duplicate_calls or not resp.tool_calls:
                # 步序 4:无调用或声明无效时收尾。T4 终态守卫(B14 对称性):
                # 与 cancel 同一清算协议——同缝 cancel 收敛(最后一跳流式期间
                # 到达的取消不被静默丢弃)+ 全组清算遗留未闭合窗口(常态零
                # entries:每轮工具全结算才推进到下一轮请求)。
                turn_items = deps.store.read_turn_items(state.turn_id)
                if _cancel_requested(turn_items, state.turn_id):
                    return _converge_cancelled(deps, state, resp.content, unknown_calls)
                if duplicate_calls:
                    return _finish_turn(
                        deps, state, TurnStatus.FAILED, "duplicate_tool_call_id", resp.content, unknown_calls,
                    )
                completion = await _complete_candidate(
                    deps, state, ctx, response_seq=window_seq, seen_input=seen_input, answer=resp.content,
                    reported_unknown=unknown_calls,
                )
                if completion is not None:
                    return completion
                continue
            # 步序 5:按声明顺序准入,只共享已通过管道检查的调用。
            calls = (_model_call(call, window_seq) for call in resp.tool_calls)
            results = await execute_batch(calls, ctx, verify_authority=verify_channel)
            for result in results:
                if result.status is ResultStatus.PAUSED:
                    return _paused_result(deps, state, last_content, unknown_calls)
                _note_unknown(result, unknown_calls)
            if any(result.status is ResultStatus.OUTCOME_UNKNOWN for result in results):
                if paused := _reconciliation_pause(
                    deps, state, last_content, deps.store.read_turn_items(state.turn_id),
                ):
                    return paused
            # 步序 6:一轮完整"请求+全部工具"算一步。
            state.steps += 1
            if state.steps >= deps.max_steps:
                return _finish_turn(
                    deps, state, TurnStatus.FAILED, "step_limit_exceeded", last_content, unknown_calls,
                )
    except ModelDispatchRefusedError as exc:
        if exc.reason == "cancel_requested":
            return _converge_cancelled(deps, state, last_content, unknown_calls)
        return _budget_paused(
            deps, state, Admission(False, exc.reason, exc.dimension), last_content, unknown_calls,
        )
    except asyncio.CancelledError:
        # A durable cancellation request can arrive from any client. Task shutdown alone
        # can also mean the caller, terminal, or background host is closing.
        return _interrupt_turn(deps, state, "executor_stopped", last_content, unknown_calls)
    except ModelUnavailableError as exc:
        reason = f"model_unavailable:{exc.failure.kind}: {exc}"
        if exc.reason_code is not None:
            reason = f"{reason} [{exc.reason_code}]"
        return _interrupt_turn(deps, state, reason, last_content, unknown_calls)
    except ChannelForbiddenError as exc:
        return _finish_turn(
            deps, state, TurnStatus.FAILED, f"{type(exc).__name__}: {exc}", last_content, unknown_calls,
        )
    except Exception as exc:  # noqa: BLE001 — stop ownership while leaving the original Turn recoverable
        return _interrupt_turn(deps, state, f"executor_error:{type(exc).__name__}", last_content, unknown_calls)
