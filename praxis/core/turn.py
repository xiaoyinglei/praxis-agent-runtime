"""Run a persisted Turn through model requests, tools, and completion checks.

The caller owns the execution lock. Committed model responses declare tools,
and the pipeline records dispatch and outcome under the declaration window.
An interruption releases ownership while keeping unresolved work and evidence.
A durable cancellation request and a terminal outcome settle open windows.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
from hashlib import sha256
from pathlib import Path
from sqlite3 import Connection
from typing import Literal
from uuid import uuid4

from praxis.core.agents import wait_for_child_activity
from praxis.core.approvals import pending_approval_summaries
from praxis.core.budget import Admission, BudgetTracker, close_model_claims
from praxis.core.compaction import (
    SUMMARY_MAX_OUTPUT_TOKENS,
    SUMMARY_PROMPT_MAX_CHARS,
    CompactionOutcome,
    maybe_compact,
)
from praxis.core.compensation import close_unresolved, unclosed_windows, unknown_tool_results
from praxis.core.completion import CompletionEvidence, evaluate_completion
from praxis.core.context import (
    operator_tool_result,
    tool_result_text,
)
from praxis.core.context_window import ContextWindow
from praxis.core.events import EventBus
from praxis.core.memory import MemorySnapshot
from praxis.core.pipeline import ExecCtx, SandboxCompiler, SandboxFinalizer, execute_batch, settle_hook
from praxis.core.recovery import mark_interrupted
from praxis.core.request import assemble_request
from praxis.core.results import ResumeAction as ResumeAction
from praxis.core.results import TurnResult as TurnResult
from praxis.core.results import pending_stop_hooks as pending_stop_hooks
from praxis.core.sampling import (
    attempt_records_from_items,
    emit_output_deltas,
    model_response_entry,
    persist_attempts,
    preview_stream,
)
from praxis.core.statemachine import TurnStatus, transition
from praxis.core.tool_discovery import step_tools
from praxis.core.working_state import WorkingState
from praxis.protocol.attachments import AttachmentRef
from praxis.protocol.channels import ChannelForbiddenError
from praxis.protocol.events import ModelOutputPreview, ModelResponseReceived
from praxis.protocol.hooks import HookSetup, HookSpec, hook_invocation_id, stop_hook_request
from praxis.protocol.items import Item, ItemKind
from praxis.protocol.json import JsonValue
from praxis.protocol.models import (
    ModelAdapter,
    ModelEvent,
    ModelReasoningDelta,
    ModelSettings,
    ModelTextDelta,
    ModelToolCall,
    ModelToolCallDelta,
    WireRequest,
    assemble_model_events,
    collect_events,
    response_termination,
)
from praxis.protocol.permission import ApprovalSummary, PermissionContext
from praxis.protocol.retry import (
    AttemptRecord,
    ModelDispatchRefusedError,
    ModelFailure,
    ModelUnavailableError,
    RetryingStream,
    clock_floor,
    proven_not_sent,
)
from praxis.protocol.skills import SkillCatalog
from praxis.protocol.tools import ResultStatus, Tool, ToolCall, ToolResult, args_digest
from praxis.protocol.workspaces import WorkspaceCheckpoints, WorkspaceMode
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
    thread_tail_seq_tx,
    turn_has_item_tx,
)
from praxis.store.turns import Turn, get_turn

_CONTENT_PREVIEW_CHARS = 200
_UNKNOWN_TOOL_ERROR_CODE = "unknown_tool"
_CHILD_WAIT_SECONDS = 60.0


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
    classify_failure: Callable[[BaseException], ModelFailure] | None = None
    command_status: Callable[[str], str] | None = None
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
    tool_mode: str = "auto"
    use_agent_instructions: bool = False
    worker_state: Callable[[Connection, Turn], tuple[int, int]] | None = None
    worker_mode: WorkspaceMode | None = None


@dataclass
class TurnState:
    """Identity of the running Turn. Usage comes from the persisted budget ledger."""

    turn_id: str
    thread_id: str


# ---------------------------------------------------------------------------
# 结果形状(无映射层,B15)
# ---------------------------------------------------------------------------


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


def _model_call(call: ModelToolCall, window_seq: int, basis: Mapping[str, JsonValue]) -> ToolCall:
    """模型路径调用一律携带声明窗口(审批绑定键,Task 14);None 仅限直调域。"""
    return ToolCall(
        tool_call_id=call.call_id, tool_name=call.name, arguments=call.arguments, window_seq=window_seq,
        request_basis=basis,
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


class _NewInputError(RuntimeError):
    """New steering and child results must reach the model before this candidate can finish."""


class _CompletionEvidenceChangedError(RuntimeError):
    """The ledger changed while completion proofs were being evaluated."""


def _new_input_tx(conn: Connection, deps: TurnDeps, state: TurnState, after_seq: int) -> str | None:
    incoming = read_thread_items_tx(
        conn, state.thread_id, after_seq=after_seq, kinds=(ItemKind.STEERING, ItemKind.CHILD_RESULT),
    )
    for item in eligible_channel_items_tx(
        conn, incoming, str(deps.workspace), state.thread_id, active_turn_id=state.turn_id,
    ):
        if item.turn_id in (None, state.turn_id):
            return item.kind
    return None


def _finish_turn(
    deps: TurnDeps, state: TurnState, status: TurnStatus, reason: str,
    output: str, unknown_calls: Sequence[str], *, input_after: int | None = None,
    evidence_token: tuple[int, int] | None = None,
) -> TurnResult:
    """Close tool and model windows in the same transaction as the terminal status."""
    closed_unknown: list[str] = []

    def settle(conn: Connection, turn: Turn) -> None:
        items = read_turn_items_tx(conn, turn.turn_id)
        if status is not TurnStatus.CANCELLED and _cancel_requested(items, turn.turn_id):
            raise _TerminalCancelledError
        if input_after is not None and (incoming := _new_input_tx(conn, deps, state, input_after)):
            raise _NewInputError(incoming)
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
    dimension = admission.dimension if admission.reason == "budget_exhausted" else None
    transition(deps.store, deps.bus, state.turn_id, status, reason=admission.reason, budget_dimension=dimension)
    return TurnResult(
        turn_id=state.turn_id,
        status=status,
        output=output,
        reason=admission.reason,
        pending_approvals=(),
        unknown_calls=tuple(unknown_calls),
        budget_dimension=dimension,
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


def _pending_response(items: Sequence[Item]) -> tuple[int, int, str] | None:
    """Read the last complete model candidate that has not been continued."""
    for item in reversed(items):
        if item.kind == ItemKind.COMPLETION_FEEDBACK:
            return None
        if item.kind == ItemKind.MODEL_RESPONSE:
            seen, answer = item.payload.get("completion_input_seq"), item.payload.get("content")
            reason = item.payload.get("finish_reason")
            invalid = item.payload.get("invalid_calls", 0)
            if (
                type(seen) is int and isinstance(answer, str) and isinstance(reason, str)
                and type(invalid) is int and item.payload.get("tool_calls") == ()
                and not item.payload.get("rejected_tool_calls")
                and item.payload.get("termination", "answer") == "answer"
                and response_termination(reason, answer, (), invalid) == "answer"
            ):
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
    if reason not in (ItemKind.STEERING, ItemKind.CHILD_RESULT) and any(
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
    def new_input() -> str | None:
        return deps.store.snapshot(lambda conn: _new_input_tx(conn, deps, state, seen_input))

    if incoming := new_input():
        return _continue_candidate(deps, state, items, response_seq, answer, reason=incoming, digest="")
    unknown = tuple(dict.fromkeys((
        *unknown_tool_results(items),
        *(entry.call.call_id for entry in unclosed_windows(items, deps.tools) if entry.started),
    )))
    if unknown:
        return _completion_pause(deps, state, "outcome_unknown", answer, unknown)

    # A foreground CLI closes its session after this answer. Hold the answer
    # while workers are producing results, then let the parent consume them.
    if "spawn_subagent" in deps.tools and any(i.kind == ItemKind.CHILD_ALLOCATION for i in items):
        deadline = asyncio.get_running_loop().time() + _CHILD_WAIT_SECONDS
        cursor = response_seq
        while True:
            children = await wait_for_child_activity(
                deps.store, state.thread_id, state.turn_id,
                timeout=deadline - asyncio.get_running_loop().time(), after=cursor,
            )
            cursor, cancelled, incoming = deps.store.snapshot(lambda conn: (
                thread_tail_seq_tx(conn, state.thread_id),
                turn_has_item_tx(conn, state.turn_id, ItemKind.CANCEL_REQUEST),
                _new_input_tx(conn, deps, state, seen_input),
            ))
            if cancelled:
                return _converge_cancelled(deps, state, answer, ())
            if incoming:
                return _continue_candidate(deps, state, items, response_seq, answer, reason=incoming, digest="")
            if not any(child.state == "running" for child in children):
                break
            if asyncio.get_running_loop().time() >= deadline:
                return _completion_pause(deps, state, "completion_waiting", answer)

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
    recorded = prior.payload if prior is not None else None

    def candidate_version(observed: CompletionEvidence) -> str:
        return observed.version or args_digest({"response_seq": response_seq, "evidence": observed.digest})

    def record(observed: CompletionEvidence, planned: tuple[str, ...]) -> None:
        nonlocal recorded
        payload: dict[str, JsonValue] = {
            "response_seq": response_seq, "seen_input": seen_input, "hooks": planned, **observed.payload(),
            "version": candidate_version(observed),
        }
        if recorded != payload:
            deps.store.append_items(state.thread_id, state.turn_id, [ItemEntry(ItemKind.COMPLETION_CANDIDATE, payload)])
            recorded = payload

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
            if incoming := _new_input_tx(conn, deps, state, seen_input):
                raise _NewInputError(incoming)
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
            if incoming := new_input():
                return _continue_candidate(deps, state, latest, response_seq, answer, reason=incoming, digest="")
            try:
                outcome = await settle_hook(ctx, hooks, spec, request, invocation, latest, prepare_start=prepare_stop)
            except _TerminalCancelledError:
                return _converge_cancelled(deps, state, answer, ())
            except _NewInputError as exc:
                return _continue_candidate(deps, state, latest, response_seq, answer, reason=str(exc), digest="")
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
                input_after=seen_input, evidence_token=token,
            )
        except _NewInputError as exc:
            return _continue_candidate(deps, state, items, response_seq, answer, reason=str(exc), digest="")
        except _CompletionEvidenceChangedError:
            continue
    return _completion_pause(deps, state, "completion_waiting", answer)


# ---------------------------------------------------------------------------
# 循环本体
# ---------------------------------------------------------------------------


def _resume_compaction(items: Sequence[Item]) -> tuple[int, str | None, bool]:
    """Recover the soft breaker and unspent continuation from the Turn journal."""
    failures = 0
    last_wire = None
    sampled = False
    for item in reversed(items):
        if item.kind == ItemKind.COMPACTION_BOUNDARY:
            return failures, last_wire, not sampled and not failures
        if item.kind == ItemKind.MODEL_BUDGET_CLAIM and item.payload.get("purpose") == "sampling":
            sampled = True
        if item.kind == ItemKind.MODEL_RESPONSE:
            sampled = True
        if item.kind == ItemKind.CONTEXT_DIAGNOSTIC and item.payload.get("reason") == "summary_rejected":
            failures += 1
            digest = item.payload.get("wire")
            if last_wire is None and not sampled and isinstance(digest, str):
                last_wire = digest
    return failures, last_wire, False


def _measure_candidate(
    build: Callable[..., tuple[WireRequest, dict[str, JsonValue], int | None]], history: list[Item],
) -> int:
    size = build(items=history)[2]
    if size is None:
        raise ValueError("replacement cannot be measured")
    return size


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
    cancelled_by_user / ``<异常类型>: <消息>``。

    显式预算由 BudgetTracker 统一结算，额度耗尽时可追加后续跑。
    """
    unknown_calls: list[str] = []
    last_content = ""
    # R-T3-7:保护尾豁免是**逐次 dispatch** 参数(旧 ensure_token_headroom 的
    # allow_protected 每次现算,从不锁存整 turn)。continuation 旗标一次性:
    # 压缩成功置位,下一次 admit 消费即复位——豁免只及紧随压缩的那次续作。
    compaction_continuation = False
    compacted_input_size: int | None = None
    overflow_ceiling: int | None = None
    overflows = failures = 0
    rejected: frozenset[int] = frozenset()
    turn = get_turn(deps.store, state.turn_id)
    query_workers = deps.worker_state
    window = deps.context_window if deps.context_window is not None else ContextWindow(state.thread_id)

    def live_context(conn: Connection) -> tuple[list[Item], list[Item], int, bool, Item | None]:
        authorize_channel(conn)
        raw, through = window.advance(conn, state.turn_id)
        eligible = eligible_channel_items_tx(
            conn, raw, str(deps.workspace), state.thread_id, active_turn_id=state.turn_id, is_context_window=True,
        )
        work.observe_window(conn, eligible)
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

        turn_items = deps.store.read_turn_items(state.turn_id)
        if _cancel_requested(turn_items, state.turn_id):
            return _converge_cancelled(deps, state, "", unknown_calls)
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
        resume_ctx = ctx
        if resume_calls:
            resumed_tools = step_tools(deps.tools, deps.permissions, deps.tool_mode)
            resume_ctx = replace(ctx, tools=resumed_tools.execution, deferred=resumed_tools.deferred)
        for result in await execute_batch(
            resume_calls, resume_ctx, verify_authority=verify_channel, reconciliation_pending=waiting_for_receipts,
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
        attempts = attempt_records_from_items(turn_items)
        work = WorkingState(state.turn_id, turn_items)
        failures, failed_wire, compaction_continuation = _resume_compaction(turn_items)
        while True:
            raw_window, items, observed_seq, cancelled, plan_item = deps.store.snapshot(live_context)
            # T4:cancel_request 与 steering 同缝——步边界读到取消事实即收敛
            # (全组清算 + CANCELLED),不再请求模型。跨进程取消在此生效。
            if cancelled:
                return _converge_cancelled(deps, state, last_content, unknown_calls)
            work.reads.retain(items)
            permissions = deps.refresh_permissions() if deps.refresh_permissions else deps.permissions
            step = step_tools(deps.tools, permissions, deps.tool_mode, work.discoveries)
            if (query_workers is not None and turn is not None and deps.use_agent_instructions
                    and any(t.definition.name == "spawn_subagent" for t in step.published)):
                work.worker_slots, work.assigned = deps.store.snapshot(
                    lambda conn: query_workers(conn, turn)
                )
            compact_limit = deps.compact_limit_tokens
            window_limit = deps.context_window_tokens
            omitted: set[str] = set()
            if overflow_ceiling is not None:
                compact_limit = min(compact_limit or overflow_ceiling, overflow_ceiling)

            build = partial(
                assemble_request, deps, adapter, state.turn_id, items=items, plan_item=plan_item,
                work=work, permissions=permissions, step=step, observed_seq=observed_seq, omitted=omitted,
            )
            req, basis, measured_tokens = build()
            if overflow_ceiling is not None:
                window_limit = min(window_limit or (overflow_ceiling + req.max_output_tokens),
                                   overflow_ceiling + req.max_output_tokens)
            # Evict older optional tools before summarizing work. Keep new selections
            # through compaction. Only the final request is charged and dispatched.
            for cold in step.removable:
                if measured_tokens is None or (
                    (not compact_limit or measured_tokens <= compact_limit)
                    and (not window_limit or measured_tokens + req.max_output_tokens <= window_limit)
                ):
                    break
                omitted.add(cold)
                req, basis, measured_tokens = build()
            over_hard = (
                measured_tokens is not None and window_limit is not None
                and measured_tokens + req.max_output_tokens > window_limit
            )
            use_tail = compaction_continuation
            compaction_continuation = False
            # Allow another useful batch to accumulate after a partial reduction.
            # Hard capacity and observed provider errors always take priority.
            last_size = next((i.payload.get("input_tokens_after") for i in reversed(items)
                              if i.kind == ItemKind.COMPACTION_BOUNDARY), None)
            trigger = compact_limit or 0
            if type(last_size) is int and window_limit is not None:
                trigger = max(trigger, last_size + min(trigger // 4, deps.summary_max_output_tokens))
            # Do not spend another summary on one fresh round while
            # the model is still using its working set. Hard capacity wins.
            if type(last_size) is int and not over_hard and compact_limit:
                rounds = 0
                for i in reversed(items):
                    if i.kind == ItemKind.COMPACTION_BOUNDARY:
                        break
                    if i.kind == ItemKind.MODEL_RESPONSE:
                        rounds += 1
                if rounds < 3:
                    trigger = max(trigger, last_size + compact_limit)
            # Same soft request after a crash or budget stop: do not pay
            # for a rejected replacement a second time.
            same_failure = bool(failed_wire and req.serialized_json and
                                sha256(req.serialized_json.encode()).hexdigest() == failed_wire)
            if (
                (over_hard or (failures < 3 and not same_failure)) and compact_limit and measured_tokens is not None
                and (measured_tokens > trigger or over_hard)
                and (compacted_input_size is None or (over_hard and measured_tokens < compacted_input_size))
            ):
                compacted_input_size = measured_tokens
                verify_channel()
                outcome = await maybe_compact(
                    measure_replacement=partial(_measure_candidate, build), urgent=over_hard, rejected=rejected,
                    classify_failure=deps.classify_failure,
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
                    failures = 0
                    failed_wire = None
                    rejected = frozenset()
                    compaction_continuation = True  # 豁免只及下一次 admit(续作)
                    continue
                if over_hard and not rejected and outcome and outcome.rejected:
                    rejected = outcome.rejected
                    compacted_input_size = None
                    continue
                if outcome is None or outcome.usage is not None:
                    failures += 1
                    if deps.budget is not None:
                        failed_wire = sha256(req.serialized_json.encode()).hexdigest() if req.serialized_json else None
                        deps.store.append_items(state.thread_id, state.turn_id, [
                            ItemEntry(ItemKind.CONTEXT_DIAGNOSTIC, {
                                "reason": "summary_rejected", "wire": failed_wire,
                                "input_tokens": measured_tokens, "urgent": over_hard,
                            }),
                        ])
                    # An empty or failed summary may already have consumed the
                    # frame seen by the original sampling request.
                    req, basis, measured_tokens = build()
            if over_hard and window_limit is not None:
                # No further history can be compacted. Never truncate a schema or
                # promise an unavailable operation. Let the model narrow its selection.
                for selected in reversed(step.published):
                    name = selected.definition.name
                    if name not in step.deferred or name in omitted:
                        continue
                    omitted.add(name)
                    req, basis, measured_tokens = build(capacity_notice=True)
                    if measured_tokens is not None and measured_tokens + req.max_output_tokens <= window_limit:
                        over_hard = False
                        break
            if over_hard:
                deps.store.append_items(state.thread_id, state.turn_id, [
                    ItemEntry(ItemKind.CONTEXT_DIAGNOSTIC, {
                        "reason": "capacity", "input_tokens": measured_tokens, "window_tokens": window_limit,
                        "output_reserve": req.max_output_tokens, "published_tools": len(req.tools),
                        "protected_messages": sum(i.kind in (ItemKind.USER_MESSAGE, ItemKind.STEERING)
                                                  and i.turn_id == state.turn_id for i in items),
                    }),
                ])
            if over_hard and overflow_ceiling is not None:
                return _interrupt_turn(deps, state, "context_overflow_no_progress", last_content, unknown_calls)
            if over_hard:
                return _interrupt_turn(deps, state, "context_window_exceeded", last_content, unknown_calls)
            compacted_input_size = None
            rejected = frozenset()
            # core 只走流式(D1);complete() 也由同一条 stream 装配派生。
            # 重试机制由 composition 以结构签名注入:core 不认识
            # openai/httpx,只认识"给工厂、已有尝试、clock floor,拿回事件"。
            # 每次适配器调用各记一个派发时刻,成功记录用它作为 dispatched_at。
            dispatched_at = 0.0
            claim_id: str | None = None
            preview_attempt = ""

            start_index = len(attempts)

            def settle_failure(previous: AttemptRecord) -> None:
                nonlocal claim_id, start_index
                if claim_id is not None and deps.budget is not None:
                    deps.budget.fail_model(claim_id, not_sent=proven_not_sent(previous))
                    claim_id = None
                persist_attempts(deps, state, attempts, start_index)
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
                return preview_stream(deps, state, adapter, req, preview_attempt)

            try:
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
                        persist_attempts(deps, state, attempts, start_index)
                        raise
            except ModelUnavailableError as exc:
                if (exc.failure.kind != "context_overflow" or exc.failure.output_started or measured_tokens is None
                        or measured_tokens <= 1 or overflows >= 2):
                    raise
                # Force a strictly smaller replacement, never replay tool side effects.
                overflows += 1
                overflow_ceiling = measured_tokens - 1
                compacted_input_size = None
                failures = 0
                continue
            overflows = 0
            overflow_ceiling = None
            if deps.retry_stream is not None:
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
                persist_attempts(deps, state, attempts, start_index)
            resp = assemble_model_events(events)
            emit_output_deltas(deps, state, events)
            last_content = resp.content
            # A declaration window owns one call per ID. Keep malformed declarations
            # for audit without opening a window or dispatching any of the calls.
            termination = resp.termination
            # Task 14:返回即所写(B12)——model_response 的 seq 就是本轮工具
            # 调用的声明窗口,审批 request/decision 按它绑定。
            seen_input = observed_seq
            entries = [model_response_entry(
                resp, reject_calls=termination != "tools" and bool(resp.tool_calls),
                completion_input_seq=seen_input if termination == "answer" else None,
                reasoning_scope=req.reasoning_scope, request_basis=basis,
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
            if termination != "tools":
                # 步序 4:无调用或声明无效时收尾。T4 终态守卫(B14 对称性):
                # 与 cancel 同一清算协议——同缝 cancel 收敛(最后一跳流式期间
                # 到达的取消不被静默丢弃)+ 全组清算遗留未闭合窗口(常态零
                # entries:每轮工具全结算才推进到下一轮请求)。
                turn_items = deps.store.read_turn_items(state.turn_id)
                if _cancel_requested(turn_items, state.turn_id):
                    return _converge_cancelled(deps, state, resp.content, unknown_calls)
                if termination in ("model_output_truncated", "model_stream_incomplete"):
                    return _interrupt_turn(deps, state, termination, resp.content, unknown_calls)
                if termination != "answer":
                    return _finish_turn(deps, state, TurnStatus.FAILED, termination, resp.content, unknown_calls)
                completion = await _complete_candidate(
                    deps, state, ctx, response_seq=window_seq, seen_input=seen_input, answer=resp.content,
                    reported_unknown=unknown_calls,
                )
                if completion is not None:
                    return completion
                continue
            # 步序 5:按声明顺序准入,只共享已通过管道检查的调用。
            calls = (_model_call(call, window_seq, basis) for call in resp.tool_calls)
            step_ctx = replace(ctx, tools=step.execution, deferred=step.deferred)
            results = await execute_batch(calls, step_ctx, verify_authority=verify_channel)
            for result in results:
                if result.status is ResultStatus.PAUSED:
                    return _paused_result(deps, state, last_content, unknown_calls)
                _note_unknown(result, unknown_calls)
            if any(result.status is ResultStatus.OUTCOME_UNKNOWN for result in results):
                if paused := _reconciliation_pause(
                    deps, state, last_content, deps.store.read_turn_items(state.turn_id),
                ):
                    return paused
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
