"""Execute each tool declaration through one durable admission path.

Preparation resolves the published tool, normalized arguments and effects.
Permission checks and approvals bind those facts to the declaration window.
Only a committed dispatch may start a runner or release another shared read.
Workspace writes recheck targets under the lock and after any checkpoint.
The final receipt links back to that dispatch, including for budgeted web calls.
"""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import Path
from sqlite3 import Connection
from typing import cast
from uuid import uuid4

from praxis.core import permission
from praxis.core.budget import WEB_DISPATCH_ACCOUNTING, WEB_REQUEST_BUDGET_EXCEEDED, WEB_TOOL_NAMES, BudgetTracker
from praxis.core.checkpoints import checkpoint_payload
from praxis.core.compensation import settlement_outcome
from praxis.core.events import EventBus
from praxis.core.instructions import instruction_scopes, project_instructions
from praxis.core.locks import WorkspaceWriteLock
from praxis.core.statemachine import TurnStatus, transition
from praxis.core.tool_discovery import matches_published_revision, registration
from praxis.core.tool_output import artifact_notice
from praxis.protocol.budget_facts import BROWSER_TOOL_NAMES
from praxis.protocol.events import ApprovalRequested, ToolFinished, ToolStarted
from praxis.protocol.floor import host_private_paths
from praxis.protocol.hooks import (
    HookEvent,
    HookOutcome,
    HookSetup,
    HookSpec,
    fold_hook_items,
    hook_invocation_id,
)
from praxis.protocol.items import Item, ItemKind
from praxis.protocol.json import JsonValue, canonical_json, thaw_json
from praxis.protocol.messages import Missing, ToolCall, ToolError, ToolResult
from praxis.protocol.permission import APPROVAL_MODE_KEY, Decision, HookDecision, PermissionContext
from praxis.protocol.policy import resolve_policy
from praxis.protocol.sandbox import SandboxRefusal, SandboxSpec, ToolExecContext, sandbox_workspace_writable
from praxis.protocol.tools import (
    BoundCall,
    CancellationMode,
    ExecutionError,
    InterruptBehavior,
    ResolvedUse,
    ResultStatus,
    Tool,
    ToolEffect,
    ToolReturn,
    ToolValidationError,
    args_digest,
)
from praxis.protocol.workspaces import CheckpointError, WorkspaceCheckpoint, WorkspaceCheckpoints
from praxis.store.approval_state import has_approval_steering_tx
from praxis.store.artifacts import ArtifactStore
from praxis.store.log import (
    ItemEntry,
    Store,
    append_items_tx,
    read_items_at_sequences_tx,
    tool_pending_requests_tx,
    tool_state_tx,
)
from praxis.store.tool_records import DECLARATIONS, snapshot
from praxis.store.tool_state import (
    ToolState,
    read_active_skills_tx,
    read_declared_call_tx,
    read_preimages_tx,
    read_tool_cancel_seq_tx,
    read_tool_hook_tx,
)
from praxis.store.turns import Turn

_MAX_ERROR_MESSAGE_CHARS = 512
_MAX_SHARED_TOOL_CALLS = 10
_SHARED_EFFECTS = frozenset({ToolEffect.READ_WORKSPACE, ToolEffect.EXECUTE_PROCESS})
# 外部化时 item 里保留的头部片段上限(字节;按 UTF-8 边界切,见 _finalize)。
_ARTIFACT_HEAD_BYTES = 2_048

# The session binds the platform sandbox once and reuses it for each dispatch.
type SandboxCompiler = Callable[[PermissionContext, ResolvedUse, Path], SandboxSpec]
type SandboxFinalizer = Callable[[SandboxSpec, Path], None]


@dataclass(frozen=True)
class DispatchContext:
    """Runtime bindings shared by every tool in one declaration window."""

    store: Store
    bus: EventBus
    workspace: Path
    tools: Mapping[str, Tool]
    permissions: PermissionContext
    turn_id: str
    thread_id: str
    compile_sandbox: SandboxCompiler | None = None
    finalize_sandbox: SandboxFinalizer | None = None
    # Without a store, oversized results keep only a UTF-8-safe preview.
    artifacts: ArtifactStore | None = None
    hooks: HookSetup | None = None
    # Web and browser quota is reserved in the dispatch transaction.
    budget: BudgetTracker | None = None
    authorize_dispatch: Callable[[Connection], None] | None = None
    refresh_permissions: Callable[[], PermissionContext] | None = None
    reconcile_workspace_writers: Callable[[int], bool] | None = None
    checkpoints: WorkspaceCheckpoints | None = None
    delivery_enabled: bool = False
    discoverable_names: frozenset[str] = frozenset()
    parent_dispatch: str | None = None

    @cached_property
    def policy_revision(self) -> str:
        """A new permission snapshot always gets its own approval revision."""
        return self.permissions.policy.revision

    def verify_authority(self) -> None:
        """Recheck the channel after a wait. Dispatch also checks it inside the write transaction."""
        if self.authorize_dispatch is not None:
            self.store.snapshot(self.authorize_dispatch)


ExecCtx = DispatchContext  # Compatibility for existing low-level callers.


def _bounded(message: str) -> str:
    text = " ".join(message.split())[:_MAX_ERROR_MESSAGE_CHARS]
    return text.encode("utf-8", errors="replace").decode("utf-8")


def _json_field(value: JsonValue) -> JsonValue:
    """thaw_json 的静态返回类型含 list(_MutableJsonValue),而 JsonValue 用 tuple 表达
    序列——thaw 产物随后只进 json.dumps,两者 JSON 等价,cast 是形式桥。"""
    return cast("JsonValue", thaw_json(value))


@dataclass(frozen=True, slots=True)
class Receipt:
    """The host binds results to a call. A pending approval has no tool result."""

    call_id: str
    name: str
    status: ResultStatus
    output: JsonValue | Missing = Missing.OUTPUT
    error: ToolError | None = None
    evidence: Mapping[str, JsonValue] = field(default_factory=dict)

    @classmethod
    def bind(cls, call: ToolCall, value: ToolReturn) -> Receipt:
        return cls(call.call_id, call.name, value.status, value.output, value.error, value.evidence)

    def public(self) -> ToolResult:
        if self.status == ResultStatus.PAUSED:
            raise ValueError("pending approval has no result")
        error = ToolError(self.error.code, self.error.message) if self.error else None
        return ToolResult(self.call_id, self.output, error)


def _effect_names(use: ResolvedUse) -> tuple[str, ...]:
    return tuple(sorted(effect.value for effect in use.effects))


def _target_dicts(use: ResolvedUse) -> tuple[dict[str, JsonValue], ...]:
    entries: list[dict[str, JsonValue]] = []
    for target in use.targets:
        entry: dict[str, JsonValue] = {"kind": target.kind, "value": target.value}
        if target.lexical_path is not None:
            entry["lexical_path"] = target.lexical_path
        entries.append(entry)
    return tuple(entries)


def _error_result(call: BoundCall, *, status: ResultStatus, error_code: str, message: str) -> Receipt:
    error = ToolError(error_code, _bounded(message) or error_code)
    return Receipt(call.call_id, call.name, status, error=error)


def _finalize(
    raw: ToolReturn,
    *,
    call: BoundCall,
    tool: Tool,
    artifacts: ArtifactStore | None = None,
) -> Receipt:
    """Store oversized output once and return a bounded UTF-8 preview."""
    # Artifact references are host-issued. Runner evidence cannot mint one.
    if any(key.startswith("artifact_") for key in raw.evidence):
        raw = replace(raw, evidence={k: v for k, v in raw.evidence.items() if not k.startswith("artifact_")})
    if isinstance(raw.output, Missing):
        return Receipt.bind(call, raw)
    encoded = (raw.output if isinstance(raw.output, str) else canonical_json(raw.output)).encode()
    limit = tool.max_model_output_bytes
    if len(encoded) <= limit:
        return Receipt.bind(call, raw)
    evidence = dict(raw.evidence)
    evidence["output_bytes"] = len(encoded)
    evidence["output_truncated"] = True
    note = "\n[output truncated]"
    if len(note.encode()) > limit:
        note = "…" if limit >= 3 else "." * limit
    head_budget = limit - len(note.encode())
    if artifacts is not None:
        try:
            digest = artifacts.put(encoded)
        except OSError:
            evidence["artifact_unavailable"] = True
        else:
            evidence.update(artifact_digest=digest, artifact_bytes=len(encoded))
            notice = artifact_notice(digest, len(encoded))
            if len(notice.encode()) <= limit:
                note = notice
            head_budget = min(_ARTIFACT_HEAD_BYTES, limit - len(note.encode()))
    head = encoded[:head_budget].decode("utf-8", errors="ignore")
    return Receipt.bind(call, replace(raw, output=head + note, evidence=evidence))


@dataclass(frozen=True, slots=True)
class _PreparedCall:
    """The same validated arguments and resolved effects drive approval and dispatch."""

    call: BoundCall
    tool: Tool
    input: Mapping[str, JsonValue]
    use: ResolvedUse
    digest: str


def _call_entry(prepared: _PreparedCall) -> ItemEntry:
    call, tool, use = prepared.call, prepared.tool, prepared.use
    payload: dict[str, JsonValue] = {
        "declaration_seq": call.declaration_seq,
        "call_id": call.call_id,
        "name": tool.definition.name,
        "input": _json_field(prepared.input),
        "effects": _effect_names(use),
        "targets": _target_dicts(use),
        "input_hash": prepared.digest,
        "idempotent": tool.idempotent,
        "source": tool.source.value,
    }
    return ItemEntry(kind=ItemKind.TOOL_DISPATCH, payload=payload)


def tool_result_entry(
    result: Receipt,
    *,
    declaration_seq: int,
    web_dispatch: bool = False,
    dispatch_item_id: str | None = None,
) -> ItemEntry:
    payload: dict[str, JsonValue] = {
        "declaration_seq": declaration_seq,
        "call_id": result.call_id,
        "name": result.name,
        "status": result.status.value,
        **result.public().value(),
    }
    if dispatch_item_id is not None and result.evidence:
        payload["evidence"] = result.evidence
    if web_dispatch:
        payload[WEB_DISPATCH_ACCOUNTING] = True
    if dispatch_item_id is not None:
        payload["dispatch_id"] = dispatch_item_id
    return ItemEntry(kind=ItemKind.TOOL_RESULT, payload=payload)


def _policy_snapshot(ctx: DispatchContext) -> dict[str, object]:
    permissions = ctx.permissions
    return {
        "policy": permissions.policy.model_dump(mode="json"),
        "mode": permissions.mode,
        "ceilings": [p.model_dump(mode="json") for p in permissions.ceilings],
        "session": [r.model_dump(mode="json") for r in permissions.session_rules],
        "once": [r.model_dump(mode="json") for r in permissions.once_rules],
        "always": [r.model_dump(mode="json") for r in permissions.always_rules],
        "external_read_dirs": permissions.external_read_dirs,
        "desktop_approval": permissions.desktop_approval,
    }


def _append_result_item(
    ctx: DispatchContext,
    result: Receipt,
    *,
    declaration_seq: int,
    dispatch_item_id: str | None = None,
    access: ResolvedUse | None = None,
    approval_seq: int | None = None,
    instruction_scopes: tuple[str, ...] | None = None,
) -> None:
    entry = tool_result_entry(
        result,
        web_dispatch=ctx.budget is not None and result.name in WEB_TOOL_NAMES,
        declaration_seq=declaration_seq,
        dispatch_item_id=dispatch_item_id,
    )

    def commit(conn: Connection) -> None:
        fields: dict[str, JsonValue] = {}
        if result.status == ResultStatus.DENIED:
            fields["permission"] = {
                "decision": "deny",
                "policy_version": snapshot(conn, _policy_snapshot(ctx)),
                "reason": result.error.message if result.error else "Permission denied",
                **({"approval_seq": approval_seq} if approval_seq is not None else {}),
            }
            if access is not None:
                fields["access"] = {"effects": _effect_names(access), "targets": _target_dicts(access)}
        if instruction_scopes is not None:
            fields["instruction_scopes"] = instruction_scopes
        receipt = replace(entry, payload={**entry.payload, **fields})
        (written,) = append_items_tx(conn, ctx.thread_id, ctx.turn_id, [receipt])
        window = read_declared_call_tx(conn, ctx.turn_id, result.call_id, declaration_seq)
        if window is None or window.result_seq != written.seq:
            raise ValueError("result does not close the active tool dispatch")

    ctx.store.transact(commit)


# Each hook has a durable invocation ID. Approval retries reuse settled hooks.
# Keep the most severe post-hook observation without rewriting the tool outcome.
_POST_SEVERITY: dict[str, int] = {
    "allowed": 0,
    "observed": 1,
    "unknown": 2,
    "unavailable": 3,
    "error": 4,
    "timeout": 5,
    "blocked": 6,
}


def _matching_hook_specs(
    hooks: HookSetup, event: HookEvent, tool_name: str, effects: frozenset[ToolEffect]
) -> tuple[HookSpec, ...]:
    """选择器语义:空 tool_names/effects = 该轴不筛选(与加载期约定一致)。"""
    effect_names = {effect.value for effect in effects}
    return tuple(
        spec
        for spec in hooks.specs
        if spec.event == event
        and (not spec.tool_names or tool_name in spec.tool_names)
        and (not spec.effects or not spec.effects.isdisjoint(effect_names))
    )


def _hook_request(
    ctx: DispatchContext,
    call: BoundCall,
    tool_name: str,
    use: ResolvedUse,
    args: Mapping[str, JsonValue],
    invocation_id: str,
    event: HookEvent,
) -> dict[str, JsonValue]:
    """PostToolUse observes the result before the final receipt has an item ID."""
    return {
        "event": event,
        "invocation_id": invocation_id,
        "thread_id": ctx.thread_id,
        "turn_id": ctx.turn_id,
        "workspace": str(ctx.workspace.expanduser().resolve()),
        "declaration_seq": call.declaration_seq,
        "call_id": call.call_id,
        "name": tool_name,
        "input": _json_field(args),
        "effects": _effect_names(use),
        "input_revision": ctx.policy_revision,
    }


def _append_hook_item(
    ctx: DispatchContext,
    *,
    invocation_id: str,
    event: HookEvent,
    hook: str,
    phase: str,
    status: str | None = None,
    feedback: str = "",
    prepare: Callable[[Connection], None] | None = None,
) -> None:
    """started = 最小相位载荷;settled 携带结论(status/feedback)。"""
    payload: dict[str, JsonValue] = {
        "invocation_id": invocation_id,
        "event": event,
        "hook": hook,
        "phase": phase,
    }
    if status is not None:
        payload["status"] = status
        payload["feedback"] = feedback
    entry = ItemEntry(kind=ItemKind.HOOK_INVOCATION, payload=payload)
    if prepare is None:
        ctx.store.append_items(ctx.thread_id, ctx.turn_id, [entry])
        return

    def write(conn: Connection) -> None:
        prepare(conn)
        append_items_tx(conn, ctx.thread_id, ctx.turn_id, [entry])

    ctx.store.transact(write)


async def settle_hook(
    ctx: DispatchContext,
    hooks: HookSetup,
    spec: HookSpec,
    request: Mapping[str, JsonValue],
    invocation_id: str,
    items: Sequence[Item] | None = None,
    *,
    prepare_start: Callable[[Connection], None] | None = None,
) -> HookOutcome:
    """一次 hook 调用的幂等结算:已 settled ⇒ 复用(0 spawn),否则 spawn 并落账。

    外层 ``CancelledError``:先写 ``settled status="unknown"`` 再原样上抛——
    进程是否已产生副作用不可知,恢复面必须 fail-closed 而不是假装没发生。
    """
    folded = (
        fold_hook_items(items, invocation_id) if items is not None
        else ctx.store.snapshot(lambda conn: read_tool_hook_tx(conn, ctx.turn_id, invocation_id))
    )
    if folded is not None:
        return folded
    _append_hook_item(
        ctx,
        invocation_id=invocation_id,
        event=spec.event,
        hook=spec.name,
        phase="started",
        prepare=prepare_start,
    )
    try:
        outcome = await hooks.spawn(spec, request)
    except asyncio.CancelledError:
        _append_hook_item(
            ctx,
            invocation_id=invocation_id,
            event=spec.event,
            hook=spec.name,
            phase="settled",
            status="unknown",
            feedback="outer cancellation",
        )
        raise
    _append_hook_item(
        ctx,
        invocation_id=invocation_id,
        event=spec.event,
        hook=spec.name,
        phase="settled",
        status=outcome.status,
        feedback=outcome.feedback,
    )
    return outcome


async def _pre_hook_decisions(
    ctx: DispatchContext, hooks: HookSetup, prepared: _PreparedCall,
) -> tuple[HookDecision, ...]:
    """Pre-hooks can narrow permission. An allowed hook never grants permission."""
    call, tool, use = prepared.call, prepared.tool, prepared.use
    args, digest = prepared.input, prepared.digest
    decisions: list[HookDecision] = []
    for spec in _matching_hook_specs(hooks, "PreToolUse", tool.definition.name, use.effects):
        invocation_id = hook_invocation_id(ctx.turn_id, "PreToolUse", spec.name, digest)
        request = _hook_request(
            ctx, call, tool.definition.name, use, args, invocation_id, "PreToolUse"
        )
        outcome = await settle_hook(ctx, hooks, spec, request, invocation_id)
        if outcome.status != "allowed":
            decisions.append(
                HookDecision(
                    source=f"{spec.name}:{outcome.status}",
                    verdict="deny",
                    feedback=outcome.feedback,
                )
            )
    return tuple(decisions)


async def _apply_post_hooks(
    ctx: DispatchContext,
    hooks: HookSetup,
    prepared: _PreparedCall,
    raw: ToolReturn,
) -> ToolReturn:
    """Post-hooks only contribute metadata to the raw receipt."""
    call, tool, use = prepared.call, prepared.tool, prepared.use
    args, digest = prepared.input, prepared.digest
    summary: HookOutcome | None = None
    for spec in _matching_hook_specs(hooks, "PostToolUse", tool.definition.name, use.effects):
        invocation_id = hook_invocation_id(ctx.turn_id, "PostToolUse", spec.name, digest)
        request = _hook_request(
            ctx, call, tool.definition.name, use, args, invocation_id, "PostToolUse"
        )
        outcome = await settle_hook(ctx, hooks, spec, request, invocation_id)
        if summary is None or _POST_SEVERITY[outcome.status] > _POST_SEVERITY[summary.status]:
            summary = outcome
    if summary is None:
        return raw
    metadata: dict[str, JsonValue] = dict(raw.evidence)
    metadata["post_tool_hook"] = {
        "status": summary.status,
        "feedback": _bounded(summary.feedback),
    }
    return replace(raw, evidence=metadata)


def _decision_reason(item: Item) -> str:
    reason = item.payload.get("reason")
    if isinstance(reason, str) and reason:
        return reason
    return f"approval_decision {item.payload.get('decision')} bound to args digest"


def _bound_decision_valid(bound: Item, digest: str, policy_revision: str, declaration_seq: int) -> bool:
    """Require the original argument digest, policy revision and declaration window, including on replay."""
    return (
        bound.payload.get("input_hash") == digest
        and bound.payload.get("policy_revision") == policy_revision
        and "declaration_seq" in bound.payload
        and bound.payload["declaration_seq"] == declaration_seq
    )


def _pause_for_approval(
    ctx: DispatchContext,
    prepared: _PreparedCall,
    *,
    decision: Decision,
    invalidated: bool = False,
) -> Receipt:
    call, tool, use = prepared.call, prepared.tool, prepared.use
    args, digest = prepared.input, prepared.digest
    reviewable = decision.reviewable and (
        bool(use.network_domains) or (
            tool.definition.name in WEB_TOOL_NAMES and ToolEffect.NETWORK in use.effects
        )
    )
    targets = _target_dicts(use)

    def find_or_create_request(conn: Connection, turn: Turn) -> int:
        if ctx.authorize_dispatch is not None:
            ctx.authorize_dispatch(conn)
        if refusal := _cancelled_call(tool_state_tx(conn, ctx.turn_id, ctx.thread_id, call), call):
            raise _ToolDispatchCancelledError(refusal)
        requests = tool_pending_requests_tx(conn, turn.turn_id, turn.thread_id, call, digest, ctx.policy_revision)
        for item in requests:
            if (
                item.payload.get("tool_binding") == tool.approval_binding
                and item.payload.get("targets") == targets
                and item.payload.get("reviewable", False) == reviewable
                and item.payload.get(APPROVAL_MODE_KEY, ctx.permissions.mode) == ctx.permissions.mode
            ):
                return item.seq
        payload: dict[str, JsonValue] = {
            "call_id": call.call_id,
            "name": tool.definition.name,
            "input": _json_field(args),
            "effects": _effect_names(use),
            "targets": targets,
            "input_hash": digest,
            "policy_revision": ctx.policy_revision,
            "permission": {
                "decision": "ask",
                "reason": decision.reason or "Approval required",
                "policy_version": snapshot(conn, _policy_snapshot(ctx)),
            },
            "reviewable": reviewable,
            APPROVAL_MODE_KEY: ctx.permissions.mode,
            "declaration_seq": call.declaration_seq,
        }
        if invalidated:
            payload["reason"] = "stale_revision"
        if tool.approval_binding is not None:
            payload["tool_binding"] = tool.approval_binding
        return append_items_tx(conn, turn.thread_id, turn.turn_id, [
            ItemEntry(kind=ItemKind.APPROVAL_REQUEST, payload=payload),
        ])[0].seq

    try:
        transition(
            ctx.store, ctx.bus, ctx.turn_id, TurnStatus.PAUSED,
            reason="approval_required", approval_request_seq=find_or_create_request,
        )
    except _ToolDispatchCancelledError as exc:
        return exc.result
    ctx.bus.emit(
        ApprovalRequested(
            turn_id=ctx.turn_id,
            call_id=call.call_id,
            tool_name=tool.definition.name,
            args_digest=digest,
        )
    )
    return Receipt(call.call_id, call.name, ResultStatus.PAUSED)


def _tool_state(ctx: DispatchContext, call: BoundCall) -> ToolState:
    return ctx.store.snapshot(lambda conn: tool_state_tx(conn, ctx.turn_id, ctx.thread_id, call))


def _cancel_refusal(ctx: DispatchContext, state: ToolState, call: BoundCall) -> Receipt | None:
    return _cancelled_call(state, call)


def _cancelled_call(state: ToolState, call: BoundCall) -> Receipt | None:
    declaration = state.declaration
    if declaration is None or declaration.window_seq >= state.cancel_seq:
        return None
    status, text = settlement_outcome(declaration.dispatch_item_id is not None, text_for="cancelled")
    return _error_result(call, status=status, error_code=status.value, message=text)


@dataclass(frozen=True)
class _BatchAdmission:
    wait_for_earlier: Callable[[], Awaitable[None]]
    reconciliation_pending: Callable[[], bool]
    shared_dispatch: asyncio.Future[None]


class _ToolAwaitingReconciliationError(RuntimeError):
    """Dispatch was deferred while a preceding outcome is unresolved."""


def _has_execution_hooks(ctx: DispatchContext, prepared: _PreparedCall) -> bool:
    if ctx.hooks is None:
        return False
    name, effects = prepared.call.name, prepared.use.effects
    return bool(
        _matching_hook_specs(ctx.hooks, "PreToolUse", name, effects)
        or _matching_hook_specs(ctx.hooks, "PostToolUse", name, effects)
    )


def _supports_shared_execution(ctx: DispatchContext, prepared: _PreparedCall) -> bool:
    tool, use = prepared.tool, prepared.use
    if not tool.concurrency_safe or not use.effects <= _SHARED_EFFECTS:
        return False
    if tool.cancellation_mode is CancellationMode.REMOTE_BEST_EFFORT:
        return False
    if ToolEffect.EXECUTE_PROCESS in use.effects and not use.process_read_only:
        return False
    return not _has_execution_hooks(ctx, prepared)


def _reconciliation_safe(ctx: DispatchContext, prepared: _PreparedCall) -> bool:
    """Only replay declared local reads while a prior outcome is unresolved."""
    return (
        prepared.tool.idempotent
        and prepared.use.effects <= {ToolEffect.READ_WORKSPACE}
        and not _has_execution_hooks(ctx, prepared)
    )


async def execute_batch(
    calls: Iterable[BoundCall],
    ctx: DispatchContext,
    *,
    reconciliation_pending: bool = False,
) -> list[Receipt]:
    """Admit in declaration order, keeping an exclusive barrier between shared groups."""
    tasks: list[asyncio.Task[Receipt | None]] = []
    running: set[asyncio.Task[Receipt | None]] = set()

    def observe(task: asyncio.Task[Receipt | None]) -> Receipt | None:
        nonlocal reconciliation_pending
        result = task.result()
        if result is not None and result.status is ResultStatus.OUTCOME_UNKNOWN:
            reconciliation_pending = True
        return result

    async def execute_one(call: BoundCall, admission: _BatchAdmission) -> Receipt | None:
        try:
            return await execute(call, ctx, admission=admission)
        except _ToolAwaitingReconciliationError:
            return None

    owner = asyncio.current_task()
    assert owner is not None
    monitor: asyncio.Task[None] | None = None

    async def watch_cancel() -> None:
        # Local control also signals the owner immediately. This observes requests
        # written by another process while the owner is waiting or running tools.
        try:
            while True:
                await asyncio.sleep(0.05)
                if ctx.store.snapshot(lambda conn: read_tool_cancel_seq_tx(conn, ctx.turn_id)):
                    owner.cancel()
                    return
        except Exception:
            owner.cancel()
            raise

    async def wait_for_earlier() -> None:
        if running:
            await asyncio.wait(running)
            for task in running:
                observe(task)
            running.clear()
            ctx.verify_authority()

    try:
        for call in calls:
            if monitor is None:
                monitor = asyncio.create_task(watch_cancel())
            if len(running) == _MAX_SHARED_TOOL_CALLS:
                finished, running = await asyncio.wait(running, return_when=asyncio.FIRST_COMPLETED)
                for task in finished:
                    observe(task)
            ctx.verify_authority()
            shared_dispatch = asyncio.get_running_loop().create_future()
            admission = _BatchAdmission(wait_for_earlier, lambda: reconciliation_pending, shared_dispatch)
            task = asyncio.create_task(execute_one(call, admission))
            tasks.append(task)
            # Permission, budget and durable dispatch all precede the shared signal.
            # An exclusive or blocked call only advances the queue when it returns.
            await asyncio.wait((task, shared_dispatch), return_when=asyncio.FIRST_COMPLETED)
            if task.done():
                result = observe(task)
                if result is not None and result.status is ResultStatus.PAUSED:
                    break
            else:
                running.add(task)
        await wait_for_earlier()
        return [result for task in tasks if (result := task.result()) is not None]
    except BaseException:
        # Turn compensation must run only after all owned tool cleanup has stopped.
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            await _drain_task(asyncio.gather(*tasks, return_exceptions=True))
        raise
    finally:
        if monitor is not None:
            monitor.cancel()
            with suppress(asyncio.CancelledError):
                await _drain_task(monitor)


def stale_request_scopes(
    ctx: DispatchContext,
    call: BoundCall,
    tool: Tool,
    use: ResolvedUse,
) -> tuple[str, ...] | None:
    """Read current publication and steering. Even an empty scope tuple can be stale."""
    basis = call.request
    if basis is None:
        return None
    scopes = instruction_scopes(ctx.workspace, use)
    _, current = project_instructions(ctx.workspace, ctx.tools.get("read"), ctx.permissions, scopes)
    published = basis.get("instruction_versions")
    seen = basis.get("through_seq")
    if (
        matches_published_revision(basis, tool)
        and isinstance(published, Mapping)
        and {key: value for key, value in published.items() if key in scopes} == current
        and type(seen) is int
        and not ctx.store.snapshot(
            lambda conn: has_approval_steering_tx(conn, ctx.thread_id, ctx.turn_id, seen),
        )
    ):
        return None
    return tuple(current)


def _record_request_change(ctx: DispatchContext, call: BoundCall, scopes: tuple[str, ...]) -> Receipt:
    status, _ = settlement_outcome(call.retry_of is not None, text_for="interrupted")
    result = _error_result(
        call,
        status=status,
        error_code="request_changed",
        message="Request changed. Review current instructions, input and tool definitions before retrying.",
    )
    _append_result_item(
        ctx,
        result,
        declaration_seq=call.declaration_seq,
        dispatch_item_id=call.retry_of.item_id if call.retry_of else None,
        instruction_scopes=scopes,
    )
    return result


def _prepare_call(call: BoundCall, ctx: DispatchContext) -> _PreparedCall | Receipt:
    """Reject absent or hidden tools before entering extension validation."""
    tool = ctx.tools.get(call.name)
    if tool is None:
        return _error_result(
            call,
            status=ResultStatus.ERROR,
            error_code="unknown_tool",
            message=f"unknown tool: {call.name}",
        )
    if call.request is not None:
        published = call.request.get("tool_versions")
        if not isinstance(published, Mapping) or call.name not in published:
            if denied := permission.tool_denial(tool, ctx.permissions):
                return _error_result(
                    call, status=ResultStatus.DENIED, error_code="permission_denied", message=denied.reason,
                )
            status, _ = settlement_outcome(False, text_for="failed")
            return _error_result(
                call,
                status=status,
                error_code="tool_not_loaded",
                message=(
                    "Use discover_tools and wait for the next request to publish the definition."
                    if call.name in ctx.discoverable_names else "This tool was not published in this request."
                ),
            )
    try:
        arguments = tool.validate_input(call.input)
        use = tool.resolve_use(arguments)
        if not use.effects <= tool.static_effects:
            raise ValueError("resolved effects exceed tool registration")
        if ctx.parent_dispatch is not None and (
            use.effects != {ToolEffect.READ_WORKSPACE}
            or not use.targets
            or any(
                target.kind != "path" or any(not Path(p).is_relative_to(ctx.workspace) for p in target.policy_paths())
                for target in use.targets
            )
        ):
            return _error_result(
                call,
                status=ResultStatus.DENIED,
                error_code="permission_denied",
                message="Program calls may only read authorized workspace targets.",
            )
    except (ToolValidationError, ValueError, OSError, TypeError) as exc:
        # Target resolution can reject malformed paths before an effect is known.
        message = (
            f"{exc.path}: {exc.message}"
            if isinstance(exc, ToolValidationError)
            else f"{type(exc).__name__}: {_bounded(str(exc))}"
        )
        return _error_result(call, status=ResultStatus.ERROR, error_code="invalid_input", message=message)
    return _PreparedCall(call, tool, arguments, use, args_digest(arguments))


def _bind_declaration(ctx: DispatchContext, call: BoundCall) -> BoundCall:
    """Only the committed declaration determines input, version grants and origin."""

    def read(conn: Connection) -> Item:
        window = read_declared_call_tx(conn, ctx.turn_id, call.call_id, call.declaration_seq, open_only=True)
        if window is None or window.dispatch_item_id != (call.retry_of.item_id if call.retry_of else None):
            raise ValueError("no matching open declaration for dispatch")
        items = read_items_at_sequences_tx(conn, ctx.thread_id, (call.declaration_seq,))
        if not items or items[0].kind not in DECLARATIONS or items[0].turn_id != ctx.turn_id:
            raise ValueError("missing tool declaration")
        return items[0]

    origin = ctx.store.snapshot(read)
    payload = origin.payload
    if (origin.kind == ItemKind.PROGRAM_REQUEST) != (ctx.parent_dispatch is not None) or (
        payload.get("parent_dispatch_id") != ctx.parent_dispatch
    ):
        raise ValueError("tool declaration belongs to a different program")
    basis = payload.get("request")
    blocks = payload.get("tool_calls")
    if not isinstance(basis, Mapping) or not isinstance(blocks, tuple):
        raise ValueError("invalid tool declaration")
    matches = [b for b in blocks if isinstance(b, Mapping) and b.get("call_id") == call.call_id]
    if len(matches) != 1 or canonical_json(matches[0]) != canonical_json(call.block()):
        raise ValueError("tool invocation does not match its declaration")
    return replace(call, request=basis)


async def execute(
    call: BoundCall,
    ctx: DispatchContext,
    *,
    admission: _BatchAdmission | None = None,
) -> Receipt:
    """Prepare once, then authorize after the relevant shared or exclusive barrier."""
    call = _bind_declaration(ctx, call)
    prepared = _prepare_call(call, ctx)
    if isinstance(prepared, Receipt):
        if admission is not None and admission.reconciliation_pending():
            raise _ToolAwaitingReconciliationError
        return _settle_refusal(ctx, call, prepared)

    shared = admission if admission is not None and _supports_shared_execution(ctx, prepared) else None
    if admission is not None:
        if shared is None:
            await admission.wait_for_earlier()
        if admission.reconciliation_pending() and not _reconciliation_safe(ctx, prepared):
            raise _ToolAwaitingReconciliationError

    tool, use = prepared.tool, prepared.use
    state = _tool_state(ctx, call)

    refusal = _cancel_refusal(ctx, state, call)
    if refusal is not None:
        return refusal

    try:
        ctx = _refresh_permissions(ctx)
    except (OSError, ValueError) as exc:
        return _record_error(ctx, call, "permission_denied", str(exc), status=ResultStatus.DENIED)
    if call.request and permission.tool_visible(tool, ctx.permissions):
        if (scopes := stale_request_scopes(ctx, call, tool, use)) is not None:
            return _record_request_change(ctx, call, scopes)
    bound, invalidation = _approval_state(ctx, call, tool, use, state)
    decisions: tuple[HookDecision, ...] | None = None
    if ctx.hooks is not None and invalidation is None:
        decisions = await _pre_hook_decisions(ctx, ctx.hooks, prepared)
    decision = _dispatch_decision(ctx, prepared, bound, invalidation, decisions)
    if not decision.is_allow:
        if decision.is_ask and shared is not None:
            await shared.wait_for_earlier()
            state = _tool_state(ctx, call)
            refusal = _cancel_refusal(ctx, state, call)
            if refusal is not None:
                return refusal
        return _record_refusal(ctx, prepared, decision, invalidation is not None)

    if not tool.program_versions and _workspace_writer(ctx, use):
        return await _execute_write(ctx, prepared, decisions)
    return await _dispatch(ctx, prepared, state, reason=decision.reason, admission=shared)


async def _execute_write(
    ctx: DispatchContext,
    prepared: _PreparedCall,
    decisions: tuple[HookDecision, ...] | None,
) -> Receipt:
    """Acquire exclusive ownership before rechecking mutable targets and capturing the checkpoint."""
    call = prepared.call
    try:
        with WorkspaceWriteLock(ctx.workspace) as lock:
            while not lock.try_acquire():
                await asyncio.sleep(0.05)
                refusal = _cancel_refusal(ctx, _tool_state(ctx, call), call)
                if refusal is not None:
                    return refusal
            if ctx.reconcile_workspace_writers is not None:
                task = asyncio.create_task(asyncio.to_thread(ctx.reconcile_workspace_writers, lock.fd))
                try:
                    reconciled = await asyncio.shield(task)
                except asyncio.CancelledError:
                    await _drain_task(task)
                    raise
                if not reconciled:
                    raise OSError("could not confirm a prior workspace command has stopped")

            ctx, state, refusal = _check_owned_write(ctx, prepared, decisions)
            if refusal is not None:
                return refusal
            checkpoint: WorkspaceCheckpoint | None = None
            if ctx.checkpoints is not None:
                capture = asyncio.create_task(
                    asyncio.to_thread(
                        ctx.checkpoints.snapshot,
                        lock.fd,
                        trigger="pre_write",
                        origin_id=uuid4().hex,
                    )
                )
                try:
                    checkpoint = await asyncio.shield(capture)
                except asyncio.CancelledError:
                    with suppress(CheckpointError, OSError):
                        await _drain_task(capture)
                    raise
                except (CheckpointError, OSError) as exc:
                    return _record_error(ctx, call, "checkpoint_unavailable", str(exc))
                # Policy and targets can change during the asynchronous Git capture.
                ctx, state, refusal = _check_owned_write(ctx, prepared, decisions)
                if refusal is not None:
                    return refusal
            return await _dispatch(
                ctx,
                prepared,
                state,
                reason="Write permission rechecked under workspace lock",
                write_fd=lock.fd,
                checkpoint=checkpoint,
            )
    except OSError as exc:
        return _record_error(ctx, call, "workspace_write_unavailable", str(exc))


def _check_owned_write(
    ctx: DispatchContext,
    prepared: _PreparedCall,
    decisions: tuple[HookDecision, ...] | None,
) -> tuple[DispatchContext, ToolState, Receipt | None]:
    call, tool, use = prepared.call, prepared.tool, prepared.use
    state = _tool_state(ctx, call)
    refusal = _cancel_refusal(ctx, state, call)
    if refusal is not None:
        return ctx, state, refusal
    try:
        ctx = _refresh_permissions(ctx)
    except (OSError, ValueError) as exc:
        return ctx, state, _record_error(ctx, call, "permission_denied", str(exc), status=ResultStatus.DENIED)
    try:
        fresh_use = tool.resolve_use(prepared.input)
    except (ToolValidationError, ValueError, OSError, TypeError, RuntimeError) as exc:
        return ctx, state, _record_error(ctx, call, "invalid_input", str(exc))
    if fresh_use != use:
        return (
            ctx,
            state,
            _record_error(
                ctx,
                call,
                "permission_denied",
                "write target changed before dispatch",
                status=ResultStatus.DENIED,
            ),
        )
    bound, invalidation = _approval_state(ctx, call, tool, use, state)
    decision = _dispatch_decision(ctx, prepared, bound, invalidation, decisions)
    if not decision.is_allow:
        return (
            ctx,
            state,
            _record_refusal(
                ctx,
                prepared,
                decision,
                invalidation is not None,
            ),
        )
    return ctx, state, None


def _refresh_permissions(ctx: DispatchContext) -> DispatchContext:
    if ctx.refresh_permissions is None:
        return ctx
    return replace(ctx, permissions=ctx.refresh_permissions())


def _potential_writer(ctx: DispatchContext, use: ResolvedUse) -> bool:
    return ToolEffect.WRITE_WORKSPACE in use.effects or (
        ctx.compile_sandbox is not None and ToolEffect.EXECUTE_PROCESS in use.effects
    )


def _workspace_writer(ctx: DispatchContext, use: ResolvedUse) -> bool:
    if ToolEffect.WRITE_WORKSPACE in use.effects:
        return True
    if not _potential_writer(ctx, use):
        return False
    root = ctx.workspace.resolve()
    private = host_private_paths()
    policies = tuple(
        resolve_policy(policy, root, private_paths=private)
        for policy in (ctx.permissions.policy, *ctx.permissions.ceilings, *ctx.permissions.policy_overlays())
    )
    return sandbox_workspace_writable(root, policies, use)


def _approval_state(
    ctx: DispatchContext,
    call: BoundCall,
    tool: Tool,
    use: ResolvedUse,
    state: ToolState,
) -> tuple[Item | None, str | None]:
    bound = state.approval
    if bound is not None and bound.payload.get("tool_binding") != tool.approval_binding:
        return bound, "approval invalidated by a tool revision"
    if state.approval_stale or (bound is not None and bound.payload.get("policy_revision") != ctx.policy_revision):
        return bound, "approval invalidated by a policy revision"
    web = tool.definition.name in WEB_TOOL_NAMES and ToolEffect.NETWORK in use.effects
    automatic = bound is not None and bound.payload.get("source") == "model"
    if automatic and bound is not None:
        cursor = bound.payload.get("authorization_seq")
        if type(cursor) is not int or ctx.store.snapshot(
            lambda conn: has_approval_steering_tx(conn, ctx.thread_id, ctx.turn_id, cursor)
        ):
            return bound, "approval invalidated because user instructions changed"
    if bound is not None:
        request = state.approval_request
        if request is None or request.kind != ItemKind.APPROVAL_REQUEST:
            return bound, "approval invalidated because the bound request is missing"
        if (
            request.payload.get("targets") != _target_dicts(use)
            or request.payload.get("effects") != _effect_names(use)
            or request.payload.get("name") != call.name
            or request.payload.get("declaration_seq") != call.declaration_seq
            or request.payload.get("call_id") != call.call_id
        ):
            target_type = "network" if web or use.network_domains else "tool"
            return bound, f"approval invalidated because the {target_type} target changed"
    return bound, None


def _approved_web_targets(
    ctx: DispatchContext,
    call: BoundCall,
    tool: Tool,
    use: ResolvedUse,
    digest: str,
    state: ToolState,
) -> frozenset[str]:
    if tool.definition.name not in WEB_TOOL_NAMES or ToolEffect.NETWORK not in use.effects:
        return frozenset()
    bound, invalidation = _approval_state(ctx, call, tool, use, state)
    if (
        invalidation is None
        and bound is not None
        and bound.payload.get("decision") == "allow"
        and _bound_decision_valid(bound, digest, ctx.policy_revision, call.declaration_seq)
    ):
        return frozenset(target.value for target in use.targets if target.kind == "url")
    return frozenset()


def _dispatch_decision(
    ctx: DispatchContext,
    prepared: _PreparedCall,
    bound: Item | None,
    invalidation: str | None,
    decisions: tuple[HookDecision, ...] | None,
) -> Decision:
    permissions = ctx.permissions if decisions is None else replace(ctx.permissions, hook_decisions=decisions)
    decision = permission.decide(prepared.tool, prepared.use, permissions)
    if decision.is_deny:
        return decision
    if invalidation is not None:
        return Decision.deny(invalidation) if ctx.permissions.mode == "never" else Decision.ask(invalidation)
    if bound is not None and _bound_decision_valid(
        bound,
        prepared.digest,
        ctx.policy_revision,
        prepared.call.declaration_seq,
    ):
        verdict = bound.payload.get("decision")
        if bound.payload.get("source") == "model" and decision.is_ask and not decision.reviewable:
            return decision
        if verdict == "allow":
            return Decision.allow("approval_decision: args digest bound")
        if verdict == "deny":
            return Decision.deny(_decision_reason(bound), approval_seq=bound.seq)
    return decision


def _record_refusal(ctx: DispatchContext, prepared: _PreparedCall, decision: Decision, invalidated: bool) -> Receipt:
    if decision.is_ask and ctx.parent_dispatch is None:
        return _pause_for_approval(ctx, prepared, decision=decision, invalidated=invalidated)
    return _record_error(
        ctx, prepared.call, "permission_denied", decision.reason, status=ResultStatus.DENIED,
        access=prepared.use, approval_seq=decision.approval_seq,
    )


def _record_error(
    ctx: DispatchContext,
    call: BoundCall,
    code: str,
    message: str,
    *,
    status: ResultStatus = ResultStatus.ERROR,
    access: ResolvedUse | None = None,
    approval_seq: int | None = None,
) -> Receipt:
    result = _error_result(call, status=status, error_code=code, message=message)
    return _settle_refusal(ctx, call, result, access, approval_seq=approval_seq)


def _settle_refusal(
    ctx: DispatchContext,
    call: BoundCall,
    result: Receipt,
    access: ResolvedUse | None = None,
    *,
    approval_seq: int | None = None,
) -> Receipt:
    # Declining a retry does not settle the outcome of the original dispatch.
    prior = call.retry_of
    if prior is not None:
        result = replace(result, status=ResultStatus.OUTCOME_UNKNOWN)
    _append_result_item(
        ctx, result, declaration_seq=call.declaration_seq, access=access, approval_seq=approval_seq,
        dispatch_item_id=prior.item_id if prior else None,
    )
    return result


class _ApprovalAuthorizationChangedError(RuntimeError):
    """The authorization snapshot changed before dispatch."""


class _ToolDispatchCancelledError(RuntimeError):
    def __init__(self, result: Receipt) -> None:
        self.result = result


def _compile_sandbox(ctx: DispatchContext, prepared: _PreparedCall) -> SandboxSpec | Receipt | None:
    """Apply the execution floor even on resume. A refusal precedes any dispatch record."""
    call, use = prepared.call, prepared.use
    if denial := permission.safety_floor(prepared.tool, use, ctx.permissions):
        return _record_error(ctx, call, "permission_denied", denial.reason, status=ResultStatus.DENIED, access=use)
    if prepared.tool.program_versions:
        return None  # The worker installs a stricter deny-all policy before accepting input.
    if use.network_domains and (ctx.compile_sandbox is None or ctx.finalize_sandbox is None):
        return _record_error(ctx, call, "sandbox_refused", "scoped process network requires a managed sandbox")
    if ctx.compile_sandbox is None or ToolEffect.EXECUTE_PROCESS not in use.effects:
        return None
    try:
        return ctx.compile_sandbox(ctx.permissions, use, ctx.workspace)
    except SandboxRefusal as exc:
        return _record_error(ctx, call, "sandbox_refused", exc.reason)


def _dispatch_entry(
    ctx: DispatchContext,
    prepared: _PreparedCall,
    state: ToolState,
    write_fd: int | None,
    checkpoint: WorkspaceCheckpoint | None,
) -> ItemEntry | Receipt:
    """Capture recovery data under the write lock, matching the original intent on retry."""
    call, tool = prepared.call, prepared.tool
    entry = _call_entry(prepared)
    payload: dict[str, JsonValue] = {**entry.payload, "workspace_writable": write_fd is not None}
    intent = None
    if tool.program_versions:
        payload["sandbox"] = tool.config_snapshot
    if tool.prepare_write is not None and write_fd is not None:
        try:
            intent = tool.prepare_write(prepared.input, prepared.use, write_fd)
        except (OSError, ValueError) as exc:
            return _record_error(ctx, call, "write_conflict", str(exc))
    prior = call.retry_of
    if prior is not None:
        if (
            intent is None
            or intent != prior.payload.get("recovery")
            or prepared.digest != prior.payload.get("input_hash")
            or prior.turn_id != ctx.turn_id
            or prior.payload.get("source") != tool.source.value
            or prior.payload.get("name") != call.name
            or prior.payload.get("declaration_seq") != call.declaration_seq
            or prior.payload.get("call_id") != call.call_id
            or state.declaration is None
            or state.declaration.dispatch_item_id != prior.item_id
        ):
            result = _error_result(
                call,
                status=ResultStatus.OUTCOME_UNKNOWN,
                error_code="write_conflict",
                message="original write conditions changed, verify the current file before continuing",
            )
            _append_result_item(ctx, result, declaration_seq=call.declaration_seq, dispatch_item_id=prior.item_id)
            return result
        payload["retry_of"] = prior.item_id
    if intent is not None:
        payload["recovery"] = intent
    if checkpoint is not None:
        payload["checkpoint"] = checkpoint_payload(checkpoint)
    return replace(entry, payload=payload)


def _authorize_dispatch_tx(conn: Connection, ctx: DispatchContext, call: BoundCall, state: ToolState) -> None:
    """Check the current declaration, approval and user input inside the append transaction."""
    if ctx.authorize_dispatch is not None:
        ctx.authorize_dispatch(conn)
    if (
        ctx.parent_dispatch is not None
        and not conn.execute(
            "SELECT 1 FROM tool_windows WHERE turn_id=? AND dispatch_item_id=? AND result_seq IS NULL",
            (ctx.turn_id, ctx.parent_dispatch),
        ).fetchone()
    ):
        raise _ApprovalAuthorizationChangedError
    current = tool_state_tx(conn, ctx.turn_id, ctx.thread_id, call)
    if refusal := _cancelled_call(current, call):
        raise _ToolDispatchCancelledError(refusal)
    if call.request is not None:
        seen = call.request.get("through_seq")
        if type(seen) is not int or has_approval_steering_tx(conn, ctx.thread_id, ctx.turn_id, seen):
            raise _ApprovalAuthorizationChangedError
    bound = state.approval
    if (
        current.declaration is None
        or current.declaration.tool_name != call.name
        or current.declaration.dispatch_item_id != (call.retry_of.item_id if call.retry_of else None)
    ):
        raise ValueError("no matching open declaration for dispatch")
    if current.approval != bound or current.approval_stale != state.approval_stale:
        raise _ApprovalAuthorizationChangedError
    if bound is not None and bound.payload.get("source") == "model":
        cursor = bound.payload.get("authorization_seq")
        if type(cursor) is not int or has_approval_steering_tx(conn, ctx.thread_id, ctx.turn_id, cursor):
            raise _ApprovalAuthorizationChangedError


@dataclass(frozen=True, slots=True)
class _CommittedDispatch:
    item_id: str
    active_skills: Mapping[str, str | None]
    preimages: Mapping[str, tuple[str, int]] | None


def _commit_dispatch(
    ctx: DispatchContext,
    prepared: _PreparedCall,
    state: ToolState,
    entry: ItemEntry,
) -> _CommittedDispatch | Receipt:
    """Read execution facts and commit the dispatch with any web budget reservation."""
    call, tool, use = prepared.call, prepared.tool, prepared.use
    active_skills: dict[str, str | None] = {}
    preimages: dict[str, tuple[str, int]] | None = None

    def authorize(conn: Connection) -> None:
        nonlocal active_skills, preimages
        _authorize_dispatch_tx(conn, ctx, call, state)
        active_skills = read_active_skills_tx(conn, ctx.turn_id)
        if ctx.delivery_enabled or (tool.source == "builtin" and (call.name == "read" or "recovery" in entry.payload)):
            paths = tuple(target.value for target in use.targets if target.kind == "path")
            preimages = read_preimages_tx(conn, ctx.turn_id, paths)

    def commit(conn: Connection) -> str:
        authorize(conn)
        return append_items_tx(conn, ctx.thread_id, ctx.turn_id, [entry])[0].item_id

    if ctx.budget is None or call.name not in WEB_TOOL_NAMES:
        dispatch_id = ctx.store.transact(commit)
    else:

        def permitted(_current: Sequence[Item]) -> bool:
            if refusal := _cancel_refusal(ctx, _tool_state(ctx, call), call):
                raise _ToolDispatchCancelledError(refusal)
            return True

        admission = ctx.budget.commit_web_dispatch(
            entry,
            browser=ToolEffect.EXECUTE_PROCESS in use.effects or call.name in BROWSER_TOOL_NAMES,
            permitted=permitted,
            authorize_dispatch=authorize,
        )
        if not admission.allowed:
            reason = (
                f"this turn's {admission.dimension} budget is exhausted"
                if admission.dimension is not None
                else "web budget changed during admission"
            )
            return _record_error(ctx, call, WEB_REQUEST_BUDGET_EXCEEDED, reason)
        if admission.dispatch_item_id is None:
            raise RuntimeError("missing web dispatch")
        dispatch_id = admission.dispatch_item_id

    ctx.bus.emit(ToolStarted(turn_id=ctx.turn_id, call_id=call.call_id, tool_name=call.name))
    return _CommittedDispatch(dispatch_id, active_skills, preimages)


def _execution_context(
    ctx: DispatchContext,
    prepared: _PreparedCall,
    dispatch: _CommittedDispatch,
    entry: ItemEntry,
    *,
    write_fd: int | None,
    checkpoint: WorkspaceCheckpoint | None,
    sandbox: SandboxSpec | None,
    handoff_sandbox: Callable[[], None],
) -> ToolExecContext:
    def begin_write() -> None:
        # This commit precedes any filesystem effect of a conditional dispatch.
        ctx.store.append_items(
            ctx.thread_id,
            ctx.turn_id,
            [
                ItemEntry(ItemKind.WRITE_STARTED, {"dispatch_id": dispatch.item_id}),
            ],
        )

    def record_staged(version: tuple[int, ...]) -> None:
        ctx.store.append_items(
            ctx.thread_id,
            ctx.turn_id,
            [
                ItemEntry(ItemKind.WRITE_PREPARED, {"dispatch_id": dispatch.item_id, "version": version}),
            ],
        )

    async def program_call(name: str, arguments: Mapping[str, JsonValue]) -> Mapping[str, JsonValue]:
        versions = prepared.tool.program_versions
        child = ctx.tools.get(name)
        if (
            not versions
            or child is None
            or child.source != "builtin"
            or name not in versions
            or child.program_versions
            or child.static_effects != frozenset({ToolEffect.READ_WORKSPACE})
        ):
            raise PermissionError("program grant changed")
        child_registration = registration(child)
        call_id = uuid4().hex
        basis: dict[str, JsonValue] = {
            "tool_versions": versions,
            "instruction_versions": (prepared.call.request or {}).get("instruction_versions", {}),
        }

        def declare(conn: Connection) -> int:
            row = conn.execute(
                "SELECT 1 FROM tool_windows WHERE turn_id=? AND dispatch_item_id=? AND result_seq IS NULL",
                (ctx.turn_id, dispatch.item_id),
            ).fetchone()
            seen = (prepared.call.request or {}).get("through_seq")
            if (
                not row
                or read_tool_cancel_seq_tx(conn, ctx.turn_id)
                or type(seen) is not int
                or has_approval_steering_tx(conn, ctx.thread_id, ctx.turn_id, seen)
            ):
                raise PermissionError("program is no longer active")
            # The child can be absent from the model catalog, including on a denial.
            # Record its exact version atomically with the program request.
            if snapshot(conn, child_registration) != versions[name]:
                raise PermissionError("program grant changed")
            through = conn.execute("SELECT max(seq) FROM items WHERE thread_id=?", (ctx.thread_id,)).fetchone()[0]
            basis["through_seq"] = through
            declaration = ItemEntry(
                ItemKind.PROGRAM_REQUEST,
                {
                    "parent_dispatch_id": dispatch.item_id,
                    "request": basis,
                    "tool_calls": ({"type": "tool_call", "call_id": call_id, "name": name, "input": arguments},),
                },
            )
            return append_items_tx(conn, ctx.thread_id, ctx.turn_id, [declaration])[0].seq

        seq = ctx.store.transact(declare)
        child_ctx = replace(ctx, parent_dispatch=dispatch.item_id, discoverable_names=frozenset())
        result = await execute(BoundCall(call_id, name, arguments, seq, request=basis), child_ctx)
        return result.public().value()

    recovery = entry.payload.get("recovery")
    intent = recovery if isinstance(recovery, Mapping) else None
    return ToolExecContext(
        program_call=program_call if prepared.tool.program_versions else None,
        write_intent=intent,
        record_staged=record_staged if intent is not None else None,
        begin_write=begin_write if intent is not None else None,
        sandbox=sandbox,
        permissions=ctx.permissions,
        active_skill_ids=frozenset(dispatch.active_skills),
        active_skill_fingerprints=dispatch.active_skills,
        workspace_write_fd=write_fd,
        resolved_use=prepared.use,
        dispatch_id=dispatch.item_id,
        turn_id=ctx.turn_id,
        workspace=ctx.workspace,
        timeout_seconds=prepared.tool.timeout_seconds,
        workspace_preimages=dispatch.preimages,
        process_checkpoint_id=checkpoint.checkpoint_id if checkpoint is not None else None,
        handoff_sandbox=handoff_sandbox if sandbox is not None and sandbox.backend == "seatbelt" else None,
    )


async def _dispatch(
    ctx: DispatchContext,
    prepared: _PreparedCall,
    state: ToolState,
    *,
    reason: str,
    write_fd: int | None = None,
    checkpoint: WorkspaceCheckpoint | None = None,
    admission: _BatchAdmission | None = None,
) -> Receipt:
    """Commit before starting the runner. Finalize its sandbox before recording the outcome."""
    call, tool, use = prepared.call, prepared.tool, prepared.use
    sandbox = _compile_sandbox(ctx, prepared)
    if isinstance(sandbox, Receipt):
        return sandbox
    handed_off = False

    def handoff_sandbox() -> None:
        nonlocal handed_off
        handed_off = True

    try:
        entry = _dispatch_entry(ctx, prepared, state, write_fd, checkpoint)
        if isinstance(entry, Receipt):
            return entry
        if ctx.refresh_permissions is not None and _refresh_permissions(ctx).permissions != ctx.permissions:
            return _record_error(
                ctx,
                call,
                "permission_denied",
                "permissions changed before dispatch",
                status=ResultStatus.DENIED,
            )
        # A hook, writer lease or checkpoint may have yielded since the initial check.
        if write_fd is not None or ctx.hooks is not None:
            if (scopes := stale_request_scopes(ctx, call, tool, use)) is not None:
                return _record_request_change(ctx, call, scopes)
        policy = _policy_snapshot(ctx)
        policy_version = ctx.store.transact(lambda conn: snapshot(conn, policy))
        grant: dict[str, JsonValue] = {
            "decision": "allow",
            "reason": reason or "Allowed by policy",
            "policy_version": policy_version,
        }
        if state.approval is not None:
            grant["approval_seq"] = state.approval.seq
        entry = replace(entry, payload={**entry.payload, "permission": grant})
        dispatch = _commit_dispatch(ctx, prepared, state, entry)
        if isinstance(dispatch, Receipt):
            return dispatch
        execution = _execution_context(
            ctx,
            prepared,
            dispatch,
            entry,
            write_fd=write_fd,
            checkpoint=checkpoint,
            sandbox=sandbox,
            handoff_sandbox=handoff_sandbox,
        )
        targets = _approved_web_targets(ctx, call, tool, use, prepared.digest, state)
        with permission.web_approval_scope(targets):
            if admission is not None:
                admission.shared_dispatch.set_result(None)
            raw = await run_with_timeout(tool, prepared.input, execution)
    except _ToolDispatchCancelledError as exc:
        return exc.result
    except _ApprovalAuthorizationChangedError:
        if admission is not None:
            await admission.wait_for_earlier()
        if refusal := _cancel_refusal(ctx, _tool_state(ctx, call), call):
            return refusal
        if (scopes := stale_request_scopes(ctx, call, tool, use)) is not None:
            return _record_request_change(ctx, call, scopes)
        return _record_refusal(
            ctx,
            prepared,
            Decision.ask("approval invalidated because user instructions changed"),
            True,
        )
    finally:
        if (not handed_off or use.network_domains) and sandbox is not None and ctx.finalize_sandbox is not None:
            try:
                ctx.finalize_sandbox(sandbox, ctx.workspace)
            except Exception as exc:  # noqa: BLE001 — record cleanup failure on the dispatched tool
                raw = _synthetic_result(
                    tool,
                    status=ResultStatus.ERROR,
                    error_code="tool_error",
                    message=f"sandbox finalize failed: {exc}",
                )

    if ctx.hooks is not None:
        raw = await _apply_post_hooks(ctx, ctx.hooks, prepared, raw)
    result = (
        Receipt.bind(call, raw)
        if ctx.parent_dispatch
        else _finalize(
            raw,
            call=call,
            tool=tool,
            artifacts=ctx.artifacts,
        )
    )
    _append_result_item(ctx, result, declaration_seq=call.declaration_seq, dispatch_item_id=dispatch.item_id)
    ctx.bus.emit(ToolFinished(turn_id=ctx.turn_id, call_id=call.call_id, status=result.status.value))
    return result


def _synthetic_result(tool: Tool, *, status: ResultStatus, error_code: str, message: str) -> ToolReturn:
    return ToolReturn(error=ExecutionError(error_code, _bounded(message) or error_code, status))


async def _drain_task[T](task: asyncio.Future[T]) -> T:
    """Keep owning a task through repeated caller cancellation.

    Only propagate cancellation of the owned task itself. Its process, thread
    or cleanup work must finish before Turn recovery can take over.
    """
    while True:
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            if task.cancelled():
                raise


async def _call_runner(tool: Tool, arguments: Mapping[str, JsonValue], exec_ctx: ToolExecContext) -> ToolReturn:
    """Run sync or async tools, retaining ownership of a worker thread through cancellation."""
    try:
        if inspect.iscoroutinefunction(tool.run):
            # iscoroutinefunction 的 TypeGuard 把返回粗化为 Coroutine[..., Any],cast 归位。
            return cast("ToolReturn", await tool.run(arguments, exec_ctx))
        # 同步工具:线程不可杀——worker task + shield,被取消时 drain 到线程真正结束。
        worker = asyncio.create_task(asyncio.to_thread(tool.run, arguments, exec_ctx))
        try:
            raw = await asyncio.shield(worker)
        except asyncio.CancelledError:
            raw = await _drain_task(worker)
        if isinstance(raw, Awaitable):
            return await raw
        return raw
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001 — 工具异常一律归一,绝不炸穿管道
        return _synthetic_result(tool, status=ResultStatus.ERROR, error_code="tool_error", message=str(exc))


async def run_with_timeout(tool: Tool, arguments: Mapping[str, JsonValue], exec_ctx: ToolExecContext) -> ToolReturn:
    """Own the runner through timeout and cancellation.

    FINISH_CURRENT waits for its real outcome. Cancellable runners are stopped
    and drained before returning a timeout. Owner cancellation propagates to
    the Turn only after cleanup.
    """
    task = asyncio.create_task(_call_runner(tool, arguments, exec_ctx))
    try:
        done, _pending = await asyncio.wait({task}, timeout=tool.timeout_seconds)
        if task in done:
            value = task.result()
            if not isinstance(value, ToolReturn):
                return _synthetic_result(
                    tool,
                    status=ResultStatus.ERROR,
                    error_code="invalid_return",
                    message="runner must return ToolReturn",
                )
            return value
        if tool.interrupt_behavior is InterruptBehavior.FINISH_CURRENT:
            # 线程/协程都杀不掉正在做的收尾:等它真正完成,交付真实结果。
            return await _drain_task(task)
        task.cancel()
        try:
            await _drain_task(task)
        except asyncio.CancelledError:
            pass
        return _synthetic_result(
            tool, status=ResultStatus.TIMEOUT, error_code="timeout",
            message=f"tool '{tool.definition.name}' exceeded {tool.timeout_seconds}s",
        )
    except asyncio.CancelledError:
        if tool.interrupt_behavior is not InterruptBehavior.FINISH_CURRENT:
            task.cancel()
        try:
            await _drain_task(task)
        except asyncio.CancelledError:
            pass
        raise
