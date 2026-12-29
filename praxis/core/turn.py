"""Run a persisted Turn through model requests, tools, and completion checks.

The caller owns the execution lock. Committed model responses declare tools,
and the pipeline records dispatch and outcome under the declaration window.
An interruption releases ownership while keeping unresolved work and evidence.
A durable cancellation request and a terminal outcome settle open windows.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import groupby
from sqlite3 import Connection
from typing import TYPE_CHECKING, Literal

from praxis.core.agents import cascade_for_tx, wait_for_child_activity
from praxis.core.budget import Admission, close_model_claims
from praxis.core.compensation import close_unresolved, unclosed_windows, unknown_tool_results
from praxis.core.completion import CompletionEvidence, evaluate_completion
from praxis.core.context import operator_tool_result
from praxis.core.context_window import ContextWindow
from praxis.core.memory import MemorySnapshot
from praxis.core.pipeline import DispatchContext, execute_batch, settle_hook
from praxis.core.recovery import mark_interrupted
from praxis.core.request import PreparedRequest, RequestBuilder
from praxis.core.request_capacity import ContextCapacityError, RequestCapacity
from praxis.core.results import ResumeAction as ResumeAction
from praxis.core.results import TurnResult as TurnResult
from praxis.core.results import pending_stop_hooks as pending_stop_hooks
from praxis.core.results import project_result, read_result_tx
from praxis.core.sampling import attempt_records_from_items, sample_step
from praxis.core.statemachine import TurnStatus, transition
from praxis.core.tool_discovery import StepTools, ToolSearchCache, restore_step_tools, step_tools
from praxis.core.working_state import WorkingState
from praxis.protocol.attachments import AttachmentRef
from praxis.protocol.channels import ChannelForbiddenError
from praxis.protocol.hooks import HookSpec, hook_invocation_id, stop_hook_request
from praxis.protocol.items import Item, ItemKind
from praxis.protocol.json import JsonValue
from praxis.protocol.messages import ToolCall, error_code
from praxis.protocol.models import (
    ModelResponse,
    ModelSettings,
    response_termination,
)
from praxis.protocol.permission import APPROVAL_MODE_KEY, PermissionContext
from praxis.protocol.retry import (
    ModelDispatchRefusedError,
    ModelUnavailableError,
)
from praxis.protocol.skills import SkillCatalog
from praxis.protocol.tools import BoundCall, ResultStatus, args_digest
from praxis.protocol.workspaces import WorkspaceMode
from praxis.store.approval_state import read_approval_pause_tx
from praxis.store.channels import eligible_channel_items_tx
from praxis.store.log import (
    ItemEntry,
    append_items_tx,
    change_token_tx,
    latest_turn_plan_item_tx,
    read_thread_items_tx,
    read_turn_items_tx,
    thread_tail_seq_tx,
    turn_has_item_tx,
)
from praxis.store.turns import Turn

if TYPE_CHECKING:
    from praxis.core.session import SessionModel

_CHILD_WAIT_SECONDS = 60.0


# ---------------------------------------------------------------------------
# 依赖与循环状态(注入式:core 不认识具体 adapter/tool 实现)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True, kw_only=True)
class ModelTurn:
    """The current provider and model-facing inputs for one execution of a Turn."""

    dispatch: DispatchContext
    model: SessionModel
    context_window: ContextWindow | None = None
    attachment_content: Callable[[AttachmentRef], str] | None = None
    command_status: Callable[[str], str] | None = None
    skills_catalog: SkillCatalog | None = None
    load_memory_navigation: Callable[[], MemorySnapshot | None] | None = None
    worker_state: Callable[[Connection], tuple[int, int]] | None = None
    worker_mode: WorkspaceMode | None = None
    model_settings: ModelSettings = ModelSettings()
    tool_mode: str = "auto"
    system_prompt: str | None = None
    completion_prompt: str = ""
    completion_evidence: Callable[[], CompletionEvidence] | None = None
    maintenance: bool = False


@dataclass(frozen=True, slots=True)
class OperatorTurn:
    """An explicitly requested operation can only dispatch its recorded tool."""

    dispatch: DispatchContext
    tool_name: str


type TurnDeps = ModelTurn | OperatorTurn


@dataclass(frozen=True, slots=True)
class TurnIdentity:
    """Identity of the running Turn. Usage comes from the persisted budget ledger."""

    turn_id: str
    thread_id: str


TurnState = TurnIdentity  # Compatibility for existing low-level callers.


def bind_tool_call(call: ToolCall, window_seq: int, basis: Mapping[str, JsonValue]) -> BoundCall:
    """Associate each declaration with the publication and approval window that produced it."""
    return BoundCall(
        call_id=call.call_id,
        name=call.name,
        input=call.input,
        declaration_seq=window_seq,
        request=basis,
    )


def _cancel_requested(items: Sequence[Item], turn_id: str) -> bool:
    """Cancellation is durable and belongs to a single Turn, even across host processes."""
    return any(item.kind == ItemKind.CANCEL_REQUEST and item.turn_id == turn_id for item in items)


class _TerminalCancelledError(RuntimeError):
    """A cancellation reached the terminal transaction before its status write."""


class _NewInputError(RuntimeError):
    """New steering and child results must reach the model before this candidate can finish."""


class _CompletionEvidenceChangedError(RuntimeError):
    """The ledger changed while completion proofs were being evaluated."""


def _new_input_tx(conn: Connection, ctx: DispatchContext, after_seq: int) -> str | None:
    incoming = read_thread_items_tx(
        conn, ctx.thread_id, after_seq=after_seq, kinds=(ItemKind.STEERING, ItemKind.CHILD_RESULT),
    )
    for item in eligible_channel_items_tx(
        conn, incoming, str(ctx.workspace), ctx.thread_id, active_turn_id=ctx.turn_id,
    ):
        if item.turn_id in (None, ctx.turn_id):
            return item.kind
    return None


def _finish_turn(
    ctx: DispatchContext, status: TurnStatus, reason: str,
    *, input_after: int | None = None,
    evidence_token: tuple[int, int] | None = None,
) -> TurnStatus:
    """Close tool and model windows in the same transaction as the terminal status."""

    def settle(conn: Connection, turn: Turn) -> None:
        items = read_turn_items_tx(conn, turn.turn_id)
        if status is not TurnStatus.CANCELLED and _cancel_requested(items, turn.turn_id):
            raise _TerminalCancelledError
        if input_after is not None and (incoming := _new_input_tx(conn, ctx, input_after)):
            raise _NewInputError(incoming)
        if evidence_token is not None and change_token_tx(conn) != evidence_token:
            raise _CompletionEvidenceChangedError
        text_for: Literal["cancelled", "failed", "interrupted"] = (
            "cancelled" if status is TurnStatus.CANCELLED
            else "failed" if status is TurnStatus.FAILED else "interrupted"
        )
        entries, _ = close_unresolved(items, ctx.tools, text_for=text_for)
        entries.extend(close_model_claims(items))
        if entries:
            append_items_tx(conn, turn.thread_id, turn.turn_id, entries)
        if status in (TurnStatus.FAILED, TurnStatus.CANCELLED):
            cascade_for_tx(conn, turn.thread_id, turn.turn_id)

    try:
        transition(ctx.store, ctx.bus, ctx.turn_id, status, reason=reason, prepare=settle)
    except _TerminalCancelledError:
        return _finish_cancelled(ctx)
    return status


def _finish_cancelled(ctx: DispatchContext) -> TurnStatus:
    return _finish_turn(ctx, TurnStatus.CANCELLED, "cancelled_by_user")


def _interrupt_turn(ctx: DispatchContext, reason: str) -> TurnStatus:
    def check_cancellation(conn: Connection, turn: Turn) -> None:
        if turn_has_item_tx(conn, turn.turn_id, ItemKind.CANCEL_REQUEST):
            raise _TerminalCancelledError

    try:
        mark_interrupted(ctx.store, ctx.bus, ctx.turn_id, reason, prepare=check_cancellation)
    except _TerminalCancelledError:
        return _finish_cancelled(ctx)
    return TurnStatus.INTERRUPTED


def _pause_for_budget(deps: TurnDeps, admission: Admission) -> TurnStatus:
    """A pre-wire refusal pauses a resumable turn and ends a bounded maintenance attempt."""
    ctx = deps.dispatch
    if isinstance(deps, ModelTurn) and deps.maintenance:
        return _finish_turn(ctx, TurnStatus.FAILED, admission.reason)
    dimension = admission.dimension if admission.reason == "budget_exhausted" else None
    transition(ctx.store, ctx.bus, ctx.turn_id, TurnStatus.PAUSED, reason=admission.reason, budget_dimension=dimension)
    return TurnStatus.PAUSED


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


def _pause_completion(ctx: DispatchContext, reason: str) -> TurnStatus:
    def prepare(conn: Connection, turn: Turn) -> None:
        items = read_turn_items_tx(conn, turn.turn_id)
        if _cancel_requested(items, ctx.turn_id):
            raise _TerminalCancelledError
        if reason == "outcome_unknown":
            entries, _ = close_unresolved(items, ctx.tools, text_for="interrupted")
            if entries:
                append_items_tx(conn, turn.thread_id, turn.turn_id, entries)

    try:
        transition(ctx.store, ctx.bus, ctx.turn_id, TurnStatus.PAUSED, reason=reason, prepare=prepare)
    except _TerminalCancelledError:
        return _finish_cancelled(ctx)
    return TurnStatus.PAUSED


def _continue_candidate(
    deps: ModelTurn, items: Sequence[Item], response_seq: int,
    *, reason: str, digest: str, text: str | None = None,
) -> TurnStatus | None:
    ctx = deps.dispatch
    if reason not in (ItemKind.STEERING, ItemKind.CHILD_RESULT) and any(
        item.kind == ItemKind.COMPLETION_FEEDBACK and item.payload.get("digest") == digest
        for item in items
    ):
        return _pause_completion(ctx, "completion_blocked")
    payload: dict[str, JsonValue] = {"response_seq": response_seq, "reason": reason, "digest": digest}
    if text is not None:
        payload["text"] = text
    feedback = ItemEntry(ItemKind.COMPLETION_FEEDBACK, payload)
    if ctx.budget is not None:
        admission = ctx.budget.commit_completion_step(feedback)
        if admission.reason == "cancel_requested":
            return _finish_cancelled(ctx)
        if not admission.allowed:
            return _pause_for_budget(deps, admission)
    else:
        ctx.store.append_items(ctx.thread_id, ctx.turn_id, [feedback])
    return None


def _stop_invocations(
    specs: Sequence[HookSpec], turn_id: str, response_seq: int, evidence: CompletionEvidence,
) -> tuple[tuple[HookSpec, str], ...]:
    return tuple((
        spec,
        hook_invocation_id(turn_id, "Stop", spec.name, args_digest({
            "response_seq": response_seq, "hook_revision": spec.revision, "evidence": evidence.digest,
        })),
    ) for spec in specs)


async def _complete_candidate(
    deps: ModelTurn, *, response_seq: int, seen_input: int, answer: str,
) -> TurnStatus | None:
    ctx = deps.dispatch
    items = ctx.store.read_turn_items(ctx.turn_id)
    if _cancel_requested(items, ctx.turn_id):
        return _finish_cancelled(ctx)
    if pending_stop_hooks(items):
        return _pause_completion(ctx, "stop_hook_unresolved")
    def new_input() -> str | None:
        return ctx.store.snapshot(lambda conn: _new_input_tx(conn, ctx, seen_input))

    if incoming := new_input():
        return _continue_candidate(deps, items, response_seq, reason=incoming, digest="")
    if unknown_tool_results(items) or any(entry.started for entry in unclosed_windows(items, ctx.tools)):
        return _pause_completion(ctx, "outcome_unknown")

    # A foreground CLI closes its session after this answer. Hold the answer
    # while workers are producing results, then let the parent consume them.
    if "spawn_subagent" in ctx.tools and any(i.kind == ItemKind.CHILD_ALLOCATION for i in items):
        deadline = asyncio.get_running_loop().time() + _CHILD_WAIT_SECONDS
        cursor = response_seq
        while True:
            children = await wait_for_child_activity(
                ctx.store, ctx.thread_id, ctx.turn_id,
                timeout=deadline - asyncio.get_running_loop().time(), after=cursor,
            )
            cursor, cancelled, incoming = ctx.store.snapshot(lambda conn: (
                thread_tail_seq_tx(conn, ctx.thread_id),
                turn_has_item_tx(conn, ctx.turn_id, ItemKind.CANCEL_REQUEST),
                _new_input_tx(conn, ctx, seen_input),
            ))
            if cancelled:
                return _finish_cancelled(ctx)
            if incoming:
                return _continue_candidate(deps, items, response_seq, reason=incoming, digest="")
            if not any(child.state == "running" for child in children):
                break
            if asyncio.get_running_loop().time() >= deadline:
                return _pause_completion(ctx, "completion_waiting")

    def evaluate() -> CompletionEvidence:
        if deps.completion_evidence is not None:
            return deps.completion_evidence()
        return evaluate_completion(
            ctx.store, turn_id=ctx.turn_id, thread_id=ctx.thread_id, workspace=ctx.workspace, policy=None,
        )

    hooks = ctx.hooks
    specs = tuple(spec for spec in hooks.specs if spec.event == "Stop") if hooks is not None else ()
    evidence = evaluate()
    invocations = _stop_invocations(specs, ctx.turn_id, response_seq, evidence)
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
            ctx.store.append_items(ctx.thread_id, ctx.turn_id, [ItemEntry(ItemKind.COMPLETION_CANDIDATE, payload)])
            recorded = payload

    def handle_blockers(observed: CompletionEvidence) -> TurnStatus | None:
        record(observed, ())
        dispositions = {blocker.disposition for blocker in observed.blockers}
        if "fail" in dispositions:
            return _finish_turn(ctx, TurnStatus.FAILED, "completion_requirements_failed")
        if "reconcile" in dispositions or "continue" not in dispositions:
            return _pause_completion(ctx, "completion_waiting")
        detail = "\n".join(
            f"- {blocker.code} ({blocker.subject})" for blocker in observed.blockers
            if blocker.disposition == "continue"
        )
        return _continue_candidate(
            deps, items, response_seq, reason="completion_requirements", digest=observed.digest,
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
            deps, items, response_seq, reason="completion_changed", digest=evidence.digest,
            text="Completion evidence or the Stop hook changed. Review the current candidate before finishing.",
        )
    if specs or deps.completion_evidence is not None:
        record(evidence, planned)

    if hooks is not None:
        def prepare_stop(conn: Connection) -> None:
            if _cancel_requested(read_turn_items_tx(conn, ctx.turn_id), ctx.turn_id):
                raise _TerminalCancelledError
            if incoming := _new_input_tx(conn, ctx, seen_input):
                raise _NewInputError(incoming)
            if ctx.authorize_dispatch is not None:
                ctx.authorize_dispatch(conn)

        active = any(
            item.kind == ItemKind.HOOK_INVOCATION and item.payload.get("event") == "Stop"
            and item.payload.get("status") == "blocked" for item in items
        )
        request = stop_hook_request(
            ctx.turn_id, answer, candidate_version(evidence), stop_hook_active=active,
        )
        for spec, invocation in invocations:
            latest = ctx.store.read_turn_items(ctx.turn_id)
            if _cancel_requested(latest, ctx.turn_id):
                return _finish_cancelled(ctx)
            if incoming := new_input():
                return _continue_candidate(deps, latest, response_seq, reason=incoming, digest="")
            try:
                outcome = await settle_hook(ctx, hooks, spec, request, invocation, latest, prepare_start=prepare_stop)
            except _TerminalCancelledError:
                return _finish_cancelled(ctx)
            except _NewInputError as exc:
                return _continue_candidate(deps, latest, response_seq, reason=str(exc), digest="")
            if outcome.status == "blocked":
                digest = args_digest({
                    "evidence": evidence.digest, "hook": spec.name, "revision": spec.revision,
                    "feedback": " ".join(outcome.feedback.split()),
                })
                return _continue_candidate(
                    deps, items, response_seq, reason="stop_hook_blocked", digest=digest,
                    text=f"Stop hook {spec.name} requested another step.\n{outcome.feedback}".rstrip(),
                )
            if outcome.status != "allowed":
                return _pause_completion(ctx, "stop_hook_unresolved")
    # Live checks can inspect Git and the filesystem outside SQLite. Capture the
    # ledger generation before those reads and seal it under the terminal writer lock.
    for _ in range(3):
        token = ctx.store.snapshot(change_token_tx) if deps.completion_evidence is not None else None
        current = evaluate()
        if current.blockers:
            return handle_blockers(current)
        if current.digest != evidence.digest:
            return _continue_candidate(
                deps, items, response_seq, reason="completion_changed", digest=current.digest,
                text="Completion evidence changed during final checks. Recheck the current version.",
            )
        try:
            return _finish_turn(
                ctx, TurnStatus.COMPLETED, "model_finished",
                input_after=seen_input, evidence_token=token,
            )
        except _NewInputError as exc:
            return _continue_candidate(deps, items, response_seq, reason=str(exc), digest="")
        except _CompletionEvidenceChangedError:
            continue
    return _pause_completion(ctx, "completion_waiting")


def _finish_operator(ctx: DispatchContext, operator: str, items: Sequence[Item]) -> TurnStatus:
    """An operator Turn ends at its single receipt and never requests a model continuation."""
    if _cancel_requested(items, ctx.turn_id):
        return _finish_cancelled(ctx)
    receipt = operator_tool_result(items, operator)
    payload = receipt.payload if receipt is not None else {}
    status = payload.get("status")
    if status == ResultStatus.OK:
        return _finish_turn(ctx, TurnStatus.COMPLETED, "operation_finished")
    if status == ResultStatus.OUTCOME_UNKNOWN:
        return _pause_for_reconciliation(ctx)
    error = error_code(payload)
    reason = error if isinstance(error, str) else "operation_incomplete"
    return _finish_turn(ctx, TurnStatus.FAILED, reason)


def _pause_for_reconciliation(ctx: DispatchContext) -> TurnStatus:
    # Leave undispatched siblings open until the outstanding receipt is resolved.
    transition(ctx.store, ctx.bus, ctx.turn_id, TurnStatus.PAUSED, reason="outcome_unknown")
    return TurnStatus.PAUSED


async def _settle_open_calls(
    deps: TurnDeps,
    initial_call: BoundCall | None,
    resume_calls: Sequence[BoundCall],
    *,
    reconciliation_pending: bool,
) -> TurnStatus | None:
    """Settle each declaration window against its own published catalog and approval basis."""
    ctx = deps.dispatch
    if initial_call is not None:
        receipts = await execute_batch((initial_call,), ctx)
        if any(receipt.status is ResultStatus.PAUSED for receipt in receipts):
            return TurnStatus.PAUSED
        reconciliation_pending |= any(receipt.status is ResultStatus.OUTCOME_UNKNOWN for receipt in receipts)

    for _, group in groupby(resume_calls, key=lambda call: call.declaration_seq):
        batch = tuple(group)
        mode = deps.tool_mode if isinstance(deps, ModelTurn) else "full"
        step = restore_step_tools(ctx.tools, ctx.permissions, mode, batch[0].request)
        resumed = replace(ctx, tools=step.tools_by_name, discoverable_names=step.discoverable_names)
        receipts = await execute_batch(batch, resumed, reconciliation_pending=reconciliation_pending)
        if any(receipt.status is ResultStatus.PAUSED for receipt in receipts):
            return TurnStatus.PAUSED
        reconciliation_pending |= any(receipt.status is ResultStatus.OUTCOME_UNKNOWN for receipt in receipts)
    return None


@dataclass(frozen=True, slots=True)
class _StepInput:
    source_window: list[Item]
    items: list[Item]
    observed_seq: int
    cancelled: bool
    plan: Item | None


def _read_step_tx(
    conn: Connection, ctx: DispatchContext, window: ContextWindow, work: WorkingState,
) -> _StepInput:
    """Take the visible input, cancellation and plan from one authorized snapshot."""
    if ctx.authorize_dispatch is not None:
        ctx.authorize_dispatch(conn)
    source, through = window.advance(conn, ctx.turn_id)
    visible = eligible_channel_items_tx(
        conn, source, str(ctx.workspace), ctx.thread_id, active_turn_id=ctx.turn_id, is_context_window=True,
    )
    work.observe_window(conn, visible)
    return _StepInput(
        source_window=source,
        items=visible,
        observed_seq=through,
        cancelled=turn_has_item_tx(conn, ctx.turn_id, ItemKind.CANCEL_REQUEST),
        plan=latest_turn_plan_item_tx(conn, ctx.turn_id),
    )


def _tools_for_step(
    deps: ModelTurn, permissions: PermissionContext, work: WorkingState, cache: ToolSearchCache,
) -> StepTools:
    ctx = deps.dispatch
    tools = step_tools(ctx.tools, permissions, deps.tool_mode, work.discoveries, cache=cache)
    query_workers = deps.worker_state
    if (
        query_workers is not None
        and deps.system_prompt is None
        and any(tool.definition.name == "spawn_subagent" for tool in tools.candidate_tools)
    ):
        work.worker_slots, work.assigned = ctx.store.snapshot(query_workers)
    return tools


async def _execute_declared_tools(
    ctx: DispatchContext,
    request: PreparedRequest,
    permissions: PermissionContext,
    response: ModelResponse,
    window_seq: int,
) -> TurnStatus | None:
    """Use the actual request catalog, including any capacity adjustments."""
    calls = (bind_tool_call(call, window_seq, request.basis) for call in response.tool_calls)
    step_ctx = replace(
        ctx,
        permissions=permissions,
        tools=request.tools.tools_by_name,
        discoverable_names=request.tools.discoverable_names,
    )
    receipts = await execute_batch(calls, step_ctx)
    if any(receipt.status is ResultStatus.PAUSED for receipt in receipts):
        return TurnStatus.PAUSED
    if any(receipt.status is ResultStatus.OUTCOME_UNKNOWN for receipt in receipts):
        if unknown_tool_results(ctx.store.read_turn_items(ctx.turn_id)):
            return _pause_for_reconciliation(ctx)
    return None


async def _advance_turn(
    deps: TurnDeps, resume_calls: Sequence[BoundCall], initial_call: BoundCall | None,
) -> TurnStatus:
    """Settle the prior window, then sample until a durable transition stops the loop."""
    ctx = deps.dispatch
    ctx.verify_authority()
    items = ctx.store.read_turn_items(ctx.turn_id)
    if _cancel_requested(items, ctx.turn_id):
        return _finish_cancelled(ctx)
    if initial_call is not None or resume_calls:
        paused = await _settle_open_calls(
            deps, initial_call, resume_calls, reconciliation_pending=bool(unknown_tool_results(items)),
        )
        if paused is not None:
            return paused
        items = ctx.store.read_turn_items(ctx.turn_id)
    if isinstance(deps, OperatorTurn):
        return _finish_operator(ctx, deps.tool_name, items)
    if unknown_tool_results(items):
        return _pause_for_reconciliation(ctx)

    if pending := _pending_response(items):
        response_seq, seen_input, answer = pending
        status = await _complete_candidate(
            deps, response_seq=response_seq, seen_input=seen_input, answer=answer,
        )
        if status is not None:
            return status

    attempts = attempt_records_from_items(items)
    work = WorkingState(ctx.turn_id, items)
    window = deps.context_window if deps.context_window is not None else ContextWindow(ctx.thread_id)
    search_cache = ToolSearchCache()
    capacity = RequestCapacity.restore(items)
    while True:
        step = ctx.store.snapshot(lambda conn: _read_step_tx(conn, ctx, window, work))
        if step.cancelled:
            return _finish_cancelled(ctx)
        work.reads.retain(step.items)
        permissions = ctx.refresh_permissions() if ctx.refresh_permissions else ctx.permissions
        tools = _tools_for_step(deps, permissions, work, search_cache)
        use_tail = capacity.take_continuation()
        request = await capacity.prepare(
            RequestBuilder(deps, work, permissions, step.plan, step.observed_seq),
            tools,
            items=step.items,
            source_window=step.source_window,
        )
        if request is None:
            continue
        try:
            response, window_seq = await sample_step(
                ctx, deps.model, request, observed_seq=step.observed_seq, attempts=attempts, use_tail=use_tail,
            )
        except ModelUnavailableError as exc:
            if capacity.retry_smaller(exc.failure, request):
                continue
            raise
        capacity.sampled()

        termination = response.termination
        if termination == "tools":
            status = await _execute_declared_tools(ctx, request, permissions, response, window_seq)
        elif termination == "answer":
            status = await _complete_candidate(
                deps, response_seq=window_seq, seen_input=step.observed_seq, answer=response.content,
            )
        elif termination in ("model_output_truncated", "model_stream_incomplete"):
            return _interrupt_turn(ctx, termination)
        else:
            return _finish_turn(ctx, TurnStatus.FAILED, termination)
        if status is not None:
            return status


def _standalone_result(ctx: DispatchContext, permissions: PermissionContext) -> TurnResult:
    """Low-level callers predate Session.result and expect missing tools in unknown_calls too."""
    turn, items, children, proofs = ctx.store.snapshot(lambda conn: read_result_tx(conn, ctx.turn_id))
    result = project_result(
        turn, items, ctx.workspace, ctx.store.db_path, policy_revision=permissions.policy.revision,
        approval_mode_changed=lambda item: item.payload.get(APPROVAL_MODE_KEY, permissions.mode) != permissions.mode,
        children=children, receipts=proofs,
    )
    if result.unknown_tool_calls:
        legacy = tuple(dict.fromkeys((*result.unknown_tool_calls, *result.unknown_calls)))
        return replace(result, unknown_calls=legacy)
    return result


async def run_turn(
    deps: TurnDeps,
    *,
    resume_calls: Sequence[BoundCall] = (),
    initial_call: BoundCall | None = None,
    read_result: Callable[[str], TurnResult] | None = None,
) -> TurnResult:
    """Commit one outcome under the caller's execution lock, then read it from the ledger."""
    ctx = deps.dispatch
    permissions = ctx.permissions
    try:
        status = await _advance_turn(deps, resume_calls, initial_call)
        if (
            status is TurnStatus.PAUSED
            and ctx.refresh_permissions is not None
            and ctx.store.snapshot(lambda conn: read_approval_pause_tx(conn, ctx.turn_id))
        ):
            permissions = ctx.refresh_permissions()
    except ContextCapacityError as exc:
        _interrupt_turn(ctx, str(exc))
    except ModelDispatchRefusedError as exc:
        if exc.reason == "cancel_requested":
            _finish_cancelled(ctx)
        else:
            _pause_for_budget(deps, Admission(False, exc.reason, exc.dimension))
    except asyncio.CancelledError:
        # A durable cancel request takes precedence over the executor shutting down.
        _interrupt_turn(ctx, "executor_stopped")
    except ModelUnavailableError as exc:
        reason = f"model_unavailable:{exc.failure.kind}: {exc}"
        if exc.reason_code is not None:
            reason = f"{reason} [{exc.reason_code}]"
        _interrupt_turn(ctx, reason)
    except ChannelForbiddenError as exc:
        _finish_turn(ctx, TurnStatus.FAILED, f"{type(exc).__name__}: {exc}")
    except Exception as exc:  # noqa: BLE001 — release ownership while leaving the Turn recoverable
        _interrupt_turn(ctx, f"executor_error:{type(exc).__name__}")

    if read_result is not None:
        return read_result(ctx.turn_id)
    return _standalone_result(ctx, permissions)
