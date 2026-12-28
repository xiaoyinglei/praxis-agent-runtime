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
from pathlib import Path
from sqlite3 import Connection
from typing import Literal

from praxis.core.agents import wait_for_child_activity
from praxis.core.approvals import pending_approval_summaries
from praxis.core.budget import Admission, BudgetTracker, close_model_claims
from praxis.core.compaction import (
    SUMMARY_MAX_OUTPUT_TOKENS,
    SUMMARY_PROMPT_MAX_CHARS,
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
from praxis.core.pipeline import ExecCtx, Receipt, SandboxCompiler, SandboxFinalizer, execute_batch, settle_hook
from praxis.core.recovery import mark_interrupted
from praxis.core.request import RequestBuilder
from praxis.core.request_capacity import ContextCapacityError, RequestCapacity
from praxis.core.results import ResumeAction as ResumeAction
from praxis.core.results import TurnResult as TurnResult
from praxis.core.results import pending_stop_hooks as pending_stop_hooks
from praxis.core.sampling import attempt_records_from_items, sample_step
from praxis.core.statemachine import TurnStatus, transition
from praxis.core.tool_discovery import ToolSearchCache, restore_step_tools, step_tools
from praxis.core.working_state import WorkingState
from praxis.protocol.attachments import AttachmentRef
from praxis.protocol.channels import ChannelForbiddenError
from praxis.protocol.hooks import HookSetup, HookSpec, hook_invocation_id, stop_hook_request
from praxis.protocol.items import Item, ItemKind
from praxis.protocol.json import JsonValue
from praxis.protocol.messages import ToolCall, error_code
from praxis.protocol.models import (
    ModelAdapter,
    ModelSettings,
    WireRequest,
    response_termination,
)
from praxis.protocol.permission import ApprovalSummary, PermissionContext
from praxis.protocol.retry import (
    ModelDispatchRefusedError,
    ModelFailure,
    ModelUnavailableError,
    RetryingStream,
)
from praxis.protocol.skills import SkillCatalog
from praxis.protocol.tools import BoundCall, ResultStatus, Tool, args_digest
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

_UNKNOWN_TOOL_ERROR_CODE = "unknown_tool"
_CHILD_WAIT_SECONDS = 60.0


# ---------------------------------------------------------------------------
# 依赖与循环状态(注入式:core 不认识具体 adapter/tool 实现)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TurnDeps:
    """Session bindings and runtime services available for the duration of a Turn."""

    store: Store
    bus: EventBus
    adapter: ModelAdapter | None
    tools: Mapping[str, Tool]
    permissions: PermissionContext
    workspace: Path
    system_prompt: str
    compile_sandbox: SandboxCompiler | None = None
    finalize_sandbox: SandboxFinalizer | None = None
    artifacts: ArtifactStore | None = None
    attachment_content: Callable[[AttachmentRef], str] | None = None
    retry_stream: RetryingStream | None = None
    # An optional summary threshold. The hard window still includes the output reserve.
    compact_limit_tokens: int | None = None
    measure_tokens: Callable[[WireRequest], int] | None = None
    context_window_tokens: int | None = None
    context_window: ContextWindow | None = None
    classify_failure: Callable[[BaseException], ModelFailure] | None = None
    command_status: Callable[[str], str] | None = None
    summary_max_output_tokens: int = SUMMARY_MAX_OUTPUT_TOKENS
    summary_prompt_max_chars: int = SUMMARY_PROMPT_MAX_CHARS
    hooks: HookSetup | None = None
    skills_catalog: SkillCatalog | None = None
    memory_navigation: MemorySnapshot | Callable[[], MemorySnapshot | None] | None = None
    budget: BudgetTracker | None = None
    # Re-read authority at step boundaries and after waiting for a workspace lease.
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


def _model_call(call: ToolCall, window_seq: int, basis: Mapping[str, JsonValue]) -> BoundCall:
    """Associate each declaration with the publication and approval window that produced it."""
    return BoundCall(
        call_id=call.call_id,
        name=call.name,
        input=call.input,
        declaration_seq=window_seq,
        request=basis,
    )


def _note_unknown(result: Receipt, unknown_calls: list[str]) -> None:
    """未知工具已由 pipeline 落 error result 并回流给模型;这里只为上层收集展示面。"""
    if result.status is ResultStatus.ERROR and result.error and result.error.code == _UNKNOWN_TOOL_ERROR_CODE:
        unknown_calls.append(result.call_id)


def _collect_pending_approvals(deps: TurnDeps, turn_id: str) -> tuple[ApprovalSummary, ...]:
    """Project the currently paused request and its exact decision facts."""
    permissions = deps.refresh_permissions() if deps.refresh_permissions is not None else deps.permissions
    return pending_approval_summaries(
        deps.store.snapshot(lambda conn: read_approval_pause_tx(conn, turn_id)),
        policy_revision=permissions.policy.revision,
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


async def _resume_tools(
    deps: TurnDeps,
    ctx: ExecCtx,
    calls: Sequence[BoundCall],
    *,
    verify_authority: Callable[[], None],
    reconciliation_pending: bool,
) -> list[Receipt]:
    """Each open declaration may have used a different catalog and approval basis."""
    results: list[Receipt] = []
    for _, group in groupby(calls, key=lambda call: call.declaration_seq):
        batch = tuple(group)
        step = restore_step_tools(deps.tools, ctx.permissions, deps.tool_mode, batch[0].request)
        resumed = replace(ctx, tools=step.tools_by_name, discoverable_names=step.discoverable_names)
        receipts = await execute_batch(
            batch,
            resumed,
            verify_authority=verify_authority,
            reconciliation_pending=reconciliation_pending,
        )
        results.extend(receipts)
        if any(result.status is ResultStatus.PAUSED for result in receipts):
            break
        reconciliation_pending |= any(result.status is ResultStatus.OUTCOME_UNKNOWN for result in receipts)
    return results


def _finish_operator(
    deps: TurnDeps,
    state: TurnState,
    operator: str,
    last_content: str,
    unknown_calls: list[str],
) -> TurnResult:
    """An operator Turn ends at its single receipt and never requests a model continuation."""
    items = deps.store.read_turn_items(state.turn_id)
    if _cancel_requested(items, state.turn_id):
        return _converge_cancelled(deps, state, last_content, unknown_calls)
    receipt = operator_tool_result(items, operator)
    payload = receipt.payload if receipt is not None else {}
    tool_status = payload.get("status")
    status = TurnStatus.COMPLETED if tool_status == ResultStatus.OK else TurnStatus.FAILED
    error = error_code(payload)
    reason = (
        "operation_finished"
        if status == TurnStatus.COMPLETED
        else (error if isinstance(error, str) else "operation_incomplete")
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
        state.turn_id,
        status,
        tool_result_text(payload),
        reason,
        unknown_calls=tuple(unknown_calls),
    )


async def run_turn(
    deps: TurnDeps,
    state: TurnState,
    *,
    resume_calls: Sequence[BoundCall] = (),
    initial_call: BoundCall | None = None,
) -> TurnResult:
    """Advance a running Turn until it completes, pauses, fails or is interrupted.

    Settle resumed calls in their original windows before asking the model for
    another response. Only committed tool results update the next request.
    """
    unknown_calls: list[str] = []
    last_content = ""
    turn = get_turn(deps.store, state.turn_id)
    query_workers = deps.worker_state
    window = deps.context_window if deps.context_window is not None else ContextWindow(state.thread_id)

    def live_context(conn: Connection) -> tuple[list[Item], list[Item], int, bool, Item | None]:
        authorize_channel(conn)
        raw, through = window.advance(conn, state.turn_id)
        eligible = eligible_channel_items_tx(
            conn,
            raw,
            str(deps.workspace),
            state.thread_id,
            active_turn_id=state.turn_id,
            is_context_window=True,
        )
        work.observe_window(conn, eligible)
        return (
            raw,
            eligible,
            through,
            turn_has_item_tx(conn, state.turn_id, ItemKind.CANCEL_REQUEST),
            latest_turn_plan_item_tx(conn, state.turn_id),
        )

    try:
        source = (
            deps.store.snapshot(lambda conn: turn_source_tx(conn, turn.binding, str(deps.workspace), state.thread_id))
            if turn is not None
            else None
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
        if resume_calls:
            resumed_results = await _resume_tools(
                deps,
                ctx,
                resume_calls,
                verify_authority=verify_channel,
                reconciliation_pending=waiting_for_receipts,
            )
            for result in resumed_results:
                if result.status is ResultStatus.PAUSED:
                    return _paused_result(deps, state, last_content, unknown_calls)
                _note_unknown(result, unknown_calls)
        if deps.operator_tool is not None:
            return _finish_operator(deps, state, deps.operator_tool, last_content, unknown_calls)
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
                deps,
                state,
                ctx,
                response_seq=response_seq,
                seen_input=seen_input,
                answer=last_content,
                reported_unknown=unknown_calls,
            )
            if resumed is not None:
                return resumed
        attempts = attempt_records_from_items(turn_items)
        work = WorkingState(state.turn_id, turn_items)
        search_cache = ToolSearchCache()
        capacity = RequestCapacity.restore(turn_items)
        while True:
            raw_window, items, observed_seq, cancelled, plan_item = deps.store.snapshot(live_context)
            # Cross-process cancellation must stop the next model request.
            if cancelled:
                return _converge_cancelled(deps, state, last_content, unknown_calls)
            work.reads.retain(items)
            permissions = deps.refresh_permissions() if deps.refresh_permissions else deps.permissions
            step = step_tools(deps.tools, permissions, deps.tool_mode, work.discoveries, cache=search_cache)
            if (
                query_workers is not None
                and turn is not None
                and deps.use_agent_instructions
                and any(t.definition.name == "spawn_subagent" for t in step.candidate_tools)
            ):
                work.worker_slots, work.assigned = deps.store.snapshot(lambda conn: query_workers(conn, turn))
            use_tail = capacity.take_continuation()
            request = await capacity.prepare(
                RequestBuilder(deps, adapter, work, permissions, plan_item, observed_seq),
                step,
                items=items,
                source_window=raw_window,
                thread_id=state.thread_id,
                authorize=ctx.authorize_dispatch,
            )
            if request is None:
                continue
            try:
                response, window_seq = await sample_step(
                    deps,
                    state,
                    adapter,
                    request,
                    observed_seq=observed_seq,
                    attempts=attempts,
                    use_tail=use_tail,
                    authorize_dispatch=ctx.authorize_dispatch,
                )
            except ModelUnavailableError as exc:
                if capacity.retry_smaller(exc.failure, request):
                    continue
                raise
            capacity.sampled()
            last_content = response.content
            termination = response.termination
            if termination != "tools":
                turn_items = deps.store.read_turn_items(state.turn_id)
                if _cancel_requested(turn_items, state.turn_id):
                    return _converge_cancelled(deps, state, response.content, unknown_calls)
                if termination in ("model_output_truncated", "model_stream_incomplete"):
                    return _interrupt_turn(deps, state, termination, response.content, unknown_calls)
                if termination != "answer":
                    return _finish_turn(deps, state, TurnStatus.FAILED, termination, response.content, unknown_calls)
                completion = await _complete_candidate(
                    deps,
                    state,
                    ctx,
                    response_seq=window_seq,
                    seen_input=observed_seq,
                    answer=response.content,
                    reported_unknown=unknown_calls,
                )
                if completion is not None:
                    return completion
                continue
            calls = (_model_call(call, window_seq, request.basis) for call in response.tool_calls)
            step_ctx = replace(
                ctx,
                permissions=permissions,
                tools=request.tools.tools_by_name,
                discoverable_names=request.tools.discoverable_names,
            )
            results = await execute_batch(calls, step_ctx, verify_authority=verify_channel)
            for result in results:
                if result.status is ResultStatus.PAUSED:
                    return _paused_result(deps, state, last_content, unknown_calls)
                _note_unknown(result, unknown_calls)
            if any(result.status is ResultStatus.OUTCOME_UNKNOWN for result in results):
                if paused := _reconciliation_pause(
                    deps,
                    state,
                    last_content,
                    deps.store.read_turn_items(state.turn_id),
                ):
                    return paused
    except ContextCapacityError as exc:
        return _interrupt_turn(deps, state, str(exc), last_content, unknown_calls)
    except ModelDispatchRefusedError as exc:
        if exc.reason == "cancel_requested":
            return _converge_cancelled(deps, state, last_content, unknown_calls)
        return _budget_paused(
            deps,
            state,
            Admission(False, exc.reason, exc.dimension),
            last_content,
            unknown_calls,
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
            deps,
            state,
            TurnStatus.FAILED,
            f"{type(exc).__name__}: {exc}",
            last_content,
            unknown_calls,
        )
    except Exception as exc:  # noqa: BLE001 — stop ownership while leaving the original Turn recoverable
        return _interrupt_turn(deps, state, f"executor_error:{type(exc).__name__}", last_content, unknown_calls)
