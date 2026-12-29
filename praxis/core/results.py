"""Project durable Turn facts into the result shared by the CLI, SDK and host."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path
from sqlite3 import Connection
from typing import Literal

from praxis.core.agents import children_summary_tx
from praxis.core.approvals import current_pause, pending_approval_summaries
from praxis.core.compensation import unknown_tool_results
from praxis.core.completion import ToolProof, verification_outcome, workspace_mutated
from praxis.core.context import operator_tool_result, tool_result_text
from praxis.core.delivery import dispatch_results
from praxis.core.resolutions import RESOLUTION_PAUSES, PendingResolution, pending_resolutions
from praxis.core.statemachine import TurnStatus
from praxis.protocol.agents import ChildSummary
from praxis.protocol.budget import BUDGET_CONTENTION_REASON
from praxis.protocol.completion import COMPLETION_RETRY_REASONS, completion_from_binding
from praxis.protocol.delivery import VERIFY_CHANGES_TOOL
from praxis.protocol.hooks import fold_hook_items
from praxis.protocol.items import Item, ItemKind
from praxis.protocol.models import declared_tool_calls
from praxis.protocol.permission import ApprovalSummary, PermissionNotice
from praxis.protocol.workspaces import WorkspaceCheckpoints
from praxis.store.log import read_turn_items_tx
from praxis.store.turns import Turn, get_turn_tx


class ResumeAction(StrEnum):
    CONFIRM = "confirm"
    APPROVE = "approve"
    RECONCILE = "reconcile"
    EXTEND_BUDGET = "extend_budget"
    RETRY = "retry"


def retry_transition(reason: str | None) -> str | None:
    """Return the transition reason for a pause that can be retried without new input."""
    if reason in COMPLETION_RETRY_REASONS:
        return "completion_recheck"
    if reason == BUDGET_CONTENTION_REASON:
        return "budget_recheck"
    if reason == "pricing_unavailable":
        return "pricing_recheck"
    return None


@dataclass(frozen=True)
class TurnResult:
    """A Session result describes one committed Turn, including all its permission notices.

    unknown_tool_calls diagnoses unrecognized names. unknown_calls identifies unresolved
    effects and Stop hooks. Only pending_resolutions identifies each actionable receipt.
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
    pending_resolutions: tuple[PendingResolution, ...] = ()
    verification: Literal["not_requested", "pending", "passed", "failed", "unknown"] = "not_requested"
    verification_version: str | None = None
    verification_checks: tuple[str, ...] = ()
    verification_proof_ids: tuple[str, ...] = ()
    workspace_matches_verification: bool | None = None
    unknown_tool_calls: tuple[str, ...] = ()

    @property
    def resume_actions(self) -> tuple[ResumeAction, ...]:
        """Return the controls applicable to this result, independently of its cause."""
        if self.status is TurnStatus.INTERRUPTED:
            return (ResumeAction.CONFIRM,)
        if self.status is not TurnStatus.PAUSED:
            return ()
        if self.reason == "approval_required" and self.pending_approvals:
            return (ResumeAction.APPROVE,)
        if self.reason in RESOLUTION_PAUSES and any(item.actions for item in self.pending_resolutions):
            return (ResumeAction.RECONCILE,)
        if self.reason == "budget_exhausted":
            return (ResumeAction.EXTEND_BUDGET,)
        if retry_transition(self.reason) is not None:
            return (ResumeAction.RETRY,)
        return ()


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


def _last_model_response_text(items: Sequence[Item]) -> str:
    for item in reversed(items):
        if item.kind == ItemKind.MODEL_RESPONSE:
            content = item.payload.get("content")
            if isinstance(content, str):
                return content
    return ""


def read_result_tx(
    conn: Connection, turn_id: str,
) -> tuple[Turn, list[Item], tuple[ChildSummary, ...], tuple[ToolProof, ...]]:
    """Read one parent log and all associated worker states at one ledger revision."""
    turn = get_turn_tx(conn, turn_id)
    if turn is None:
        raise ValueError(f"unknown turn_id: {turn_id!r}")
    items = read_turn_items_tx(conn, turn_id)
    has_children = any(item.kind == ItemKind.CHILD_ALLOCATION for item in items)
    needs_proofs = has_children or turn.binding.get("operator_tool") == VERIFY_CHANGES_TOOL
    proofs = tuple(dispatch_results(items)) if needs_proofs else ()
    children = children_summary_tx(conn, turn.thread_id, items, proofs) if has_children else ()
    return turn, items, children, proofs


def _operator_verification(result: TurnResult, items: Sequence[Item], proofs: Sequence[ToolProof]) -> TurnResult:
    request = next((i for i in items if i.kind == ItemKind.OPERATOR_REQUEST), None)
    calls = declared_tool_calls(request) if request is not None else None
    check = calls[0].input.get("check") if calls else None
    if not calls or not isinstance(check, str):
        return replace(result, verification="unknown")
    result = replace(result, verification_checks=(check,))
    receipt = operator_tool_result(items, VERIFY_CHANGES_TOOL)
    if receipt is None and result.status in (TurnStatus.RUNNING, TurnStatus.PAUSED):
        return replace(result, verification="pending")
    for dispatch, item, facts in proofs:
        if receipt != item or dispatch.payload.get("input") != calls[0].input:
            continue
        outcome = verification_outcome(item, facts, check)
        version = facts.get("version")
        if outcome != "unknown" and isinstance(version, str):
            return replace(result, verification=outcome, verification_version=version,
                           verification_proof_ids=(item.item_id,))
    return replace(result, verification="unknown")


def _voluntary_check(result: TurnResult, proofs: Sequence[ToolProof]) -> TurnResult:
    """Report the last live check of this Turn, without imposing a completion requirement."""
    if result.status != TurnStatus.COMPLETED:
        return result
    for call, receipt, facts in reversed(proofs):
        if workspace_mutated(call, facts):
            break
        if call.payload.get("name") != VERIFY_CHANGES_TOOL:
            continue
        args = call.payload.get("input")
        if not isinstance(args, Mapping) or args.get("current") is not True:
            continue
        check, tree = args.get("check"), facts.get("tree")
        if (not isinstance(check, str) or not isinstance(tree, str) or not tree or facts.get("selector") != "current"
                or facts.get("source_turn_id") != result.turn_id):
            return replace(result, verification="unknown")
        outcome = verification_outcome(receipt, facts, check)
        if outcome == "unknown":
            return replace(result, verification="unknown")
        return replace(result, verification=outcome, verification_checks=(check,),
                       verification_version=f"workspace:{tree}", verification_proof_ids=(receipt.item_id,))
    return result


def with_verification(
    result: TurnResult, turn: Turn, items: Sequence[Item], receipts: Sequence[ToolProof],
) -> TurnResult:
    """Read the recorded verdict for this response. Never run checks when reading status."""
    if turn.binding.get("operator_tool") == VERIFY_CHANGES_TOOL:
        return _operator_verification(result, items, receipts)
    try:
        policy = completion_from_binding(turn.binding)
    except ValueError:
        # A reader can still show the original Turn for an unsupported policy version.
        return replace(result, verification="unknown")
    if policy is None and result.children_summary:
        return _voluntary_check(result, receipts)
    if policy is None or not (policy.local_checks or policy.ci):
        return result
    ci = policy.ci.checks if policy.ci else ()
    waiting = result.status in (TurnStatus.RUNNING, TurnStatus.PAUSED)
    result = replace(result, verification="pending" if waiting else "unknown",
                     verification_checks=policy.local_checks + ci)
    response = next((i for i in reversed(items) if i.kind == ItemKind.MODEL_RESPONSE), None)
    candidate = next((i for i in reversed(items) if i.kind == ItemKind.COMPLETION_CANDIDATE), None)
    if (candidate is None or response is None or candidate.seq <= response.seq
            or candidate.payload.get("response_seq") != response.seq):
        return result
    payload = candidate.payload
    version = payload.get("verified_version")
    blockers = payload.get("blockers")
    if not isinstance(blockers, tuple):
        return result
    failures = payload.get("failed_checks")
    if isinstance(failures, tuple) and failures:
        failed = [(row[1], row[2]) for row in failures if isinstance(row, tuple) and len(row) == 3
                  and row[0] in policy.local_checks and isinstance(row[1], str) and isinstance(row[2], str)]
        if failed:
            versions = {version for version, _ in failed}
            return replace(result, verification="failed", verification_proof_ids=tuple(proof for _, proof in failed),
                           verification_version=versions.pop() if len(versions) == 1 else None)
    if not isinstance(version, str) or not version or version != payload.get("version"):
        return result
    if ci and any(isinstance(b, Mapping) and b.get("code") == "ci_failed" for b in blockers):
        return replace(result, verification="failed", verification_version=version,
                       verification_proof_ids=(candidate.item_id,))
    checks = payload.get("verified_checks")
    if (blockers or result.status != TurnStatus.COMPLETED or payload.get("ci_passed") != ci
            or not isinstance(checks, tuple)):
        return result
    proofs = {row[0]: row[1] for row in checks if isinstance(row, tuple) and len(row) == 2
              and isinstance(row[0], str) and isinstance(row[1], str) and row[1]}
    if set(proofs) != set(policy.local_checks) or len(proofs) != len(checks):
        return result
    ids = tuple(proofs[name] for name in policy.local_checks)
    return replace(result, verification="passed", verification_version=version,
                   verification_proof_ids=ids + ((candidate.item_id,) if ci else ()))


def compare_verified_workspace(
    result: TurnResult, receipts: Sequence[ToolProof], checkpoints: WorkspaceCheckpoints,
) -> TurnResult:
    """Local proofs of a passed candidate share one tree. CI alone has no local snapshot."""
    for dispatch, receipt, facts in receipts:
        if receipt.item_id not in result.verification_proof_ids or dispatch.payload.get("name") != VERIFY_CHANGES_TOOL:
            continue
        tree, version, selector = facts.get("tree"), facts.get("version"), facts.get("selector")
        if not isinstance(tree, str) or not isinstance(version, str):
            return result
        if selector not in ("current", "checkpoint_id", "preview_id"):
            return result
        checkpoint_id = None if selector == "preview_id" else version
        matches = checkpoints.matches_verification(tree, checkpoint_id=checkpoint_id)
        return replace(result, workspace_matches_verification=matches)
    return result


def _unknown_tool_calls(items: Sequence[Item]) -> tuple[str, ...]:
    calls = []
    for item in items:
        if item.kind != ItemKind.TOOL_RESULT or item.payload.get("dispatch_id") is not None:
            continue
        error = item.payload.get("error")
        call_id = item.payload.get("call_id")
        if isinstance(error, Mapping) and error.get("code") == "unknown_tool" and isinstance(call_id, str):
            calls.append(call_id)
    return tuple(calls)


def project_result(
    turn: Turn, items: Sequence[Item], workspace: Path, database: Path, *, policy_revision: str,
    approval_mode_changed: Callable[[Item], bool], children: tuple[ChildSummary, ...],
    receipts: Sequence[ToolProof],
) -> TurnResult:
    last = next((i for i in reversed(items) if i.kind == ItemKind.TURN_STATUS), None)
    reason = last.payload.get("reason") if last else None
    dimension = last.payload.get("budget_dimension") if last else None
    hooks = pending_stop_hooks(items)
    operator = turn.binding.get("operator_tool")
    receipt = operator_tool_result(items, operator) if isinstance(operator, str) else None
    pause = current_pause(items)
    current_requests = {item.seq for item in pause[1] if not approval_mode_changed(item)} if pause else set()
    approvals = pending_approval_summaries(items, policy_revision=policy_revision) if current_requests else ()
    result = TurnResult(
        turn_id=turn.turn_id,
        status=TurnStatus(turn.status),
        output=tool_result_text(receipt.payload) if receipt is not None else _last_model_response_text(items),
        reason=reason if isinstance(reason, str) else None,
        budget_dimension=dimension if isinstance(dimension, str) and reason == "budget_exhausted" else None,
        children_summary=children,
        pending_approvals=tuple(a for a in approvals if a.request_seq in current_requests),
        unknown_tool_calls=_unknown_tool_calls(items),
        unknown_calls=tuple(dict.fromkeys((*unknown_tool_results(items), *hooks))),
        pending_resolutions=pending_resolutions(
            items, hooks, workspace, database,
        )
        if turn.status == TurnStatus.PAUSED and isinstance(reason, str) and reason in RESOLUTION_PAUSES else (),
        notices=tuple(
            PermissionNotice(kind, text, event_id)
            for item in items if item.kind == ItemKind.PERMISSION_NOTICE
            if isinstance(kind := item.payload.get("kind"), str)
            and isinstance(text := item.payload.get("text"), str)
            and isinstance(event_id := item.payload.get("event_id"), str)
        ),
    )
    return with_verification(result, turn, items, receipts)
