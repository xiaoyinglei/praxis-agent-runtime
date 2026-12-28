"""Evaluate a completion candidate against typed, current delivery evidence."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from sqlite3 import Connection
from typing import Literal

from praxis.core.delivery import DeliveryJournal, dispatch_results
from praxis.core.statemachine import TurnStatus
from praxis.protocol.agents import ROOT_WORKSPACE_KEY
from praxis.protocol.channel_delivery import OPEN_PULL_REQUEST_TOOL, PUSH_DELIVERY_TOOL, CIRequest
from praxis.protocol.completion import CompletionCI, CompletionPolicy, CompletionPublication
from praxis.protocol.delivery import APPLY_BUNDLE_TOOL, VERIFY_CHANGES_TOOL, DeliveryCommitResult, DeliveryError
from praxis.protocol.items import Item, ItemKind
from praxis.protocol.json import JsonValue, canonical_json
from praxis.protocol.messages import error_code
from praxis.protocol.operations import CheckObservation
from praxis.protocol.tools import ResultStatus, ToolSource
from praxis.protocol.workspaces import REWIND_TOOL
from praxis.store.channel_delivery import get_intent_tx
from praxis.store.channel_outbox import get_outbox_tx
from praxis.store.log import Store
from praxis.store.turns import get_turn

type CompletionDisposition = Literal["continue", "wait", "reconcile", "fail"]

_FILE_MUTATORS = ("write", "apply_patch", APPLY_BUNDLE_TOOL, "integrate_child_workspace")
_TERMINAL = (TurnStatus.COMPLETED, TurnStatus.CANCELLED, TurnStatus.FAILED)


@dataclass(frozen=True, slots=True)
class VerificationReceipt:
    check: str
    check_revision: str
    selector: str
    version: str
    tree: str | None
    baseline_checkpoint_id: str | None
    source_turn_id: str


@dataclass(frozen=True, slots=True)
class CompletionBlocker:
    code: str
    subject: str
    disposition: CompletionDisposition = "continue"

    def payload(self) -> dict[str, JsonValue]:
        return {"code": self.code, "subject": self.subject, "disposition": self.disposition}


@dataclass(frozen=True, slots=True)
class CompletionEvidence:
    version: str | None
    digest: str
    blockers: tuple[CompletionBlocker, ...]
    proof_ids: tuple[str, ...]
    # A negative receipt explains the pause but cannot satisfy a requirement.
    failed_checks: tuple[tuple[str, str, str], ...] = ()
    ci_passed: tuple[str, ...] = ()
    verified_checks: tuple[tuple[str, str], ...] = ()

    def payload(self) -> dict[str, JsonValue]:
        return {
            "version": self.version, "digest": self.digest,
            "blockers": tuple(blocker.payload() for blocker in self.blockers), "proof_ids": self.proof_ids,
            "verified_version": self.version, "failed_checks": self.failed_checks, "ci_passed": self.ci_passed,
            "verified_checks": self.verified_checks,
        }


type CurrentCheck = Callable[[VerificationReceipt, DeliveryCommitResult | None], str | None]
type Checks = Callable[[CIRequest], CheckObservation]
type ToolProof = tuple[Item, Item, Mapping[str, JsonValue]]


def completion_instructions(policy: CompletionPolicy, turn_id: str) -> str:
    lines = [
        "The operator supplied completion requirements for this Turn.",
        "Finish when the required evidence is recorded. An answer alone does not satisfy these requirements.",
        policy.model_dump_json(exclude_none=True),
    ]
    if policy.integrate_write_children:
        lines.append(
            "Wait for each write child. Use integrate_child_workspace to inspect all changes without paths. "
            "Apply the inspected bundle or inspect and apply subsets covering every changed path. "
            "Explicitly discard only when the remaining work can be removed."
        )
    if policy.commit_branch is not None:
        lines.append(
            f"Use preview_changes with source_turn_id={turn_id} and the required branch to prepare the Git candidate."
        )
    if policy.local_checks:
        selection = "its preview_id" if policy.commit_branch is not None else "current=true"
        lines.append(
            "After the last parent edit or integration, run verify_changes with each required "
            f"check name and {selection}. A bundle check alone does not cover the combined result."
        )
    return "\n".join(lines)


def workspace_mutated(dispatch: Item, facts: Mapping[str, JsonValue]) -> bool:
    name = dispatch.payload.get("name")
    # Applied links have no regular-file receipt. A late conflict may also
    # report a nonempty applied prefix despite an error status.
    if name in (APPLY_BUNDLE_TOOL, "integrate_child_workspace") and facts.get("applied"):
        return True
    if name in _FILE_MUTATORS:
        return bool(facts.get("file_changes"))
    paths = facts.get("paths")
    return name == REWIND_TOOL and isinstance(paths, tuple) and any(
        isinstance(path, Mapping) and path.get("status") == "applied" for path in paths
    )


def _verification_target(
    dispatch: Item, arguments: Mapping[str, JsonValue], facts: Mapping[str, JsonValue],
    delivery: DeliveryJournal | None,
) -> tuple[str | None, str | None]:
    if isinstance(preview_id := arguments.get("preview_id"), str):
        if delivery is None:
            return None, None
        try:
            preview = delivery.recorded_preview(preview_id)
        except DeliveryError:
            return None, None
        return preview.source_turn_id, preview.tree
    source = facts.get("source_turn_id", dispatch.turn_id)
    return source if isinstance(source, str) else None, None


def verification_outcome(
    result: Item, facts: Mapping[str, JsonValue], check: str,
) -> Literal["passed", "failed", "unknown"]:
    """Only an actual exit on the same inputs is evidence about the check."""
    revision, version, code = (facts.get(key) for key in ("check_revision", "version", "exit_code"))
    if (
        facts.get("check") != check or not isinstance(revision, str) or not revision
        or facts.get("observed_check_revision") != revision or not isinstance(version, str) or not version
        or facts.get("observed_version") != version or type(code) is not int
    ):
        return "unknown"
    if result.payload.get("status") == ResultStatus.OK and code == 0:
        return "passed"
    if (
        result.payload.get("status") == ResultStatus.ERROR
        and code != 0
        and error_code(result.payload) == "verification_failed"
    ):
        return "failed"
    return "unknown"


def _verification_receipt(
    result: Item, arguments: Mapping[str, JsonValue], facts: Mapping[str, JsonValue],
    check: str, source: str,
) -> VerificationReceipt | None:
    revision, selector, version = (facts.get(key) for key in ("check_revision", "selector", "version"))
    tree, baseline = facts.get("tree"), facts.get("baseline_checkpoint_id")
    if (
        not isinstance(revision, str) or not isinstance(version, str)
        or (tree is not None and not isinstance(tree, str))
        or (baseline is not None and not isinstance(baseline, str))
        or ("source_turn_id" in facts and facts["source_turn_id"] != source)
    ):
        return None
    selected = (
        selector == "current" and arguments.get("current") is True
        or selector in ("checkpoint_id", "preview_id") and arguments.get(selector) == version
    )
    if not selected or not isinstance(selector, str):
        return None
    return VerificationReceipt(check, revision, selector, version, tree, baseline, source)


type CheckProof = tuple[str, str, str]  # check name, current version, result item ID


def _local_checks(
    checks: tuple[str, ...], results: Sequence[ToolProof], mutation: int, source: str,
    delivery: DeliveryJournal | None, commit: DeliveryCommitResult | None, current_check: CurrentCheck | None,
) -> tuple[tuple[CheckProof, ...], tuple[CheckProof, ...]]:
    verified: list[CheckProof] = []
    failed: list[CheckProof] = []
    pending = set(checks)
    for dispatch, result, facts in reversed(results):
        if not pending or result.seq <= mutation:
            break
        if dispatch.payload.get("name") != VERIFY_CHANGES_TOOL:
            continue
        args = dispatch.payload.get("input")
        if not isinstance(args, Mapping) or not isinstance(check := args.get("check"), str) or check not in pending:
            continue
        # A pre-apply bundle check is independent of checks on the completed candidate.
        target_source, target_tree = _verification_target(dispatch, args, facts, delivery)
        if "bundle_id" in args or target_source != source:
            continue
        pending.remove(check)
        if dispatch.seq <= mutation or current_check is None:
            continue
        outcome = verification_outcome(result, facts, check)
        if outcome == "unknown":
            continue
        receipt = _verification_receipt(result, args, facts, check, source)
        if receipt is None or (receipt.selector == "preview_id" and receipt.tree != target_tree):
            continue
        if commit is not None and (
            receipt.selector != "preview_id" or target_tree != commit.intent.preview.tree
        ):
            continue
        if (version := current_check(receipt, commit)) is not None:
            receipts = verified if outcome == "passed" else failed
            receipts.append((check, version, result.item_id))
    return tuple(verified), tuple(failed)


def child_disposition(
    results: Sequence[ToolProof], allocation: Item, child: str,
) -> tuple[str, tuple[str, ...]]:
    """Match successful selections against a full inspection of this child.

    Paths alone cannot distinguish two revisions or a mode-only change.
    An empty selection cannot implicitly dispose of a worktree.
    """
    inspected: dict[str, Mapping[str, JsonValue]] = {}
    expected: dict[str, JsonValue] = {}
    applied: dict[str, JsonValue] = {}
    full_review = False
    # Cleanup settles the remainder. Keep the preceding reviews and successful
    # applications independently auditable even after the worktree is gone.
    receipts: list[str] = []
    discarded = False
    changed = False
    for dispatch, result, facts in results:
        if (
            dispatch.turn_id != allocation.turn_id
            or dispatch.seq <= allocation.seq
            or dispatch.payload.get("name") != "integrate_child_workspace"
            or facts.get("child_thread_id") != child
        ):
            continue
        args = dispatch.payload.get("input")
        action = facts.get("action")
        if not isinstance(args, Mapping) or args.get("child_thread_id") != child or args.get("action") != action:
            continue
        if action == "apply" and facts.get("applied"):
            changed = True
        if result.payload.get("status") != ResultStatus.OK:
            continue
        if action == "discard":
            receipts.append(result.item_id)
            discarded = True
            break
        bundle = facts.get("bundle_id")
        if not isinstance(bundle, str) or not bundle:
            continue
        if action == "inspect":
            entries = facts.get("entry_ids")
            if (
                not isinstance(entries, Mapping) or tuple(entries) != facts.get("paths")
                or not all(isinstance(value, str) and value for value in entries.values())
            ):
                continue
            inspected[bundle] = entries
            receipts.append(result.item_id)
            if "paths" not in args:
                expected = dict(entries)
                full_review = True
            elif full_review:
                expected.update(entries)
        elif action == "apply" and args.get("bundle_id") == bundle and facts.get("conflicts") == ():
            selected = inspected.get(bundle)
            if selected and facts.get("applied") == tuple(selected):
                applied.update(selected)
                receipts.append(result.item_id)

    if full_review and expected and all(applied.get(path) == version for path, version in expected.items()):
        return "applied", tuple(receipts)
    if discarded:
        return ("partial_discarded" if changed else "discarded"), tuple(receipts)
    if changed:
        return "partial", ()
    return ("reviewed" if inspected else "unreviewed"), ()


def _write_children(
    store: Store, items: Sequence[Item], parent: str, results: Sequence[ToolProof],
    blockers: list[CompletionBlocker], proofs: list[str],
) -> None:
    for item in items:
        facts = item.payload
        if (
            item.kind != ItemKind.CHILD_ALLOCATION or item.turn_id != parent
            or facts.get("parent_turn_id", parent) != parent or facts.get("workspace_mode") != "write"
            or facts.get("source") == "memory" or not isinstance(child := facts.get("child_thread_id"), str)
            or not isinstance(root := facts.get("child_root_turn_id"), str)
        ):
            continue
        turn = get_turn(store, root)
        if turn is None or turn.thread_id != child or turn.binding.get("parent_turn_id") != parent:
            blockers.append(CompletionBlocker("child_unresolved", child, "reconcile"))
        elif turn.status not in _TERMINAL:
            blockers.append(CompletionBlocker("child_active", child, "wait"))
        elif not (disposition := child_disposition(results, item, child)[1]):
            blockers.append(CompletionBlocker("child_disposition_required", child))
        else:
            proofs.extend(disposition)


def _publication(
    store: Store, items: Sequence[Item], workspace: str, thread: str,
    requirement: CompletionPublication, commit: DeliveryCommitResult,
) -> tuple[str, str] | None:
    preview, sha = commit.intent.preview, commit.intent.commit_sha
    audience = (requirement.source_id, requirement.destination, requirement.principal)
    branch = preview.target_ref.removeprefix("refs/heads/")
    tool = PUSH_DELIVERY_TOOL if requirement.kind == "push" else OPEN_PULL_REQUEST_TOOL
    dispatches = {
        item.item_id: item
        for item in items
        if item.kind == ItemKind.TOOL_DISPATCH
        and item.payload.get("source") == ToolSource.BUILTIN
        and item.payload.get("name") == tool
    }

    def read(conn: Connection) -> tuple[str, str] | None:
        latest = None
        for item in reversed(items):
            payload = item.payload
            identifier = payload.get("operation_id")
            if item.kind != ItemKind.PUBLICATION_QUEUED or not isinstance(identifier, str):
                continue
            dispatch_id = payload.get("dispatch_id")
            dispatch = dispatches.get(dispatch_id) if isinstance(dispatch_id, str) else None
            if (
                dispatch is None
                or dispatch.turn_id != item.turn_id
                or dispatch.seq >= item.seq
                or payload.get("workspace") != workspace
                or payload.get("kind") != requirement.kind
                or dispatch.payload.get("input") != {"preview_id": payload.get("preview_id")}
            ):
                continue
            row, intent = get_outbox_tx(conn, workspace, identifier), get_intent_tx(conn, workspace, identifier)
            if (
                row is None or intent is None or row.thread_id != thread or intent.thread_id != thread
                or row.kind != requirement.kind or row.turn_id != item.turn_id or row.source_item_id != dispatch_id
                or (row.source_id, row.destination, row.principal) != audience
                or intent.workspace != workspace or intent.target_version != 2
                or intent.preview_id != payload.get("preview_id") or intent.actor != row.actor
                or intent.source_revision != row.revision or intent.expires_at != row.expires_at
                or intent.request.kind != requirement.kind
                or (intent.request.source_id, intent.request.destination, intent.request.principal) != audience
                or intent.repository_id != preview.repository_id
                or intent.target.branch != branch or intent.target.head_sha != sha
                or intent.target.repository.casefold() != requirement.destination.split(":")[1].casefold()
            ):
                continue
            if row.state == "sent" and row.remote_id and (row.kind != "push" or row.remote_id == sha):
                return item.item_id, "sent"
            if latest is None:
                latest = (item.item_id, row.state if row.state != "sent" else "uncertain")
        return latest

    return store.snapshot(read)


def _ci(
    requirement: CompletionCI, commit: DeliveryCommitResult, checks: Checks | None,
) -> tuple[CompletionBlocker | None, JsonValue]:
    sha = commit.intent.commit_sha
    _, repository, number = requirement.destination.split(":")
    subject = requirement.destination
    try:
        observation = checks(requirement.request(sha)) if checks is not None else None
    except (OSError, ValueError):
        observation = None
    if observation is None:
        return CompletionBlocker("ci_not_observed", subject, "wait"), None
    exact_head = (
        observation.repository == repository and observation.pull_request == int(number)
        and observation.expected_sha == observation.observed_sha == sha
    )
    if observation.status == "passed" and exact_head and (
        tuple(sorted(observation.checks)) == tuple(sorted((name, "pass") for name in requirement.checks))
    ):
        return None, (sha, requirement.checks)
    if observation.status == "failed" and exact_head:
        return CompletionBlocker("ci_failed", subject), observation.checks
    return (
        CompletionBlocker("ci_current_checks_required", subject, "wait"),
        (observation.status, observation.observed_sha),
    )


def evaluate_completion(
    store: Store, *, turn_id: str, thread_id: str, workspace: Path, policy: CompletionPolicy | None,
    delivery: DeliveryJournal | None = None, current_check: CurrentCheck | None = None,
    ci_checks: Checks | None = None, unknown_calls: Sequence[str] = (),
) -> CompletionEvidence:
    """Read source-bound receipts and return stable blockers for this candidate's live state."""
    blockers = [
        CompletionBlocker("tool_outcome_unknown", call, "reconcile") for call in sorted(set(unknown_calls))
    ]
    facts: list[JsonValue] = []
    proofs: list[str] = []
    verified: tuple[CheckProof, ...] = ()
    failed: tuple[CheckProof, ...] = ()
    ci_passed: tuple[str, ...] = ()
    version = None
    if policy is not None and (
        policy.local_checks or policy.integrate_write_children or policy.commit_branch is not None
    ):
        items = store.read_items(thread_id)
        scoped_turns = {
            identifier for identifier in {item.turn_id for item in items} if identifier is not None
            and (turn := get_turn(store, identifier)) is not None
            and turn.binding.get(ROOT_WORKSPACE_KEY) == str(workspace)
        }
        scoped = tuple(item for item in items if item.turn_id in scoped_turns)
        results = tuple(dispatch_results(scoped))
        mutation = max((result.seq for call, result, meta in results if workspace_mutated(call, meta)), default=0)
        facts.append(mutation)

        commit = None
        if policy.commit_branch is not None:
            committed = delivery.completion_commit(turn_id, policy.commit_branch) if delivery is not None else None
            if committed is not None and committed[0].seq > mutation:
                commit_item, commit = committed
                version = commit.intent.commit_sha
                proofs.append(commit_item.item_id)
            else:
                blockers.append(CompletionBlocker("commit_required", policy.commit_branch))

        verified, failed = _local_checks(
            policy.local_checks, results, mutation, turn_id, delivery, commit, current_check,
        )
        verified_names = {check for check, _, _ in verified}
        versions = {observed for _, observed, _ in verified}
        proofs.extend(proof_id for _, _, proof_id in verified)
        facts.extend((check, observed) for check, observed, _ in sorted(verified))
        for check in policy.local_checks:
            if check not in verified_names:
                blockers.append(CompletionBlocker("local_check_required", check))
        if len(versions) > 1:
            blockers.append(CompletionBlocker("local_check_version_mismatch", ", ".join(policy.local_checks)))
        elif versions and version is None:
            version = next(iter(versions))

        if policy.integrate_write_children:
            _write_children(store, scoped, turn_id, results, blockers, proofs)
        if commit is not None and policy.publication is not None:
            publication = _publication(store, scoped, str(workspace), thread_id, policy.publication, commit)
            subject = policy.publication.kind
            if publication is None:
                blockers.append(CompletionBlocker("publication_required", subject))
            else:
                proof, state = publication
                facts.append((proof, state))
                if state == "sent":
                    proofs.append(proof)
                elif state == "uncertain":
                    blockers.append(CompletionBlocker("publication_uncertain", subject, "reconcile"))
                elif state in ("failed", "revoked"):
                    blockers.append(CompletionBlocker("publication_failed", subject))
                else:
                    blockers.append(CompletionBlocker("publication_pending", subject, "wait"))
        if commit is not None and policy.ci is not None:
            blocker, observation = _ci(policy.ci, commit, ci_checks)
            facts.append(observation)
            if blocker is not None:
                blockers.append(blocker)
            else:
                ci_passed = policy.ci.checks

    digest = sha256(canonical_json([
        policy.model_dump(mode="json") if policy is not None else None,
        version, facts, sorted(proofs), [blocker.payload() for blocker in blockers],
    ]).encode()).hexdigest()
    return CompletionEvidence(
        version, digest, tuple(blockers), tuple(proofs), failed_checks=failed, ci_passed=ci_passed,
        verified_checks=tuple((name, proof) for name, _, proof in verified),
    )
