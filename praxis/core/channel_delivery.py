"""Local approval and finite CI observation for registered channel audiences."""

from __future__ import annotations

import asyncio
import logging
import math
import re
import sqlite3
import time
from collections.abc import Callable
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from sqlite3 import Connection

from praxis.protocol.agents import ROOT_WORKSPACE_KEY
from praxis.protocol.channel_delivery import (
    OPEN_PULL_REQUEST_TOOL,
    PUSH_DELIVERY_TOOL,
    REPLY_TO_REVIEW_TOOL,
    SHA_PATTERN,
    ChannelAudience,
    CheckState,
    CICheck,
    CIProvider,
    CIRequest,
    CISnapshot,
    GitTarget,
    PublicationIntent,
    PublicationKind,
    PublicationRequest,
    ReviewAnchor,
    ReviewObservation,
    ReviewPositionResolver,
    ReviewRequest,
    check_state,
)
from praxis.protocol.channels import (
    CHANNEL_INPUT_KEY,
    ChannelConflictError,
    ChannelForbiddenError,
    ChannelRoute,
    Envelope,
    ProviderError,
)
from praxis.protocol.items import Item, ItemKind
from praxis.protocol.json import canonical_json
from praxis.protocol.operations import CancellationToken, CheckObservation, CheckObservationStatus
from praxis.protocol.policy import PermissionPolicy, network_decision, resolve_policy, tool_decision
from praxis.protocol.tools import ToolSource, args_digest
from praxis.store.channel_delivery import (
    CIHead,
    CIWatch,
    advance_head_tx,
    ci_head_tx,
    get_intent_tx,
    get_publication_preview_tx,
    get_watch_tx,
    insert_watch_tx,
    list_intents_tx,
    list_watches_tx,
    next_watch_tx,
    pause_watch_tx,
    put_intent_tx,
    record_ci_head_tx,
    record_ci_tx,
    renew_intent_tx,
    reserve_poll_tx,
    review_payloads_tx,
    watches_for_target_tx,
)
from praxis.store.channel_outbox import (
    OutboxRow,
    get_outbox_tx,
    insert_outbox_tx,
    outbox_for_dispatch_tx,
    requeue_expired_publication_tx,
)
from praxis.store.channels import RegisteredSource, check_input_revision_tx, input_tx, source_tx
from praxis.store.log import ItemEntry, Store, append_items_tx, read_thread_items_tx, read_turn_items_tx
from praxis.store.turns import get_turn_tx

logger = logging.getLogger(__name__)
_POLL_INTERVAL = 0.5


def channel_authority_tx(
    conn: Connection, workspace: str, audience: ChannelAudience, operation: str, *,
    revision: int | None = None, thread_id: str | None = None,
) -> tuple[RegisteredSource, ChannelRoute]:
    source = source_tx(conn, audience.source_id)
    if (
        source is None or not source.enabled or source.workspace != workspace
        or source.registration.source.kind != "github"
        or (revision is not None and source.revision != revision)
    ):
        raise ChannelForbiddenError()
    route = source.grant(audience.destination, audience.principal, operation)
    if thread_id is not None and route.thread_id != thread_id:
        raise ChannelForbiddenError()
    return source, route


class Publication:
    """Prepare an immutable draft and enqueue only its explicitly approved identity."""

    def __init__(
        self, store: Store, workspace: Path, target: Callable[[Path], GitTarget],
        policy: Callable[[Path], PermissionPolicy], *, ref_target: Callable[[Path, str], GitTarget] | None = None,
        review: Callable[[ReviewRequest], ReviewObservation] | None = None,
        repository_id: Callable[[Path], str] | None = None,
        validate_branch: Callable[[Path, str], None] | None = None,
    ) -> None:
        self._store = store
        self._workspace = workspace
        self._target = target
        self._ref_target = ref_target
        self._review = review
        self._repository_id = repository_id
        self._validate_branch = validate_branch
        self._policy = policy
        self._clock: Callable[[], float] = time.time

    def _policy_for(self, operation: str, ceiling: PermissionPolicy) -> PermissionPolicy:
        try:
            policy = self._policy(self._workspace)
        except (OSError, ValueError):
            raise ChannelForbiddenError() from None
        for rules in (policy, ceiling):
            resolved = resolve_policy(rules, self._workspace)
            if (
                resolved.profile == "read-only" or tool_decision(resolved, operation) == "deny"
                or network_decision(resolved, "https://api.github.com") == "deny"
                or operation == "push" and network_decision(resolved, "https://github.com") == "deny"
            ):
                raise ChannelForbiddenError()
        return policy

    def check_policy(self, intent: PublicationIntent, source: RegisteredSource) -> None:
        try:
            policy = self._policy_for(intent.request.kind, source.registration.ceiling)
            if policy.revision != intent.policy_revision:
                raise ChannelForbiddenError()
        except (OSError, ValueError):
            raise ChannelForbiddenError() from None

    def check_target(self, intent: PublicationIntent, source: RegisteredSource) -> None:
        self.check_policy(intent, source)
        try:
            if intent.target_version == 2:
                if (
                    self._ref_target is None or self._repository_id is None
                    or self._repository_id(self._workspace) != intent.repository_id
                ):
                    raise ChannelForbiddenError()
                actual = self._ref_target(self._workspace, f"refs/heads/{intent.target.branch}")
            else:
                actual = self._target(self._workspace)
            if actual != intent.target:
                raise ChannelForbiddenError()
            if intent.request.base is not None and self._validate_branch is not None:
                self._validate_branch(self._workspace, intent.request.base)
            if intent.review_anchor is not None and self._review_anchor(intent.request, actual) != intent.review_anchor:
                raise ChannelForbiddenError()
        except (OSError, RuntimeError, ValueError):
            raise ChannelForbiddenError() from None

    @staticmethod
    def _view(intent: PublicationIntent, state: str) -> dict[str, object]:
        return {
            "operation_id": intent.operation_id, "state": state, "kind": intent.request.kind,
            "workspace": intent.workspace, "thread_id": intent.thread_id, "source_id": intent.request.source_id,
            "destination": intent.request.destination, "principal": intent.request.principal, "actor": intent.actor,
            "source_revision": intent.source_revision, "policy_revision": intent.policy_revision,
            "target": intent.target.model_dump(mode="json"), "expires_at": intent.expires_at,
            "target_version": intent.target_version,
            "repository_id": intent.repository_id,
            "preview_id": intent.preview_id,
            "base": intent.request.base, "comment_id": intent.request.comment_id,
            "title": intent.request.title, "body": intent.request.body,
            "review_anchor": intent.review_anchor.model_dump(mode="json") if intent.review_anchor is not None else None,
        }

    def _review_anchor(self, request: PublicationRequest, target: GitTarget) -> ReviewAnchor:
        if self._review is None or request.review_receipt_id is None:
            raise ChannelConflictError()
        observed = self._review(ReviewRequest(
            source_id=request.source_id, destination=request.destination, principal=request.principal,
            receipt_id=request.review_receipt_id, head_sha=target.head_sha,
        ))
        if observed.anchor is None or observed.comment_id != request.comment_id:
            raise ChannelConflictError()
        return observed.anchor

    @staticmethod
    def _expired_without_dispatch(row: OutboxRow, now: float) -> bool:
        return (
            row.expires_at <= now and row.send_attempts == row.reconcile_attempts == 0
            and row.claim_token is None and row.remote_id is None
            and (row.state == "queued" or row.state == "failed" and row.reason == "retry_exhausted")
        )

    def prepare(
        self, request: PublicationRequest, *, thread_id: str | None = None,
        managed_ref: str | None = None, commit_sha: str | None = None, turn_id: str | None = None,
        repository_id: str | None = None,
    ) -> dict[str, object]:
        workspace = str(self._workspace)

        def read(conn: Connection) -> tuple[RegisteredSource, ChannelRoute]:
            if managed_ref is not None:
                if thread_id is None or turn_id is None:
                    raise ChannelForbiddenError()
                self._check_turn_audience(conn, workspace, thread_id, turn_id, request)
            return channel_authority_tx(conn, workspace, request, request.kind, thread_id=thread_id)

        observed, route = self._store.snapshot(read)
        native = observed.registration.source
        if not native.outbound_principal or not native.outbound_token_env:
            raise ChannelForbiddenError()
        policy = self._policy_for(request.kind, observed.registration.ceiling)
        if managed_ref is None:
            if commit_sha is not None or repository_id is not None or request.review_receipt_id is not None:
                raise ChannelConflictError()
            target = self._target(self._workspace)
            if target.branch.startswith("praxis/"):
                raise ChannelConflictError()
        else:
            if (
                self._ref_target is None or self._repository_id is None or thread_id is None
                or not managed_ref.startswith("refs/heads/praxis/")
                or self._repository_id(self._workspace) != repository_id
            ):
                raise ChannelForbiddenError()
            target = self._ref_target(self._workspace, managed_ref)
            if target.head_sha != commit_sha or managed_ref != f"refs/heads/{target.branch}":
                raise ChannelConflictError()
        if target.repository.casefold() != (native.repository or "").casefold():
            raise ChannelForbiddenError()
        if request.kind == "open_pr" and target.branch == request.base:
            raise ValueError("pull request needs a different base branch")
        if request.base is not None and self._validate_branch is not None:
            self._validate_branch(self._workspace, request.base)
        scope = (
            [target.branch] if request.kind == "push" else
            [target.branch, request.base, request.title, request.body] if request.kind == "open_pr" else
            [request.destination.rsplit(":", 1)[-1], request.comment_id, request.body]
        )
        # Scope identity excludes the transport grant or deadline. Re-authorizing the same effect cannot duplicate it.
        operation_id = sha256(canonical_json([
            workspace, target.repository.casefold(), target.head_sha, request.kind, *scope,
        ]).encode()).hexdigest()
        expires = self._clock() + request.ttl_seconds
        preview_id = sha256(canonical_json([operation_id, repository_id, expires]).encode()).hexdigest()
        intent = PublicationIntent(
            operation_id=operation_id, workspace=workspace, thread_id=route.thread_id,
            source_revision=observed.revision, actor=native.outbound_principal,
            policy_revision=policy.revision, target=target, request=request,
            target_version=2 if managed_ref is not None else 1,
            repository_id=repository_id,
            preview_id=preview_id if managed_ref is not None else None,
            review_anchor=self._review_anchor(request, target)
            if managed_ref is not None and request.kind == "review_reply" else None,
            expires_at=expires,
        )

        def commit(conn: Connection) -> dict[str, object]:
            if managed_ref is not None and turn_id is not None:
                self._check_turn_audience(conn, workspace, route.thread_id, turn_id, request)
            channel_authority_tx(
                conn, workspace, request, request.kind, revision=observed.revision, thread_id=route.thread_id,
            )
            prior = get_intent_tx(conn, workspace, operation_id)
            if prior is not None:
                same = prior.model_copy(update={
                    "expires_at": intent.expires_at, "request": intent.request, "preview_id": intent.preview_id,
                }) == intent
                same_request = prior.request.model_dump(exclude={"ttl_seconds"}) == request.model_dump(
                    exclude={"ttl_seconds"},
                )
                if not same or not same_request:
                    raise ChannelConflictError()
                row = get_outbox_tx(conn, workspace, operation_id)
                now = self._clock()
                if prior.target_version == 2 and prior.expires_at <= now and (
                    row is None or self._expired_without_dispatch(row, now)
                ):
                    renew_intent_tx(conn, intent)
                    return self._view(intent, "prepared")
                if row is not None and row.expires_at != prior.expires_at:
                    return self._view(prior, "prepared")
                return self._view(prior, row.state if row is not None else "prepared")
            put_intent_tx(conn, intent)
            return self._view(intent, "prepared")

        return self._store.transact(commit)

    def _authorized_intent(
        self, conn: Connection, identifier: str, *, preview: bool = False,
    ) -> tuple[PublicationIntent, RegisteredSource]:
        workspace = str(self._workspace)
        load = get_publication_preview_tx if preview else get_intent_tx
        intent = load(conn, workspace, identifier)
        if intent is None:
            raise ChannelConflictError()
        source, _ = channel_authority_tx(
            conn, workspace, intent.request, intent.request.kind,
            revision=intent.source_revision, thread_id=intent.thread_id,
        )
        if source.registration.source.outbound_principal != intent.actor:
            raise ChannelForbiddenError()
        return intent, source

    def delivery_intent(self, preview_id: str, thread_id: str, kind: PublicationKind) -> PublicationIntent:
        def read(conn: Connection) -> PublicationIntent:
            intent, _ = self._authorized_intent(conn, preview_id, preview=True)
            if (
                intent.target_version != 2 or intent.thread_id != thread_id or intent.request.kind != kind
                or self._clock() >= intent.expires_at
            ):
                raise ChannelConflictError()
            return intent

        return self._store.snapshot(read)

    def approve(self, operation_id: str) -> dict[str, object]:
        return self._enqueue(operation_id)

    def enqueue_approved(
        self, preview_id: str, turn_id: str, dispatch_id: str, kind: PublicationKind,
    ) -> dict[str, object]:
        return self._enqueue(preview_id, approval=(turn_id, dispatch_id, kind))

    def recover_dispatch(self, thread_id: str, dispatch_id: str, kind: PublicationKind) -> dict[str, object] | None:
        workspace = str(self._workspace)

        def recover(conn: Connection) -> dict[str, object] | None:
            row = outbox_for_dispatch_tx(conn, workspace, thread_id, dispatch_id)
            if row is not None and row.kind == kind:
                intent = get_intent_tx(conn, workspace, row.operation_id)
                if (
                    intent is not None and intent.target_version == 2 and intent.thread_id == thread_id
                    and intent.expires_at == row.expires_at
                ):
                    return self._view(intent, row.state)
            items = read_thread_items_tx(conn, thread_id, kinds=(ItemKind.PUBLICATION_QUEUED,))
            for item in reversed(items):
                if (
                    item.payload.get("workspace") == workspace
                    and item.payload.get("dispatch_id") == dispatch_id
                    and item.payload.get("kind") == kind
                ):
                    return {**item.payload, "state": "queued"}
            return None

        return self._store.snapshot(recover)

    def _enqueue(
        self, identifier: str, *, approval: tuple[str, str, PublicationKind] | None = None,
    ) -> dict[str, object]:
        workspace = str(self._workspace)

        def read(conn: Connection) -> tuple[PublicationIntent, RegisteredSource]:
            intent, source = self._authorized_intent(conn, identifier, preview=approval is not None)
            if (intent.target_version == 2) != (approval is not None):
                raise ChannelConflictError()
            return intent, source

        intent, source = self._store.snapshot(read)
        self.check_target(intent, source)

        def commit(conn: Connection) -> dict[str, object]:
            current, active = read(conn)
            if approval is not None:
                self._check_dispatch_approval(conn, current, *approval)
            # The draft is immutable. Approval is the first queued row committed for this exact operation ID.
            existing = get_outbox_tx(conn, workspace, current.operation_id)
            if existing is not None and existing.expires_at == current.expires_at:
                return self._view(current, existing.state)
            now = self._clock()
            if now >= current.expires_at:
                raise ChannelConflictError()
            if existing is not None:
                if approval is None or not requeue_expired_publication_tx(
                    conn, existing, turn_id=approval[0], dispatch_id=approval[1], now=now,
                    expires_at=current.expires_at,
                ):
                    raise ChannelConflictError()
            else:
                insert_outbox_tx(
                    conn, operation_id=current.operation_id, source=active, principal=current.request.principal,
                    destination=current.request.destination, thread_id=current.thread_id,
                    turn_id=approval[0] if approval is not None else "",
                    source_item_id=approval[1] if approval is not None else current.operation_id,
                    kind=current.request.kind, text="", now=now, expires_at=current.expires_at,
                )
            if approval is not None:
                append_items_tx(
                    conn,
                    current.thread_id,
                    approval[0],
                    [
                        ItemEntry(
                            ItemKind.PUBLICATION_QUEUED,
                            {
                                "workspace": workspace,
                                "kind": current.request.kind,
                                "dispatch_id": approval[1],
                                "operation_id": current.operation_id,
                                "preview_id": current.preview_id,
                            },
                        )
                    ],
                )
            return self._view(current, "queued")

        return self._store.transact(commit)

    @staticmethod
    def _check_turn_audience(
        conn: Connection, workspace: str, thread_id: str, turn_id: str, request: PublicationRequest,
    ) -> None:
        turn = get_turn_tx(conn, turn_id)
        if (
            turn is None or turn.status != "running" or turn.thread_id != thread_id
            or turn.binding.get(ROOT_WORKSPACE_KEY) != workspace or turn.binding.get("parent_turn_id") is not None
        ):
            raise ChannelForbiddenError()
        if CHANNEL_INPUT_KEY in turn.binding:
            reference = turn.binding[CHANNEL_INPUT_KEY]
            source = input_tx(conn, reference) if isinstance(reference, str) else None
            if (
                source is None or source.operation != "input" or source.job_id is None
                or (source.source_id, source.destination, source.principal)
                != (request.source_id, request.destination, request.principal)
            ):
                raise ChannelForbiddenError()
            check_input_revision_tx(conn, source, workspace, thread_id)

    def _check_dispatch_approval(
        self, conn: Connection, intent: PublicationIntent, turn_id: str, dispatch_id: str, kind: PublicationKind,
    ) -> None:
        expected_tool = {
            "open_pr": OPEN_PULL_REQUEST_TOOL, "push": PUSH_DELIVERY_TOOL, "review_reply": REPLY_TO_REVIEW_TOOL,
        }.get(kind)
        if expected_tool is None or kind != intent.request.kind:
            raise ChannelForbiddenError()
        self._check_turn_audience(conn, intent.workspace, intent.thread_id, turn_id, intent.request)
        items = read_turn_items_tx(conn, turn_id)
        call = next(
            (item for item in items if item.item_id == dispatch_id and item.kind == ItemKind.TOOL_DISPATCH), None
        )
        if (
            call is None
            or call.payload.get("source") != ToolSource.BUILTIN
            or call.payload.get("name") != expected_tool
        ):
            raise ChannelForbiddenError()
        arguments = {"preview_id": intent.preview_id}
        window = call.payload.get("declaration_seq")
        if type(window) is not int or call.payload.get("input") != arguments:
            raise ChannelForbiddenError()
        if call.payload.get("input_hash") != args_digest(arguments):
            raise ChannelForbiddenError()

        def matches(item: Item) -> bool:
            return window < item.seq < call.seq and all(
                item.payload.get(key) == call.payload.get(key) for key in ("call_id", "declaration_seq")
            )

        request = next((
            item for item in reversed(items) if item.kind == ItemKind.APPROVAL_REQUEST and matches(item)
        ), None)
        if request is None or any(
            request.payload.get(key) != call.payload.get(key)
            for key in (
                "name",
                "input",
                "input_hash",
                "targets",
                "effects",
            )
        ):
            raise ChannelForbiddenError()
        decision = next((
            item for item in reversed(items) if item.kind == ItemKind.APPROVAL_DECISION
            and matches(item) and item.payload.get("request_seq") == request.seq
        ), None)
        if (
            decision is None
            or decision.seq <= request.seq
            or decision.payload.get("decision") != "allow"
            or any(decision.payload.get(key) != request.payload.get(key) for key in ("input_hash", "policy_revision"))
        ):
            raise ChannelForbiddenError()
        consumed = next((
            item for item in reversed(items) if item.kind == ItemKind.APPROVAL_CONSUMED
            and matches(item) and item.payload.get("request_seq") == request.seq
        ), None)
        if (
            consumed is None or consumed.seq <= decision.seq or consumed.payload.get("outcome") != "accepted"
            or consumed.payload.get("decision_seq") != decision.seq
        ):
            raise ChannelForbiddenError()

    def list(self) -> list[dict[str, object]]:
        workspace = str(self._workspace)

        def read(conn: Connection) -> list[dict[str, object]]:
            result = []
            for intent in list_intents_tx(conn, workspace):
                row = get_outbox_tx(conn, workspace, intent.operation_id)
                prepared = "expired" if self._clock() >= intent.expires_at else "prepared"
                state = row.state if row is not None and row.expires_at == intent.expires_at else prepared
                result.append(self._view(intent, state))
            return result

        return self._store.snapshot(read)


class ChannelReviews:
    """Read signed review receipts and prove a current position using local Git objects."""

    def __init__(
        self, store: Store, workspace: Path,
        position: ReviewPositionResolver | None,
    ) -> None:
        self._store = store
        self._workspace = workspace
        self._position = position

    def observe(self, request: ReviewRequest) -> ReviewObservation:
        def evidence(conn: Connection) -> tuple[str, dict[str, object], list[dict[str, object]], CIHead | None]:
            source, route = channel_authority_tx(conn, str(self._workspace), request, "status")
            repository = source.registration.source.repository
            assert repository is not None
            rows = review_payloads_tx(
                conn, route.thread_id, request.source_id, request.destination, source.revision,
                receipt_id=request.receipt_id,
            )
            if not rows or rows[0].get("event") != "pull_request_review_comment":
                raise ChannelConflictError()
            versions = review_payloads_tx(
                conn, route.thread_id, request.source_id, request.destination, source.revision,
            )
            head = ci_head_tx(conn, str(self._workspace), request.source_id, request.destination, source.revision)
            return repository, rows[0], versions, head

        repository, comment, versions, head_receipt = self._store.snapshot(evidence)
        recorded_head = head_receipt.sha if head_receipt is not None else None
        pull = comment.get("pull_request")
        comment_id = comment.get("review_id")
        if (
            type(pull) is not int or pull < 1 or request.destination != f"github:{repository}:{pull}"
            or not isinstance(comment_id, str) or re.fullmatch(r"[1-9][0-9]{0,18}", comment_id) is None
        ):
            raise ChannelConflictError()

        def sha(value: object) -> str | None:
            return value if isinstance(value, str) and re.fullmatch(SHA_PATTERN, value) else None

        versions.sort(key=lambda row: row.get("event") != "pull_request")
        latest = next((
            (head, base) for row in versions
            if (head := sha(row.get("head_sha"))) is not None
            and (recorded_head is None or head == recorded_head)
            and (base := sha(row.get("base_sha"))) is not None
        ), None)
        observed_head = recorded_head or (latest[0] if latest is not None else None)
        original, line = sha(comment.get("original_commit_id")), comment.get("original_line")
        if original is None or type(line) is not int:
            original, line = sha(comment.get("commit_id")), comment.get("line")
            if original != sha(comment.get("head_sha")):
                line = None
        path, body = comment.get("path"), comment.get("body")
        path = path if isinstance(path, str) else None
        line = line if type(line) is int and line > 0 else None
        current = observed_head == request.head_sha and (head_receipt is None or not head_receipt.uncertain)
        anchor = None
        if (
            latest is not None and current and self._position is not None and comment.get("side") == "RIGHT"
            and original is not None and line is not None and path is not None
        ):
            mapped = self._position(
                self._workspace, base_sha=latest[1], head_sha=latest[0], path=path, old_sha=original, line=line,
            )
            if mapped is not None:
                anchor = ReviewAnchor(
                    receipt_id=request.receipt_id, repository=repository, pull_request=pull, comment_id=int(comment_id),
                    path=path, original_sha=original, original_line=line,
                    base_sha=latest[1], head_sha=latest[0], line=mapped,
                )
        return ReviewObservation(
            receipt_id=request.receipt_id, repository=repository, pull_request=pull, comment_id=int(comment_id),
            body=body if isinstance(body, str) else None, path=path, original_sha=original, original_line=line,
            observed_head_sha=observed_head,
            status="anchored" if anchor is not None else "ambiguous" if current else "stale", anchor=anchor,
        )


class ChannelCI:
    """Reserve bounded reads and commit provider/check evidence for the current SHA."""

    def __init__(
        self, store: Store, workspace: Path, provider: CIProvider, policy: Callable[[Path], PermissionPolicy],
    ) -> None:
        self._store = store
        self._workspace = str(workspace)
        self._policy = policy
        self._provider = provider
        self._clock: Callable[[], float] = time.time

    def watch(self, request: CIRequest) -> dict[str, object]:
        def register(conn: Connection) -> dict[str, object]:
            source, route = channel_authority_tx(conn, self._workspace, request, "status")
            native = source.registration.source
            assert native.repository is not None
            watch_id = sha256(canonical_json([
                self._workspace, source.revision, request.model_dump(mode="json"),
            ]).encode()).hexdigest()
            now = self._clock()
            head = ci_head_tx(conn, self._workspace, request.source_id, request.destination, source.revision)
            existing = get_watch_tx(conn, self._workspace, watch_id)
            if existing is not None:
                return existing.public(head=head)
            if len(watches_for_target_tx(conn, request.source_id, request.destination, source.revision, now=now)) >= 32:
                raise ChannelConflictError()
            watch = insert_watch_tx(
                conn, watch_id=watch_id, workspace=self._workspace, revision=source.revision, thread_id=route.thread_id,
                repository=native.repository, request=request, now=now,
                head_sha=head.sha if head is not None else request.head_sha,
            )
            if not native.outbound_token_env or not native.outbound_principal:
                pause_watch_tx(conn, watch)
            return watch.public(head=head)

        return self._store.transact(register)

    def list(self) -> list[dict[str, object]]:
        def read(conn: Connection) -> list[dict[str, object]]:
            heads: dict[tuple[str, str, int], CIHead | None] = {}
            views = []
            for watch in list_watches_tx(conn, self._workspace):
                target = watch.source_id, watch.destination, watch.revision
                if target not in heads:
                    heads[target] = ci_head_tx(conn, self._workspace, *target)
                views.append(watch.public(head=heads[target]))
            return views

        return self._store.snapshot(read)

    @staticmethod
    def _expected(request: CIRequest) -> CheckObservation:
        parts = request.destination.split(":")
        if (
            len(parts) != 3 or parts[0] != "github" or not parts[1]
            or re.fullmatch(r"[1-9][0-9]{0,18}", parts[2]) is None
        ):
            raise ValueError("checks require a GitHub repository and pull request destination")
        return CheckObservation(parts[1], int(parts[2]), request.head_sha, "not_observed")

    def checks(self, request: CIRequest) -> CheckObservation:
        """Read existing evidence by repository, PR, head SHA, and exact app/check names."""
        expected = self._expected(request)

        def read(conn: Connection) -> CheckObservation:
            source, route = channel_authority_tx(conn, self._workspace, request, "status")
            head = ci_head_tx(conn, self._workspace, request.source_id, request.destination, source.revision)
            if head is not None and head.sha != expected.expected_sha:
                return replace(expected, status="stale", observed_sha=head.sha)
            watches = [
                watch for watch in watches_for_target_tx(
                    conn, request.source_id, request.destination, source.revision, now=self._clock(),
                )
                if watch.workspace == self._workspace and watch.thread_id == route.thread_id
                and watch.repository == expected.repository and watch.request.principal == request.principal
            ]
            advanced = {
                watch.head_sha for watch in watches
                if watch.request.head_sha == expected.expected_sha and watch.head_sha != expected.expected_sha
            }
            exact = [watch for watch in watches if watch.head_sha == expected.expected_sha]
            if head is None and (advanced or (watches and not exact)):
                heads = advanced or {watch.head_sha for watch in watches}
                return replace(expected, status="stale", observed_sha=next(iter(heads)) if len(heads) == 1 else None)

            selected: list[tuple[str, CheckState]] = []
            for identity in request.checks:
                candidates = [watch.results.get(identity) for watch in exact if identity in watch.request.checks]
                states: set[CheckState] = {check.state if check is not None else "pending" for check in candidates}
                if states:
                    selected.append((identity, next(iter(states)) if len(states) == 1 else "pending"))
            if not selected:
                return expected
            if head is not None and head.uncertain:
                return replace(expected, status="pending", observed_sha=head.sha)

            status: CheckObservationStatus = "pending"
            if any(state in ("fail", "cancel", "skipping") for _, state in selected):
                status = "failed"
            elif len(selected) == len(request.checks) and all(state == "pass" for _, state in selected):
                status = "passed"
            return replace(expected, status=status, observed_sha=expected.expected_sha, checks=tuple(selected))

        return self._store.snapshot(read)

    async def wait_checks(
        self, request: CIRequest, *, deadline: float, cancellation: CancellationToken | None = None,
    ) -> CheckObservation:
        """Wait until evidence settles or an absolute monotonic deadline or token stops this read."""
        if not math.isfinite(deadline):
            raise ValueError("checks wait requires a finite monotonic deadline")
        latest = self._expected(request)

        async def observe() -> CheckObservation:
            nonlocal latest
            while True:
                latest = await asyncio.to_thread(self.checks, request)
                if latest.status != "pending":
                    return latest
                await asyncio.sleep(_POLL_INTERVAL)

        if cancellation is not None and cancellation.cancelled:
            return replace(latest, status="cancelled")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return replace(latest, status="timed_out")

        observer = asyncio.create_task(observe())
        stop = asyncio.create_task(cancellation.wait()) if cancellation is not None else None
        tasks = (observer, stop) if stop is not None else (observer,)
        try:
            done, _ = await asyncio.wait(tasks, timeout=remaining, return_when=asyncio.FIRST_COMPLETED)
            if cancellation is not None and cancellation.cancelled:
                return replace(latest, status="cancelled")
            if observer in done:
                return observer.result()
            return replace(latest, status="timed_out")
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    def _record_head(
        self, conn: Connection, source: RegisteredSource, route: ChannelRoute, head_sha: str,
        *, uncertain: bool = False,
    ) -> None:
        native = source.registration.source
        updated = record_ci_head_tx(
            conn, self._workspace, native.source_id, route.destination, source.revision, head_sha, uncertain=uncertain,
        )
        if not updated:
            return
        watches = watches_for_target_tx(conn, native.source_id, route.destination, source.revision, now=self._clock())
        for watch in watches:
            if (
                watch.workspace == self._workspace and watch.thread_id == route.thread_id
                and watch.repository == native.repository and route.allows(watch.request.principal, "status")
            ):
                advance_head_tx(conn, watch, watch.head_sha, head_sha)

    def receive_tx(self, conn: Connection, source: RegisteredSource, route: ChannelRoute, event: Envelope) -> None:
        evidence = event.evidence
        repository = source.registration.source.repository
        head = evidence.get("head_sha")
        if (
            repository is None or evidence.get("repository") != repository
            or not isinstance(head, str) or not re.fullmatch(SHA_PATTERN, head)
        ):
            return
        native = evidence.get("event")
        action = evidence.get("action")
        is_sync = native == "pull_request" and action == "synchronize"
        known = ci_head_tx(conn, self._workspace, event.source_id, event.destination, source.revision)
        if is_sync:
            before = evidence.get("before_sha")
            if isinstance(before, str) and re.fullmatch(SHA_PATTERN, before) and before != head:
                if known is None or known.sha == before:
                    self._record_head(conn, source, route, head, uncertain=known is not None and known.uncertain)
                elif known.sha != head:
                    # A missing transition hides the latest HEAD. Only a later
                    # authorized poll may clear the resulting uncertainty.
                    self._record_head(conn, source, route, known.sha, uncertain=True)
            return
        if known is not None and (known.sha != head or known.uncertain):
            return
        identity, run = evidence.get("check_identity"), evidence.get("check_id")
        observation = None
        if (
            native == "check_run" and isinstance(identity, str)
            and isinstance(run, str) and re.fullmatch(r"[0-9]{1,19}", run)
        ):
            state = check_state(evidence.get("status"), evidence.get("conclusion"))
            if int(run) > 0:
                observation = CISnapshot(head_sha=head, checks=(CICheck(
                    identity=identity, run_id=int(run), state="pending" if action == "rerequested" else state,
                    reset=action == "rerequested",
                ),))
        if observation is None:
            return
        watches = watches_for_target_tx(conn, event.source_id, event.destination, source.revision, now=self._clock())
        for watch in watches:
            if (
                watch.workspace != self._workspace or watch.revision != source.revision
                or watch.thread_id != route.thread_id or watch.repository != repository
                or not route.allows(watch.request.principal, "status")
            ):
                continue
            record_ci_tx(conn, watch, observation, polled=False)

    def _reserve(self) -> tuple[CIWatch, RegisteredSource, CIHead | None] | None:
        now = self._clock()
        observed = self._store.snapshot(lambda conn: next_watch_tx(conn, self._workspace, now))
        if observed is None:
            return None

        def reserve(conn: Connection) -> tuple[CIWatch, RegisteredSource, CIHead | None] | None:
            current = get_watch_tx(conn, self._workspace, observed.watch_id)
            if current != observed:
                return None
            if now >= current.expires_at or current.polls >= current.request.max_polls:
                pause_watch_tx(conn, current)
                return None
            try:
                source, _ = channel_authority_tx(
                    conn, self._workspace, current.request, "status",
                    revision=current.revision, thread_id=current.thread_id,
                )
            except ChannelForbiddenError:
                pause_watch_tx(conn, current)
                return None
            head = ci_head_tx(conn, self._workspace, current.source_id, current.destination, current.revision)
            if head is not None:
                advance_head_tx(conn, current, current.head_sha, head.sha)
            return reserve_poll_tx(conn, current, now + 65), source, head

        return self._store.transact(reserve)

    async def poll_one(self) -> bool:
        selected = await asyncio.to_thread(self._reserve)
        if selected is None:
            return False
        watch, source, head = selected

        def current(conn: Connection) -> tuple[CIWatch, ChannelRoute]:
            active = get_watch_tx(conn, self._workspace, watch.watch_id)
            if (
                active is None or active.head_sha != watch.head_sha or active.polls != watch.polls
                or self._clock() >= active.expires_at
                or ci_head_tx(conn, self._workspace, watch.source_id, watch.destination, watch.revision) != head
            ):
                raise ChannelForbiddenError()
            _, route = channel_authority_tx(
                conn, self._workspace, active.request, "status", revision=active.revision, thread_id=active.thread_id,
            )
            return active, route

        async def authorize() -> None:
            def check_network() -> None:
                workspace = Path(self._workspace)
                try:
                    policy = self._policy(workspace)
                except (OSError, ValueError):
                    raise ChannelForbiddenError() from None
                for rules in (policy, source.registration.ceiling):
                    resolved = resolve_policy(rules, workspace)
                    if network_decision(resolved, "https://api.github.com") == "deny":
                        raise ChannelForbiddenError()

            await asyncio.to_thread(check_network)
            await asyncio.to_thread(self._store.snapshot, current)

        observation = None
        try:
            async with asyncio.timeout(max(0.001, watch.expires_at - self._clock())):
                observation = await self._provider.poll_ci(
                    source.registration.source, watch.destination, watch.head_sha, authorize=authorize,
                )
        except (ChannelForbiddenError, ProviderError, OSError):
            pass

        def commit(conn: Connection) -> None:
            try:
                active, route = current(conn)
            except ChannelForbiddenError:
                return
            # current() binds PR HEAD to the reserved generation. A same-head
            # check webhook keeps its evidence unless a later poll refreshes it.
            if observation is not None:
                self._record_head(conn, source, route, observation.head_sha)
                if observation.head_sha == active.head_sha and active.version == watch.version:
                    record_ci_tx(conn, active, observation, polled=True)
            now = self._clock()
            due = now + min(60, 2 ** active.polls)
            due_at = due if due < active.expires_at and active.polls < active.request.max_polls else None
            conn.execute("UPDATE channel_ci_watches SET due_at = ? WHERE watch_id = ?", (due_at, active.watch_id))

        await asyncio.to_thread(self._store.transact, commit)
        return True

    async def serve(self, stopping: Callable[[], bool]) -> None:
        while not stopping():
            try:
                await self.poll_one()
            except sqlite3.OperationalError as exc:
                if (getattr(exc, "sqlite_errorcode", 0) & 0xff) not in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
                    raise
                logger.warning("channel CI writer unavailable (%s)", type(exc).__name__)
            await asyncio.sleep(_POLL_INTERVAL)
