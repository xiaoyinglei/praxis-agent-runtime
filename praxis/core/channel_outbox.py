"""Replay committed notifications and converge effect uncertainty in one outbox."""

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
from sqlite3 import Connection
from uuid import uuid4

from praxis.core.channel_delivery import Publication
from praxis.core.execution import has_child_binding
from praxis.protocol.agents import ROOT_WORKSPACE_KEY
from praxis.protocol.channel_delivery import PublicationIntent, PublicationProvider
from praxis.protocol.channels import (
    CHANNEL_INPUT_KEY,
    ChannelForbiddenError,
    DeliveryOutcome,
    NotificationKind,
    OutboxProvider,
    OutboxState,
    ProviderError,
)
from praxis.protocol.items import Item, ItemKind
from praxis.protocol.json import canonical_json
from praxis.store.channel_delivery import get_intent_tx
from praxis.store.channel_outbox import (
    NotificationCursor,
    OutboxRow,
    advance_cursor_tx,
    begin_outbox_tx,
    claim_outbox_tx,
    confirm_outbox_tx,
    get_outbox_tx,
    insert_outbox_tx,
    list_outbox_tx,
    next_outbox_tx,
    pending_cursors_tx,
    recover_outbox_tx,
    register_cursors_tx,
    release_preflight_tx,
    settle_outbox_tx,
)
from praxis.store.channels import RegisteredSource, check_source_revision_tx, input_tx, list_sources_tx, source_tx
from praxis.store.log import Store, read_thread_items_tx
from praxis.store.turns import Turn, get_turn_tx

_PAGE = 32
_ROUTES_PER_PASS = 16
_MAX_SENDS = 4
_MAX_LOOKUPS = 3
_OPERATION_SECONDS = 900
_CLAIM_SECONDS = 65
_POLL_SECONDS = 0.5
_REMOTE_ID = re.compile(r"[A-Za-z0-9_-]{1,256}\Z")
_STATUS = frozenset(("paused", "interrupted", "completed", "failed", "cancelled"))
_NOTICE = {
    "command_network_blocked": "Command network access now requires approval.",
    "always_memory_only": "A permission grant applies in memory for this session.",
    "extend_settles_pending": "Extending budget settled pending approvals without execution.",
}
_REASONS = frozenset((
    "authorization_revoked", "connection_unavailable", "credential_rejected", "credential_unconfigured",
    "deadline_exceeded", "invalid", "invalid_destination", "invalid_remote_response", "outbound_identity_mismatch",
    "outbound_identity_required",
    "provider_has_no_lookup", "rate_limited", "remote_not_proven", "remote_outcome_unknown", "remote_rejected",
    "response_too_large", "source_disabled", "text_too_large", "transport_outcome_unknown", "sender_interrupted",
    "publication_target_mismatch", "publication_scope_mismatch",
))
logger = logging.getLogger(__name__)


def _notification(item: Item) -> tuple[NotificationKind, str] | None:
    if item.kind == ItemKind.TURN_STATUS:
        state = item.payload.get("to")
        if isinstance(state, str) and state in _STATUS:
            return "turn_status", f"Praxis: Turn {state}."
    elif item.kind == ItemKind.PERMISSION_NOTICE:
        kind = item.payload.get("kind")
        text = _NOTICE.get(kind, "A permission change was recorded.") if isinstance(kind, str) else (
            "A permission change was recorded."
        )
        return "permission_notice", f"Praxis: {text}"
    return None


def _visible(
    conn: Connection, turn: Turn | None, workspace: str, thread_id: str,
    source_id: str, revision: int, destination: str,
) -> bool:
    if (
        turn is None or turn.thread_id != thread_id or turn.binding.get(ROOT_WORKSPACE_KEY) != workspace
        or has_child_binding(turn.binding)
    ):
        return False
    if CHANNEL_INPUT_KEY not in turn.binding:
        return True
    reference = turn.binding[CHANNEL_INPUT_KEY]
    origin = input_tx(conn, reference) if isinstance(reference, str) else None
    return origin is not None and (
        origin.operation == "input" and origin.thread_id == thread_id and origin.source_id == source_id
        and origin.destination == destination and origin.revision == revision
    )


class ChannelOutbox:
    """One SDK-owned outbox over the workspace store and native provider adapter."""

    def __init__(
        self, store: Store, workspace: str, provider: OutboxProvider, *, clock: Callable[[], float] = time.time,
        publication: Publication | None = None, publication_provider: PublicationProvider | None = None,
    ) -> None:
        self._store = store
        self._workspace = workspace
        self._provider = provider
        self._clock = clock
        self._publication = publication
        self._publication_provider = publication_provider

    def recover(self) -> None:
        """Only the detached host owner calls this after acquiring its process lock."""
        sources = self._store.snapshot(lambda conn: list_sources_tx(conn, self._workspace))

        def reopen(conn: Connection) -> None:
            recover_outbox_tx(conn, self._workspace, self._clock())

        self._store.transact(reopen)
        for source in sources:
            if not source.enabled:
                continue

            def seed(conn: Connection, source: RegisteredSource = source) -> None:
                try:
                    check_source_revision_tx(
                        conn, source.registration.source.source_id, self._workspace, source.revision,
                    )
                except ChannelForbiddenError:
                    return
                # A T8 registration without an exposure cursor has no historical grant boundary.
                register_cursors_tx(conn, source)

            self._store.transact(seed)

    def project(self) -> int:
        """Prepare bounded read pages, then commit each page and its cursor atomically."""
        cursors = self._store.snapshot(lambda conn: pending_cursors_tx(conn, self._workspace, _ROUTES_PER_PASS))
        return sum(self._project_page(cursor) for cursor in cursors)

    def _project_page(self, cursor: NotificationCursor) -> int:
        def prepare(
            conn: Connection,
        ) -> tuple[RegisteredSource, str, int, list[tuple[Item, NotificationKind, str]]] | None:
            source = source_tx(conn, cursor.source_id)
            if (
                source is None or not source.enabled or source.workspace != self._workspace
                or source.revision != cursor.revision
            ):
                return None
            principal = next((
                grant.principal
                for route in source.registration.routes if route.destination == cursor.destination
                and route.thread_id == cursor.thread_id
                for grant in route.grants if "notify" in grant.operations
            ), None)
            if principal is None:
                return None
            items = read_thread_items_tx(
                conn, cursor.thread_id, after_seq=cursor.seq, limit=_PAGE,
                kinds=(ItemKind.TURN_STATUS, ItemKind.PERMISSION_NOTICE),
            )
            if not items:
                return None
            turns: dict[str, Turn | None] = {}
            candidates: list[tuple[Item, NotificationKind, str]] = []
            for item in items:
                notice = _notification(item)
                if notice is None or item.turn_id is None:
                    continue
                if item.turn_id not in turns:
                    turns[item.turn_id] = get_turn_tx(conn, item.turn_id)
                if _visible(
                    conn, turns[item.turn_id], self._workspace, cursor.thread_id,
                    cursor.source_id, cursor.revision, cursor.destination,
                ):
                    candidates.append((item, *notice))
            return source, principal, items[-1].seq, candidates

        page = self._store.snapshot(prepare)
        if page is None:
            return 0
        source, principal, last_seq, candidates = page

        def commit(conn: Connection) -> int:
            try:
                check_source_revision_tx(conn, cursor.source_id, self._workspace, cursor.revision)
            except ChannelForbiddenError:
                return 0
            if not advance_cursor_tx(conn, cursor, last_seq):
                return 0
            now = self._clock()
            for item, kind, text in candidates:
                assert item.turn_id is not None
                operation_id = sha256(canonical_json([item.item_id, cursor.destination, kind]).encode()).hexdigest()
                insert_outbox_tx(
                    conn, operation_id=operation_id, source=source, principal=principal, destination=cursor.destination,
                    thread_id=cursor.thread_id, turn_id=item.turn_id, source_item_id=item.item_id, kind=kind,
                    text=text, now=now, expires_at=now + _OPERATION_SECONDS,
                )
            return len(candidates)

        return self._store.transact(commit)

    def _claim(self, *, reconcile: bool) -> tuple[OutboxRow, RegisteredSource, PublicationIntent | None] | None:
        now = self._clock()
        observed = self._store.snapshot(lambda conn: next_outbox_tx(conn, self._workspace, now, reconcile=reconcile))
        if observed is None:
            return None

        def claim(conn: Connection) -> tuple[OutboxRow, RegisteredSource, PublicationIntent | None] | None:
            current = get_outbox_tx(conn, self._workspace, observed.operation_id)
            if current != observed:
                return None
            attempts = current.reconcile_attempts if reconcile else current.send_attempts
            if now >= current.expires_at or attempts >= (_MAX_LOOKUPS if reconcile else _MAX_SENDS):
                settle_outbox_tx(
                    conn, current, "uncertain" if reconcile else "failed",
                    reason="reconciliation_exhausted" if reconcile else "retry_exhausted",
                )
                return None
            source = source_tx(conn, current.source_id)
            publication = current.kind in ("push", "open_pr", "review_reply")
            operation = current.kind if publication else "notify"
            route = source.registration.route(current.destination, current.principal, operation) if source else None
            if (
                source is None or not source.enabled or source.workspace != self._workspace
                or source.revision != current.revision or source.registration.source.kind != current.provider
                or source.registration.source.outbound_principal != current.actor
                or route is None or route.thread_id != current.thread_id
            ):
                settle_outbox_tx(
                    conn, current, "uncertain" if reconcile else "revoked", reason="authorization_revoked",
                )
                return None
            intent = get_intent_tx(conn, self._workspace, current.operation_id) if publication else None
            if publication:
                visible = intent is not None and (
                    intent.thread_id == current.thread_id and intent.actor == current.actor
                    and intent.source_revision == current.revision and intent.request.source_id == current.source_id
                    and intent.request.destination == current.destination
                    and intent.request.principal == current.principal
                    and intent.request.kind == current.kind and intent.expires_at == current.expires_at
                    and intent.target.repository.casefold() == (source.registration.source.repository or "").casefold()
                    and self._publication is not None and self._publication_provider is not None
                )
            else:
                visible = _visible(
                    conn, get_turn_tx(conn, current.turn_id), self._workspace, current.thread_id,
                    current.source_id, current.revision, current.destination,
                )
            if not visible:
                settle_outbox_tx(
                    conn, current, "uncertain" if reconcile else "revoked", reason="authorization_revoked",
                )
                return None
            claimed = claim_outbox_tx(conn, current, uuid4().hex, now + _CLAIM_SECONDS, reconcile=reconcile)
            return claimed, source, intent

        return self._store.transact(claim)

    def _authorize(self, row: OutboxRow, *, dispatch: bool) -> None:
        def authorize(conn: Connection) -> None:
            current = get_outbox_tx(conn, self._workspace, row.operation_id)
            if (
                current is None or current.claim_token != row.claim_token or current.state != row.state
                or current.claim_until is None
            ):
                raise ChannelForbiddenError()
            if self._clock() >= min(current.claim_until, current.expires_at):
                raise TimeoutError("channel outbox claim expired")
            # Claim checked target/grant/visibility. The immutable Turn binding and this
            # exact source revision seal those facts until this commitment.
            check_source_revision_tx(conn, row.source_id, self._workspace, row.revision)
            if dispatch:
                begin_outbox_tx(conn, current)

        if dispatch:
            self._store.transact(authorize)
        else:
            self._store.snapshot(authorize)

    @staticmethod
    def _next_due(row: OutboxRow, outcome: DeliveryOutcome, attempts: int, cap: int, now: float) -> float | None:
        if attempts >= cap or now >= row.expires_at or outcome.reason == "provider_has_no_lookup":
            return None
        wait = 2.0 ** min(attempts, 6)
        if outcome.retry_after is not None and math.isfinite(outcome.retry_after):
            wait = max(wait, outcome.retry_after)
        due = now + wait
        return due if due < row.expires_at else None

    def _finish(self, row: OutboxRow, outcome: DeliveryOutcome, *, reconcile: bool) -> None:
        now = self._clock()

        def finish(conn: Connection) -> None:
            current = get_outbox_tx(conn, self._workspace, row.operation_id)
            if current is None or current.claim_token != row.claim_token:
                return
            reason = outcome.reason if outcome.reason in _REASONS else "provider_outcome_unavailable"
            possible_effect = reconcile or current.state == "sending"
            if reason == "sender_interrupted" and not possible_effect:
                release_preflight_tx(conn, current)
            elif outcome.status == "sent" and possible_effect and outcome.remote_id and _REMOTE_ID.fullmatch(
                outcome.remote_id
            ):
                settle_outbox_tx(conn, current, "sent", remote_id=outcome.remote_id)
            elif outcome.status == "revoked":
                uncertain = reconcile or (possible_effect and not outcome.definitely_unsent)
                settle_outbox_tx(
                    conn, current, "uncertain" if uncertain else "revoked", reason="authorization_revoked",
                )
            elif outcome.status == "unsent" and outcome.safe_retry:
                due = self._next_due(current, outcome, current.send_attempts, _MAX_SENDS, now)
                settle_outbox_tx(conn, current, "queued" if due is not None else "failed", due=due, reason=reason)
            elif possible_effect and (reconcile or outcome.status in ("sent", "uncertain")):
                due = self._next_due(current, outcome, current.reconcile_attempts, _MAX_LOOKUPS, now)
                settle_outbox_tx(conn, current, "uncertain", due=due, reason=reason)
            else:
                settle_outbox_tx(conn, current, "failed", reason=reason)

        self._store.transact(finish)

    async def _process_one(self, *, reconcile: bool) -> bool:
        selected = await asyncio.to_thread(self._claim, reconcile=reconcile)
        if selected is None:
            return False
        row, source, intent = selected

        def check_local() -> None:
            if intent is not None:
                assert self._publication is not None
                check = self._publication.check_policy if reconcile else self._publication.check_target
                check(intent, source)

        async def authorize() -> None:
            await asyncio.to_thread(self._authorize, row, dispatch=not reconcile)

        async def authorize_publication(effect: bool) -> None:
            await asyncio.to_thread(check_local)
            await asyncio.to_thread(self._authorize, row, dispatch=effect and not reconcile)
            if effect and not reconcile:
                # The writer may have waited behind another transaction. Verify
                # the live local target again after committing the sending mark.
                await asyncio.to_thread(check_local)
                await asyncio.to_thread(self._authorize, replace(row, state="sending"), dispatch=False)

        try:
            if intent is not None:
                await asyncio.to_thread(check_local)
                assert self._publication_provider is not None
                action = (
                    self._publication_provider.reconcile_publication if reconcile
                    else self._publication_provider.publish
                )
                outcome = await action(source.registration.source, intent, authorize=authorize_publication)
            else:
                method = self._provider.reconcile if reconcile else self._provider.send
                outcome = await method(
                    source.registration.source, row.destination, row.text, row.operation_id, authorize=authorize,
                )
        except asyncio.CancelledError:
            # A normal stop can settle the known local window. SIGKILL leaves the
            # durable sending row for the next owner to reconcile.
            await asyncio.shield(asyncio.to_thread(
                self._finish, row, DeliveryOutcome("uncertain", "sender_interrupted"), reconcile=reconcile,
            ))
            raise
        except ChannelForbiddenError:
            outcome = DeliveryOutcome("revoked", "authorization_revoked")
        except (OSError, ProviderError) as exc:
            logger.warning("channel provider outcome unavailable (%s)", type(exc).__name__)
            outcome = DeliveryOutcome("uncertain", "transport_outcome_unknown")
        await asyncio.to_thread(self._finish, row, outcome, reconcile=reconcile)
        return True

    async def deliver_one(self) -> bool:
        return await self._process_one(reconcile=False)

    async def reconcile_one(self) -> bool:
        return await self._process_one(reconcile=True)

    async def serve(self, stopping: Callable[[], bool]) -> None:
        recovered = False
        while not stopping():
            try:
                if not recovered:
                    await asyncio.to_thread(self.recover)
                    recovered = True
                await asyncio.to_thread(self.project)
                if not stopping():
                    await self.reconcile_one()
                if not stopping():
                    await self.deliver_one()
            except sqlite3.OperationalError as exc:
                if (getattr(exc, "sqlite_errorcode", 0) & 0xff) not in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
                    raise
                logger.warning("channel outbox writer unavailable (%s)", type(exc).__name__)
            await asyncio.sleep(_POLL_SECONDS)

    def list(self, *, state: OutboxState | None = None, limit: int = 100) -> list[dict[str, str | int | float | None]]:
        if not 1 <= limit <= 500:
            raise ValueError("outbox limit must be between 1 and 500")
        rows = self._store.snapshot(lambda conn: list_outbox_tx(conn, self._workspace, state, limit))
        return [
            {key: getattr(row, key) for key in (
                "operation_id", "source_id", "destination", "thread_id", "turn_id", "source_item_id", "kind",
                "state", "send_attempts", "reconcile_attempts", "due_at", "remote_id", "reason",
            )}
            for row in rows
        ]

    def confirm(self, operation_id: str, *, remote_id: str | None) -> None:
        if remote_id is not None and not _REMOTE_ID.fullmatch(remote_id):
            raise ValueError("invalid confirmed remote ID")
        self._store.transact(
            lambda conn: confirm_outbox_tx(conn, self._workspace, operation_id, now=self._clock(), remote_id=remote_id)
        )
