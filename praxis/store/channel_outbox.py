"""Indexed notification cursor and outbox operations on the shared writer."""

from __future__ import annotations

import re
from dataclasses import dataclass
from sqlite3 import Connection, Row

from praxis.protocol.channel_delivery import PublicationKind
from praxis.protocol.channels import (
    ChannelConflictError,
    Envelope,
    NotificationKind,
    OutboxState,
    ProviderKind,
    notification_body,
)
from praxis.store.channel_delivery import get_intent_tx
from praxis.store.channels import RegisteredSource
from praxis.store.log import thread_tail_seq_tx

_MARKER = re.compile(r"\n\n<!-- praxis-delivery:([0-9a-f]{64}) -->\Z")


@dataclass(frozen=True, slots=True)
class NotificationCursor:
    source_id: str
    destination: str
    workspace: str
    revision: int
    thread_id: str
    seq: int


@dataclass(frozen=True, slots=True)
class OutboxRow:
    operation_id: str
    workspace: str
    source_id: str
    revision: int
    provider: ProviderKind
    actor: str | None
    principal: str
    destination: str
    thread_id: str
    turn_id: str
    source_item_id: str
    kind: NotificationKind | PublicationKind
    text: str
    state: OutboxState
    send_attempts: int
    reconcile_attempts: int
    created_at: float
    expires_at: float
    due_at: float | None
    claim_token: str | None
    claim_until: float | None
    remote_id: str | None
    reason: str | None


def _row(raw: Row) -> OutboxRow:
    return OutboxRow(**dict(raw))


def register_cursors_tx(conn: Connection, source: RegisteredSource, *, reset: bool = False) -> None:
    source_id = source.registration.source.source_id
    if reset:
        conn.execute("DELETE FROM channel_notification_cursors WHERE source_id = ?", (source_id,))
    if not source.enabled:
        return
    for route in source.registration.routes:
        if any("notify" in grant.operations for grant in route.grants):
            conn.execute(
                "INSERT OR IGNORE INTO channel_notification_cursors"
                "(source_id, destination, workspace, revision, thread_id, seq) VALUES (?, ?, ?, ?, ?, ?)",
                (source_id, route.destination, source.workspace, source.revision, route.thread_id,
                 thread_tail_seq_tx(conn, route.thread_id)),
            )


def pending_cursors_tx(conn: Connection, workspace: str, limit: int) -> tuple[NotificationCursor, ...]:
    rows = conn.execute(
        "SELECT c.* FROM channel_notification_cursors c JOIN channel_sources s"
        " ON s.source_id = c.source_id AND s.workspace = c.workspace AND s.revision = c.revision"
        " WHERE c.workspace = ? AND s.enabled = 1 AND EXISTS ("
        " SELECT 1 FROM items WHERE thread_id = c.thread_id AND seq > c.seq"
        " AND kind IN ('permission_notice', 'turn_status'))"
        " ORDER BY c.seq, c.source_id, c.destination LIMIT ?",
        (workspace, limit),
    )
    return tuple(NotificationCursor(**dict(row)) for row in rows)


def advance_cursor_tx(conn: Connection, cursor: NotificationCursor, seq: int) -> bool:
    return conn.execute(
        "UPDATE channel_notification_cursors SET seq = ? WHERE source_id = ? AND workspace = ?"
        " AND destination = ? AND revision = ? AND thread_id = ? AND seq = ?",
        (seq, cursor.source_id, cursor.workspace, cursor.destination, cursor.revision, cursor.thread_id, cursor.seq),
    ).rowcount == 1


def insert_outbox_tx(
    conn: Connection, *, operation_id: str, source: RegisteredSource, principal: str, destination: str,
    thread_id: str, turn_id: str, source_item_id: str, kind: NotificationKind | PublicationKind, text: str,
    now: float, expires_at: float,
) -> None:
    provider = source.registration.source
    conn.execute(
        "INSERT OR IGNORE INTO channel_outbox("
        "operation_id, workspace, source_id, revision, provider, actor, principal, destination,"
        " thread_id, turn_id, source_item_id, kind, text, state, created_at, expires_at, due_at)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'queued', ?, ?, ?)",
        (operation_id, source.workspace, provider.source_id, source.revision, provider.kind,
         provider.outbound_principal, principal, destination, thread_id, turn_id, source_item_id, kind,
         text, now, expires_at, now),
    )


def get_outbox_tx(conn: Connection, workspace: str, operation_id: str) -> OutboxRow | None:
    row = conn.execute(
        "SELECT * FROM channel_outbox WHERE operation_id = ? AND workspace = ?", (operation_id, workspace),
    ).fetchone()
    return _row(row) if row is not None else None


def outbox_for_dispatch_tx(conn: Connection, workspace: str, thread_id: str, dispatch_id: str) -> OutboxRow | None:
    rows = conn.execute(
        "SELECT * FROM channel_outbox WHERE workspace = ? AND thread_id = ? AND source_item_id = ? LIMIT 2",
        (workspace, thread_id, dispatch_id),
    ).fetchall()
    return _row(rows[0]) if len(rows) == 1 else None


def requeue_expired_publication_tx(
    conn: Connection, row: OutboxRow, *, turn_id: str, dispatch_id: str, now: float, expires_at: float,
) -> bool:
    return conn.execute(
        "UPDATE channel_outbox SET state = 'queued', turn_id = ?, source_item_id = ?,"
        " expires_at = ?, due_at = ?, reason = NULL WHERE operation_id = ? AND expires_at <= ?"
        " AND send_attempts = 0 AND reconcile_attempts = 0 AND remote_id IS NULL AND claim_token IS NULL"
        " AND (state = 'queued' OR (state = 'failed' AND reason = 'retry_exhausted'))",
        (turn_id, dispatch_id, expires_at, now, row.operation_id, now),
    ).rowcount == 1


def list_outbox_tx(conn: Connection, workspace: str, state: OutboxState | None, limit: int) -> tuple[OutboxRow, ...]:
    rows = conn.execute(
        "SELECT * FROM channel_outbox WHERE workspace = ?"
        + (" AND state = ?" if state is not None else "")
        + " ORDER BY created_at DESC, operation_id DESC LIMIT ?",
        (workspace, limit) if state is None else (workspace, state, limit),
    )
    return tuple(_row(row) for row in rows)


def next_outbox_tx(conn: Connection, workspace: str, now: float, *, reconcile: bool) -> OutboxRow | None:
    states = ("sending", "uncertain") if reconcile else ("queued",)
    marks = ", ".join("?" for _ in states)
    row = conn.execute(
        "SELECT * FROM channel_outbox WHERE workspace = ?"
        f" AND state IN ({marks}) AND due_at <= ? AND (claim_until IS NULL OR claim_until <= ?)"
        " ORDER BY due_at, operation_id LIMIT 1",
        (workspace, *states, now, now),
    ).fetchone()
    return _row(row) if row is not None else None


def claim_outbox_tx(
    conn: Connection, row: OutboxRow, token: str, until: float, *, reconcile: bool,
) -> OutboxRow:
    if reconcile:
        conn.execute(
            "UPDATE channel_outbox SET claim_token = ?, claim_until = ?, state = 'uncertain',"
            " reconcile_attempts = reconcile_attempts + 1 WHERE operation_id = ?",
            (token, until, row.operation_id),
        )
    else:
        conn.execute(
            "UPDATE channel_outbox SET claim_token = ?, claim_until = ?,"
            " send_attempts = send_attempts + 1 WHERE operation_id = ?",
            (token, until, row.operation_id),
        )
    claimed = get_outbox_tx(conn, row.workspace, row.operation_id)
    assert claimed is not None
    return claimed


def begin_outbox_tx(conn: Connection, row: OutboxRow) -> None:
    conn.execute(
        "UPDATE channel_outbox SET state = 'sending' WHERE operation_id = ?",
        (row.operation_id,),
    )


def settle_outbox_tx(
    conn: Connection, row: OutboxRow, state: OutboxState, *, due: float | None = None,
    remote_id: str | None = None, reason: str | None = None,
) -> None:
    conn.execute(
        "UPDATE channel_outbox SET state = ?, due_at = ?, remote_id = ?, reason = ?, claim_token = NULL,"
        " claim_until = NULL WHERE operation_id = ?",
        (state, due, remote_id, reason, row.operation_id),
    )


def release_preflight_tx(conn: Connection, row: OutboxRow) -> None:
    conn.execute(
        "UPDATE channel_outbox SET claim_token = NULL, claim_until = NULL, send_attempts = send_attempts - 1"
        " WHERE operation_id = ? AND state = 'queued' AND claim_token = ?",
        (row.operation_id, row.claim_token),
    )


def recover_outbox_tx(conn: Connection, workspace: str, now: float) -> None:
    conn.execute(
        "UPDATE channel_outbox SET state = 'uncertain', due_at = ?, reason = 'interrupted_after_dispatch',"
        " claim_token = NULL, claim_until = NULL WHERE workspace = ? AND state = 'sending'",
        (now, workspace),
    )
    conn.execute(
        "UPDATE channel_outbox SET claim_token = NULL, claim_until = NULL,"
        " send_attempts = send_attempts - (state = 'queued')"
        " WHERE workspace = ? AND state IN ('queued', 'uncertain') AND claim_token IS NOT NULL",
        (workspace,),
    )


def confirm_outbox_tx(
    conn: Connection, workspace: str, operation_id: str, *, now: float, remote_id: str | None,
) -> None:
    row = get_outbox_tx(conn, workspace, operation_id)
    if row is None or row.state != "uncertain" or (row.claim_until is not None and row.claim_until > now):
        raise ChannelConflictError()
    settle_outbox_tx(
        conn, row, "sent" if remote_id is not None else "failed", remote_id=remote_id,
        reason="operator_confirmed_sent" if remote_id is not None else "operator_confirmed_unsent",
    )


def own_notification_echo_tx(conn: Connection, source: RegisteredSource, event: Envelope) -> bool:
    if source.registration.source.kind != "github":
        return False
    marker = _MARKER.search(event.text)
    if marker is None:
        return False
    row = get_outbox_tx(conn, source.workspace, marker[1])
    if row is None or not (
        row.provider == "github" and row.source_id == event.source_id
        and row.actor == event.principal and row.state in ("sending", "uncertain", "sent")
        and row.send_attempts > 0
    ):
        return False
    if row.kind in ("permission_notice", "turn_status"):
        return (
            event.native_id.startswith("issue_comment:") and row.destination == event.destination
            and event.text == notification_body(row.text, row.operation_id)
        )
    intent = get_intent_tx(conn, source.workspace, row.operation_id)
    if intent is None or intent.request.body is None:
        return False
    body = notification_body(intent.request.body, row.operation_id)
    if row.kind == "open_pr":
        return (
            event.native_id.startswith("pull_request:") and event.native_id.endswith(":opened")
            and event.destination.startswith(f"github:{intent.target.repository}:")
            and event.text == f"{intent.request.title}\n{body}"
        )
    return row.kind == "review_reply" and (
        event.native_id.startswith("pull_request_review_comment:") and row.destination == event.destination
        and event.evidence.get("in_reply_to_id") == intent.request.comment_id and event.text == body
    )
