"""Indexed reads for approval and steering facts in the current turn."""

from __future__ import annotations

from sqlite3 import Connection

from praxis.protocol.items import Item
from praxis.store.log import APPROVAL_REQUEST_FACTS_SQL, APPROVAL_REQUEST_SEQ_SQL, ITEM_COLUMNS, item_from_row

_STEERING_SCOPE = "FROM items WHERE thread_id = ? AND turn_id IS ? AND kind = 'steering' AND seq > ?"


def first_approval_decision_tx(conn: Connection, turn_id: str, request_seq: int) -> Item | None:
    """Find the first decision for an exact request even after that pause was consumed."""
    row = conn.execute(
        f"SELECT {ITEM_COLUMNS} FROM items WHERE turn_id = ? AND {APPROVAL_REQUEST_FACTS_SQL}"
        f" AND kind = 'approval_decision' AND {APPROVAL_REQUEST_SEQ_SQL} = ? ORDER BY seq LIMIT 1",
        (turn_id, request_seq),
    ).fetchone()
    return item_from_row(row) if row is not None else None


def read_approval_pause_tx(conn: Connection, turn_id: str) -> list[Item]:
    """Read the current approval pause, its exact requests and their decision facts."""
    statuses = [item_from_row(row) for row in conn.execute(
        f"SELECT {ITEM_COLUMNS} FROM items WHERE turn_id = ? AND kind = 'turn_status' ORDER BY seq DESC LIMIT 2",
        (turn_id,),
    )]
    if not statuses:
        return []
    pause = statuses[0]
    if pause.payload.get("to") != "paused" or pause.payload.get("reason") != "approval_required":
        return []
    linked = pause.payload.get("approval_request_seq")
    if type(linked) is int:
        requests = [item_from_row(row) for row in conn.execute(
            f"SELECT {ITEM_COLUMNS} FROM items WHERE thread_id = ? AND seq = ? AND turn_id = ?"
            " AND kind = 'approval_request'", (pause.thread_id, linked, turn_id),
        )]
    else:
        # Earlier pauses carried no explicit request identity.
        previous = statuses[1].seq if len(statuses) == 2 else 0
        requests = [item_from_row(row) for row in conn.execute(
            f"SELECT {ITEM_COLUMNS} FROM items WHERE turn_id = ? AND kind = 'approval_request'"
            " AND seq > ? AND seq < ? ORDER BY seq", (turn_id, previous, pause.seq),
        )]
    facts = [
        item_from_row(row)
        for request in requests
        for row in conn.execute(
            f"SELECT {ITEM_COLUMNS} FROM items WHERE turn_id = ? AND {APPROVAL_REQUEST_FACTS_SQL}"
            f" AND kind IN ('approval_decision', 'approval_consumed') AND {APPROVAL_REQUEST_SEQ_SQL} = ?",
            (turn_id, request.seq),
        )
    ]
    return sorted([*statuses, *requests, *facts], key=lambda item: item.seq)


def has_approval_steering_tx(conn: Connection, thread_id: str, turn_id: str, after_seq: int) -> bool:
    """Check both steering scopes that can supersede an approval."""
    row = conn.execute(
        f"SELECT 1 {_STEERING_SCOPE} UNION ALL SELECT 1 {_STEERING_SCOPE} LIMIT 1",
        (thread_id, None, after_seq, thread_id, turn_id, after_seq),
    ).fetchone()
    return row is not None


def read_approval_steering_tx(conn: Connection, thread_id: str, turn_id: str, after_seq: int) -> list[Item]:
    """Read the applicable steering text for an automatic review."""
    rows = conn.execute(
        f"SELECT {ITEM_COLUMNS} {_STEERING_SCOPE} UNION ALL"
        f" SELECT {ITEM_COLUMNS} {_STEERING_SCOPE} ORDER BY seq",
        (thread_id, None, after_seq, thread_id, turn_id, after_seq),
    )
    return [item_from_row(row) for row in rows]


def read_approval_reviews_tx(conn: Connection, turn_id: str, request_seq: int) -> list[Item]:
    rows = conn.execute(
        f"SELECT {ITEM_COLUMNS} FROM items WHERE turn_id = ? AND {APPROVAL_REQUEST_FACTS_SQL}"
        f" AND kind = 'approval_review' AND {APPROVAL_REQUEST_SEQ_SQL} = ? ORDER BY seq", (turn_id, request_seq),
    )
    return [item_from_row(row) for row in rows]


def approval_review_limit_reached_tx(conn: Connection, turn_id: str, limit: int) -> bool:
    row = conn.execute(
        "SELECT 1 FROM items WHERE turn_id = ? AND kind = 'approval_review' "
        "AND CASE WHEN json_valid(payload) THEN json_extract(payload, '$.phase') END = 'started' LIMIT 1 OFFSET ?",
        (turn_id, limit - 1),
    ).fetchone()
    return row is not None
