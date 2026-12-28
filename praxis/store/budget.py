"""SQLite storage for the derived budget counters and keyed accounting state."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from sqlite3 import Connection
from typing import Any

from praxis.protocol.items import Item, ItemKind

BUDGET_INPUT_KINDS = (
    ItemKind.MODEL_RESPONSE,
    ItemKind.SUMMARY,
    ItemKind.MODEL_BUDGET_CLAIM,
    ItemKind.MODEL_BUDGET_DISPATCH,
    ItemKind.MODEL_BUDGET_SETTLED,
    ItemKind.COMPLETION_FEEDBACK,
    ItemKind.TOOL_DISPATCH,
    ItemKind.TOOL_RESULT,
    ItemKind.OPERATOR_REQUEST,
    ItemKind.TURN_STATUS,
    ItemKind.BUDGET_EXTENSION,
    ItemKind.CHILD_ALLOCATION,
)
BUDGET_INPUT_KINDS_SQL = ", ".join(repr(kind.value) for kind in BUDGET_INPUT_KINDS)

_FIELDS = {
    ItemKind.MODEL_RESPONSE: ("usage", "claim_id", "tool_calls"),
    ItemKind.SUMMARY: ("usage", "claim_id"),
    ItemKind.MODEL_BUDGET_CLAIM: ("epoch", "claim_id", "tokens", "cost_micros", "steps"),
    ItemKind.MODEL_BUDGET_DISPATCH: ("claim_id",),
    ItemKind.MODEL_BUDGET_SETTLED: ("claim_id", "outcome", "tokens", "cost_micros"),
    ItemKind.COMPLETION_FEEDBACK: ("response_seq",),
    ItemKind.TOOL_DISPATCH: ("name",),
    ItemKind.TOOL_RESULT: ("dispatch_id",),
    ItemKind.OPERATOR_REQUEST: ("tool_calls",),
    ItemKind.TURN_STATUS: ("to",),
    ItemKind.BUDGET_EXTENSION: ("limits_delta",),
    ItemKind.CHILD_ALLOCATION: ("allocation_id", "child_thread_id", "child_root_turn_id", "grant", "source"),
}


def _budget_fields_sql() -> str:
    """Keep large response text and tool output off the budget read path."""
    expressions = []
    for kind, fields in _FIELDS.items():
        pairs = [f"'{field}',payload -> '$.{field}'" for field in fields]
        if kind == ItemKind.TOOL_RESULT:
            pairs.append("'evidence',json_object('browser_render',payload -> '$.evidence.browser_render')")
        expressions.append(f"WHEN '{kind}' THEN json_object({', '.join(pairs)})")
    return "CASE kind " + " ".join(expressions) + " END"


_SELECT_INPUT = f"""SELECT item_id, seq, kind, {_budget_fields_sql()}, created_at,
  CASE WHEN kind IN ('tool_dispatch','tool_result','model_response') THEN
    (SELECT body FROM tool_runtime WHERE item_id=items.item_id) END
  FROM items INDEXED BY items_budget_projection
  WHERE thread_id = ? AND turn_id = ? AND seq > ? AND kind IN ({BUDGET_INPUT_KINDS_SQL})"""


def latest_budget_cancel_tx(conn: Connection, thread_id: str, turn_id: str) -> tuple[Item, ...]:
    row = conn.execute(
        "SELECT item_id, seq, kind, payload, created_at FROM items WHERE turn_id = ? AND kind = ?"
        " AND thread_id = ? ORDER BY seq DESC LIMIT 1", (turn_id, ItemKind.CANCEL_REQUEST, thread_id),
    ).fetchone()
    if row is None:
        return ()
    item_id, seq, kind, payload, created_at = row
    return (Item(item_id, thread_id, turn_id, seq, kind, json.loads(payload), created_at),)


@dataclass(frozen=True, slots=True)
class BudgetProjectionRows:
    conn: Connection
    thread_id: str
    turn_id: str

    def read(self) -> tuple[int, dict[str, Any]]:
        row = self.conn.execute(
            "SELECT seq, state FROM budget_projection_turns WHERE thread_id = ? AND turn_id = ?",
            (self.thread_id, self.turn_id),
        ).fetchone()
        return (row[0], json.loads(row[1])) if row is not None else (0, {})

    def write(self, seq: int, state: dict[str, Any]) -> None:
        self.conn.execute(
            "INSERT INTO budget_projection_turns VALUES (?, ?, ?, ?)"
            " ON CONFLICT(thread_id, turn_id) DO UPDATE SET seq = excluded.seq, state = excluded.state",
            (self.thread_id, self.turn_id, seq, json.dumps(state)),
        )

    def changes_since(self, seq: int, *, before: int | None = None) -> Iterator[Item]:
        if before is None:
            rows = self.conn.execute(_SELECT_INPUT + " ORDER BY seq", (self.thread_id, self.turn_id, seq))
        else:
            rows = self.conn.execute(
                _SELECT_INPUT + " AND seq < ? ORDER BY seq", (self.thread_id, self.turn_id, seq, before),
            )
        for item_id, seq, kind, payload, created_at, details in rows:
            data = json.loads(payload)
            if details:
                data.update(json.loads(details))
            yield Item(item_id, self.thread_id, self.turn_id, seq, kind, data, created_at)

    def entries(self, kind: str) -> Iterator[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT state FROM budget_projection_entries WHERE thread_id = ? AND turn_id = ? AND kind = ?",
            (self.thread_id, self.turn_id, kind),
        )
        return (json.loads(row[0]) for row in rows)

    def entry(self, kind: str, key: str, seq: int = 0) -> dict[str, Any]:
        row = self.conn.execute(
            "SELECT state FROM budget_projection_entries WHERE thread_id = ? AND turn_id = ?"
            " AND kind = ? AND key = ? AND window_seq = ?", (self.thread_id, self.turn_id, kind, key, seq),
        ).fetchone()
        return json.loads(row[0]) if row is not None else {}

    def put_entry(self, kind: str, key: str, state: dict[str, Any], seq: int = 0) -> None:
        self.conn.execute(
            "INSERT INTO budget_projection_entries VALUES (?, ?, ?, ?, ?, ?)"
            " ON CONFLICT(thread_id, turn_id, kind, key, window_seq) DO UPDATE SET state = excluded.state",
            (self.thread_id, self.turn_id, kind, key, seq, json.dumps(state)),
        )

    def add_usage(self, seq: int, claim_id: str | None, usage: tuple[int, int, int]) -> None:
        self.conn.execute("INSERT INTO budget_projection_unclaimed_usage VALUES (?, ?, ?, ?, ?)",
                          (self.thread_id, self.turn_id, seq, claim_id, json.dumps(usage)))

    def unclaimed_usage(self) -> Iterator[tuple[int, int, int]]:
        rows = self.conn.execute(
            "SELECT usage FROM budget_projection_unclaimed_usage WHERE thread_id = ? AND turn_id = ?",
            (self.thread_id, self.turn_id),
        )
        return (tuple(json.loads(row[0])) for row in rows)

    def remove_claim_usage(self, claim_id: str) -> list[tuple[int, int, int]]:
        rows = self.conn.execute(
            "DELETE FROM budget_projection_unclaimed_usage INDEXED BY budget_unclaimed_by_claim"
            " WHERE thread_id = ? AND turn_id = ? AND claim_id IS NOT NULL AND claim_id = ? RETURNING usage",
            (self.thread_id, self.turn_id, claim_id),
        )
        return [tuple(json.loads(row[0])) for row in rows]
