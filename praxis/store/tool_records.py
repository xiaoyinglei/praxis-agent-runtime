"""Persist execution-only details separately from the model and tool records."""

from __future__ import annotations

import hashlib
from sqlite3 import Connection
from typing import Any

from praxis.protocol.items import ItemKind
from praxis.protocol.json import canonical_json

DECLARATIONS = (ItemKind.MODEL_RESPONSE, ItemKind.OPERATOR_REQUEST, ItemKind.PROGRAM_REQUEST)


def snapshot(conn: Connection, value: object) -> str:
    body = canonical_json(value)
    digest = hashlib.sha256(body.encode()).hexdigest()
    conn.execute("INSERT OR IGNORE INTO tool_snapshots VALUES (?,?)", (digest, body))
    return digest


# Keep implementation-specific recovery facts separate from the versioned payload.
_FIELDS: dict[str, set[str]] = {
    ItemKind.TURN_STATUS: {"from", "to", "reason"},
    ItemKind.MODEL_ATTEMPT: {"attempt", "dispatched_at", "outcome", "output_started"},
    ItemKind.OPERATOR_REQUEST: {"request", "tool_calls"},
    ItemKind.PROGRAM_REQUEST: {"parent_dispatch_id", "request", "tool_calls"},
    ItemKind.MODEL_RESPONSE: {"request", "content", "tool_calls", "finish_reason", "usage"},
    ItemKind.TOOL_DISPATCH: {
        "declaration_seq",
        "call_id",
        "name",
        "input",
        "effects",
        "targets",
        "permission",
        "retry_of",
        "sandbox",
    },
    ItemKind.APPROVAL_REQUEST: {
        "declaration_seq",
        "call_id",
        "name",
        "input",
        "effects",
        "targets",
        "permission",
        "input_hash",
    },
    ItemKind.APPROVAL_DECISION: {"request_seq", "decision", "source"},
    ItemKind.TOOL_RESULT: {
        "declaration_seq",
        "call_id",
        "dispatch_id",
        "status",
        "output",
        "error",
        "evidence",
        "access",
        "permission",
        "resolves_seq",
    },
}
DETAIL_SQL = "(SELECT body FROM tool_runtime WHERE item_id=items.item_id) AS runtime"


def record_payload(conn: Connection, item_id: str, kind: str, p: dict[str, Any]) -> dict[str, Any]:
    """Store host-only fields under the same item ID, in the same transaction."""
    if kind == ItemKind.MODEL_RESPONSE and isinstance(usage := p.get("usage"), dict) and "cache_reported" in usage:
        p["cache_reported"] = usage.pop("cache_reported")
    if kind == ItemKind.TOOL_RESULT:
        p.pop("name", None)  # Read from the referenced declaration.
    if kind in DECLARATIONS and "request" in p:
        request = p["request"]
        p["context"] = {
            k: request.pop(k)
            for k in set(request) - {"through_seq", "tool_versions", "instruction_versions", "omitted"}
        }
        if not p["context"]:
            del p["context"]
    if fields := _FIELDS.get(kind):
        private = {key: p.pop(key) for key in set(p) - fields}
        if private:
            conn.execute("INSERT INTO tool_runtime VALUES (?,?)", (item_id, canonical_json(private)))
    return p


# Independent of tool_windows, which may be undergoing a rebuild.
RESULT_NAME_SQL = """CASE WHEN kind='tool_result' AND json_valid(payload) THEN
 (SELECT json_extract(c.value,'$.name') FROM items d,json_each(d.payload,'$.tool_calls') c
 WHERE d.thread_id=items.thread_id AND d.turn_id=items.turn_id
 AND d.seq=json_extract(items.payload,'$.declaration_seq')
 AND json_extract(c.value,'$.call_id')=json_extract(items.payload,'$.call_id') LIMIT 1) END"""
