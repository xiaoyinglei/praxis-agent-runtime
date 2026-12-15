"""Current tool control facts, maintained by the same transaction as the event log.

Only the item writer advances this projection. Session and the tool pipeline
read keyed state under a SQLite snapshot, including when reopened by another
process. Historical readers keep using the original event log.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from sqlite3 import Connection, Row

from praxis.protocol.call_history import matches_window_fact
from praxis.protocol.delivery import APPLY_BUNDLE_TOOL, file_changes, file_image
from praxis.protocol.hooks import HookOutcome, fold_hook_items
from praxis.protocol.items import Item, ItemKind
from praxis.protocol.models import declared_tool_calls
from praxis.protocol.tools import ToolCall

TOOL_STATE_KINDS = (
    ItemKind.CANCEL_REQUEST, ItemKind.MODEL_RESPONSE, ItemKind.OPERATOR_REQUEST,
    ItemKind.TOOL_CALL, ItemKind.TOOL_RESULT, ItemKind.APPROVAL_REQUEST,
    ItemKind.APPROVAL_DECISION, ItemKind.APPROVAL_CONSUMED, ItemKind.HOOK_INVOCATION,
)
_STATE_KEY = "tool_state_projection"
_FILE_MUTATORS = ("write", "apply_patch", APPLY_BUNDLE_TOOL, "integrate_child_workspace")
_DIRECT_WINDOW = -1


@dataclass(frozen=True, slots=True)
class DeclaredCall:
    window_seq: int
    tool_name: str
    dispatch_item_id: str | None
    result_seq: int | None


@dataclass(frozen=True, slots=True)
class ToolState:
    cancel_seq: int
    declaration: DeclaredCall | None
    approval: Item | None
    approval_request: Item | None
    approval_stale: bool


def initialize_tool_state(conn: Connection, decode: Callable[[Row], Item]) -> None:
    """Backfill old databases once, atomically and before serving execution."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        version = conn.execute("SELECT value FROM store_metadata WHERE key = ?", (_STATE_KEY,)).fetchone()
        if version is not None and version[0] not in ("1", "2"):
            raise ValueError("unsupported tool state projection version")
        if version is None or version[0] == "1":
            # Rebuild derived rows only. The source log remains immutable.
            for table in ("tool_windows", "tool_cancellations", "tool_approval_bindings", "tool_pending_requests",
                          "tool_skill_activations", "tool_hooks", "tool_preimages"):
                conn.execute(f"DELETE FROM {table}")
            placeholders = ",".join("?" for _ in TOOL_STATE_KINDS)
            rows = conn.execute(
                f"SELECT * FROM items WHERE turn_id IS NOT NULL AND json_valid(payload)"
                f" AND kind IN ({placeholders}) ORDER BY thread_id, seq",
                TOOL_STATE_KINDS,
            )
            for row in rows:
                apply_tool_fact(conn, decode(row))
            conn.execute("INSERT OR REPLACE INTO store_metadata(key, value) VALUES (?, '2')", (_STATE_KEY,))
        conn.execute("COMMIT")
    except BaseException:
        conn.execute("ROLLBACK")
        raise


def _window_key(window: object) -> int | None:
    if window is None:
        return _DIRECT_WINDOW
    return window if type(window) is int and 0 <= window < (1 << 63) else None


def apply_tool_fact(conn: Connection, item: Item) -> None:
    """Apply only this committed-in-the-same-transaction fact to current state."""
    turn_id = item.turn_id
    if turn_id is None:
        return
    payload = item.payload
    if item.kind == ItemKind.CANCEL_REQUEST:
        conn.execute(
            "INSERT INTO tool_cancellations VALUES (?, ?) ON CONFLICT(turn_id) DO UPDATE SET seq=excluded.seq",
            (turn_id, item.seq),
        )
    elif not isinstance(payload, Mapping):
        return
    elif item.kind in (ItemKind.MODEL_RESPONSE, ItemKind.OPERATOR_REQUEST):
        calls = declared_tool_calls(item)
        if calls is not None:
            conn.executemany(
                "INSERT OR IGNORE INTO tool_windows(turn_id, call_id, window_seq, tool_name) VALUES (?, ?, ?, ?)",
                ((turn_id, call.call_id, item.seq, call.name) for call in calls),
            )
    elif item.kind in (ItemKind.TOOL_CALL, ItemKind.TOOL_RESULT):
        call_id, window = payload.get("call_id"), payload.get("window_seq")
        if not isinstance(call_id, str) or (window is not None and _window_key(window) is None):
            return
        prior = read_declared_call_tx(conn, turn_id, call_id, window if type(window) is int else None)
        if prior is None:
            if window is not None:
                return
        elif prior.window_seq >= item.seq or not matches_window_fact(item, prior.tool_name, prior.dispatch_item_id):
            return
        elif item.kind == ItemKind.TOOL_CALL:
            conn.execute(
                """UPDATE tool_windows SET dispatch_item_id = ?, result_seq = NULL
                   WHERE turn_id = ? AND call_id = ? AND window_seq = ?""",
                (item.item_id, turn_id, call_id, prior.window_seq),
            )
        else:
            conn.execute(
                "UPDATE tool_windows SET result_seq = ? WHERE turn_id = ? AND call_id = ? AND window_seq = ?",
                (item.seq, turn_id, call_id, prior.window_seq),
            )
        if item.kind == ItemKind.TOOL_RESULT:
            _apply_tool_result(conn, item)
    elif item.kind == ItemKind.HOOK_INVOCATION:
        invocation_id = payload.get("invocation_id")
        if isinstance(invocation_id, str) and payload.get("event") != "Stop":
            outcome = fold_hook_items((item,), invocation_id)
            if outcome is not None:
                started = payload.get("phase") == "started"
                conn.execute(
                    """INSERT INTO tool_hooks VALUES (?, ?, ?, ?)
                       ON CONFLICT(turn_id, invocation_id) DO UPDATE
                       SET status=excluded.status, feedback=excluded.feedback
                       WHERE tool_hooks.status IS NULL AND excluded.status IS NOT NULL""",
                    (turn_id, invocation_id, None if started else outcome.status, outcome.feedback),
                )
    else:
        _apply_approval_fact(conn, item)


def _apply_approval_fact(conn: Connection, item: Item) -> None:
    payload = item.payload
    request_seq = payload.get("request_seq")
    if item.kind == ItemKind.APPROVAL_CONSUMED and request_seq is not None and _window_key(request_seq) is not None:
        conn.execute(
            "DELETE FROM tool_pending_requests WHERE turn_id = ? AND request_seq = ?",
            (item.turn_id, request_seq),
        )
    if "window_seq" not in payload or not isinstance(call_id := payload.get("call_id"), str):
        return
    window = _window_key(payload["window_seq"])
    if window is None:
        return
    key = (item.turn_id, call_id, window)
    if item.kind == ItemKind.APPROVAL_REQUEST:
        digest = payload.get("args_digest")
        revision = payload.get("policy_revision")
        if isinstance(digest, str) and isinstance(revision, str):
            conn.execute(
                "INSERT INTO tool_pending_requests VALUES (?, ?, ?, ?, ?, ?)",
                (item.turn_id, item.seq, call_id, window, digest, revision),
            )
    elif item.kind == ItemKind.APPROVAL_DECISION:
        conn.execute(
            """INSERT INTO tool_approval_bindings VALUES (?, ?, ?, ?, 0)
               ON CONFLICT(turn_id, call_id, window_seq) DO UPDATE SET decision_seq=excluded.decision_seq, stale=0""",
            (*key, item.seq),
        )
    elif item.kind == ItemKind.APPROVAL_CONSUMED:
        outcome = payload.get("outcome")
        conn.execute(
            """INSERT INTO tool_approval_bindings VALUES (?, ?, ?, NULL, ?)
               ON CONFLICT(turn_id, call_id, window_seq) DO UPDATE SET stale=excluded.stale,
               decision_seq=CASE WHEN ? THEN NULL ELSE tool_approval_bindings.decision_seq END""",
            (*key, outcome == "stale_revision", outcome == "mode_recheck"),
        )


def _apply_tool_result(conn: Connection, item: Item) -> None:
    payload = item.payload
    tool_name = payload.get("tool_name")
    metadata = payload.get("metadata")
    if not isinstance(metadata, Mapping):
        return
    if tool_name not in ("invoke_skill", "read", *_FILE_MUTATORS):
        return
    dispatch = payload.get("dispatch_item_id")
    if not isinstance(dispatch, str):
        return
    # Only receipts attributable to an earlier builtin dispatch may activate skills or affect write preconditions.
    call_id = payload.get("call_id")
    window = payload.get("window_seq")
    if not isinstance(call_id, str) or (window is not None and _window_key(window) is None):
        return
    verified = conn.execute(
        """SELECT json_extract(payload, '$.recovery.path') FROM items
           WHERE item_id = ? AND turn_id = ? AND thread_id = ? AND seq < ?
           AND kind = 'tool_call' AND json_valid(payload)
           AND json_extract(payload, '$.source') = 'builtin'
           AND json_extract(payload, '$.call_id') IS ? AND json_extract(payload, '$.tool_name') IS ?
           AND json_extract(payload, '$.window_seq') IS ?""",
        (dispatch, item.turn_id, item.thread_id, item.seq, call_id, tool_name, window),
    ).fetchone()
    if verified is None:
        return
    if tool_name == "invoke_skill" and payload.get("status") == "ok" and payload.get("is_error") is not True:
        if isinstance(skill_id := metadata.get("skill_id"), str) and skill_id:
            fingerprint = metadata.get("fingerprint")
            conn.execute(
                """INSERT INTO tool_skill_activations VALUES (?, ?, ?)
                   ON CONFLICT(turn_id, skill_id) DO UPDATE SET fingerprint=excluded.fingerprint""",
                (item.turn_id, skill_id, fingerprint if isinstance(fingerprint, str) else None),
            )
        return
    changes: list[tuple[str, tuple[str, int] | None]] = []
    if tool_name == "read":
        evidence = metadata.get("file_preimage")
        if (
            payload.get("status") == "ok" and isinstance(evidence, Mapping)
            and isinstance(path := evidence.get("path"), str) and (image := file_image(evidence)) is not None
        ):
            changes.append((path, image))
    else:
        changes.extend((path, after) for path, _before, after in file_changes(metadata))
        if metadata.get("not_applied_by_recovery") is True and isinstance(verified[0], str):
            changes.append((verified[0], None))
    for path, after in changes:
        if after is None:
            conn.execute("DELETE FROM tool_preimages WHERE turn_id = ? AND path = ?", (item.turn_id, path))
        else:
            conn.execute(
                """INSERT INTO tool_preimages VALUES (?, ?, ?, ?)
                   ON CONFLICT(turn_id, path) DO UPDATE SET sha256=excluded.sha256, mode=excluded.mode""",
                (item.turn_id, path, *after),
            )


def read_declared_call_tx(
    conn: Connection, turn_id: str, call_id: str, window_seq: int | None, *, open_only: bool = False,
) -> DeclaredCall | None:
    query = """
        SELECT window_seq, tool_name, dispatch_item_id, result_seq FROM tool_windows
        WHERE turn_id = ? AND call_id = ?
    """
    if open_only:
        query += " AND result_seq IS NULL"
    if window_seq is None:
        row = conn.execute(query + " ORDER BY window_seq DESC LIMIT 1", (turn_id, call_id)).fetchone()
    elif _window_key(window_seq) is not None:
        row = conn.execute(query + " AND window_seq = ?", (turn_id, call_id, window_seq)).fetchone()
    else:
        return None
    return DeclaredCall(*row) if row is not None else None


def read_tool_cancel_seq_tx(conn: Connection, turn_id: str) -> int:
    row = conn.execute("SELECT seq FROM tool_cancellations WHERE turn_id = ?", (turn_id,)).fetchone()
    return int(row[0]) if row is not None else 0


def read_tool_state_tx(
    conn: Connection, turn_id: str, thread_id: str, call: ToolCall, decode: Callable[[Row], Item],
) -> ToolState:
    cancel_seq = read_tool_cancel_seq_tx(conn, turn_id)
    declaration = read_declared_call_tx(conn, turn_id, call.tool_call_id, call.window_seq, open_only=True)
    binding = conn.execute(
        """SELECT decision_seq, stale FROM tool_approval_bindings
           WHERE turn_id = ? AND call_id = ? AND window_seq = ?""",
        (turn_id, call.tool_call_id, _window_key(call.window_seq)),
    ).fetchone()
    approval = request = None
    if binding is not None:
        approval = _read_fact(conn, turn_id, thread_id, binding["decision_seq"], decode)
        if approval is not None:
            request = _read_fact(conn, turn_id, thread_id, approval.payload.get("request_seq"), decode)
    return ToolState(cancel_seq, declaration, approval, request, binding is not None and bool(binding["stale"]))


def _read_fact(
    conn: Connection, turn_id: str, thread_id: str, seq: object, decode: Callable[[Row], Item],
) -> Item | None:
    if seq is None or _window_key(seq) is None:
        return None
    row = conn.execute("SELECT * FROM items WHERE thread_id = ? AND seq = ? AND turn_id = ?",
                       (thread_id, seq, turn_id)).fetchone()
    return decode(row) if row is not None else None


def read_tool_pending_requests_tx(
    conn: Connection, turn_id: str, thread_id: str, call: ToolCall, digest: str, revision: str,
    decode: Callable[[Row], Item],
) -> tuple[Item, ...]:
    return tuple(decode(row) for row in conn.execute(
        """SELECT fact.* FROM tool_pending_requests AS request
           JOIN items AS fact ON fact.thread_id = ? AND fact.seq = request.request_seq
           WHERE request.turn_id = ? AND request.call_id = ? AND request.window_seq = ?
             AND request.args_digest = ? AND request.policy_revision = ? ORDER BY request.request_seq DESC""",
        (thread_id, turn_id, call.tool_call_id, _window_key(call.window_seq),
         digest, revision),
    ))


def read_active_skills_tx(conn: Connection, turn_id: str) -> dict[str, str | None]:
    return dict(conn.execute("SELECT skill_id, fingerprint FROM tool_skill_activations WHERE turn_id = ?", (turn_id,)))


def read_tool_hook_tx(conn: Connection, turn_id: str, invocation_id: str) -> HookOutcome | None:
    row = conn.execute("SELECT status, feedback FROM tool_hooks WHERE turn_id = ? AND invocation_id = ?",
                       (turn_id, invocation_id)).fetchone()
    return HookOutcome(row["status"] or "unknown", row["feedback"]) if row is not None else None


def read_preimages_tx(conn: Connection, turn_id: str, paths: Sequence[str]) -> dict[str, tuple[str, int]]:
    images = {}
    for path in set(paths):
        row = conn.execute("SELECT sha256, mode FROM tool_preimages WHERE turn_id = ? AND path = ?",
                           (turn_id, path)).fetchone()
        if row is not None:
            images[path] = (row["sha256"], row["mode"])
    return images
