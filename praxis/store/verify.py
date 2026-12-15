"""Praxis verify 离线校验。

只读扫描,问题累积,永不修复。设计参考 §5.1。

已知状态的合法取值(核心统计机见 Task 7 构建):core/statemachine.TurnStatus;
现阶段以硬编码集合为准,新增 status 值时仅报错不抛业务异常。
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from sqlite3 import Connection, Row

from praxis.protocol.call_history import call_history
from praxis.protocol.items import Item, ItemKind
from praxis.store.log import Store

_KNOWN_TURN_STATUSES: frozenset[str] = frozenset(
    {"running", "paused", "interrupted", "completed", "failed", "cancelled"}
)


@dataclass(frozen=True)
class VerifyReport:
    """一次校验的只读报告。"""

    ok: bool
    problems: tuple[str, ...]
    checked_items: int


type _Projection = dict[tuple[str, str, int], tuple[str, str | None, int | None]]


def _check_thread_rows(rows: list[Row], expected: _Projection) -> list[str]:
    """Check seq contiguity + raw-payload JSON/type + orphan tool_call for one thread."""
    problems: list[str] = []
    expected_seq = 1
    tid = rows[0]["thread_id"] if rows else "?"

    # -- seq contiguous ---------------------------------------------------------
    for row in rows:
        if row["seq"] != expected_seq:
            problems.append(
                f"seq gap in thread {tid}: expected {expected_seq}, got {row['seq']}"
            )
        expected_seq = row["seq"] + 1

    # -- Single-pass: JSON parse/type-check + collect call_ids ------------------
    items: list[Item] = []
    for row in rows:
        raw = str(row["payload"])
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            problems.append(
                f"corrupt payload at {tid}/seq={row['seq']} "
                f"(item_id={row['item_id']}): JSON parse failure"
            )
            continue

        # Finding 1: valid JSON but non-object type — not usable as tool metadata
        if not isinstance(parsed, dict):
            problems.append(
                f"non-object payload at {tid}/seq={row['seq']} "
                f"(item_id={row['item_id']}): expected dict, got {type(parsed).__name__}"
            )
            continue

        items.append(Item(
            row["item_id"], tid, row["turn_id"], row["seq"], row["kind"], parsed, row["created_at"],
        ))

    history = call_history(items)
    problems.extend(f"thread {tid}: {issue}" for issue in history.issues)
    for key, declaration in history.declarations.items():
        turn, window, call_id = key
        dispatch = history.dispatches.get(key)
        ref = history.results.get(key)
        if turn is not None:
            expected[turn, call_id, window] = declaration.name, dispatch, ref[0] if ref else None
        if dispatch is not None and ref is None:
            problems.append(
                f"orphan tool_call {call_id!r} in thread {tid}, turn {turn}, "
                f"window {window}, dispatch {dispatch}: no matching tool_result"
            )

    # Direct legacy calls have no declaration. Never let another Turn settle them.
    direct: dict[tuple[str | None, str], str] = {}
    for item in items:
        if item.seq in history.owners or item.payload.get("window_seq") is not None:
            continue
        cid = item.payload.get("call_id")
        if not isinstance(cid, str):
            continue
        identity = item.turn_id, cid
        if item.kind == ItemKind.TOOL_CALL:
            direct[identity] = item.item_id
        elif item.kind == ItemKind.TOOL_RESULT:
            reference = item.payload.get("dispatch_item_id")
            if reference is None or reference == direct.get(identity):
                direct.pop(identity, None)
    for (turn_id, cid), dispatch_id in direct.items():
        problems.append(f"orphan tool_call {cid!r} in thread {tid}, turn {turn_id}, dispatch {dispatch_id}")
    return problems


def verify_store(store: Store) -> VerifyReport:
    """Read-only verification scan of the entire store.

    Checks performed (never raises business exceptions, never repairs):

    1. Per-thread: ``seq`` values are contiguous integers starting from 1.
    2. Each item's stored payload parses as valid JSON.
    3. Every turn's ``status`` is in the known set.
    4. ``tool_call`` items without a matching ``tool_result`` in the same turn
       are listed as informational problems.

    All problems are accumulated into :class:`VerifyReport.problems`.
    """

    def _scan(conn: Connection) -> VerifyReport:
        problems: list[str] = []

        # -- Read all items grouped by thread -----------------------------------
        item_rows = conn.execute(
            "SELECT item_id, thread_id, turn_id, seq, kind, payload, created_at "
            "FROM items ORDER BY thread_id, seq"
        ).fetchall()

        thread_map: dict[str, list[Row]] = defaultdict(list)
        for r in item_rows:
            thread_map[r["thread_id"]].append(r)

        # -- Per-thread checks --------------------------------------------------
        expected: _Projection = {}
        for rows in thread_map.values():
            problems.extend(_check_thread_rows(rows, expected))

        # A legacy read-only database need not have derived state at all.
        if conn.execute("SELECT 1 FROM sqlite_master WHERE name='store_metadata'").fetchone():
            version = conn.execute("SELECT value FROM store_metadata WHERE key='tool_state_projection'").fetchone()
            if version is not None and version[0] == "2":
                actual = {
                    (turn, cid, seq): (name, dispatch, result)
                    for turn, cid, seq, name, dispatch, result in conn.execute(
                        "SELECT turn_id, call_id, window_seq, tool_name, dispatch_item_id, result_seq FROM tool_windows"
                    )
                }
                for key in sorted(actual.keys() | expected.keys()):
                    if actual.get(key) != expected.get(key):
                        problems.append(f"tool_windows mismatch at {key!r}")

        # -- Turn status check --------------------------------------------------
        turn_rows = conn.execute(
            "SELECT turn_id, thread_id, status FROM turns ORDER BY created_at, turn_id"
        ).fetchall()
        for tr in turn_rows:
            if tr["status"] not in _KNOWN_TURN_STATUSES:
                problems.append(
                    f"unknown turn status {tr['status']!r} for turn {tr['turn_id']!r} "
                    f"(thread {tr['thread_id']})"
                )

        result: VerifyReport = VerifyReport(
            ok=len(problems) == 0,
            problems=tuple(problems),
            checked_items=len(item_rows),
        )
        return result

    return store.snapshot(_scan)
