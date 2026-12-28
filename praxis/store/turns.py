"""Praxis turns 表:创建、查询与 turn 状态写入唯一入口(设计 §5.1)。

本文件是全代码库唯一允许出现 UPDATE 作用于 turns 表 SQL 字符串的地方
(CI 硬规则扫描强制)。状态变更只能经 write_status,它在一个事务内同时
改写 turns.status 并追加一条 turn_status item,保证表状态与日志永不漂移。
create_turn 的初始 status="running" 走 INSERT——插入不是改写。
"""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import cast

from praxis.protocol.items import ItemKind
from praxis.protocol.json import JsonValue, freeze_json, thaw_json
from praxis.store.log import (
    CHILD_ALLOCATION_THREAD_SQL,
    CHILD_TURN_SQL,
    TURN_WORKSPACE_SQL,
    ItemEntry,
    Store,
    append_items_tx,
)

_TURN_COLUMNS = "turn_id, thread_id, status, created_at, updated_at, binding"


@dataclass(frozen=True, slots=True)
class Turn:
    """一次 turn 的当前状态快照;binding 为 JSON 兼容映射(能力绑定,设计 §4.3)。"""

    turn_id: str
    thread_id: str
    status: str
    created_at: float
    updated_at: float
    binding: Mapping[str, JsonValue]


def _row_to_turn(row: sqlite3.Row) -> Turn:
    binding = freeze_json(json.loads(row["binding"]), path="$")
    return Turn(
        turn_id=row["turn_id"],
        thread_id=row["thread_id"],
        status=row["status"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        binding=cast("Mapping[str, JsonValue]", binding),
    )


def get_turn_tx(conn: sqlite3.Connection, turn_id: str) -> Turn | None:
    row = conn.execute(f"SELECT {_TURN_COLUMNS} FROM turns WHERE turn_id = ?", (turn_id,)).fetchone()
    return _row_to_turn(row) if row is not None else None


def memory_scope_watermark_tx(conn: sqlite3.Connection) -> tuple[int, int]:
    """Fence append-only turn bindings and allocation items with two rowid lookups."""
    row = conn.execute(
        "SELECT COALESCE((SELECT MAX(rowid) FROM turns), 0), COALESCE((SELECT MAX(rowid) FROM items), 0)"
    ).fetchone()
    return int(row[0]), int(row[1])


def create_turn_tx(
    conn: sqlite3.Connection,
    *,
    turn_id: str,
    thread_id: str,
    binding: Mapping[str, JsonValue],
) -> None:
    """在**调用方已开启的事务内** INSERT 一条 status="running" 的 turn。

    与 ``append_items_tx`` 同纪律(阶段4 T5,R-T5-3):spawn 的"child_allocation
    item + 子根 turn"经同一 BEGIN IMMEDIATE 提交,kill 于事务任一侧都不产生
    半写孤儿。写入口仍 INSERT only——初始状态不经由改写路径产生。
    """
    now = time.time()
    conn.execute(
        "INSERT INTO turns VALUES (?, ?, ?, ?, ?, ?)",
        (
            turn_id,
            thread_id,
            "running",
            now,
            now,
            json.dumps(thaw_json({**binding, "tool_protocol": 2}), sort_keys=True),
        ),
    )


def create_turn(
    store: Store,
    *,
    turn_id: str,
    thread_id: str,
    binding: Mapping[str, JsonValue],
) -> Turn:
    """INSERT 一条 status="running" 的 turn(初始状态不经由改写路径产生)。"""

    def _insert(conn: sqlite3.Connection) -> Turn:
        create_turn_tx(conn, turn_id=turn_id, thread_id=thread_id, binding=binding)
        turn = get_turn_tx(conn, turn_id)
        assert turn is not None
        return turn

    return store.transact(_insert)


def get_turn(store: Store, turn_id: str) -> Turn | None:
    return store.snapshot(lambda conn: get_turn_tx(conn, turn_id))


@dataclass(frozen=True, slots=True)
class ThreadAdmission:
    child_thread: bool
    missing_workspace: bool
    different_workspace: bool
    running: bool


def read_thread_admission_tx(conn: sqlite3.Connection, thread_id: str, workspace: str) -> ThreadAdmission:
    """Read indexed existence checks under the transaction admitting a root turn."""
    row = conn.execute(
        f"""
        SELECT
          EXISTS(SELECT 1 FROM turns WHERE thread_id = :thread AND {CHILD_TURN_SQL})
            OR EXISTS(SELECT 1 FROM items WHERE kind = :allocation
                       AND {CHILD_ALLOCATION_THREAD_SQL} = :thread) AS child_thread,
          EXISTS(SELECT 1 FROM turns WHERE thread_id = :thread AND {TURN_WORKSPACE_SQL} IS NULL)
            AS missing_workspace,
          EXISTS(SELECT 1 FROM turns WHERE thread_id = :thread AND {TURN_WORKSPACE_SQL} < :workspace)
            OR EXISTS(SELECT 1 FROM turns WHERE thread_id = :thread AND {TURN_WORKSPACE_SQL} > :workspace)
            AS different_workspace,
          EXISTS(SELECT 1 FROM turns WHERE thread_id = :thread AND status = 'running') AS running
        """,
        {"thread": thread_id, "workspace": workspace, "allocation": ItemKind.CHILD_ALLOCATION.value},
    ).fetchone()
    return ThreadAdmission(
        child_thread=bool(row["child_thread"]),
        missing_workspace=bool(row["missing_workspace"]),
        different_workspace=bool(row["different_workspace"]),
        running=bool(row["running"]),
    )


def list_turns(
    store: Store,
    *,
    thread_id: str | None = None,
    status: str | None = None,
) -> list[Turn]:
    return store.snapshot(lambda conn: list_turns_tx(conn, thread_id=thread_id, status=status))


def list_turns_tx(
    conn: sqlite3.Connection, *, thread_id: str | None = None, status: str | None = None,
    latest_limit: int | None = None,
) -> list[Turn]:
    sql = f"SELECT {_TURN_COLUMNS} FROM turns"
    conditions: list[str] = []
    params: list[object] = []
    if thread_id is not None:
        conditions.append("thread_id = ?")
        params.append(thread_id)
    if status is not None:
        conditions.append("status = ?")
        params.append(status)
    if conditions:
        sql += " WHERE " + " AND ".join(conditions)
    if latest_limit is None:
        sql += " ORDER BY created_at, turn_id"
    else:
        sql += " ORDER BY created_at DESC, turn_id DESC LIMIT ?"
        params.append(latest_limit)
    return [_row_to_turn(row) for row in conn.execute(sql, params)]


def first_turn_tx(conn: sqlite3.Connection, thread_id: str) -> Turn | None:
    """The original Turn carries the thread's child identity, even after follow-ups."""
    row = conn.execute(
        f"SELECT {_TURN_COLUMNS} FROM turns WHERE thread_id = ? ORDER BY created_at, turn_id LIMIT 1",
        (thread_id,),
    ).fetchone()
    return _row_to_turn(row) if row is not None else None


def latest_turn_tx(conn: sqlite3.Connection, thread_id: str, *, status: str | None = None) -> Turn | None:
    status_filter = "" if status is None else " AND status = ?"
    params = (thread_id,) if status is None else (thread_id, status)
    row = conn.execute(
        f"SELECT {_TURN_COLUMNS} FROM turns WHERE thread_id = ?{status_filter} "
        "ORDER BY created_at DESC, turn_id DESC LIMIT 1", params,
    ).fetchone()
    return _row_to_turn(row) if row is not None else None


def thread_has_status_tx(conn: sqlite3.Connection, thread_id: str, *statuses: str) -> bool:
    placeholders = ", ".join("?" for _ in statuses)
    return conn.execute(
        f"SELECT 1 FROM turns WHERE thread_id = ? AND status IN ({placeholders}) LIMIT 1",
        (thread_id, *statuses),
    ).fetchone() is not None


def _last_status_row(conn: sqlite3.Connection, turn: Turn) -> sqlite3.Row | None:
    row: sqlite3.Row | None = conn.execute(
        "SELECT seq, thread_id, json_extract(payload, '$.to') AS status,"
        " json_extract(payload, '$.reason') AS reason FROM items"
        " WHERE turn_id = ? AND kind = ? ORDER BY seq DESC LIMIT 1",
        (turn.turn_id, ItemKind.TURN_STATUS),
    ).fetchone()
    if row is None or row["thread_id"] != turn.thread_id or row["status"] != turn.status:
        return None
    return row


def last_status_seq_tx(conn: sqlite3.Connection, turn: Turn) -> int | None:
    row = _last_status_row(conn, turn)
    return int(row["seq"]) if row is not None else None


def last_status_reason_tx(conn: sqlite3.Connection, turn: Turn) -> str | None:
    row = _last_status_row(conn, turn)
    reason = row["reason"] if row is not None else None
    return reason if isinstance(reason, str) else None


def write_status_tx(
    conn: sqlite3.Connection, turn: Turn, to: str, *, reason: str, approval_request_seq: int | None = None,
    budget_dimension: str | None = None,
) -> Turn:
    """Update turns.status and append the matching item in the caller's transaction."""
    payload: dict[str, JsonValue] = {"from": turn.status, "to": to, "reason": reason}
    if budget_dimension is not None:
        payload["budget_dimension"] = budget_dimension
    if approval_request_seq is not None:
        payload["approval_request_seq"] = approval_request_seq
    if to == "interrupted":
        last_seq_row = conn.execute(
            "SELECT COALESCE(MAX(seq), 0) FROM items WHERE thread_id = ?", (turn.thread_id,)
        ).fetchone()
        payload["last_seq"] = int(last_seq_row[0])
    conn.execute("UPDATE turns SET status = ?, updated_at = ? WHERE turn_id = ?", (to, time.time(), turn.turn_id))
    append_items_tx(conn, turn.thread_id, turn.turn_id, [ItemEntry(kind=ItemKind.TURN_STATUS, payload=payload)])
    updated = get_turn_tx(conn, turn.turn_id)
    assert updated is not None
    return updated

def write_status(store: Store, turn_id: str, to: str, *, reason: str) -> Turn:
    """Update status and its fact in an independent transaction."""

    def _write(conn: sqlite3.Connection) -> Turn:
        turn = get_turn_tx(conn, turn_id)
        if turn is None:
            raise ValueError(f"unknown turn_id: {turn_id!r}")
        return write_status_tx(conn, turn, to, reason=reason)

    return store.transact(_write)
