"""Praxis append-only 事件日志(设计 §5.1;findings B1/B12 写侧)。

线程模型:每个 Store 实例独占一个写者线程,该线程持有唯一 sqlite3 连接;
所有公开方法(读包括在内)把工作提交到写者线程并阻塞等待结果(queue + Future)。
进程内串行来自写者线程;跨进程串行来自 BEGIN IMMEDIATE + busy_timeout=5000。
后续任务的 async 调用方用 asyncio.to_thread 包装这些同步方法即可。

不变量:
- items 表只 INSERT,永不改写(B12 结构性消亡):append_items 直接返回刚写入的
  (item_id, seq),调用方无需再查"最新一条"。
- 读路径对 kind 零校验(B1):未知 kind 原样读出。
- seq 在同一 IMMEDIATE 事务内 SELECT COALESCE(MAX(seq),0) 分配,
  UNIQUE(thread_id, seq) 是最后防线。
- WAL + synchronous=FULL;schema_version 记入 store_metadata。
"""

from __future__ import annotations

import json
import os
import queue
import sqlite3
import stat
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future
from contextlib import closing, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar, cast

from praxis.atomic_fs import rename_noreplace
from praxis.protocol.agents import CHILD_ASSEMBLY_KEY, ROOT_WORKSPACE_KEY
from praxis.protocol.items import Item, ItemKind
from praxis.protocol.json import JsonValue, freeze_json, thaw_json
from praxis.protocol.tools import BoundCall
from praxis.store.budget import BUDGET_INPUT_KINDS, BUDGET_INPUT_KINDS_SQL
from praxis.store.budget_projection import advance_budget_tx
from praxis.store.tool_records import DETAIL_SQL, RESULT_NAME_SQL, record_payload
from praxis.store.tool_state import (
    TOOL_STATE_KINDS,
    ToolState,
    apply_tool_fact,
    initialize_tool_state,
    read_tool_pending_requests_tx,
    read_tool_state_tx,
)

T = TypeVar("T")

SCHEMA_VERSION = "1"

# The admission query uses the same expressions as these indexes. NULL means
# a legacy missing binding and an empty string means a malformed binding.
TURN_WORKSPACE_SQL = f"""CASE
  WHEN NOT json_valid(binding) THEN ''
  WHEN json_type(binding, '$.{ROOT_WORKSPACE_KEY}') IS NULL THEN NULL
  WHEN json_type(binding, '$.{ROOT_WORKSPACE_KEY}') = 'text'
    THEN json_extract(binding, '$.{ROOT_WORKSPACE_KEY}')
  ELSE '' END"""
CHILD_TURN_SQL = f"""CASE WHEN json_valid(binding) THEN (
  json_type(binding, '$.{CHILD_ASSEMBLY_KEY}') IS NOT NULL
  OR json_type(binding, '$.parent_turn_id') IS NOT NULL
  OR json_type(binding, '$.root_turn_id') IS NOT NULL) ELSE 0 END"""
CHILD_ALLOCATION_THREAD_SQL = "CASE WHEN json_valid(payload) THEN json_extract(payload, '$.child_thread_id') END"
CHILD_ALLOCATION_TURN_SQL = "CASE WHEN json_valid(payload) THEN json_extract(payload, '$.child_root_turn_id') END"
MODEL_BUDGET_CLAIM_SQL = "CASE WHEN json_valid(payload) THEN json_extract(payload, '$.claim_id') END"

_SCHEMA_SQL = f"""
CREATE TABLE IF NOT EXISTS tool_runtime(item_id TEXT PRIMARY KEY, body TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS tool_runtime_claim ON tool_runtime(json_extract(body,'$.claim_id'))
  WHERE json_extract(body,'$.claim_id') IS NOT NULL;
CREATE TABLE IF NOT EXISTS tool_snapshots(version TEXT PRIMARY KEY, body TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS threads(thread_id TEXT PRIMARY KEY, created_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS turns(turn_id TEXT PRIMARY KEY, thread_id TEXT NOT NULL,
  status TEXT NOT NULL, created_at REAL NOT NULL, updated_at REAL NOT NULL, binding TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS items(item_id TEXT PRIMARY KEY, thread_id TEXT NOT NULL,
  turn_id TEXT, seq INTEGER NOT NULL, kind TEXT NOT NULL, payload TEXT NOT NULL,
  created_at REAL NOT NULL, UNIQUE(thread_id, seq));
CREATE TABLE IF NOT EXISTS compacted_receipts(
  thread_id TEXT NOT NULL, source_seq INTEGER NOT NULL, summary_seq INTEGER NOT NULL,
  PRIMARY KEY(thread_id, source_seq));
CREATE INDEX IF NOT EXISTS items_turn ON items(turn_id, seq);
CREATE INDEX IF NOT EXISTS items_turn_kind ON items(turn_id, kind, seq);
CREATE INDEX IF NOT EXISTS items_thread_kind ON items(thread_id, kind, seq);
CREATE INDEX IF NOT EXISTS turns_thread_status ON turns(thread_id, status);
CREATE INDEX IF NOT EXISTS turns_running_order ON turns(created_at, turn_id) WHERE status = 'running';
CREATE INDEX IF NOT EXISTS turns_thread_workspace ON turns(thread_id, {TURN_WORKSPACE_SQL});
CREATE INDEX IF NOT EXISTS turns_child_thread ON turns(thread_id) WHERE {CHILD_TURN_SQL};
CREATE INDEX IF NOT EXISTS items_child_thread ON items(kind, {CHILD_ALLOCATION_THREAD_SQL});
CREATE INDEX IF NOT EXISTS items_child_turn ON items(kind, {CHILD_ALLOCATION_TURN_SQL});
CREATE INDEX IF NOT EXISTS items_model_budget_claim ON items(turn_id, {MODEL_BUDGET_CLAIM_SQL}, seq)
  WHERE {MODEL_BUDGET_CLAIM_SQL} IS NOT NULL;
CREATE TABLE IF NOT EXISTS store_metadata(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS host_jobs(
  job_id INTEGER PRIMARY KEY, request_key TEXT NOT NULL UNIQUE,
  operation TEXT NOT NULL CHECK(operation IN ('start', 'resume')),
  thread_id TEXT NOT NULL, workspace TEXT NOT NULL, turn_id TEXT,
  payload TEXT NOT NULL, payload_hash TEXT NOT NULL,
  state TEXT NOT NULL CHECK(state IN ('queued', 'accepted', 'finished', 'rejected')),
  rejection TEXT);
CREATE INDEX IF NOT EXISTS host_jobs_state_order ON host_jobs(state, job_id);
CREATE TABLE IF NOT EXISTS host_job_locations(
  job_id INTEGER PRIMARY KEY REFERENCES host_jobs(job_id),
  workspace_identity TEXT NOT NULL, database_identity TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS host_jobs_executed_turn
  ON host_jobs(turn_id) WHERE state IN ('accepted', 'finished');
CREATE INDEX IF NOT EXISTS host_paused_turn_order ON turns(turn_id) WHERE status = 'paused';
CREATE INDEX IF NOT EXISTS host_jobs_thread_queue
  ON host_jobs(thread_id, job_id) WHERE state = 'queued';
CREATE INDEX IF NOT EXISTS host_jobs_thread_resume
  ON host_jobs(thread_id, job_id) WHERE state = 'queued' AND operation = 'resume';
CREATE TABLE IF NOT EXISTS channel_sources(
  source_id TEXT PRIMARY KEY, workspace TEXT NOT NULL, revision INTEGER NOT NULL,
  config TEXT NOT NULL, enabled INTEGER NOT NULL);
CREATE INDEX IF NOT EXISTS channel_sources_workspace ON channel_sources(workspace, source_id);
CREATE TABLE IF NOT EXISTS channel_inputs(
  input_id TEXT PRIMARY KEY, source_id TEXT NOT NULL, provider TEXT NOT NULL,
  revision INTEGER NOT NULL, digest TEXT NOT NULL, native_id TEXT NOT NULL,
  principal TEXT NOT NULL, destination TEXT NOT NULL, thread_id TEXT NOT NULL,
  operation TEXT NOT NULL, job_id INTEGER UNIQUE, turn_id TEXT,
  UNIQUE(source_id, provider, digest));
CREATE UNIQUE INDEX IF NOT EXISTS channel_inputs_native
  ON channel_inputs(source_id, provider, native_id) WHERE native_id <> '';
CREATE TABLE IF NOT EXISTS channel_delivery_ids(
  source_id TEXT NOT NULL, provider TEXT NOT NULL, delivery_id TEXT NOT NULL,
  body_hash TEXT NOT NULL, input_id TEXT NOT NULL,
  PRIMARY KEY(source_id, provider, delivery_id));
CREATE TABLE IF NOT EXISTS channel_notification_cursors(
  source_id TEXT NOT NULL, destination TEXT NOT NULL, workspace TEXT NOT NULL,
  revision INTEGER NOT NULL, thread_id TEXT NOT NULL, seq INTEGER NOT NULL,
  PRIMARY KEY(source_id, destination));
CREATE INDEX IF NOT EXISTS channel_notification_workspace
  ON channel_notification_cursors(workspace, seq, source_id, destination);
CREATE TABLE IF NOT EXISTS channel_outbox(
  operation_id TEXT PRIMARY KEY, workspace TEXT NOT NULL, source_id TEXT NOT NULL,
  revision INTEGER NOT NULL, provider TEXT NOT NULL, actor TEXT, principal TEXT NOT NULL,
  destination TEXT NOT NULL, thread_id TEXT NOT NULL, turn_id TEXT NOT NULL,
  source_item_id TEXT NOT NULL, kind TEXT NOT NULL, text TEXT NOT NULL,
  state TEXT NOT NULL CHECK(state IN ('queued', 'sending', 'uncertain', 'sent', 'failed', 'revoked')),
  send_attempts INTEGER NOT NULL DEFAULT 0, reconcile_attempts INTEGER NOT NULL DEFAULT 0,
  created_at REAL NOT NULL, expires_at REAL NOT NULL, due_at REAL,
  claim_token TEXT, claim_until REAL, remote_id TEXT, reason TEXT);
CREATE INDEX IF NOT EXISTS channel_outbox_due ON channel_outbox(workspace, state, due_at, operation_id);
CREATE INDEX IF NOT EXISTS channel_outbox_workspace ON channel_outbox(workspace, created_at, operation_id);
CREATE TABLE IF NOT EXISTS channel_publication_intents(
  operation_id TEXT PRIMARY KEY, workspace TEXT NOT NULL, intent TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS channel_publication_workspace ON channel_publication_intents(workspace, operation_id);
CREATE TABLE IF NOT EXISTS channel_ci_heads(
  workspace TEXT NOT NULL, source_id TEXT NOT NULL, destination TEXT NOT NULL, revision INTEGER NOT NULL,
  head_sha TEXT NOT NULL, generation INTEGER NOT NULL, uncertain INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY(workspace, source_id, destination, revision));
CREATE TABLE IF NOT EXISTS channel_ci_watches(
  watch_id TEXT PRIMARY KEY, workspace TEXT NOT NULL, source_id TEXT NOT NULL, revision INTEGER NOT NULL,
  destination TEXT NOT NULL, thread_id TEXT NOT NULL, repository TEXT NOT NULL, request TEXT NOT NULL,
  head_sha TEXT NOT NULL, results TEXT NOT NULL, expires_at REAL NOT NULL, due_at REAL,
  polls INTEGER NOT NULL DEFAULT 0, version INTEGER NOT NULL DEFAULT 0);
CREATE INDEX IF NOT EXISTS channel_ci_due ON channel_ci_watches(workspace, due_at, watch_id);
CREATE INDEX IF NOT EXISTS channel_ci_destination ON channel_ci_watches(source_id, destination, revision, expires_at);
"""

APPROVAL_REQUEST_SEQ_SQL = "CASE WHEN json_valid(payload) THEN json_extract(payload, '$.request_seq') END"
APPROVAL_REQUEST_FACTS_SQL = "kind IN ('approval_decision', 'approval_consumed', 'approval_review')"

APPROVAL_STATE_SQL = f"""
CREATE INDEX IF NOT EXISTS items_approval_request ON items(turn_id, kind, {APPROVAL_REQUEST_SEQ_SQL}, seq)
  WHERE {APPROVAL_REQUEST_FACTS_SQL};
CREATE INDEX IF NOT EXISTS items_steering_scope ON items(thread_id, turn_id, seq) WHERE kind = 'steering';
"""

_SCHEMA_SQL += f"""
CREATE TABLE IF NOT EXISTS tool_windows(
  turn_id TEXT NOT NULL, call_id TEXT NOT NULL, window_seq INTEGER NOT NULL,
  tool_name TEXT NOT NULL, dispatch_item_id TEXT, result_seq INTEGER,
  PRIMARY KEY(turn_id, call_id, window_seq)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS tool_open_windows ON tool_windows(turn_id, call_id, window_seq)
  WHERE result_seq IS NULL;
CREATE TABLE IF NOT EXISTS tool_cancellations(
  turn_id TEXT PRIMARY KEY, seq INTEGER NOT NULL
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS tool_approval_bindings(
  turn_id TEXT NOT NULL, call_id TEXT NOT NULL, window_seq INTEGER NOT NULL,
  decision_seq INTEGER, stale INTEGER NOT NULL,
  PRIMARY KEY(turn_id, call_id, window_seq)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS tool_pending_requests(
  turn_id TEXT NOT NULL, request_seq INTEGER NOT NULL, call_id TEXT NOT NULL,
  window_seq INTEGER NOT NULL, args_digest TEXT NOT NULL, policy_revision TEXT NOT NULL,
  PRIMARY KEY(turn_id, request_seq)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS tool_pending_request_identity
  ON tool_pending_requests(turn_id, call_id, window_seq, args_digest, policy_revision, request_seq);
CREATE TABLE IF NOT EXISTS tool_skill_activations(
  turn_id TEXT NOT NULL, skill_id TEXT NOT NULL, fingerprint TEXT,
  PRIMARY KEY(turn_id, skill_id)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS tool_hooks(
  turn_id TEXT NOT NULL, invocation_id TEXT NOT NULL, status TEXT, feedback TEXT NOT NULL,
  PRIMARY KEY(turn_id, invocation_id)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS tool_preimages(
  turn_id TEXT NOT NULL, path TEXT NOT NULL, sha256 TEXT NOT NULL, mode INTEGER NOT NULL,
  PRIMARY KEY(turn_id, path)
) WITHOUT ROWID;

CREATE INDEX IF NOT EXISTS items_budget_projection ON items(thread_id, turn_id, seq)
  WHERE kind IN ({BUDGET_INPUT_KINDS_SQL});
CREATE TABLE IF NOT EXISTS budget_projection_turns(
  thread_id TEXT NOT NULL, turn_id TEXT NOT NULL, seq INTEGER NOT NULL, state TEXT NOT NULL,
  PRIMARY KEY(thread_id, turn_id)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS budget_projection_entries(
  thread_id TEXT NOT NULL, turn_id TEXT NOT NULL, kind TEXT NOT NULL, key TEXT NOT NULL,
  window_seq INTEGER NOT NULL, state TEXT NOT NULL,
  PRIMARY KEY(thread_id, turn_id, kind, key, window_seq)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS budget_projection_unclaimed_usage(
  thread_id TEXT NOT NULL, turn_id TEXT NOT NULL, seq INTEGER NOT NULL, claim_id TEXT, usage TEXT NOT NULL,
  PRIMARY KEY(thread_id, turn_id, seq)) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS budget_unclaimed_by_claim
  ON budget_projection_unclaimed_usage(thread_id, turn_id, claim_id) WHERE claim_id IS NOT NULL;
""" + APPROVAL_STATE_SQL

ITEM_COLUMNS = (
    f"item_id, thread_id, turn_id, seq, kind, payload, created_at, {RESULT_NAME_SQL} AS declared_name, {DETAIL_SQL}"
)

_Work = tuple[Callable[[sqlite3.Connection], Any], Future[Any]]


@dataclass(frozen=True, slots=True)
class ItemEntry:
    """写入端最小单元:kind 为开放集合,payload 必须是 JSON 兼容映射。"""

    kind: str
    payload: Mapping[str, JsonValue]


@dataclass(frozen=True, slots=True)
class AppendedItem:
    """刚写入行的身份——返回即所写,不存在"事后查最新"的歧义。"""

    item_id: str
    seq: int


def item_from_row(row: sqlite3.Row) -> Item:
    raw = json.loads(row["payload"])
    kind = row["kind"]
    if isinstance(raw, dict):
        if "runtime" in row.keys() and row["runtime"]:
            raw = {**json.loads(row["runtime"]), **raw}
        if "declared_name" in row.keys() and row["declared_name"]:
            raw["name"] = row["declared_name"]
        if "cache_reported" in raw and isinstance(raw.get("usage"), dict):
            raw["usage"]["cache_reported"] = raw.pop("cache_reported")
    payload = freeze_json(raw, path="$")
    return Item(
        item_id=row["item_id"],
        thread_id=row["thread_id"],
        turn_id=row["turn_id"],
        seq=row["seq"],
        kind=kind,
        payload=cast("Mapping[str, JsonValue]", payload),
        created_at=row["created_at"],
    )


def tool_state_tx(conn: sqlite3.Connection, turn_id: str, thread_id: str, call: BoundCall) -> ToolState:
    return read_tool_state_tx(conn, turn_id, thread_id, call, item_from_row)


def tool_pending_requests_tx(
    conn: sqlite3.Connection,
    turn_id: str,
    thread_id: str,
    call: BoundCall,
    digest: str,
    revision: str,
) -> tuple[Item, ...]:
    return read_tool_pending_requests_tx(conn, turn_id, thread_id, call, digest, revision, item_from_row)


def change_token_tx(conn: sqlite3.Connection) -> tuple[int, int]:
    """Detect changes from other connections and writes on this connection."""
    return int(conn.execute("PRAGMA data_version").fetchone()[0]), conn.total_changes


def read_turn_items_tx(conn: sqlite3.Connection, turn_id: str) -> list[Item]:
    rows = conn.execute(f"SELECT {ITEM_COLUMNS} FROM items WHERE turn_id = ? ORDER BY seq", (turn_id,))
    return [item_from_row(row) for row in rows]


def read_thread_items_tx(
    conn: sqlite3.Connection,
    thread_id: str,
    *,
    after_seq: int = 0,
    limit: int | None = None,
    kinds: Sequence[ItemKind] = (),
    before_seq: int | None = None,
    turn_id: str | None = None,
    newest_first: bool = False,
    public_results_only: bool = False,
) -> list[Item]:
    sql = f"SELECT {ITEM_COLUMNS} FROM items WHERE thread_id = ? AND seq > ?"
    params: list[Any] = [thread_id, after_seq]
    if before_seq is not None:
        sql += " AND seq < ?"
        params.append(before_seq)
    if turn_id is not None:
        sql += " AND turn_id = ?"
        params.append(turn_id)
    if kinds:
        sql += " AND kind IN (" + ", ".join("?" for _ in kinds) + ")"
        params.extend(kinds)
    if public_results_only:
        # A page can start between a program request and its receipt. Resolve
        # ownership before pagination so no child receipt crosses that boundary.
        sql += """ AND (kind <> 'tool_result' OR EXISTS (
            SELECT 1 FROM items d WHERE d.thread_id = items.thread_id
              AND d.turn_id = items.turn_id AND d.seq = items.payload ->> '$.declaration_seq'
              AND d.kind IN ('model_response', 'operator_request')))"""
    sql += " ORDER BY seq DESC" if newest_first else " ORDER BY seq"
    if limit is not None:
        sql += " LIMIT ?"
        params.append(limit)
    return [item_from_row(row) for row in conn.execute(sql, params)]


def receipt_archives_tx(conn: sqlite3.Connection, thread_id: str, seq: int | None) -> list[Item]:
    """Use the atomic receipt index when available. Older archives have no index."""
    if seq is not None and 0 < seq < 2**63:
        row = conn.execute(
            "SELECT summary_seq FROM compacted_receipts WHERE thread_id=? AND source_seq=?", (thread_id, seq),
        ).fetchone()
        if row:
            return read_items_at_sequences_tx(conn, thread_id, [row[0]])
    return read_thread_items_tx(conn, thread_id, kinds=(ItemKind.SUMMARY,), newest_first=True)


def read_receipt_turn_tx(conn: sqlite3.Connection, thread_id: str, item_id: str) -> list[Item]:
    """Load the receipt's declaration and dispatch history, scoped to its owning Turn."""
    row = conn.execute(
        "SELECT turn_id FROM items WHERE item_id = ? AND thread_id = ? AND kind = 'tool_result'",
        (item_id, thread_id),
    ).fetchone()
    return read_turn_items_tx(conn, row[0]) if row and row[0] is not None else []


def read_items_at_sequences_tx(conn: sqlite3.Connection, thread_id: str, sequences: Sequence[int]) -> list[Item]:
    """Read named originals without scanning the intervening archive."""
    items: list[Item] = []
    for start in range(0, len(sequences), 500):
        batch = sequences[start:start + 500]
        placeholders = ",".join("?" for _ in batch)
        rows = conn.execute(
            f"SELECT {ITEM_COLUMNS} FROM items WHERE thread_id = ? AND seq IN ({placeholders})",
            (thread_id, *batch),
        )
        items.extend(item_from_row(row) for row in rows)
    return sorted(items, key=lambda item: item.seq)


def turn_has_item_tx(conn: sqlite3.Connection, turn_id: str, kind: ItemKind) -> bool:
    row = conn.execute("SELECT 1 FROM items WHERE turn_id = ? AND kind = ? LIMIT 1", (turn_id, kind)).fetchone()
    return row is not None


def latest_turn_plan_item_tx(conn: sqlite3.Connection, turn_id: str) -> Item | None:
    row = conn.execute(
        f"SELECT {ITEM_COLUMNS} FROM items WHERE turn_id = ? AND kind = 'tool_result' AND json_valid(payload) "
        "AND declared_name = 'update_plan' AND json_extract(payload, '$.status') = 'ok' "
        "ORDER BY seq DESC LIMIT 1",
        (turn_id,),
    ).fetchone()
    return item_from_row(row) if row is not None else None


def turn_tail_seq_tx(conn: sqlite3.Connection, turn_id: str) -> int:
    row = conn.execute("SELECT COALESCE(MAX(seq), 0) FROM items WHERE turn_id = ?", (turn_id,)).fetchone()
    return int(row[0])


def thread_tail_seq_tx(conn: sqlite3.Connection, thread_id: str) -> int:
    row = conn.execute("SELECT COALESCE(MAX(seq), 0) FROM items WHERE thread_id = ?", (thread_id,)).fetchone()
    return int(row[0])


def last_control_seq_tx(conn: sqlite3.Connection, turn_id: str, kind: ItemKind) -> int:
    row = conn.execute(
        "SELECT COALESCE(MAX(seq), 0) FROM items WHERE turn_id = ? AND kind = ?", (turn_id, kind),
    ).fetchone()
    return int(row[0])


def read_model_settlement_tx(
    conn: sqlite3.Connection, turn_id: str, claim_id: str,
) -> list[AppendedItem]:
    rows = conn.execute(
        "SELECT item_id, seq, kind FROM items WHERE turn_id = ? AND kind IN (?, ?, ?)"
        f" AND {MODEL_BUDGET_CLAIM_SQL} = ?"
        " UNION ALL SELECT i.item_id, i.seq, i.kind FROM tool_runtime r JOIN items i ON i.item_id=r.item_id"
        " WHERE json_extract(r.body,'$.claim_id')=? AND i.turn_id=? AND i.kind=? ORDER BY seq",
        (
            turn_id,
            ItemKind.SUMMARY,
            ItemKind.COMPACTION_BOUNDARY,
            ItemKind.MODEL_BUDGET_SETTLED,
            claim_id,
            claim_id,
            turn_id,
            ItemKind.MODEL_RESPONSE,
        ),
    ).fetchall()
    if not any(row["kind"] == ItemKind.MODEL_BUDGET_SETTLED for row in rows):
        return []
    return [AppendedItem(item_id=str(row["item_id"]), seq=int(row["seq"])) for row in rows]


def read_child_allocations_tx(conn: sqlite3.Connection, turn_id: str, thread_id: str) -> list[Item]:
    rows = conn.execute(
        f"SELECT {ITEM_COLUMNS} FROM items WHERE kind = ? AND {CHILD_ALLOCATION_THREAD_SQL} = ?"
        f" UNION SELECT {ITEM_COLUMNS} FROM items WHERE kind = ? AND {CHILD_ALLOCATION_TURN_SQL} = ?",
        (ItemKind.CHILD_ALLOCATION, thread_id, ItemKind.CHILD_ALLOCATION, turn_id),
    )
    return [item_from_row(row) for row in rows]


def read_thread_allocations_tx(conn: sqlite3.Connection, thread_id: str) -> list[Item]:
    rows = conn.execute(
        f"SELECT {ITEM_COLUMNS} FROM items WHERE thread_id = ? AND kind = ? ORDER BY seq",
        (thread_id, ItemKind.CHILD_ALLOCATION),
    )
    return [item_from_row(row) for row in rows]


def ensure_thread_tx(conn: sqlite3.Connection, thread_id: str) -> None:
    conn.execute("INSERT OR IGNORE INTO threads(thread_id, created_at) VALUES (?, ?)", (thread_id, time.time()))


def append_items_tx(
    conn: sqlite3.Connection,
    thread_id: str,
    turn_id: str | None,
    entries: Sequence[ItemEntry],
) -> list[AppendedItem]:
    """在**调用方已开启的事务内**追加一批 item 并返回其身份。

    seq 分配:先 SELECT COALESCE(MAX(seq),0) 取基准,再逐条 INSERT base+i。
    并发安全完全依赖外层 BEGIN IMMEDIATE 把写事务串到同一临界区;
    UNIQUE(thread_id, seq) 兜底任何逻辑外冲突(触发即整批回滚)。
    公开此函数是让 store.turns 的 write_status 能在同一事务内追加
    turn_status item——跨模块只走公开接口(CI 硬规则)。
    """
    row = conn.execute(
        "SELECT COALESCE(MAX(seq), 0) FROM items WHERE thread_id = ?", (thread_id,)
    ).fetchone()
    base = int(row[0])
    now = time.time()
    out: list[AppendedItem] = []
    budget_facts: list[Item] = []
    for i, entry in enumerate(entries, start=1):
        item_id = uuid.uuid4().hex
        raw = cast("dict[str, Any]", thaw_json(entry.payload))
        kind = entry.kind
        raw = record_payload(conn, item_id, kind, raw)
        payload_text = json.dumps(raw, sort_keys=True)
        conn.execute(
            "INSERT INTO items VALUES (?,?,?,?,?,?,?)",
            (item_id, thread_id, turn_id, base + i, kind, payload_text, now),
        )
        if entry.kind == ItemKind.SUMMARY:
            receipts = entry.payload.get("receipt_seqs")
            if isinstance(receipts, (tuple, list)):
                conn.executemany(
                    "INSERT OR IGNORE INTO compacted_receipts VALUES(?, ?, ?)",
                    ((thread_id, seq, base + i) for seq in receipts if type(seq) is int and 0 < seq <= base),
                )
        project_tool = turn_id is not None and entry.kind in TOOL_STATE_KINDS
        project_budget = turn_id is not None and entry.kind in BUDGET_INPUT_KINDS
        if project_tool or project_budget:
            fact = Item(
                item_id=item_id, thread_id=thread_id, turn_id=turn_id, seq=base + i,
                kind=entry.kind, payload=cast("Mapping[str, JsonValue]", freeze_json(entry.payload, path="$")),
                created_at=now,
            )
            if project_tool:
                apply_tool_fact(conn, fact)
            if project_budget:
                budget_facts.append(fact)
        out.append(AppendedItem(item_id=item_id, seq=base + i))
    if turn_id is not None and budget_facts:
        advance_budget_tx(conn, thread_id, turn_id, budget_facts)
    return out


def read_committed_command_result(
    db_path: Path, db_identity: tuple[int, int], dispatch_item_id: str,
) -> Mapping[str, JsonValue] | None:
    """Return only the bash result committed for this dispatch in its original database."""
    try:
        before = db_path.stat(follow_symlinks=False)
        if (before.st_dev, before.st_ino) != db_identity:
            return None
        with closing(sqlite3.connect(f"{db_path.as_uri()}?mode=ro", uri=True, timeout=0.2)) as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                """
                SELECT result.*, 'bash' AS declared_name FROM items AS dispatch
                JOIN items AS result
                  ON result.thread_id = dispatch.thread_id
                  AND result.turn_id = dispatch.turn_id
                  AND result.seq > dispatch.seq
                  AND result.kind = 'tool_result'
                WHERE dispatch.item_id = ? AND dispatch.kind = 'tool_dispatch'
                  AND dispatch.payload ->> '$.name' = 'bash'
                  AND result.payload ->> '$.dispatch_id' = dispatch.item_id
                  AND result.payload ->> '$.call_id' = dispatch.payload ->> '$.call_id'
                  AND result.payload ->> '$.declaration_seq' IS dispatch.payload ->> '$.declaration_seq'
                ORDER BY result.seq DESC LIMIT 1
                """,
                (dispatch_item_id,),
            ).fetchone()
        after = db_path.stat(follow_symlinks=False)
        if row is not None and (after.st_dev, after.st_ino) == db_identity:
            return item_from_row(row).payload
    except (OSError, ValueError, sqlite3.Error):
        pass
    return None


def _create_private_database(path: Path) -> bool:
    """Publish the empty inode only after its creation descriptor has closed."""
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        temporary = f".praxis-db-{uuid.uuid4().hex}"
        descriptor = os.open(temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600, dir_fd=directory)
        try:
            try:
                os.fchmod(descriptor, 0o600)
            finally:
                os.close(descriptor)
            try:
                rename_noreplace(directory, temporary, directory, path.name)
            except FileExistsError:
                return False
            return True
        finally:
            with suppress(FileNotFoundError):
                os.unlink(temporary, dir_fd=directory)
    finally:
        os.close(directory)


def _private_database_file(path: Path, *, create: bool = False) -> None:
    # Closing a separately opened descriptor for an existing SQLite inode can
    # release locks already held on that inode by this process.
    try:
        info = path.lstat()
    except FileNotFoundError:
        if not create:
            return
        if _create_private_database(path):
            return
        info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_nlink != 1:
        raise PermissionError(f"unsafe Praxis database file: {path}")
    if stat.S_IMODE(info.st_mode) == 0o600:
        return
    try:
        os.chmod(path, 0o600, follow_symlinks=False)
    except FileNotFoundError:
        if create:
            raise


def _enable_wal(conn: sqlite3.Connection) -> None:
    """Retry a competing journal-mode transition while both connections open."""
    deadline = time.monotonic() + 5
    while True:
        try:
            row = conn.execute("PRAGMA journal_mode=WAL").fetchone()
        except sqlite3.OperationalError as exc:
            code = getattr(exc, "sqlite_errorcode", 0) & 0xFF
            if code not in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED) or time.monotonic() >= deadline:
                raise
            time.sleep(0.025)
        else:
            if row is None or str(row[0]).lower() != "wal":
                raise sqlite3.OperationalError("Praxis session database could not enable WAL")
            return


class Store:
    """append-only 事件日志的持久化门面;单写者线程持有唯一连接。"""

    def __init__(self, db_path: Path, *, read_only: bool = False) -> None:
        self._db_path = Path(db_path)
        self._read_only = read_only
        self._queue: queue.Queue[_Work | None] = queue.Queue()
        self._lock = threading.Lock()
        self._closed = False
        ready: Future[None] = Future()
        self._writer = threading.Thread(
            target=self._writer_loop, args=(ready,), name="praxis-store-writer", daemon=True
        )
        self._writer.start()
        ready.result()  # 打开连接/初始化 schema 的失败在此同步抛出

    @property
    def db_path(self) -> Path:
        """本 Store 的库文件路径(只读)。

        阶段4 T5:子 Session 必须与父**同库**(§5.13 同库独立 thread)——
        子工作区是独立目录时,composition 仍把 Store 指向父库文件,经本属性
        取路径,不读私有字段。
        """
        return self._db_path

    # -- 写者线程 --------------------------------------------------------------

    def _open(self) -> sqlite3.Connection:
        if self._read_only:
            conn = sqlite3.connect(f"{self._db_path.resolve().as_uri()}?mode=ro", uri=True, isolation_level=None)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA busy_timeout=5000")
            return conn
        _private_database_file(self._db_path, create=True)
        for suffix in ("-wal", "-shm", "-journal"):
            _private_database_file(self._db_path.with_name(self._db_path.name + suffix))
        conn = sqlite3.connect(self._db_path, isolation_level=None)
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA busy_timeout=5000")
            _enable_wal(conn)
            conn.execute("PRAGMA synchronous=FULL")
            conn.executescript(_SCHEMA_SQL)
            initialize_tool_state(conn, item_from_row)
            conn.execute(
                "INSERT OR IGNORE INTO store_metadata(key, value) VALUES ('schema_version', ?)",
                (SCHEMA_VERSION,),
            )
            return conn
        except BaseException:
            conn.close()
            raise

    def _writer_loop(self, ready: Future[None]) -> None:
        try:
            conn = self._open()
        except BaseException as exc:  # noqa: BLE001 — 必须把失败经 Future 传回构造方
            ready.set_exception(exc)
            return
        ready.set_result(None)
        try:
            while True:
                work = self._queue.get()
                if work is None:  # close() 哨兵
                    break
                fn, future = work
                if not future.set_running_or_notify_cancel():
                    continue
                try:
                    future.set_result(fn(conn))
                except BaseException as exc:  # noqa: BLE001 — 每个 Future 必须有归宿
                    future.set_exception(exc)
        finally:
            conn.close()

    def _submit(self, fn: Callable[[sqlite3.Connection], T]) -> T:
        future: Future[T] = Future()
        with self._lock:
            if self._closed:
                raise RuntimeError(f"store closed: {self._db_path}")
            self._queue.put((fn, future))
        return future.result()

    # -- 事务入口与写入 ----------------------------------------------------------

    def transact(self, fn: Callable[[sqlite3.Connection], T]) -> T:
        """Run a snapshot read or an immediate write transaction on the Store connection."""

        return self._transaction(fn, immediate=not self._read_only)

    def snapshot(self, fn: Callable[[sqlite3.Connection], T]) -> T:
        """Read a consistent snapshot without requesting the database's reserved write lock."""
        return self._transaction(fn, immediate=False)

    def _transaction(self, fn: Callable[[sqlite3.Connection], T], *, immediate: bool) -> T:
        def _run(conn: sqlite3.Connection) -> T:
            conn.execute("BEGIN IMMEDIATE" if immediate else "BEGIN")
            try:
                result = fn(conn)
                conn.execute("COMMIT")
            except BaseException:
                # COMMIT 抛错时事务可能仍处于活动态(如 SQLITE_BUSY);若不回滚,
                # 该连接后续每次 BEGIN 都会报 "within a transaction",整个 Store 报废。
                # ROLLBACK 自身失败不能掩盖原始异常——吞掉它,继续重抛原始错误。
                try:
                    conn.execute("ROLLBACK")
                except BaseException:
                    pass
                raise
            return result

        return self._submit(_run)

    def append_items(
        self,
        thread_id: str,
        turn_id: str | None,
        entries: Sequence[ItemEntry],
    ) -> list[AppendedItem]:
        """一批原子追加,返回刚写入的 (item_id, seq)(B12:返回即所写)。"""
        return self.transact(lambda conn: append_items_tx(conn, thread_id, turn_id, entries))

    # -- 读取(对 kind 零校验,B1)-------------------------------------------------

    def read_items(self, thread_id: str, *, after_seq: int = 0, limit: int | None = None) -> list[Item]:
        return self._submit(lambda conn: read_thread_items_tx(conn, thread_id, after_seq=after_seq, limit=limit))

    def read_turn_items(self, turn_id: str) -> list[Item]:
        return self._submit(lambda conn: read_turn_items_tx(conn, turn_id))

    def data_version(self) -> int:
        """Observe commits from other connections on this Store's SQLite connection."""
        return self._submit(lambda conn: int(conn.execute("PRAGMA data_version").fetchone()[0]))

    def read_child_allocations(self, turn_id: str, thread_id: str) -> list[Item]:
        """Read allocations claiming either part of a child identity, including conflicts."""
        return self._submit(lambda conn: read_child_allocations_tx(conn, turn_id, thread_id))

    # -- threads ----------------------------------------------------------------

    def create_thread(self) -> str:
        thread_id = uuid.uuid4().hex

        def _insert(conn: sqlite3.Connection) -> str:
            conn.execute("INSERT INTO threads(thread_id, created_at) VALUES (?, ?)", (thread_id, time.time()))
            return thread_id

        return self.transact(_insert)

    def ensure_thread(self, thread_id: str) -> None:
        self.transact(lambda conn: ensure_thread_tx(conn, thread_id))

    def list_threads(self) -> list[str]:
        def _read(conn: sqlite3.Connection) -> list[str]:
            rows = conn.execute("SELECT thread_id FROM threads ORDER BY created_at, thread_id")
            return [str(row["thread_id"]) for row in rows]

        return self._submit(_read)

    # -- 生命周期 ----------------------------------------------------------------

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._queue.put(None)
        self._writer.join()
