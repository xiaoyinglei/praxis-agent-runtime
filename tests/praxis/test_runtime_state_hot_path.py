"""Bound tool admission and family budget work independently of archived turn length."""

from __future__ import annotations

import asyncio
import json
import re
import sqlite3
import subprocess
import sys
from collections.abc import Iterator, Mapping, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter
from typing import Any

import pytest

from praxis.adapters.web.client import PublicHttpClient, WebFetchResponse
from praxis.adapters.web.limits import WebLimits
from praxis.adapters.web.tools import create_web_fetch_tools
from praxis.core import budget
from praxis.core.budget import WEB_REQUEST_BUDGET_EXCEEDED, BudgetTracker
from praxis.core.events import EventBus
from praxis.core.pipeline import ExecCtx, execute, execute_batch
from praxis.protocol.budget import Limits, allocation_payload, cancel_request_payload
from praxis.protocol.items import Item, ItemKind
from praxis.protocol.json import JsonValue, thaw_json
from praxis.protocol.permission import PermissionContext
from praxis.protocol.policy import NetworkPolicy, PermissionPolicy, ToolRule
from praxis.protocol.tools import InterruptBehavior, ResultStatus, Tool, ToolCall, ToolResult
from praxis.store.log import ItemEntry, Store
from praxis.store.turns import create_turn
from praxis.tools.builtins.filesystem import create_read_tool, create_write_tool

_HISTORY_SIZES = (200, 2_000, 20_000)
_TURN = "turn"
_THREAD = "thread"
_TEXT = "durable fixture content"
_READ_ARGS = {"path": "fixture.txt"}
_WEB_ARGS = {"url": "https://example.test/fixture.txt"}
_ITEM_SELECT = re.compile(r"\b(?:FROM|JOIN)\s+(?:main\.)?[\"`]?items\b", re.IGNORECASE)
_FULL_READ = re.compile(
    r"\bFROM items WHERE (?:turn_id = '[^']*'|thread_id = '[^']*' AND seq > 0) ORDER BY seq$",
    re.IGNORECASE,
)
_ARCHIVE_REPLAY = re.compile(r"\bFROM items WHERE turn_id IS NOT NULL.*\bORDER BY thread_id, seq$", re.IGNORECASE)


@dataclass
class _Work:
    calls: int
    item_query_rows: int = 0
    full_reads: int = 0
    archive_replays: int = 0
    full_budget_folds: int = 0
    sqlite_ticks: int = 0
    elapsed_ms: float = 0.0

    def assert_bounded(self, scenario: str, history_rows: int) -> None:
        # A progress callback per 100 SQLite VM instructions catches a scan even
        # when the SELECT reduces all matching rows to one aggregate result.
        print(
            f"{scenario} history={history_rows} calls={self.calls} "
            f"ms={self.elapsed_ms:.2f} full_reads={self.full_reads} "
            f"item_query_rows={self.item_query_rows} "
            f"archive_replays={self.archive_replays} full_budget_folds={self.full_budget_folds} "
            f"sqlite_ticks={self.sqlite_ticks}"
        )
        assert self.full_reads == self.archive_replays == self.full_budget_folds == 0
        assert self.item_query_rows <= 40 * self.calls
        assert self.sqlite_ticks <= 120 * self.calls


@contextmanager
def _measure(store: Store, calls: int, monkeypatch: pytest.MonkeyPatch) -> Iterator[_Work]:
    """Observe real returned SQLite rows, including reads outside Store read helpers."""
    work = _Work(calls)
    read_items = False
    fold = budget.fold_turn_facts

    def count_fold(items: Sequence[Item], **kwargs: Any) -> budget.UsageFacts:
        if len(items) >= _HISTORY_SIZES[0]:
            work.full_budget_folds += 1
        return fold(items, **kwargs)

    def trace(sql: str) -> None:
        nonlocal read_items
        read_items = sql.lstrip().upper().startswith(("SELECT", "WITH")) and bool(_ITEM_SELECT.search(sql))
        if read_items and _FULL_READ.search(sql):
            work.full_reads += 1
        if read_items and _ARCHIVE_REPLAY.search(sql):
            work.archive_replays += 1

    def row_factory(cursor: sqlite3.Cursor, row: tuple[Any, ...]) -> sqlite3.Row:
        if read_items:
            work.item_query_rows += 1
        return sqlite3.Row(cursor, row)

    def tick() -> int:
        work.sqlite_ticks += 1
        return 0

    def install(conn: sqlite3.Connection) -> None:
        conn.row_factory = row_factory
        conn.set_trace_callback(trace)
        conn.set_progress_handler(tick, 100)

    def uninstall(conn: sqlite3.Connection) -> None:
        conn.set_progress_handler(None, 0)
        conn.set_trace_callback(None)
        conn.row_factory = sqlite3.Row

    with monkeypatch.context() as patch:
        patch.setattr(budget, "fold_turn_facts", count_fold)
        store.snapshot(install)
        started = perf_counter()
        try:
            yield work
        finally:
            work.elapsed_ms = (perf_counter() - started) * 1_000
            store.snapshot(uninstall)


def _response(calls: Sequence[ToolCall]) -> ItemEntry:
    return ItemEntry(
        ItemKind.MODEL_RESPONSE,
        {
            "content": "",
            "tool_calls": tuple(
                {"call_id": call.tool_call_id, "name": call.tool_name, "arguments": call.arguments} for call in calls
            ),
            "usage": {"input_tokens": 4, "output_tokens": 1, "source": "provider"},
            "finish_reason": "tool_calls",
        },
    )


def _history_entries(rows: int) -> list[ItemEntry]:
    history: list[ItemEntry] = []
    for _ in range(rows // 4):
        window_seq = len(history) + 1
        # Providers may reuse the same call ID each round.
        historical = ToolCall(tool_call_id="call-0", tool_name="read", arguments=_READ_ARGS)
        history.extend(
            (
                _response((historical,)),
                ItemEntry(
                    ItemKind.TOOL_CALL,
                    {
                        "call_id": historical.tool_call_id,
                        "tool_name": historical.tool_name,
                        "arguments": _READ_ARGS,
                        "window_seq": window_seq,
                    },
                ),
                ItemEntry(
                    ItemKind.TOOL_RESULT,
                    {
                        "call_id": historical.tool_call_id,
                        "tool_name": historical.tool_name,
                        "window_seq": window_seq,
                        "status": "ok",
                        "content": ({"type": "text", "data": {"text": "archived result " * 12}},),
                    },
                ),
                ItemEntry(ItemKind.STEERING, {"content": "archived user instruction"}),
            )
        )
    assert len(history) == rows
    return history


def _seed_history(store: Store, thread: str, turn: str, rows: int) -> None:
    store.append_items(thread, turn, _history_entries(rows))


def _declare(
    store: Store, thread: str, turn: str, name: str, arguments: Mapping[str, JsonValue], count: int
) -> tuple[ToolCall, ...]:
    calls = tuple(ToolCall(tool_call_id=f"call-{index}", tool_name=name, arguments=arguments) for index in range(count))
    (window,) = store.append_items(thread, turn, [_response(calls)])
    return tuple(
        ToolCall(
            tool_call_id=call.tool_call_id, tool_name=call.tool_name, arguments=call.arguments, window_seq=window.seq
        )
        for call in calls
    )


def _ctx(
    store: Store,
    workspace: Path,
    tool: Tool,
    *,
    turn: str = _TURN,
    thread: str = _THREAD,
    tracker: BudgetTracker | None = None,
) -> ExecCtx:
    policy = PermissionPolicy(network=NetworkPolicy(decision="allow"))
    return ExecCtx(
        store=store,
        bus=EventBus(),
        workspace=workspace,
        tools={tool.definition.name: tool},
        permissions=PermissionContext(workspace=str(workspace), policy=policy, mode="on-request"),
        turn_id=turn,
        thread_id=thread,
        policy_revision=policy.revision,
        budget=tracker,
    )


@pytest.mark.parametrize("history_rows", _HISTORY_SIZES)
@pytest.mark.parametrize("call_count", (1, 4), ids=("single", "same-batch"))
def test_tool_admission_materializes_only_current_facts(
    store: Store,
    workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
    history_rows: int,
    call_count: int,
) -> None:
    (workspace / "fixture.txt").write_text(_TEXT, encoding="utf-8")
    create_turn(store, turn_id=_TURN, thread_id=_THREAD, binding={})
    _seed_history(store, _THREAD, _TURN, history_rows)
    calls = _declare(store, _THREAD, _TURN, "read", _READ_ARGS, call_count)
    ctx = _ctx(store, workspace, create_read_tool(workspace))

    async def run() -> list[ToolResult]:
        if call_count == 1:
            return [await execute(calls[0], ctx)]
        return await execute_batch(calls, ctx, verify_authority=lambda: None)

    with _measure(store, call_count, monkeypatch) as work:
        results = asyncio.run(run())

    assert [(result.tool_call_id, result.status, result.text) for result in results] == [
        (call.tool_call_id, ResultStatus.OK, _TEXT) for call in calls
    ]
    work.assert_bounded("single" if call_count == 1 else "same-batch", history_rows)
    receipts = [
        item
        for item in store.read_turn_items(_TURN)
        if item.kind == ItemKind.TOOL_RESULT and item.payload.get("window_seq") == calls[0].window_seq
    ]
    assert sorted(str(item.payload["call_id"]) for item in receipts) == [call.tool_call_id for call in calls]


def _local_web_tool(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Tool, list[str]]:
    limits = WebLimits()
    client = PublicHttpClient(authorize=lambda _url: None, limits=limits)
    fetched: list[str] = []

    async def fetch(url: str, **_kwargs: Any) -> WebFetchResponse:
        fetched.append(url)
        return WebFetchResponse(200, {}, (workspace / "fixture.txt").read_bytes(), url, "text/plain")

    monkeypatch.setattr(client, "fetch", fetch)
    (tool,) = create_web_fetch_tools(client, limits=limits)
    return tool, fetched


def _family(store: Store, workspace: Path, history_rows: int) -> tuple[BudgetTracker, BudgetTracker]:
    create_turn(store, turn_id=_TURN, thread_id=_THREAD, binding={"budget": {"web_requests": 4}})
    _seed_history(store, _THREAD, _TURN, history_rows)
    for thread, turn in (("child-thread", "child"), ("sibling-thread", "sibling")):
        create_turn(
            store,
            turn_id=turn,
            thread_id=thread,
            binding={
                "budget": {"web_requests": 2},
                "parent_turn_id": _TURN,
                "root_turn_id": turn,
            },
        )
        _seed_history(store, thread, turn, history_rows)
        store.append_items(
            _THREAD,
            _TURN,
            [
                ItemEntry(
                    ItemKind.CHILD_ALLOCATION,
                    allocation_payload(
                        allocation_id=f"{turn}-allocation",
                        parent_turn_id=_TURN,
                        child_thread_id=thread,
                        child_root_turn_id=turn,
                        workspace_mode="read_only",
                        workspace=str(workspace),
                        grant=Limits(web_requests=2),
                        requested=None,
                        source="model",
                    ),
                )
            ],
        )
    return (
        BudgetTracker(
            store=store, thread_id=_THREAD, turn_id=_TURN, root_limits=Limits(web_requests=4), unit_costs=None
        ),
        BudgetTracker(
            store=store, thread_id="child-thread", turn_id="child", root_limits=Limits(web_requests=2), unit_costs=None
        ),
    )


@pytest.mark.parametrize("history_rows", _HISTORY_SIZES)
def test_child_budget_admission_is_bounded_by_family_and_new_facts(
    store: Store,
    workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
    history_rows: int,
) -> None:
    (workspace / "fixture.txt").write_text(_TEXT, encoding="utf-8")
    parent, child = _family(store, workspace, history_rows)
    tool, fetched = _local_web_tool(workspace, monkeypatch)
    ctx = _ctx(store, workspace, tool, turn="child", thread="child-thread", tracker=child)
    calls = _declare(store, "child-thread", "child", "web_fetch", _WEB_ARGS, 3)
    with _measure(store, len(calls) + 1, monkeypatch) as work:
        grant, _ = parent.child_grant(Limits(web_requests=1), lambda _conn, _family: None)
        results = asyncio.run(execute_batch(calls, ctx, verify_authority=lambda: None))

    assert grant.web_requests == 0  # Both active children reserve the whole parent allowance.
    assert [result.status for result in results] == [ResultStatus.OK, ResultStatus.OK, ResultStatus.ERROR]
    assert all(_TEXT in result.text for result in results[:2])
    assert results[-1].error_code == WEB_REQUEST_BUDGET_EXCEEDED
    assert fetched == [_WEB_ARGS["url"]] * 2
    work.assert_bounded("child-budget", history_rows)
    assert child.refresh().used.web_requests == 2


@pytest.mark.parametrize("history_rows", _HISTORY_SIZES)
def test_first_child_grant_from_uncapped_root_has_no_history_backlog(
    store: Store, workspace: Path, monkeypatch: pytest.MonkeyPatch, history_rows: int,
) -> None:
    create_turn(store, turn_id=_TURN, thread_id=_THREAD, binding={"workspace": str(workspace)})
    _seed_history(store, _THREAD, _TURN, history_rows)
    tracker = BudgetTracker(
        store=store, thread_id=_THREAD, turn_id=_TURN, root_limits=Limits.UNLIMITED, unit_costs=None,
    )
    requested = Limits(web_requests=1)
    with _measure(store, 1, monkeypatch) as work:
        grant, _ = tracker.child_grant(requested, lambda _conn, _family: None)
    assert grant.web_requests == 1
    work.assert_bounded("first-uncapped-child-grant", history_rows)


def test_successful_writes_update_the_current_file_preimage(store: Store, workspace: Path) -> None:
    path = workspace / "fixture.txt"
    path.write_text(_TEXT, encoding="utf-8")
    create_turn(store, turn_id=_TURN, thread_id=_THREAD, binding={})
    reader = create_read_tool(workspace)
    writer = create_write_tool(workspace)
    policy = PermissionPolicy(tools=(ToolRule(pattern="write", decision="allow"),))
    ctx = _ctx(store, workspace, reader)
    ctx = replace(
        ctx, tools={"read": reader, "write": writer}, delivery_enabled=True,
        permissions=replace(ctx.permissions, policy=policy), policy_revision=policy.revision,
    )

    async def run() -> None:
        for name, args in (
            ("read", _READ_ARGS),
            ("write", {**_READ_ARGS, "content": "first version"}),
            ("write", {**_READ_ARGS, "content": "second version"}),
        ):
            (call,) = _declare(store, _THREAD, _TURN, name, args, 1)
            result = await execute(call, ctx)
            assert result.status is ResultStatus.OK, result.text

    asyncio.run(run())
    assert path.read_text(encoding="utf-8") == "second version"


def _cancel() -> ItemEntry:
    return ItemEntry(ItemKind.CANCEL_REQUEST, cancel_request_payload(source="user", parent_turn_id=None))


def test_cancel_from_another_writer_between_permission_and_dispatch(
    store: Store,
    workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    create_turn(store, turn_id=_TURN, thread_id=_THREAD, binding={})
    _seed_history(store, _THREAD, _TURN, 2_000)
    (call,) = _declare(store, _THREAD, _TURN, "write", {**_READ_ARGS, "content": _TEXT}, 1)
    ctx = _ctx(store, workspace, create_write_tool(workspace))
    policy = PermissionPolicy(tools=(ToolRule(pattern="write", decision="allow"),))
    permissions = replace(ctx.permissions, policy=policy)
    alternate = Store(store.db_path)
    refreshes = 0

    def refresh() -> PermissionContext:
        nonlocal refreshes
        refreshes += 1
        if refreshes == 2:
            # The lock-held permission refresh follows the preliminary cancel
            # check. The writer transaction must see this newly committed fact.
            alternate.append_items(_THREAD, _TURN, [_cancel()])
        return permissions

    try:
        with _measure(store, 1, monkeypatch) as work:
            result = asyncio.run(
                execute(
                    call,
                    replace(ctx, permissions=permissions, policy_revision=policy.revision, refresh_permissions=refresh),
                ),
            )
    finally:
        alternate.close()

    assert refreshes >= 2
    assert result.status is ResultStatus.NOT_EXECUTED
    assert not (workspace / "fixture.txt").exists()
    work.assert_bounded("cancel-race", 2_000)
    assert not any(item.payload.get("window_seq") == call.window_seq for item in store.read_turn_items(_TURN))


def test_legacy_database_projects_pending_windows_and_reopens_without_replay(
    workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (workspace / "fixture.txt").write_text(_TEXT, encoding="utf-8")
    db_path = workspace / "legacy.sqlite"
    history = _history_entries(2_000)
    old_call = ToolCall(tool_call_id="call-0", tool_name="read", arguments=_READ_ARGS, window_seq=len(history) + 1)
    old_items = [*history, _response((old_call,)), _cancel()]
    # Build the original event store without any derived tables.
    with closing(sqlite3.connect(db_path)) as conn:
        conn.executescript("""
            CREATE TABLE threads(thread_id TEXT PRIMARY KEY, created_at REAL NOT NULL);
            CREATE TABLE turns(turn_id TEXT PRIMARY KEY, thread_id TEXT NOT NULL,
              status TEXT NOT NULL, created_at REAL NOT NULL, updated_at REAL NOT NULL, binding TEXT NOT NULL);
            CREATE TABLE items(item_id TEXT PRIMARY KEY, thread_id TEXT NOT NULL,
              turn_id TEXT, seq INTEGER NOT NULL, kind TEXT NOT NULL, payload TEXT NOT NULL,
              created_at REAL NOT NULL, UNIQUE(thread_id, seq));
        """)
        conn.execute("INSERT INTO threads VALUES (?, 0)", (_THREAD,))
        conn.execute("INSERT INTO turns VALUES (?, ?, 'running', 0, 0, '{}')", (_TURN, _THREAD))
        conn.executemany(
            "INSERT INTO items VALUES (?, ?, ?, ?, ?, ?, 0)",
            (
                (
                    f"original-{seq}", _THREAD, _TURN, seq, entry.kind,
                    "null" if entry.kind == ItemKind.CANCEL_REQUEST else json.dumps(thaw_json(entry.payload)),
                )
                for seq, entry in enumerate(old_items, 1)
            ),
        )
        # Preserve a malformed historical receipt for audit without losing cancellation.
        conn.execute(
            "INSERT INTO items VALUES ('malformed-receipt', ?, ?, ?, 'tool_result', '[]', 0)",
            (_THREAD, _TURN, len(old_items) + 1),
        )
        conn.commit()

    store, first_replays, _ = _open_with_replay_probe(db_path, monkeypatch)
    try:
        ctx = _ctx(store, workspace, create_read_tool(workspace))
        assert asyncio.run(execute(old_call, ctx)).status is ResultStatus.NOT_EXECUTED
        assert [item.item_id for item in store.read_turn_items(_TURN)] == [
            *(f"original-{seq}" for seq in range(1, len(old_items) + 1)),
            "malformed-receipt",
        ]
        (new_call,) = _declare(store, _THREAD, _TURN, "read", _READ_ARGS, 1)
    finally:
        store.close()

    reopened, second_replays, open_ticks = _open_with_replay_probe(db_path, monkeypatch)
    try:
        assert open_ticks < 100, "opening an initialized database replayed archived rows"
        ctx = _ctx(reopened, workspace, create_read_tool(workspace))
        with _measure(reopened, 1, monkeypatch) as work:
            result = asyncio.run(execute(new_call, ctx))
        assert (result.status, result.text) == (ResultStatus.OK, _TEXT)
        work.assert_bounded("reopened", len(old_items))
    finally:
        reopened.close()
    assert (first_replays, second_replays) == (1, 0)


def _open_with_replay_probe(path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Store, int, int]:
    connect = sqlite3.connect
    replays = sqlite_ticks = 0

    def tick() -> int:
        nonlocal sqlite_ticks
        sqlite_ticks += 1
        return 0

    def trace(sql: str) -> None:
        nonlocal replays
        if _ARCHIVE_REPLAY.search(sql):
            replays += 1

    def observed_connect(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        conn = connect(*args, **kwargs)
        conn.set_progress_handler(tick, 100)
        conn.set_trace_callback(trace)
        return conn

    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, "connect", observed_connect)
        store = Store(path)
    return store, replays, sqlite_ticks


_CRASH_WRITER = """
import os
import sys
from pathlib import Path

from praxis.protocol.budget import cancel_request_payload
from praxis.protocol.items import ItemKind
from praxis.store.log import ItemEntry, Store, append_items_tx

path, thread, turn, committed = sys.argv[1:]
store = Store(Path(path))
entry = ItemEntry(ItemKind.CANCEL_REQUEST, cancel_request_payload(source="user", parent_turn_id=None))
if committed == "yes":
    store.append_items(thread, turn, [entry])
    os._exit(37)

def crash_during_transaction(conn):
    append_items_tx(conn, thread, turn, [entry])
    os._exit(37)

store.transact(crash_during_transaction)
"""


def test_other_process_cancel_stops_inflight_runner(
    store: Store, workspace: Path,
) -> None:
    create_turn(store, turn_id=_TURN, thread_id=_THREAD, binding={})
    _seed_history(store, _THREAD, _TURN, 2_000)
    calls = _declare(store, _THREAD, _TURN, "read", _READ_ARGS, 1)

    async def run() -> None:
        started = asyncio.Event()
        stopped: list[int] = []

        async def blocking_runner(_arguments: object, _context: object) -> ToolResult:
            process = await asyncio.create_subprocess_exec(sys.executable, "-c", "import time; time.sleep(30)")
            started.set()
            try:
                await process.wait()
                pytest.fail("the runner was not interrupted")
            finally:
                if process.returncode is None:
                    process.terminate()
                stopped.append(await process.wait())

        tool = replace(create_read_tool(workspace), run=blocking_runner, interrupt_behavior=InterruptBehavior.CANCEL)
        ctx = _ctx(store, workspace, tool)
        batch = asyncio.create_task(execute_batch(calls, ctx, verify_authority=lambda: None))
        await asyncio.wait_for(started.wait(), 3)
        writer = await asyncio.create_subprocess_exec(
            sys.executable, "-c", _CRASH_WRITER, str(store.db_path), _THREAD, _TURN, "yes",
        )
        assert await asyncio.wait_for(writer.wait(), 3) == 37
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(batch, 3)
        assert stopped and stopped[0] != 0

    asyncio.run(run())


@pytest.mark.parametrize("committed", [False, True], ids=("before-commit", "after-commit"))
def test_cancel_state_recovers_with_its_event_after_writer_process_exits(
    store: Store,
    workspace: Path,
    committed: bool,
) -> None:
    (workspace / "fixture.txt").write_text(_TEXT, encoding="utf-8")
    create_turn(store, turn_id=_TURN, thread_id=_THREAD, binding={})
    _seed_history(store, _THREAD, _TURN, 200)
    (call,) = _declare(store, _THREAD, _TURN, "read", _READ_ARGS, 1)

    crashed = subprocess.run(
        [sys.executable, "-c", _CRASH_WRITER, str(store.db_path), _THREAD, _TURN, "yes" if committed else "no"],
        check=False,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert crashed.returncode == 37, crashed.stderr

    reopened = Store(store.db_path)
    try:
        status = ResultStatus.NOT_EXECUTED if committed else ResultStatus.OK
        ctx = _ctx(reopened, workspace, create_read_tool(workspace))
        assert asyncio.run(execute(call, ctx)).status is status
        items = reopened.read_turn_items(_TURN)
        assert sum(item.kind == ItemKind.CANCEL_REQUEST for item in items) == int(committed)
        current_receipts = [item for item in items if item.payload.get("window_seq") == call.window_seq]
        assert [item.kind for item in current_receipts] == (
            [] if committed else [ItemKind.TOOL_CALL, ItemKind.TOOL_RESULT]
        )
    finally:
        reopened.close()
