"""Execution identity and ownership regressions."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from pathlib import Path

import pytest

from praxis.core.events import EventBus
from praxis.core.locks import thread_execution_lock
from praxis.core.recovery import sweep
from praxis.interfaces.sdk import ConversationBusy, ScriptedAdapter, open_session
from praxis.protocol.agents import CHILD_ASSEMBLY_KEY, child_assembly_payload
from praxis.protocol.budget import UNLIMITED, allocation_payload
from praxis.protocol.items import ItemKind
from praxis.store.log import ItemEntry, Store
from praxis.store.turns import create_turn, get_turn


@pytest.fixture
def execution_db(tmp_path: Path) -> Iterator[tuple[Path, Store]]:
    workspace = tmp_path.resolve() / "parent"
    workspace.mkdir()
    (workspace / ".praxis").mkdir()
    store = Store(workspace / ".praxis" / "praxis.sqlite")
    create_turn(store, turn_id="father", thread_id="parent", binding={})
    try:
        yield workspace, store
    finally:
        store.close()


def _allocate(store: Store, workspace: Path, allocation_id: str) -> None:
    store.append_items(
        "parent",
        "father",
        [
            ItemEntry(
                kind=ItemKind.CHILD_ALLOCATION,
                payload=allocation_payload(
                    allocation_id=allocation_id,
                    parent_turn_id="father",
                    child_thread_id="child",
                    child_root_turn_id="son",
                    workspace_mode="write",
                    workspace=str(workspace),
                    grant=UNLIMITED,
                    requested=None,
                    source="model",
                ),
            )
        ],
    )


def test_historical_child_uses_unique_verified_allocation(execution_db: tuple[Path, Store], tmp_path: Path) -> None:
    parent, store = execution_db
    child = tmp_path.resolve() / "child"
    child.mkdir()
    create_turn(store, turn_id="son", thread_id="child", binding={"parent_turn_id": "father", "root_turn_id": "son"})
    _allocate(store, child, "legacy")

    with thread_execution_lock(child, "child"):
        assert sweep(store, EventBus(), parent) == ["father"]
        assert sweep(store, EventBus(), parent) == []
    assert sweep(store, EventBus(), parent) == ["son"]
    assert sweep(store, EventBus(), parent) == []

    session = open_session(parent, ScriptedAdapter([]), thread_id="child", db_path=store.db_path, resume_turn_id="son")
    try:
        assert session.workspace == child
    finally:
        session.close()


@pytest.mark.parametrize("invalid", ["malformed", "wrong_db", "missing_path", "multiple_allocations"])
def test_unresolved_child_is_diagnosed_without_rewriting_turn(
    execution_db: tuple[Path, Store],
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    invalid: str,
) -> None:
    parent, store = execution_db
    child = tmp_path.resolve() / "child"
    child.mkdir()
    binding = {"parent_turn_id": "father", "root_turn_id": "son"}
    if invalid == "malformed":
        binding[CHILD_ASSEMBLY_KEY] = {"workspace": str(child)}
        _allocate(store, child, "valid-fallback-must-not-hide-corruption")
    elif invalid == "multiple_allocations":
        alternate = tmp_path.resolve() / "alternate"
        alternate.mkdir()
        _allocate(store, child, "one")
        _allocate(store, alternate, "two")
    else:
        binding[CHILD_ASSEMBLY_KEY] = child_assembly_payload(
            workspace_mode="write",
            workspace=str(child if invalid == "wrong_db" else child / "gone"),
            parent_db_path=str(store.db_path if invalid == "missing_path" else child / "wrong.sqlite"),
            parent_workspace=str(parent),
        )
    created = create_turn(store, turn_id="son", thread_id="child", binding=binding)
    items = store.read_turn_items("son")

    with thread_execution_lock(parent, "parent"):
        assert sweep(store, EventBus(), parent) == []
        assert sweep(store, EventBus(), parent) == []
    assert get_turn(store, "son") == created
    assert store.read_turn_items("son") == items
    assert "son" in caplog.text and "identity" in caplog.text
    with pytest.raises(ValueError, match="identity.*son|son.*identity"):
        open_session(parent, ScriptedAdapter([]), thread_id="child", resume_turn_id="son")


def test_direct_resume_rejects_child_opened_with_parent_identity(
    execution_db: tuple[Path, Store], tmp_path: Path
) -> None:
    parent, store = execution_db
    child = tmp_path.resolve() / "child"
    child.mkdir()
    session = open_session(parent, ScriptedAdapter([]), thread_id="child")
    create_turn(
        store,
        turn_id="son",
        thread_id="child",
        binding={
            "parent_turn_id": "father",
            "root_turn_id": "son",
            CHILD_ASSEMBLY_KEY: child_assembly_payload(
                workspace_mode="write",
                workspace=str(child),
                parent_db_path=str(store.db_path),
                parent_workspace=str(parent),
            ),
        },
    )
    try:
        before = store.read_turn_items("son")
        with pytest.raises(ValueError, match="workspace|identity"):
            asyncio.run(session.resume("son", confirm=True))
        assert store.read_turn_items("son") == before
    finally:
        session.close()


def test_submit_busy_claim_leaves_no_turn_or_item(tmp_path: Path) -> None:
    session = open_session(tmp_path, ScriptedAdapter([]), thread_id="root")
    try:
        with thread_execution_lock(tmp_path, "root"), pytest.raises(ConversationBusy):
            asyncio.run(session.submit("must not be recorded"))
        assert session.turns() == []
        assert session.items() == []
    finally:
        session.close()


def test_spawn_holds_child_lock_when_running_is_inserted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from praxis.core import agents
    from praxis.core.locks import ThreadBusy
    from praxis.core.statemachine import TurnStatus, transition
    from praxis.interfaces.sdk import ModelResponse, Usage

    create_child = agents.create_turn_tx
    observed: list[tuple[Path, str]] = []

    def inspect_lock(conn, *, turn_id, thread_id, binding):
        workspace = Path(binding[CHILD_ASSEMBLY_KEY]["workspace"])
        with pytest.raises(ThreadBusy):
            with thread_execution_lock(workspace, thread_id):
                pass
        observed.append((workspace, thread_id))
        create_child(conn, turn_id=turn_id, thread_id=thread_id, binding=binding)

    monkeypatch.setattr(agents, "create_turn_tx", inspect_lock)

    async def scenario() -> None:
        adapter = ScriptedAdapter([ModelResponse("child done", (), Usage(1, 1), "stop")])
        parent = open_session(tmp_path, adapter, thread_id="parent", tools=())
        manager = agents.SubagentManager(parent=parent, store=parent.store)
        try:
            create_turn(parent.store, turn_id="anchor", thread_id=parent.thread_id, binding={})
            transition(parent.store, EventBus(), "anchor", TurnStatus.COMPLETED, reason="test_anchor")
            child = await manager.spawn(
                "maintenance", source="memory", parent_turn_id="anchor", maintenance_purpose="test"
            )
            with pytest.raises(ValueError, match="unknown child thread"):
                await manager.wait(child.child_thread_id)
            assert (await manager.wait(child.child_thread_id, maintenance_anchor="anchor")).state == "done"
            assert observed == [(tmp_path.resolve(), child.child_thread_id)]
            with thread_execution_lock(child.workspace, child.child_thread_id):
                pass
        finally:
            await manager.aclose()
            await parent.aclose()

    asyncio.run(scenario())


def test_legacy_root_lock_comes_from_database_workspace(execution_db: tuple[Path, Store], tmp_path: Path) -> None:
    parent, store = execution_db
    unrelated = tmp_path / "other"
    unrelated.mkdir()
    with thread_execution_lock(parent, "parent"):
        assert sweep(store, EventBus(), unrelated) == []
        turn = get_turn(store, "father")
        assert turn is not None and turn.status == "running"
    assert sweep(store, EventBus(), unrelated) == ["father"]


def test_submit_binds_workspace_even_if_database_lives_elsewhere(tmp_path: Path) -> None:
    from praxis.interfaces.sdk import ModelResponse, Usage

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside_db = tmp_path / "external.sqlite"
    session = open_session(
        workspace,
        ScriptedAdapter([ModelResponse("done", (), Usage(1, 1), "stop")]),
        db_path=outside_db,
    )
    try:
        result = asyncio.run(session.submit("bind this workspace"))
        assert session.status(result.turn_id).binding["execution_workspace"] == str(workspace.resolve())
    finally:
        session.close()


def test_custom_db_submit_rejects_second_workspace_without_writing(tmp_path: Path) -> None:
    from praxis.interfaces.sdk import ModelResponse, Usage

    owner_workspace = tmp_path / "first"
    other_workspace = tmp_path / "other"
    owner_workspace.mkdir()
    other_workspace.mkdir()
    database = tmp_path / "external.sqlite"
    responded = ModelResponse("done", (), Usage(1, 1), "stop")

    async def scenario() -> None:
        dispatch = asyncio.Event()
        release = asyncio.Event()

        class HoldingAdapter(ScriptedAdapter):
            async def stream(self, request):
                dispatch.set()
                await release.wait()
                async for event in super().stream(request):
                    yield event

        owner = open_session(owner_workspace, HoldingAdapter([responded]), thread_id="root", db_path=database)
        other = open_session(other_workspace, ScriptedAdapter([responded]), thread_id="root", db_path=database)
        task = asyncio.create_task(owner.submit("first claim"))
        try:
            await asyncio.wait_for(dispatch.wait(), timeout=5)
            before = other.items()
            with pytest.raises((ConversationBusy, ValueError), match="workspace|executing"):
                await other.submit("wrong workspace")
            assert other.items() == before
            assert len(other.turns()) == 1
            release.set()
            await task

            before = other.items()
            with pytest.raises(ValueError, match="workspace"):
                await other.submit("wrong workspace after completion")
            assert other.items() == before
            assert len(other.turns()) == 1
        finally:
            release.set()
            await task
            await other.aclose()
            await owner.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("failure", ["create_task_raises", "cancel_before_start"])
def test_spawn_releases_ownership_if_driver_never_starts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    from praxis import composition
    from praxis.core.agents import SubagentManager
    from praxis.core.statemachine import TurnStatus, transition
    from praxis.interfaces.sdk import ModelResponse, Usage

    open_child = composition.build_child_session
    create_task = asyncio.create_task
    children = []

    def capture_child(**kwargs):
        child = open_child(**kwargs)
        children.append(child)
        return child

    def fail_driver(coroutine, *, name=None, **kwargs):
        is_child = name is not None and name.startswith("child:")
        if is_child and failure == "create_task_raises":
            raise RuntimeError("driver could not be scheduled")
        task = create_task(coroutine, name=name, **kwargs)
        if is_child:
            task.cancel()
        return task

    monkeypatch.setattr(composition, "build_child_session", capture_child)
    monkeypatch.setattr(asyncio, "create_task", fail_driver)

    async def scenario() -> None:
        parent = open_session(tmp_path, ScriptedAdapter([]), thread_id="parent", tools=())
        manager = SubagentManager(parent=parent, store=parent.store)
        try:
            create_turn(parent.store, turn_id="anchor", thread_id="parent", binding={})
            transition(parent.store, EventBus(), "anchor", TurnStatus.COMPLETED, reason="test_anchor")
            options = {
                "source": "memory",
                "parent_turn_id": "anchor",
                "maintenance_purpose": "test",
                "context_summary": "context before the failure",
            }
            if failure == "create_task_raises":
                with pytest.raises(RuntimeError, match="could not be scheduled"):
                    await manager.spawn("maintenance", **options)
            else:
                handle = await manager.spawn("maintenance", **options)
                await manager.wait(handle.child_thread_id, maintenance_anchor="anchor")
                await asyncio.sleep(0)  # callback must release the abandoned claim
            (child,) = children
            with pytest.raises(RuntimeError, match="store closed"):
                child.items()
            with thread_execution_lock(child.workspace, child.thread_id):
                pass
            (interrupted,) = sweep(parent.store, EventBus(), parent.workspace)
            resumed = open_session(
                tmp_path,
                ScriptedAdapter([ModelResponse("child resumed", (), Usage(1, 1), "stop")]),
                resume_turn_id=interrupted,
            )
            try:
                result = await resumed.resume(interrupted, confirm=True)
                assert result.status is TurnStatus.COMPLETED
                request = resumed.adapter.last_request
                assert request is not None
                assert [message.content for message in request.messages if message.role == "user"] == [
                    "context before the failure\n\nmaintenance"
                ]
                original = [
                    item.payload["text"]
                    for item in parent.store.read_turn_items(interrupted)
                    if item.kind == ItemKind.USER_MESSAGE
                ]
                assert original == ["context before the failure\n\nmaintenance"]
            finally:
                await resumed.aclose()
        finally:
            await manager.aclose()
            await parent.aclose()

    asyncio.run(scenario())


def test_reopening_bound_root_restores_database_workspace_and_thread(tmp_path: Path) -> None:
    from praxis.interfaces.sdk import ModelResponse, Usage

    workspace = tmp_path / "execution"
    workspace.mkdir()
    database_root = tmp_path / "database"
    (database_root / ".praxis").mkdir(parents=True)
    database = database_root / ".praxis" / "praxis.sqlite"
    response = ModelResponse("done", (), Usage(1, 1), "stop")
    session = open_session(workspace, ScriptedAdapter([response]), db_path=database, thread_id="bound")
    try:
        result = asyncio.run(session.submit("bound turn"))
    finally:
        session.close()

    reopened = open_session(database_root, ScriptedAdapter([]), resume_turn_id=result.turn_id)
    try:
        assert reopened.workspace == workspace.resolve()
        assert reopened.store.db_path == database.resolve()
        assert reopened.thread_id == "bound"
        assert reopened.status(result.turn_id).status == "completed"
    finally:
        reopened.close()


def test_read_only_child_cannot_resume_through_unassembled_session(
    execution_db: tuple[Path, Store],
) -> None:
    parent, store = execution_db
    unassembled = open_session(parent, ScriptedAdapter([]), thread_id="child")
    try:
        create_turn(
            store,
            turn_id="son",
            thread_id="child",
            binding={
                "parent_turn_id": "father",
                "root_turn_id": "son",
                CHILD_ASSEMBLY_KEY: child_assembly_payload(
                    workspace_mode="read_only",
                    workspace=str(parent),
                    parent_db_path=str(store.db_path),
                    parent_workspace=str(parent),
                ),
            },
        )
        assert sweep(store, EventBus(), parent) == ["son"]
        before = store.read_turn_items("son")
        with pytest.raises(ValueError, match="child identity"):
            asyncio.run(unassembled.resume("son", confirm=True))
        assert store.read_turn_items("son") == before

        assembled = open_session(parent, ScriptedAdapter([]), thread_id="child")
        try:
            assert [policy.profile for policy in assembled.permissions.ceilings] == ["read-only"]
        finally:
            assembled.close()
    finally:
        unassembled.close()


def test_unbound_legacy_custom_database_stays_readable_without_recovery(tmp_path: Path) -> None:
    database = tmp_path / "custom.sqlite"
    store = Store(database)
    try:
        turn = create_turn(store, turn_id="legacy", thread_id="root", binding={})
        assert sweep(store, EventBus(), tmp_path) == []
        assert get_turn(store, "legacy") == turn
        session = open_session(tmp_path, ScriptedAdapter([]), db_path=database, thread_id="root")
        try:
            assert session.turns() == [turn]
            with pytest.raises(ValueError, match="legacy custom database"):
                asyncio.run(session.resume("legacy", confirm=True))
            assert session.items() == []
        finally:
            session.close()
    finally:
        store.close()


def test_existing_child_thread_rejects_fresh_root_submit_even_after_completion(
    execution_db: tuple[Path, Store],
) -> None:
    from praxis.core.statemachine import TurnStatus, transition
    from praxis.interfaces.sdk import ModelResponse, Usage

    parent, store = execution_db
    stale = open_session(
        parent, ScriptedAdapter([ModelResponse("unexpected root", (), Usage(1, 1), "stop")]), thread_id="child"
    )
    try:
        create_turn(
            store,
            turn_id="son",
            thread_id="child",
            binding={
                "parent_turn_id": "father",
                "root_turn_id": "son",
                CHILD_ASSEMBLY_KEY: child_assembly_payload(
                    workspace_mode="read_only",
                    workspace=str(parent),
                    parent_db_path=str(store.db_path),
                    parent_workspace=str(parent),
                ),
            },
        )
        transition(store, EventBus(), "son", TurnStatus.COMPLETED, reason="child_finished")
        before = stale.items()
        with pytest.raises(ValueError, match="child thread"):
            asyncio.run(stale.submit("new root on a child thread"))
        assert stale.items() == before
        assert [turn.turn_id for turn in stale.turns()] == ["son"]
    finally:
        stale.close()


def test_sdk_cannot_stamp_unverified_child_mode(tmp_path: Path) -> None:
    with pytest.raises(TypeError, match="child_workspace_mode"):
        session = open_session(tmp_path, ScriptedAdapter([]), thread_id="child", child_workspace_mode="read_only")
        session.close()


def test_submit_checks_admission_with_bounded_work(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import json

    from praxis.interfaces.sdk import ModelResponse, Usage

    adapter = ScriptedAdapter([ModelResponse("done", (), Usage(1, 1), "stop")])
    session = open_session(tmp_path, adapter, thread_id="root")
    try:
        binding = json.dumps({"execution_workspace": str(tmp_path.resolve())})

        def seed(conn):
            conn.executemany(
                "INSERT INTO turns VALUES (?, 'root', 'completed', ?, ?, ?)",
                [(f"prior-{i}", i, i, binding) for i in range(1500)],
            )

            conn.executemany(
                "INSERT INTO items VALUES (?, 'inputs', NULL, ?, 'child_allocation', ?, 0)",
                [(f"item-{i}", i, json.dumps({"child_thread_id": f"peer-{i}"})) for i in range(1500)],
            )

        original_transact = Store.transact
        original_transact(session.store, seed)
        visits = []

        def measured_transact(store, callback):
            def measured(conn):
                increments = 0

                def count():
                    nonlocal increments
                    increments += 1
                    return 0

                conn.set_progress_handler(count, 100)
                try:
                    return callback(conn)
                finally:
                    conn.set_progress_handler(None, 0)
                    visits.append(increments)

            return original_transact(store, measured if store is session.store else callback)

        monkeypatch.setattr(Store, "transact", measured_transact)
        assert asyncio.run(session.submit("one admission")).status.value == "completed"
        assert visits and max(visits) < 20, visits
    finally:
        session.close()
