"""Phase 5 host memory: one lease, atomic maintenance admission and safe source selection."""

from __future__ import annotations

import asyncio
import json
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from praxis.core import memory as memory_module
from praxis.core.agents import ChildLimitError, SubagentManager
from praxis.core.budget import BudgetTracker
from praxis.core.events import EventBus
from praxis.core.memory import (
    JOB_KEY,
    LEASE_KEY,
    MEMORY_LEASE_SECONDS,
    MEMORY_RETRY_SECONDS,
    STATE_KEY,
    claim_lease,
    release_lease,
    remember_memory,
    run_update,
)
from praxis.core.statemachine import TurnStatus, transition
from praxis.interfaces.sdk import ModelResponse, ScriptedAdapter, ToolCall, Usage, open_session
from praxis.protocol.agents import ROOT_WORKSPACE_KEY
from praxis.protocol.budget import UNLIMITED, Limits, allocation_payload
from praxis.protocol.items import Item, ItemKind
from praxis.protocol.session import SessionOptions
from praxis.store.log import ItemEntry, Store
from praxis.store.memory import cas_put_metadata, get_metadata, read_state_verified
from praxis.store.turns import create_turn, get_turn, list_turns
from tests.praxis.acceptance.test_background_host import HostCLI, _wait_for
from tests.praxis.conftest import make_turn
from tests.praxis.tool_facts import append_history


def _response(text: str) -> ModelResponse:
    return ModelResponse(text, (), Usage(0, 0), "stop")


def _source_history(
    workspace: Path, *, thread: str = "notes", db_path: Path | None = None, budget: Limits = UNLIMITED,
) -> tuple[str, str]:
    async def seed() -> tuple[str, str]:
        session = open_session(
            workspace, ScriptedAdapter([_response("Use the Kestrel test target.")]),
            thread_id=thread, db_path=db_path, options=SessionOptions(budget=budget),
        )
        try:
            result = await session.submit("The workspace uses Kestrel as a test target.")
            item = next(item for item in session.items() if item.kind == ItemKind.USER_MESSAGE)
            return result.turn_id, item.item_id
        finally:
            await session.aclose()

    return asyncio.run(seed())


def _job(store: Store) -> dict:
    return json.loads(get_metadata(store, JOB_KEY) or "{}")


def _allocations(store: Store, parent_thread: str = "notes") -> list[Item]:
    return [item for item in store.read_items(parent_thread) if item.kind == ItemKind.CHILD_ALLOCATION]


def _pending(store: Store) -> None:
    assert store.transact(lambda conn: cas_put_metadata(conn, JOB_KEY, None, '{"status":"pending"}'))


def test_idle_detached_host_only_consumes_when_enabled_and_after_lease_release(tmp_path: Path) -> None:
    cli = HostCLI(tmp_path)
    foreign = tmp_path / "foreign-workspace"
    foreign.mkdir()
    cli.db.parent.mkdir()
    _source_history(foreign, thread="foreign", db_path=cli.db)
    anchor, evidence = _source_history(cli.workspace)
    store = Store(cli.db)
    _pending(store)
    entry = {"key": "test-target", "title": "Test target", "text": "Use Kestrel.", "source_item_ids": [evidence]}
    script = tmp_path / "memory-model.json"
    script.write_text(json.dumps([{"content": json.dumps({"entries": [entry]})}] * 2), encoding="utf-8")
    try:
        cli.run("host", "start", "--scripted", str(script))
        time.sleep(1.1)
        assert _job(store)["status"] == "pending" and _allocations(store) == []
        cli.run("host", "stop")

        lease = claim_lease(store, owner="another-consumer", now=time.time())
        assert lease is not None
        cli.run("host", "start", "--scripted", str(script), "--enable-memory")
        time.sleep(1.1)
        assert _job(store)["status"] == "pending" and _allocations(store) == []
        release_lease(store, lease)

        deadline = time.monotonic() + 15
        while _job(store).get("status") != "done":
            assert time.monotonic() < deadline, _job(store)
            time.sleep(0.05)
        job = _job(store)
        assert job["source_thread"] == "notes"
        assert list_turns(store, thread_id="default") == []
        assert _allocations(store, "foreign") == []
        allocations = _allocations(store)
        assert len(allocations) == 2
        assert all(item.turn_id == anchor and item.payload["source"] == "memory" for item in allocations)
        assert [item.payload["child_root_turn_id"] for item in allocations] == job["turn_ids"]
        state = store.snapshot(lambda conn: read_state_verified(conn, STATE_KEY))
        assert state is not None
        assert [item["key"] for item in state["entries"]] == ["test-target"]  # type: ignore[union-attr,index]
    finally:
        try:
            if cli.status_in("running") is not None:
                cli.run("host", "stop")
        finally:
            store.close()


def test_hosted_root_enqueues_and_shutdown_preserves_incomplete_job(tmp_path: Path) -> None:
    cli = HostCLI(tmp_path)
    script = tmp_path / "model.json"
    script.write_text(json.dumps([{"content": '{"entries":[]}'}]), encoding="utf-8")
    cli.db.parent.mkdir()
    store = Store(cli.db)
    lease = claim_lease(store, owner="admission-probe", now=time.time())
    assert lease is not None

    def dispatched_child() -> str | None:
        for turn_id in _job(store).get("turn_ids", ()):
            if any(item.kind == ItemKind.MODEL_BUDGET_DISPATCH for item in store.read_turn_items(turn_id)):
                return turn_id
        return None

    try:
        cli.run("host", "start", "--scripted", str(script), "--scripted-delay", "5", "--enable-memory")
        cli.run("run", "Retain workspace facts from this root.", "--background", "--thread", "notes")
        _wait_for(lambda: True if _job(store).get("status") == "pending" else None, timeout=15)
        release_lease(store, lease)
        child_id = _wait_for(dispatched_child, timeout=15)
        (root,) = list_turns(store, thread_id="notes")
        assert root.status == "completed" and root.binding["enable_memory"] is True
        assert _job(store)["source_thread"] == "notes"
        assert _job(store)["status"] == "running"
        assert json.loads(cli.run("host", "stop"))["state"] == "stopped"
        job = _job(store)
        assert job["status"] == "needs_reconciliation"
        assert job["turn_ids"] == [child_id]
        child = get_turn(store, child_id)
        assert child is not None and child.status in {"cancelled", "interrupted"}
        assert get_metadata(store, LEASE_KEY) is None
        assert store.snapshot(lambda conn: read_state_verified(conn, STATE_KEY)) is None
    finally:
        try:
            if cli.status_in("running") is not None:
                cli.run("host", "stop")
        finally:
            store.close()


def test_disabled_host_resume_cannot_start_a_consumer_from_old_root_binding(tmp_path: Path) -> None:
    cli = HostCLI(tmp_path)
    cli.db.parent.mkdir()
    store = Store(cli.db)
    turn = create_turn(
        store, turn_id="prior-root", thread_id="notes",
        binding={ROOT_WORKSPACE_KEY: str(cli.workspace.resolve()), "enable_memory": True},
    )
    store.append_items("notes", turn.turn_id, [ItemEntry(ItemKind.USER_MESSAGE, {"text": "Prior input"})])
    transition(store, EventBus(), turn.turn_id, TurnStatus.INTERRUPTED, reason="executor_lost")
    script = tmp_path / "resume-model.json"
    script.write_text(json.dumps([{"content": "resumed once"}]), encoding="utf-8")
    try:
        cli.run("host", "start", "--scripted", str(script))
        cli.run("resume", turn.turn_id, "--thread", "notes", "--background", "--confirm")
        _wait_for(lambda: True if (root := get_turn(store, turn.turn_id)) and root.status == "completed" else None)
        assert json.loads(cli.run("host", "stop"))["state"] == "stopped"
        assert get_metadata(store, JOB_KEY) is None
        assert _allocations(store) == []
        assert [item.payload["content"] for item in store.read_turn_items(turn.turn_id)
                if item.kind == ItemKind.MODEL_RESPONSE] == ["resumed once"]
    finally:
        try:
            if cli.status_in("running") is not None:
                cli.run("host", "stop")
        finally:
            store.close()


def test_generate_off_does_not_enqueue_on_memory_enabled_turn(workspace: Path) -> None:
    async def run() -> None:
        session = open_session(
            workspace, ScriptedAdapter([_response("root completed")]),
            options=SessionOptions(enable_memory=True), role="job", thread_id="notes",
        )
        try:
            state = {**memory_module.initial_state(), "generate_memories": False}
            session.store.transact(lambda conn: memory_module.put_state_enveloped(conn, STATE_KEY, state))
            result = await session.submit("This turn generates no memory work.")
            assert result.status is TurnStatus.COMPLETED
            assert "read_memory" in session.tools
            assert get_metadata(session.store, JOB_KEY) is None
        finally:
            await session.aclose()

    asyncio.run(run())


def test_detached_host_admits_memory_at_the_new_cli_configuration_version(tmp_path: Path) -> None:
    cli = HostCLI(tmp_path)
    anchor, evidence = _source_history(cli.workspace)
    disabled = json.loads(cli.run("memory", "configure", "--generate-memories", "off", "--json"))
    entry = {"key": "test-target", "title": "Test target", "text": "Use Kestrel.", "source_item_ids": [evidence]}
    script = tmp_path / "memory-model.json"
    script.write_text(json.dumps([{"content": json.dumps({"entries": [entry]})}] * 2), encoding="utf-8")
    store = Store(cli.db)
    try:
        cli.run("host", "start", "--scripted", str(script), "--enable-memory")
        assert cli.status_in("running") is not None
        assert get_metadata(store, JOB_KEY) is None
        assert _allocations(store) == []
        enabled = json.loads(cli.run(
            "memory", "configure", "--generate-memories", "on",
            "--expected-version", str(disabled["version"]), "--json",
        ))
        job = _wait_for(lambda: row if (row := _job(store)).get("status") == "done" else None)
        assert job["memory_version"] == enabled["version"]
        assert [item.turn_id for item in _allocations(store)] == [anchor, anchor]
        status = json.loads(cli.run("memory", "status", "--json"))
        assert status["generate_memories"] and status["version"] == enabled["version"] + 1
        assert [entry["key"] for entry in status["entries"]] == ["test-target"]
    finally:
        try:
            if cli.status_in("running") is not None:
                cli.run("host", "stop")
        finally:
            store.close()


def test_configuration_change_during_source_selection_prevents_job_admission(
    workspace: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _source_history(workspace)
    original = memory_module._source

    def select_then_disable(store: Store, *args, **kwargs):
        selected = original(store, *args, **kwargs)
        assert selected is not None
        writer = Store(store.db_path)
        try:
            memory_module.configure_memory(writer, generate_memories=False)
        finally:
            writer.close()
        return selected

    monkeypatch.setattr(memory_module, "_source", select_then_disable)

    async def run() -> None:
        session = open_session(workspace, ScriptedAdapter([]), tools=(), thread_id="notes")
        manager = SubagentManager(parent=session, store=session.store)
        try:
            outcome = await run_update(session.store, manager)
            assert outcome.status == "unchanged"
            assert get_metadata(session.store, JOB_KEY) is None
            assert _allocations(session.store) == []
        finally:
            await manager.aclose()
            await session.aclose()

    asyncio.run(run())


@pytest.mark.parametrize("reenable", [False, True])
def test_configure_generate_off_rejects_in_flight_result(tmp_path: Path, reenable: bool) -> None:
    cli = HostCLI(tmp_path)
    anchor, evidence = _source_history(cli.workspace)
    answer = json.dumps({"entries": [{
        "key": "test-target", "title": "Test target", "text": "Use Kestrel.",
        "source_item_ids": [evidence],
    }]})

    async def run() -> None:
        consolidation_started = asyncio.Event()
        release_consolidation = asyncio.Event()
        requests = 0

        class GatedAdapter(ScriptedAdapter):
            async def stream(self, request):
                nonlocal requests
                requests += 1
                if requests == 2:
                    consolidation_started.set()
                    await release_consolidation.wait()
                async for event in super().stream(request):
                    yield event

        adapter = GatedAdapter([_response(answer), _response(answer)])
        session = open_session(cli.workspace, adapter, tools=(), thread_id="notes")
        manager = SubagentManager(parent=session, store=session.store)
        retained = remember_memory(session.store, key="explicit", text="Keep this entry.")
        task = asyncio.create_task(run_update(session.store, manager))
        try:
            await asyncio.wait_for(consolidation_started.wait(), timeout=5)
            lease = get_metadata(session.store, LEASE_KEY)
            assert lease is not None
            changed = json.loads(await asyncio.to_thread(
                cli.run, "memory", "configure", "--generate-memories", "off", "--json",
            ))
            assert changed["version"] == retained.version + 1 and changed["generate_memories"] is False
            view = memory_module.read_memory_status(session.store, session.tools)
            assert view.version == changed["version"] and view.generate_memories is False
            assert view.job.in_flight and view.job.lease_active
            assert get_metadata(session.store, LEASE_KEY) == lease

            if reenable:
                changed = json.loads(await asyncio.to_thread(
                    cli.run, "memory", "configure", "--generate-memories", "on", "--json",
                ))
            release_consolidation.set()
            outcome = await asyncio.wait_for(task, timeout=5)
            assert outcome.status == "failed"
            assert outcome.error_message == "workspace memory changed before commit"
            current = memory_module.read_memory_status(session.store, session.tools)
            assert current.version == changed["version"] and current.generate_memories is reenable
            assert [entry.key for entry in current.entries] == ["explicit"]
            assert current.job.status == "failed" and not current.job.lease_active
            assert len(current.job.turn_ids) == requests == 2
            assert [item.turn_id for item in _allocations(session.store)] == [anchor, anchor]
            history = memory_module.explain_memory(session.store, key="explicit", version=retained.version)
            assert history.entry is not None and history.total_changes == 1
        finally:
            release_consolidation.set()
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            await manager.aclose()
            await session.aclose()

    asyncio.run(run())


@pytest.mark.parametrize("boundary", ["before-commit", "after-commit"])
def test_sigkill_cannot_split_memory_registration_from_child_allocation(workspace: Path, boundary: str) -> None:
    _source_history(workspace)
    code = """
import asyncio, os, signal, sys
from pathlib import Path
from praxis.core import agents
from praxis.core.agents import SubagentManager
from praxis.core.budget import BudgetTracker
from praxis.core.memory import run_update
from praxis.interfaces.sdk import ScriptedAdapter, open_session

def kill():
    os.kill(os.getpid(), signal.SIGKILL)

if sys.argv[2] == 'before-commit':
    create_turn_tx = agents.create_turn_tx
    def create_and_kill(*args, **kwargs):
        create_turn_tx(*args, **kwargs)
        kill()
    agents.create_turn_tx = create_and_kill
else:
    commit_if_current = BudgetTracker.commit_if_current
    def commit_and_kill(self, *args, **kwargs):
        committed = commit_if_current(self, *args, **kwargs)
        if committed:
            kill()
        return committed
    BudgetTracker.commit_if_current = commit_and_kill

session = open_session(Path(sys.argv[1]), ScriptedAdapter([]), tools=(), thread_id='notes')
asyncio.run(run_update(session.store, SubagentManager(parent=session, store=session.store)))
"""
    completed = subprocess.run([sys.executable, "-c", code, str(workspace), boundary], timeout=15)
    assert completed.returncode == -signal.SIGKILL
    store = Store(workspace / ".praxis" / "praxis.sqlite")
    try:
        recorded = _job(store)["turn_ids"]
        allocations = _allocations(store)
        children = [turn for turn in list_turns(store) if turn.binding.get("memory_maintenance")]
        if boundary == "before-commit":
            assert recorded == [] and allocations == [] and children == []
        else:
            assert len(recorded) == len(allocations) == len(children) == 1
            assert allocations[0].payload["child_root_turn_id"] == children[0].turn_id == recorded[0]
            assert [item.kind for item in store.read_turn_items(recorded[0])] == [ItemKind.USER_MESSAGE]
    finally:
        store.close()


@pytest.mark.parametrize("rival", ["lease", "job"])
def test_competing_owner_or_job_revision_rolls_back_entire_admission(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, rival: str,
) -> None:
    _source_history(workspace)
    adapter = ScriptedAdapter([_response('{"entries":[]}')])
    session = open_session(workspace, adapter, tools=(), thread_id="notes")
    manager = SubagentManager(parent=session, store=session.store)
    other = Store(session.store.db_path)
    started_at = time.time()
    commit_if_current = BudgetTracker.commit_if_current
    lease_id = ""

    def compete(self, snapshot, write):
        nonlocal lease_id
        if rival == "lease":
            takeover = claim_lease(other, owner="rival", now=started_at + MEMORY_LEASE_SECONDS + 1)
            assert takeover is not None
            lease_id = takeover.lease_id
        else:
            raw = get_metadata(other, JOB_KEY)
            replacement = {**_job(other), "source_revision": "competing-source-revision"}
            assert other.transact(lambda conn: cas_put_metadata(conn, JOB_KEY, raw, json.dumps(replacement)))
        return commit_if_current(self, snapshot, write)

    monkeypatch.setattr(BudgetTracker, "commit_if_current", compete)

    async def run() -> None:
        try:
            result = await run_update(session.store, manager, now=started_at)
            assert result.status == "failed"
            assert result.error_message == (
                "memory lease is no longer owned" if rival == "lease" else "memory job changed before write"
            )
            assert _job(other)["turn_ids"] == [] and _allocations(other) == []
            assert len(list_turns(other)) == 1 and adapter.last_request is None
            assert all(not other.read_items(thread) for thread in other.list_threads() if thread != "notes")
            if rival == "lease":
                assert json.loads(get_metadata(other, LEASE_KEY) or "{}")["lease_id"] == lease_id
            else:
                assert _job(other)["source_revision"] == "competing-source-revision"
        finally:
            await manager.aclose()
            await session.aclose()
            other.close()

    asyncio.run(run())


@pytest.mark.parametrize("tool_state", ["none", "unknown", "reconciled"])
def test_aged_interrupted_sibling_releases_completed_evidence_only(workspace: Path, tool_state: str) -> None:
    anchor, _ = _source_history(workspace)
    scripted = ScriptedAdapter([_response('{"entries":[]}')])
    session = open_session(workspace, scripted, tools=(), thread_id="notes")
    manager = SubagentManager(parent=session, store=session.store)
    interrupted = make_turn(session.store, "interrupted", "notes")
    recorded = append_history(
        session.store,
        "notes",
        interrupted.turn_id,
        [
            ItemEntry(ItemKind.USER_MESSAGE, {"text": "Incomplete transcript sentinel"}),
            *(
                [
                    ItemEntry(
                        ItemKind.MODEL_RESPONSE,
                        {"tool_calls": [{"type": "tool_call", "call_id": "c", "name": "write", "input": {}}]},
                    ),
                    ItemEntry(ItemKind.TOOL_DISPATCH, {"call_id": "c", "name": "write"}),
                    ItemEntry(ItemKind.TOOL_RESULT, {"call_id": "c", "name": "write", "status": "outcome_unknown"}),
                ]
                if tool_state != "none"
                else []
            ),
        ],
    )

    async def run() -> None:
        try:
            before = await run_update(session.store, manager, now=interrupted.updated_at + 1)
            assert before.status != "updated"
            if tool_state == "reconciled":
                session.store.append_items(
                    "notes",
                    interrupted.turn_id,
                    [
                        ItemEntry(
                            ItemKind.TOOL_RESULT,
                            {
                                "call_id": "c",
                                "declaration_seq": recorded[1].seq,
                                "dispatch_id": recorded[2].item_id,
                                "resolves_seq": recorded[3].seq,
                                "status": "ok",
                                "output": None,
                            },
                        ),
                    ],
                )
            after = await run_update(session.store, manager, now=interrupted.updated_at + MEMORY_RETRY_SECONDS + 1)
            if tool_state == "unknown":
                assert after.status != "updated"
                assert scripted.last_request is None and _allocations(session.store) == []
            else:
                assert after.status == "updated"
                dispatch = scripted.last_request
                assert dispatch is not None and "Kestrel" in dispatch.serialized_json
                assert "Incomplete transcript sentinel" not in dispatch.serialized_json
                assert [item.turn_id for item in _allocations(session.store)] == [anchor]
        finally:
            await manager.aclose()
            await session.aclose()

    asyncio.run(run())


def test_proven_pre_wire_budget_denial_does_not_block_other_memory_sources(tmp_path: Path) -> None:
    cli = HostCLI(tmp_path)
    _source_history(cli.workspace, thread="small-budget", budget=Limits(tokens=400))
    _source_history(cli.workspace)
    script = tmp_path / "bounded-model.json"
    script.write_text(json.dumps([{
        "content": '{"entries":[]}', "usage": {"input_tokens": 300},
    }]), encoding="utf-8")
    store = Store(cli.db)
    try:
        cli.run("host", "start", "--scripted", str(script), "--enable-memory")
        _wait_for(lambda: True if _job(store).get("status") == "done" else None, timeout=15)
        job = _job(store)
        assert job["source_thread"] == "notes"
        refused = job["sources"]["small-budget"]
        assert refused["status"] == "failed"
        (child_id,) = refused["turn_ids"]
        child = get_turn(store, child_id)
        assert child is not None and child.status == "failed"
        items = store.read_turn_items(child_id)
        assert items[-1].payload["reason"] == "budget_exhausted"
        assert not any(item.kind == ItemKind.MODEL_BUDGET_DISPATCH for item in items)
        assert not any(item.kind == ItemKind.MODEL_RESPONSE for item in items)
        (healthy_id,) = job["turn_ids"]
        assert any(item.kind == ItemKind.MODEL_BUDGET_DISPATCH for item in store.read_turn_items(healthy_id))
    finally:
        try:
            if cli.status_in("running") is not None:
                cli.run("host", "stop")
        finally:
            store.close()


def test_source_with_no_child_grant_does_not_stall_idle_host(tmp_path: Path) -> None:
    cli = HostCLI(tmp_path)
    _source_history(cli.workspace, thread="no-child-grant", budget=Limits(steps=1))
    _source_history(cli.workspace)
    script = tmp_path / "bounded-model.json"
    script.write_text(json.dumps([{"content": '{"entries":[]}'}]), encoding="utf-8")
    store = Store(cli.db)
    try:
        cli.run("host", "start", "--scripted", str(script), "--enable-memory")
        refused = _wait_for(lambda: _job(store).get("sources", {}).get("no-child-grant"), timeout=5)
        assert refused["status"] == "failed"
        first_job = json.loads(get_metadata(store, f"{JOB_KEY}:1") or "{}")
        assert first_job["error_type"] == "ChildGrantError"
        assert refused["retry_after"] > time.time() and refused["turn_ids"] == []
        assert _allocations(store, "no-child-grant") == []
        _wait_for(lambda: True if _job(store).get("status") == "done" else None, timeout=5)
        job = _job(store)
        assert job["source_thread"] == "notes"
        (healthy_id,) = job["turn_ids"]
        assert any(item.kind == ItemKind.MODEL_BUDGET_DISPATCH for item in store.read_turn_items(healthy_id))
    finally:
        try:
            if cli.status_in("running") is not None:
                cli.run("host", "stop")
        finally:
            store.close()


def test_resolved_older_turn_is_learned_once_after_later_turn(workspace: Path) -> None:
    db = workspace / ".praxis" / "praxis.sqlite"
    db.parent.mkdir()
    store = Store(db)
    interrupted = make_turn(store, "interrupted", "notes")
    store.append_items("notes", interrupted.turn_id, [
        ItemEntry(ItemKind.USER_MESSAGE, {"text": "Recovered-history sentinel"}),
    ])
    store.close()
    _source_history(workspace)
    now = interrupted.updated_at + MEMORY_RETRY_SECONDS + 1
    adapter = ScriptedAdapter([_response('{"entries":[]}')] * 2)

    async def learn(status: str = "updated") -> str:
        session = open_session(workspace, adapter, tools=(), thread_id="default")
        manager = SubagentManager(parent=session, store=session.store)
        try:
            assert (await run_update(session.store, manager, now=now)).status == status
            assert adapter.last_request is not None
            return adapter.last_request.serialized_json
        finally:
            await manager.aclose()
            await session.aclose()

    first = asyncio.run(learn())
    assert "Kestrel" in first and "Recovered-history sentinel" not in first

    async def resume() -> None:
        session = open_session(workspace, ScriptedAdapter([_response("Resolution confirmed.")]), thread_id="notes")
        try:
            assert (await session.resume(interrupted.turn_id, confirm=True)).status == TurnStatus.COMPLETED
        finally:
            await session.aclose()

    asyncio.run(resume())
    second = asyncio.run(learn())
    assert second.count("Recovered-history sentinel") == 1 and "Kestrel" not in second
    asyncio.run(learn("unchanged"))
    probe = Store(db)
    try:
        assert len(_allocations(probe)) == 2
    finally:
        probe.close()


def test_legacy_item_cursor_migrates_without_replaying_consumed_history(workspace: Path) -> None:
    _source_history(workspace)
    adapter = ScriptedAdapter([_response('{"entries":[]}')] * 2)

    async def learn() -> None:
        session = open_session(workspace, adapter, tools=(), thread_id="default")
        manager = SubagentManager(parent=session, store=session.store)
        try:
            assert (await run_update(session.store, manager)).status == "updated"
        finally:
            await manager.aclose()
            await session.aclose()

    asyncio.run(learn())
    store = Store(workspace / ".praxis" / "praxis.sqlite")
    try:
        raw = get_metadata(store, JOB_KEY)
        job = _job(store)
        previous = job["sources"]["notes"]
        for field in ("cursor", "next_cursor"):
            previous[field] = {key: previous[field][key] for key in ("item_id", "part", "source_byte_limit")}
        assert store.transact(lambda conn: cas_put_metadata(conn, JOB_KEY, raw, json.dumps(job)))
    finally:
        store.close()
    async def submit() -> None:
        session = open_session(workspace, ScriptedAdapter([_response("Confirmed new material.")]), thread_id="notes")
        try:
            assert (await session.submit("New evidence sentinel")).status == TurnStatus.COMPLETED
        finally:
            await session.aclose()

    asyncio.run(submit())
    asyncio.run(learn())
    assert adapter.last_request is not None
    assert "New evidence sentinel" in adapter.last_request.serialized_json
    assert "Kestrel" not in adapter.last_request.serialized_json


@pytest.mark.parametrize("stage", ["extract", "consolidate"])
def test_competing_source_write_blocks_stale_memory_before_dispatch(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, stage: str,
) -> None:
    anchor, ref = _source_history(workspace)
    entry = {"key": "target", "title": "Target", "text": "Use Kestrel", "source_item_ids": [ref]}
    adapter = ScriptedAdapter([_response(json.dumps({"entries": [entry]}))] * 2)
    session = open_session(workspace, adapter, tools=(), thread_id="default")
    manager = SubagentManager(parent=session, store=session.store)
    other = Store(session.store.db_path)
    commit_if_current = BudgetTracker.commit_if_current
    injected = False
    allowed_count = int(stage == "consolidate")

    def compete(self, snapshot, write):
        nonlocal injected
        if snapshot.path[0].turn_id == anchor and not injected:
            if len(_job(other)["turn_ids"]) == allowed_count:
                other.append_items(
                    "notes",
                    anchor,
                    [
                        ItemEntry(
                            ItemKind.TOOL_RESULT,
                            {
                                "call_id": "rival",
                                "name": "write",
                                "status": "outcome_unknown",
                            },
                        )
                    ],
                )
                injected = True
        return commit_if_current(self, snapshot, write)

    monkeypatch.setattr(BudgetTracker, "commit_if_current", compete)

    async def learn() -> None:
        try:
            outcome = await run_update(session.store, manager)
            assert outcome.status == "failed" and outcome.error_message == "memory source changed during extraction"
            assert injected
            assert len(_job(other)["turn_ids"]) == len(_allocations(other)) == allowed_count
            assert sum(
                item.kind == ItemKind.MODEL_BUDGET_DISPATCH
                for turn in list_turns(other) if turn.binding.get("memory_maintenance")
                for item in other.read_turn_items(turn.turn_id)
            ) == allowed_count
        finally:
            await manager.aclose()
            await session.aclose()
            other.close()

    asyncio.run(learn())


@pytest.mark.parametrize("custom_db", [False, True])
def test_model_visible_memory_requires_the_database_workspace(tmp_path: Path, custom_db: bool) -> None:
    owner, foreign = tmp_path / "owner", tmp_path / "foreign"
    owner.mkdir()
    foreign.mkdir()
    db = tmp_path / "shared.sqlite" if custom_db else owner / ".praxis" / "praxis.sqlite"
    db.parent.mkdir(exist_ok=True)
    _source_history(owner, db_path=db)
    store = Store(db)
    remember_memory(store, key="owner-key", text="Private workspace memory sentinel")
    store.close()

    async def read(workspace: Path, thread: str) -> str:
        adapter = ScriptedAdapter(
            [
                ModelResponse("", (ToolCall("read", "read_memory", {"key": "owner-key"}),), Usage(0, 0), "tool_calls"),
                _response("done"),
            ]
        )
        session = open_session(workspace, adapter, db_path=db, thread_id=thread,
                               options=SessionOptions(enable_memory=True), role="job")
        try:
            assert (await session.submit("Read memory")).status == TurnStatus.COMPLETED
            assert adapter.last_request is not None
            return adapter.last_request.serialized_json
        finally:
            await session.aclose()

    assert "Private workspace memory sentinel" in asyncio.run(read(owner, "owner-root"))
    assert "Private workspace memory sentinel" not in asyncio.run(read(foreign, "foreign-root"))


@pytest.mark.parametrize("rival", [None, "admit_foreign", "publish_foreign", "admit_local", "publish_local"])
def test_custom_memory_scope_is_resolved_outside_the_writer_and_checked_inside(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, rival: str | None,
) -> None:
    db = workspace / "custom.sqlite"
    anchor, _ = _source_history(workspace, db_path=db)
    adapter = ScriptedAdapter([_response('{"entries":[]}')])
    session = open_session(workspace, adapter, db_path=db, tools=(), thread_id="default")
    manager = SubagentManager(parent=session, store=session.store)
    other = Store(db)
    foreign = workspace / "foreign-workspace"
    foreign.mkdir()
    writing = threading.local()
    transact = Store.transact
    resolve = memory_module.resolve_execution_location_tx
    commit_if_current = BudgetTracker.commit_if_current
    competing_write = False

    def insert_competing_root() -> None:
        nonlocal competing_write
        competing_write = True
        root = foreign if rival and rival.endswith("_foreign") else workspace
        create_turn(other, turn_id="rival-root", thread_id="rival",
                    binding={ROOT_WORKSPACE_KEY: str(root.resolve())})
        other.append_items("rival", "rival-root", [ItemEntry(ItemKind.USER_MESSAGE, {"text": "another thread"})])

    def track_writer(self, fn):
        if (self is session.store and rival and rival.startswith("publish")
                and fn.__name__ == "_commit" and not competing_write):
            insert_competing_root()

        def marked(conn):
            writing.active = True
            try:
                return fn(conn)
            finally:
                writing.active = False

        return transact(self, marked)

    def check_scope_read(conn, turn, db_path):
        assert not getattr(writing, "active", False), "workspace resolution used the SQLite writer"
        return resolve(conn, turn, db_path)

    def compete_at_admission(self, snapshot, write):
        if rival and rival.startswith("admit") and snapshot.path[0].turn_id == anchor and not competing_write:
            insert_competing_root()
        return commit_if_current(self, snapshot, write)

    monkeypatch.setattr(Store, "transact", track_writer)
    monkeypatch.setattr(memory_module, "resolve_execution_location_tx", check_scope_read)
    monkeypatch.setattr(BudgetTracker, "commit_if_current", compete_at_admission)

    async def run() -> None:
        try:
            outcome = await run_update(session.store, manager)
            if rival is not None:
                assert competing_write
            if rival is None or rival.endswith("_local"):
                assert outcome.status == "updated"
                assert len(_allocations(other)) == 1
                assert other.snapshot(lambda conn: read_state_verified(conn, STATE_KEY)) is not None
            else:
                assert outcome.status == "failed" and "memory scope changed" in (outcome.error_message or "")
                assert len(_allocations(other)) == (1 if rival.startswith("publish") else 0)
                assert other.snapshot(lambda conn: read_state_verified(conn, STATE_KEY)) is None
        finally:
            await manager.aclose()
            await session.aclose()
            other.close()

    asyncio.run(run())


@pytest.mark.parametrize("active", [False, True])
def test_memory_children_have_separate_cumulative_count_and_shared_concurrency(workspace: Path, active: bool) -> None:
    anchor, _ = _source_history(workspace)
    session = open_session(workspace, ScriptedAdapter([_response('{"entries":[]}')]), tools=(), thread_id="notes")
    store = session.store
    prior = make_turn(store, "running" if active else "completed", "interactive-child")
    store.append_items("notes", anchor, [ItemEntry(ItemKind.CHILD_ALLOCATION, allocation_payload(
        allocation_id="model-child", parent_turn_id=anchor, child_thread_id=prior.thread_id,
        child_root_turn_id=prior.turn_id, workspace_mode="read_only", workspace=str(workspace),
        grant=Limits(), requested=None, source="model",
    ))])
    manager = SubagentManager(parent=session, store=store, limits_cfg={"max_total": 1, "max_concurrent": 1})

    async def run() -> None:
        try:
            if active:
                with pytest.raises(ChildLimitError, match="concurrent"):
                    await manager.spawn(
                        "extract", source="memory", parent_turn_id=anchor, maintenance_purpose="extract",
                    )
            else:
                child = await manager.spawn(
                    "extract", source="memory", parent_turn_id=anchor, maintenance_purpose="extract",
                )
                with pytest.raises(ValueError, match="no allocation"):
                    await manager.wait(child.child_thread_id)
                assert (await manager.wait(child.child_thread_id, maintenance_anchor=anchor)).state == "done"
        finally:
            await manager.aclose()
            await session.aclose()

    asyncio.run(run())
