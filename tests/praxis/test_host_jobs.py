"""Durable host admission through the SDK and real execution ownership."""

from __future__ import annotations

import asyncio
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from contextvars import ContextVar
from dataclasses import replace
from pathlib import Path
from threading import Event

import pytest

from praxis import composition
from praxis.interfaces import sdk
from praxis.protocol.session import SessionOptions


def _reply(text: str = "done") -> sdk.ModelResponse:
    return sdk.ModelResponse(text, (), sdk.Usage(1, 1), "stop")


def test_enqueue_replays_original_job_and_checks_payload_identity(workspace: Path) -> None:
    with_session = sdk.open_session(workspace, sdk.ScriptedAdapter([]), thread_id="root")
    controls = sdk.open_session_controls(workspace, thread_id="root")
    try:
        jobs = sdk.HostJobs(controls)
        original = jobs.enqueue_start("source:event:1", "first prompt")
        assert original.state == "queued"
        assert original.turn_id is None
        assert jobs.enqueue_start("source:event:1", "first prompt") == original
        with pytest.raises(sdk.HostJobConflictError):
            jobs.enqueue_start("source:event:1", "different prompt")
        assert with_session.turns() == []
        assert jobs.list("queued") == (original,)
    finally:
        controls.close()
        with_session.close()


def test_enqueue_shares_the_callers_transaction(workspace: Path) -> None:
    session = sdk.open_session(workspace, sdk.ScriptedAdapter([]), thread_id="root")
    jobs = sdk.HostJobs(session)

    def register_and_fail(conn):
        jobs.enqueue_start_tx(conn, "delivery:1", "new prompt")
        raise RuntimeError("delivery fact failed")

    try:
        with pytest.raises(RuntimeError, match="delivery fact failed"):
            session.store.transact(register_and_fail)
        assert jobs.get("delivery:1") is None
        queued = session.store.transact(lambda conn: jobs.enqueue_start_tx(conn, "delivery:1", "new prompt"))
        assert jobs.get("delivery:1") == queued
    finally:
        session.close()


@pytest.mark.parametrize("change", ["workspace", "database"])
@pytest.mark.parametrize("driver", ["worker", "sdk"])
def test_queued_start_is_bound_before_its_turn_exists(tmp_path: Path, change: str, driver: str) -> None:
    root = tmp_path / "project"
    root.mkdir()
    db = tmp_path / "host.sqlite"
    with closing(sdk.open_session_controls(root, thread_id="t", db_path=db)) as controls:
        job = sdk.HostJobs(controls).enqueue_start("key", "only here")
    if change == "workspace":
        root.rename(tmp_path / "previous")
        root.mkdir()
    else:
        backup = tmp_path / "copy.sqlite"
        with closing(sqlite3.connect(db)) as source, closing(sqlite3.connect(backup)) as destination:
            source.backup(destination)
        db = backup
    adapter = sdk.ScriptedAdapter([_reply()])
    with closing(sdk.open_session(root, adapter, thread_id="t", db_path=db)) as session:
        jobs = sdk.HostJobs(session)
        if driver == "worker":
            with jobs.claim_queued(job) as owner:
                assert owner is None
        else:
            assert asyncio.run(jobs.run(job.job_id)).state == "rejected"
        rejected = jobs.get("key")
        assert rejected.state == "rejected" and change in rejected.rejection
        assert adapter.last_request is None and not session.turns()
        assert not (root / ".praxis" / "locks" / "t.lock").exists()
    if change == "database":
        with closing(sdk.open_session_controls(root, thread_id="t", db_path=tmp_path / "host.sqlite")) as original:
            assert sdk.HostJobs(original).get("key") == job


def test_queue_checks_the_open_directory_before_creating_lockfiles(tmp_path: Path, monkeypatch) -> None:
    from praxis.core import host_jobs

    root = tmp_path / "project"
    root.mkdir()
    with closing(sdk.open_session_controls(root, thread_id="t", db_path=tmp_path / "host.sqlite")) as controls:
        jobs = sdk.HostJobs(controls)
        job = jobs.enqueue_start("first", "run")
        original = host_jobs.thread_execution_lock

        def swap_before_open(*args, **kwargs):
            root.rename(tmp_path / "original")
            root.mkdir()
            return original(*args, **kwargs)

        monkeypatch.setattr(host_jobs, "thread_execution_lock", swap_before_open)
        with jobs.claim_queued(job) as owner:
            assert owner is None
        assert jobs.get("first").state == "rejected"
        assert not (root / ".praxis").exists()


def test_unbound_legacy_start_requires_a_fresh_request(workspace: Path) -> None:
    with closing(sdk.open_session(workspace, sdk.ScriptedAdapter([_reply()]), thread_id="t")) as session:
        jobs = sdk.HostJobs(session)
        old = jobs.enqueue_start("old", "before upgrade")
        session.store.transact(lambda c: c.execute("DELETE FROM host_job_locations WHERE job_id = ?", (old.job_id,)))
        assert asyncio.run(jobs.run(old.job_id)).state == "rejected"
        assert not session.turns()
        new = jobs.enqueue_start("new", "after upgrade")
        assert asyncio.run(jobs.run(new.job_id)).state == "finished"


def test_thread_order_and_foreground_claim_do_not_block_other_threads(workspace: Path) -> None:
    first = sdk.open_session(workspace, sdk.ScriptedAdapter([_reply(), _reply()]), thread_id="first")
    other = sdk.open_session(workspace, sdk.ScriptedAdapter([_reply()]), thread_id="other")
    try:
        jobs = sdk.HostJobs(first)
        other_jobs = sdk.HostJobs(other)
        one = jobs.enqueue_start("one", "one")
        two = jobs.enqueue_start("two", "two")
        separate = other_jobs.enqueue_start("three", "three")
        assert jobs.list("queued") == (one, two, separate)
        with first.claim_execution():
            assert asyncio.run(jobs.run(one.job_id)) == one
            assert asyncio.run(other_jobs.run(separate.job_id)).state == "finished"
        assert asyncio.run(jobs.run(two.job_id)) == two
        assert asyncio.run(jobs.run(one.job_id)).state == "finished"
        assert asyncio.run(jobs.run(two.job_id)).state == "finished"
        assert [item.payload["text"] for item in first.items() if item.kind == sdk.ItemKind.USER_MESSAGE] == [
            "one", "two",
        ]
    finally:
        first.close()
        other.close()


@pytest.mark.parametrize("phase", ["before", "after"])
def test_restart_replays_only_unaccepted_work(workspace: Path, phase: str) -> None:
    original = sdk.open_session(workspace, sdk.ScriptedAdapter([]), thread_id="root")
    queued = sdk.HostJobs(original).enqueue_start("crash", "run once")
    original.close()
    worker = """
import asyncio
import os
import sys
from pathlib import Path
from praxis.core import session
from praxis.interfaces import sdk

original_create = session.create_turn_tx
def before_commit(*args, **kwargs):
    original_create(*args, **kwargs)
    os._exit(88)

def after_commit(*args, **kwargs):
    os._exit(88)

workspace, job_id, phase = sys.argv[1:]
driver = sdk.open_session(Path(workspace), sdk.ScriptedAdapter([]), thread_id="root")
if phase == 'before':
    session.create_turn_tx = before_commit
else:
    sdk.Session.drive_owned = after_commit
asyncio.run(sdk.HostJobs(driver).run(int(job_id)))
"""
    process = subprocess.run(
        [sys.executable, "-c", worker, str(workspace), str(queued.job_id), phase],
        check=False, capture_output=True, text=True, timeout=20,
    )
    assert process.returncode == 88, process.stderr

    controls = sdk.open_session_controls(workspace, thread_id="root")
    try:
        persisted = sdk.HostJobs(controls).get("crash")
        assert persisted is not None
        if phase == "before":
            assert persisted == queued
            assert controls.turns() == []
            assert controls.items() == []
        else:
            assert persisted.state == "accepted"
            assert [turn.turn_id for turn in controls.turns()] == [persisted.turn_id]
            assert controls.turns()[0].status == "running"
            assert [item.payload["text"] for item in controls.items() if item.kind == "user_message"] == ["run once"]
    finally:
        controls.close()

    adapter = sdk.ScriptedAdapter([_reply()])
    reopened = sdk.open_session(workspace, adapter, thread_id="root")
    try:
        settled = asyncio.run(sdk.HostJobs(reopened).run(queued.job_id))
        assert settled.state == "finished"
        assert len(reopened.turns()) == 1
        assert [item.payload["text"] for item in reopened.items() if item.kind == "user_message"] == ["run once"]
        if phase == "before":
            assert reopened.turns()[0].status == "completed"
        else:
            assert settled.turn_id == persisted.turn_id
            assert reopened.turns()[0].status == "interrupted"
            assert all(item.kind != sdk.ItemKind.MODEL_RESPONSE for item in reopened.items())
    finally:
        reopened.close()


def test_admission_reloads_declared_policy_and_applies_ceiling(workspace: Path) -> None:
    declaration = workspace / ".praxis" / "permissions.json"
    declaration.parent.mkdir()
    allow = sdk.PermissionPolicy(tools=(sdk.ToolRule(pattern="write", decision="allow"),))
    deny = sdk.PermissionPolicy(tools=(sdk.ToolRule(pattern="write", decision="deny"),))
    declaration.write_text(allow.model_dump_json(), encoding="utf-8")
    calls = (sdk.ToolCall("write-one", "write", {"path": "artifact.txt", "content": "never"}),)
    response = sdk.ModelResponse("", calls, sdk.Usage(1, 1), "tool_calls")
    session = sdk.open_session(
        workspace, sdk.ScriptedAdapter([response, _reply(), response, _reply()]), thread_id="root",
    )
    try:
        jobs = sdk.HostJobs(session)
        first = jobs.enqueue_start("policy:1", "queue while allowed")
        declaration.write_text(deny.model_dump_json(), encoding="utf-8")
        assert asyncio.run(jobs.run(first.job_id, ceiling=allow)).state == "finished"
        second = jobs.enqueue_start("policy:2", "allow declaration, deny ceiling")
        declaration.write_text(allow.model_dump_json(), encoding="utf-8")
        assert asyncio.run(jobs.run(second.job_id, ceiling=deny)).state == "finished"
        assert not (workspace / "artifact.txt").exists()
        assert [i.payload["status"] for i in session.items() if i.kind == "tool_result"] == ["denied", "denied"]
    finally:
        session.close()


def _status_seq(session: sdk.Session, turn_id: str) -> int:
    return max(item.seq for item in session.items() if item.turn_id == turn_id and item.kind == "turn_status")


@pytest.mark.parametrize("cut", ["before", "after"])
def test_resume_accepts_input_and_transition_in_one_commit(workspace: Path, cut: str) -> None:
    session = sdk.open_session(
        workspace, sdk.ScriptedAdapter([_reply()]), thread_id="root", options=SessionOptions(budget=sdk.Limits(steps=0))
    )
    try:
        paused = asyncio.run(session.submit("paused by budget"))
        turn_id = paused.turn_id
        assert paused.status == "paused"
        epoch = _status_seq(session, turn_id)
        jobs = sdk.HostJobs(session)
        queued = jobs.enqueue_resume("extend:1", turn_id, status_seq=epoch, extend={"steps": 2})
    finally:
        session.close()
    worker = """
import asyncio
import os
import sys
from pathlib import Path
from praxis.core import statemachine
from praxis.interfaces import sdk

workspace, job_id, cut = sys.argv[1:]
driver = sdk.open_session(Path(workspace), sdk.ScriptedAdapter([]), thread_id="root")

def crash(*args, **kwargs):
    os._exit(88)

if cut == 'before':
    statemachine.write_status_tx = crash
else:
    sdk.Session._classify_and_prepare = crash
asyncio.run(sdk.HostJobs(driver).run(int(job_id)))
"""
    process = subprocess.run(
        [sys.executable, "-c", worker, str(workspace), str(queued.job_id), cut],
        check=False, capture_output=True, text=True, timeout=20,
    )
    assert process.returncode == 88, process.stderr
    controls = sdk.open_session_controls(workspace, thread_id="root")
    try:
        jobs = sdk.HostJobs(controls)
        persisted = jobs.get("extend:1")
        assert persisted is not None and persisted.turn_id == turn_id
        extensions = [i.payload["limits_delta"] for i in controls.items() if i.kind == "budget_extension"]
        if cut == "before":
            assert persisted == queued
            assert extensions == []
            assert controls.status(turn_id).status == "paused"
        else:
            assert persisted.state == "accepted"
            assert extensions == [{"steps": 2}]
            assert controls.status(turn_id).status == "running"
    finally:
        controls.close()


def test_queued_confirm_cannot_authorize_a_later_crash(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def crash(*args, **kwargs):
        raise RuntimeError("crash after admission")

    def crash_once(session, operation):
        with monkeypatch.context() as patch:
            patch.setattr(sdk.Session, "_execute", crash)
            with pytest.raises(RuntimeError, match="crash after admission"):
                asyncio.run(operation())

    old = sdk.open_session(workspace, sdk.ScriptedAdapter([]), thread_id="root")
    crash_once(old, lambda: old.submit("unfinished"))
    turn_id = old.turns()[0].turn_id
    old.close()

    foreground = sdk.open_session(workspace, sdk.ScriptedAdapter([]), thread_id="root")
    first_epoch = _status_seq(foreground, turn_id)
    jobs = sdk.HostJobs(foreground)
    queued = jobs.enqueue_resume("old-confirm", turn_id, status_seq=first_epoch, confirm=True)
    with foreground.claim_execution(turn_id):
        assert asyncio.run(jobs.run(queued.job_id)) == queued
    crash_once(foreground, lambda: foreground.resume(turn_id, confirm=True))
    foreground.close()

    reopened = sdk.open_session(workspace, sdk.ScriptedAdapter([_reply()]), thread_id="root")
    try:
        next_epoch = _status_seq(reopened, turn_id)
        assert next_epoch > first_epoch
        jobs = sdk.HostJobs(reopened)
        assert jobs.enqueue_resume("old-confirm", turn_id, status_seq=first_epoch, confirm=True) == queued
        with pytest.raises(sdk.HostJobInvalidError, match="epoch"):
            jobs.enqueue_resume("new-key-old-epoch", turn_id, status_seq=first_epoch, confirm=True)
        assert asyncio.run(jobs.run(queued.job_id)).state == "rejected"
        assert _status_seq(reopened, turn_id) == next_epoch
        current = jobs.enqueue_resume("new-confirm", turn_id, status_seq=next_epoch, confirm=True)
        assert asyncio.run(jobs.run(current.job_id)).state == "finished"
        assert reopened.status(turn_id).status == "completed"
        assert len([i for i in reopened.items() if i.kind == "user_message"]) == 1
    finally:
        reopened.close()


def test_two_processes_claim_one_job_and_one_turn(workspace: Path) -> None:
    controls = sdk.open_session(workspace, sdk.ScriptedAdapter([]), thread_id="root")
    try:
        queued = sdk.HostJobs(controls).enqueue_start("shared", "exactly one turn")
    finally:
        controls.close()
    worker = """
import asyncio
import sys
from pathlib import Path
from praxis.interfaces import sdk

path, job_id = sys.argv[1:]
adapter = sdk.ScriptedAdapter([sdk.ModelResponse("done", (), sdk.Usage(1, 1), "stop")])
session = sdk.open_session(Path(path), adapter, thread_id="root")
print("ready", flush=True)
sys.stdin.readline()
print(asyncio.run(sdk.HostJobs(session).run(int(job_id))).state, flush=True)
session.close()
"""
    processes = []
    try:
        for _ in range(2):
            processes.append(subprocess.Popen(
                [sys.executable, "-c", worker, str(workspace), str(queued.job_id)],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            ))
        for child in processes:
            assert child.stdout is not None and child.stdout.readline() == "ready\n"
        for child in processes:
            assert child.stdin is not None
            child.stdin.write("\n")
            child.stdin.flush()
        outcomes = []
        for child in processes:
            output, error = child.communicate(timeout=10)
            assert child.returncode == 0, error
            outcomes.append(output.strip())
        assert "finished" in outcomes and set(outcomes) <= {"queued", "accepted", "finished"}
    finally:
        for child in processes:
            if child.poll() is None:
                child.kill()
            child.communicate(timeout=5)
    check = sdk.open_session_controls(workspace, thread_id="root")
    try:
        assert len(check.turns()) == 1
        assert len([i for i in check.items() if i.kind == "user_message"]) == 1
        assert len([i for i in check.items() if i.kind == "model_response"]) == 1
    finally:
        check.close()


def test_first_start_creates_thread_only_with_durable_enqueue(workspace: Path) -> None:
    control = sdk.open_session_controls(workspace, thread_id="new-thread")
    try:
        jobs = sdk.HostJobs(control)
        assert control.store.list_threads() == []

        def register_and_abort(conn):
            jobs.enqueue_start_tx(conn, "aborted", "new thread")
            raise RuntimeError("delivery rejected")

        with pytest.raises(RuntimeError, match="delivery rejected"):
            control.store.transact(register_and_abort)
        assert control.store.list_threads() == []
        assert jobs.get("aborted") is None
        queued = jobs.enqueue_start("committed", "new thread")
        assert queued.thread_id == "new-thread"
        assert control.store.list_threads() == ["new-thread"]
        assert control.turns() == []
    finally:
        control.close()


def test_resume_unblocks_an_older_queued_start(workspace: Path) -> None:
    original = sdk.open_session(
        workspace, sdk.ScriptedAdapter([]), thread_id="root", options=SessionOptions(budget=sdk.Limits(steps=0))
    )
    try:
        paused = asyncio.run(original.submit("paused by budget"))
        assert paused.status == "paused"
        jobs = sdk.HostJobs(original)
        start = jobs.enqueue_start("next-job", "next turn")
        resume = jobs.enqueue_resume(
            "unblock", paused.turn_id, status_seq=_status_seq(original, paused.turn_id), extend={"steps": 2},
        )
    finally:
        original.close()
    session = sdk.open_session(workspace, sdk.ScriptedAdapter([_reply(), _reply()]), thread_id="root")
    try:
        jobs = sdk.HostJobs(session)
        assert asyncio.run(jobs.run(start.job_id)) == start
        assert asyncio.run(jobs.run(resume.job_id)).state == "finished"
        assert session.status(paused.turn_id).status == "completed"
        finished = asyncio.run(jobs.run(start.job_id))
        assert finished.state == "finished"
        assert finished.turn_id not in (None, paused.turn_id)
    finally:
        session.close()


def test_resume_job_requires_authority_from_current_recorded_approval(workspace: Path) -> None:
    declaration = workspace / ".praxis" / "permissions.json"
    declaration.parent.mkdir()
    ask = sdk.PermissionPolicy(tools=(sdk.ToolRule(pattern="write", decision="ask"),))
    declaration.write_text(ask.model_dump_json(), encoding="utf-8")
    call = sdk.ToolCall("write-approved", "write", {"path": "allowed.txt", "content": "once"})
    response = sdk.ModelResponse("", (call,), sdk.Usage(1, 1), "tool_calls")
    session = sdk.open_session(workspace, sdk.ScriptedAdapter([response, _reply()]), thread_id="root")
    controls = sdk.open_session_controls(workspace, thread_id="root")
    try:
        paused = asyncio.run(session.submit("ask before writing"))
        request_seq = paused.pending_approvals[0].request_seq
        status_seq = _status_seq(controls, paused.turn_id)
        jobs = sdk.HostJobs(controls)

        def enqueue():
            return jobs.enqueue_resume(
                "approval", paused.turn_id, status_seq=status_seq, approval_request_seq=request_seq,
            )

        with pytest.raises(sdk.HostJobInvalidError, match="unconsumed decision"):
            enqueue()
        controls.record_approval(paused.turn_id, request_seq, "allow")
        queued = enqueue()
        assert not (workspace / "allowed.txt").exists()
        finished = asyncio.run(sdk.HostJobs(session).run(queued.job_id))
        assert finished.state == "finished"
        assert enqueue() == finished
        assert (workspace / "allowed.txt").read_text(encoding="utf-8") == "once"
        assert len([item for item in controls.items() if item.kind == "approval_consumed"]) == 1
    finally:
        controls.close()
        session.close()


def test_store_writer_syncs_commits_to_wal(workspace: Path) -> None:
    controls = sdk.open_session_controls(workspace, thread_id="root")

    def inspect(conn: sqlite3.Connection) -> tuple[str, int]:
        return str(conn.execute("PRAGMA journal_mode").fetchone()[0]), int(
            conn.execute("PRAGMA synchronous").fetchone()[0]
        )

    try:
        assert controls.store.transact(inspect) == ("wal", 2)  # SQLite FULL
    finally:
        controls.close()


@pytest.mark.parametrize(("operation", "valid_update"), [("start", True), ("resume", True), ("start", False)])
def test_policy_change_while_waiting_to_admit_is_rechecked(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, operation: str, valid_update: bool,
) -> None:
    declaration = workspace / ".praxis" / "permissions.json"
    declaration.parent.mkdir()
    initial = sdk.PermissionPolicy(
        tools=(sdk.ToolRule(pattern="write", decision="allow" if operation == "start" else "ask"),),
    )
    deny = sdk.PermissionPolicy(tools=(sdk.ToolRule(pattern="write", decision="deny"),))
    declaration.write_text(initial.model_dump_json(), encoding="utf-8")
    call = sdk.ToolCall("pause", "write", {"path": "blocked.txt", "content": "must not run"})
    response = sdk.ModelResponse("", (call,), sdk.Usage(1, 1), "tool_calls")
    session = sdk.open_session(workspace, sdk.ScriptedAdapter([response, _reply()]), thread_id="root")
    policy_loaded = Event()
    real_load = composition.resolve_declared_policy

    def observe_load(root: Path, explicit: sdk.PermissionPolicy | None) -> sdk.PermissionPolicy:
        policy = real_load(root, explicit)
        policy_loaded.set()
        return policy

    try:
        jobs = sdk.HostJobs(session)
        if operation == "start":
            queued = jobs.enqueue_start("wait-for-writer", "write a file")
        else:
            paused = asyncio.run(session.submit("write a file"))
            request = paused.pending_approvals[0].request_seq
            session.record_approval(paused.turn_id, request, "allow")
            queued = jobs.enqueue_resume(
                "wait-for-writer", paused.turn_id, status_seq=_status_seq(session, paused.turn_id),
                approval_request_seq=request,
            )
        monkeypatch.setattr(composition, "resolve_declared_policy", observe_load)
        with ThreadPoolExecutor(max_workers=1) as pool, closing(
            sqlite3.connect(session.store.db_path, isolation_level=None)
        ) as competing:
            competing.execute("BEGIN IMMEDIATE")
            worker = pool.submit(lambda: asyncio.run(jobs.run(queued.job_id)))
            try:
                assert policy_loaded.wait(timeout=3)
                row = competing.execute("SELECT state FROM host_jobs WHERE job_id = ?", (queued.job_id,)).fetchone()
                assert row == ("queued",)
                declaration.write_text(deny.model_dump_json() if valid_update else "{", encoding="utf-8")
            finally:
                competing.execute("ROLLBACK")
            if valid_update:
                finished = worker.result(timeout=5)
                assert finished.state == "finished"
                assert [item.payload["status"] for item in session.items() if item.kind == "tool_result"] == ["denied"]
            else:
                with pytest.raises(ValueError, match="cannot load policy file"):
                    worker.result(timeout=5)
                accepted = jobs.get(queued.request_key)
                assert accepted is not None and accepted.state == "accepted" and accepted.turn_id is not None
                assert session.status(accepted.turn_id).status == "running"
                assert all(item.kind != "model_response" for item in session.items())
        assert not (workspace / "blocked.txt").exists()
    finally:
        session.close()

    if not valid_update:
        declaration.write_text(initial.model_dump_json(), encoding="utf-8")
        reopened = sdk.open_session(workspace, sdk.ScriptedAdapter([]), thread_id="root")
        try:
            recovered = asyncio.run(sdk.HostJobs(reopened).run(queued.job_id))
            assert recovered.state == "finished" and recovered.turn_id == accepted.turn_id
            assert recovered.turn_id is not None
            assert reopened.status(recovered.turn_id).status == "interrupted"
            assert all(item.kind != "model_response" for item in reopened.items())
        finally:
            reopened.close()


@pytest.mark.parametrize("background", [False, True])
def test_root_binding_uses_the_adapters_execution_context(workspace: Path, background: bool) -> None:
    model = ContextVar("test_model_alias", default="fallback")

    class ContextAdapter(sdk.ScriptedAdapter):
        def build_request(self, messages, tools, settings):
            request = replace(super().build_request(messages, tools, settings), model=model.get())
            self.last_request = request
            return request

    adapter = ContextAdapter([_reply()])
    session = sdk.open_session(workspace, adapter, thread_id="root")

    async def submit() -> str:
        token = model.set("caller-selected")
        try:
            if background:
                jobs = sdk.HostJobs(session)
                queued = jobs.enqueue_start("context", "start")
                finished = await jobs.run(queued.job_id)
                assert finished.turn_id is not None
                return finished.turn_id
            return (await session.submit("start")).turn_id
        finally:
            model.reset(token)

    try:
        turn_id = asyncio.run(submit())
        assert adapter.last_request is not None and adapter.last_request.model == "caller-selected"
        assert session.status(turn_id).binding["model"] == adapter.last_request.model
    finally:
        session.close()
