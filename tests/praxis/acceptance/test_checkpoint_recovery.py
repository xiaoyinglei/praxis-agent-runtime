"""Checkpoint evidence at public session boundaries."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import time
from pathlib import Path

import pytest

from praxis.adapters.sandbox.base import probe_backend
from praxis.adapters.workspaces.checkpoints import ShadowCheckpoints
from praxis.core.locks import WorkspaceWriteLock
from praxis.interfaces.sdk import (
    ItemKind,
    ModelResponse,
    PermissionPolicy,
    ScriptedAdapter,
    ToolCall,
    ToolRule,
    TurnStatus,
    Usage,
    open_session,
    open_session_controls,
)
from praxis.process_identity import process_birth_identity
from praxis.protocol.floor import command_jobs_dir
from praxis.store.log import read_committed_command_result
from praxis.tools.builtins import command_sessions as command_sessions_module
from praxis.tools.builtins.command_sessions import CommandSessionError, CommandSessions
from praxis.tools.builtins.process import mark_command_observed
from tests.praxis.acceptance.test_durable_process_jobs import _kill_fixture_group
from tests.praxis.acceptance.test_kill9_command_inflight import _tool_resp
from tests.praxis.acceptance.test_kill9_resume import (
    RESP_DONE,
    _cleanup,
    _kill9,
    _open_store,
    _prepare,
    _response,
    _start_child,
    _wait_for,
)


@pytest.mark.skipif(not probe_backend().available, reason="no sandbox backend")
def test_sandboxed_sdk_bash_can_write_a_rewound_file(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    note = workspace / "note.txt"
    note.write_text("before", encoding="utf-8")
    checkpoints = ShadowCheckpoints(workspace)
    with WorkspaceWriteLock(workspace) as lock:
        assert lock.try_acquire()
        target = checkpoints.snapshot(lock.fd, trigger="pre_write", origin_id="turn-1")
        note.write_text("after", encoding="utf-8")
        preview = checkpoints.preview(target.checkpoint_id)
        rewind = checkpoints.restore(
            lock.fd, target.checkpoint_id, preview.preview_id, operation_id="rewind",
            record_intent=lambda _: None,
        )
    assert rewind.paths[0].status == "applied"
    adapter = ScriptedAdapter(
        [
            ModelResponse(
                content="",
                tool_calls=(
                    ToolCall(
                        "shell",
                        "bash",
                        {
                            "command": "printf '+shell' >> note.txt",
                            "yield_time_seconds": 1,
                        },
                    ),
                ),
                usage=Usage(1, 1),
                finish_reason="tool_calls",
            ),
            ModelResponse(content="done", tool_calls=(), usage=Usage(1, 1), finish_reason="stop"),
        ]
    )

    async def drive() -> None:
        session = open_session(
            workspace, adapter, thread_id="same-workspace",
            policy=PermissionPolicy(tools=(ToolRule(pattern="bash", decision="allow"),)),
        )
        try:
            result = await session.submit("Run the write command")
            if result.status is TurnStatus.PAUSED:
                result = await session.resume(result.turn_id, approval={"shell": "allow"})
            assert result.status is TurnStatus.COMPLETED
            receipt, = [item for item in session.items() if item.kind == ItemKind.TOOL_RESULT]
            assert receipt.payload["status"] == "ok", receipt.payload
        finally:
            await session.aclose()

    asyncio.run(drive())
    assert note.read_text(encoding="utf-8") == "before+shell"


def test_checkpoint_is_bound_to_the_approved_write_and_survives_reopening(tmp_path: Path) -> None:
    workspace = tmp_path / "repo"
    workspace.mkdir()
    target = workspace / "note.txt"
    target.write_text("original", encoding="utf-8")
    adapter = ScriptedAdapter(
        [
            _response(_tool_resp("before", "read", {"path": target.name})),
            ModelResponse(
                content="",
                tool_calls=(ToolCall("update", "write", {"path": "note.txt", "content": "edited"}),),
                usage=Usage(1, 1),
                finish_reason="tool_calls",
            ),
            _response(_tool_resp("current", "read", {"path": target.name})),
            _response(_tool_resp("retry", "write", {"path": target.name, "content": "edited"})),
            ModelResponse(content="done", tool_calls=(), usage=Usage(1, 1), finish_reason="stop"),
        ]
    )
    policy = PermissionPolicy(tools=(ToolRule(pattern="write", decision="ask"),))

    async def drive() -> str:
        session = open_session(workspace, adapter, thread_id="checkpoint", policy=policy)
        try:
            paused = await session.submit("Edit the note")
            assert paused.status is TurnStatus.PAUSED
            assert session.checkpoints() == ()
            assert target.read_text(encoding="utf-8") == "original"
            # The checkpoint must describe the authorized pre-write state even if
            # a user saves another version while the approval is waiting.
            target.write_text("saved while waiting", encoding="utf-8")
            again = await session.resume(paused.turn_id, approval={"update": "allow"})
            assert again.status is TurnStatus.PAUSED and again.pending_approvals[0].call_id == "retry"
            assert target.read_text(encoding="utf-8") == "saved while waiting"
            rejected, = [i for i in session.items() if i.kind == ItemKind.TOOL_RESULT
                         and i.payload["call_id"] == "update"]
            assert rejected.payload["error"]["code"] == "write_conflict"
            result = await session.resume(paused.turn_id, approval={"retry": "allow"})
            assert result.status is TurnStatus.COMPLETED
            assert target.read_text(encoding="utf-8") == "edited"
            checkpoints = session.checkpoints()
            assert [entry.checkpoint_id for entry in checkpoints] == [
                i.payload["checkpoint"]["checkpoint_id"]
                for i in session.items()
                if i.kind == ItemKind.TOOL_DISPATCH and i.payload["name"] == "write"
            ]
            checkpoint = checkpoints[-1]
            (call,) = [
                i for i in session.items() if i.kind == ItemKind.TOOL_DISPATCH and i.payload["call_id"] == "retry"
            ]
            assert call.payload["checkpoint"]["checkpoint_id"] == checkpoint.checkpoint_id
            return checkpoint.checkpoint_id
        finally:
            await session.aclose()

    checkpoint_id = asyncio.run(drive())
    control = open_session_controls(workspace, thread_id="checkpoint", read_only=True)
    try:
        assert tuple(item.checkpoint_id for item in control.checkpoints()) == tuple(
            i.payload["checkpoint"]["checkpoint_id"]
            for i in control.items()
            if i.kind == ItemKind.TOOL_DISPATCH and i.payload["name"] == "write"
        )
        preview = asyncio.run(control.checkpoint_preview(checkpoint_id))
        change, = preview.changes
        assert change.path == "note.txt"
        assert change.before is not None and change.after is not None
        assert change.before.blob_id != change.after.blob_id
    finally:
        control.close()


def test_pre_write_checkpoint_survives_sigkill_before_tool_effect(tmp_path: Path) -> None:
    workspace = _prepare(tmp_path, "checkpoint-sigkill")
    original = workspace / "original.txt"
    original.write_text("original", encoding="utf-8")
    draft = _tool_resp("write", "write", {"path": original.name, "content": "never written"})
    writer = _start_child(tmp_path, workspace, [draft, RESP_DONE], "writer", "hold-write")
    store = _open_store(workspace)
    try:
        items = _wait_for(
            store,
            "writer",
            writer,
            lambda entries: any(item.kind == ItemKind.TOOL_DISPATCH for item in entries),
            "the checkpoint and write dispatch to be recorded",
        )
        dispatch = next(item for item in items if item.kind == ItemKind.TOOL_DISPATCH)
        assert dispatch.turn_id is not None
        checkpoint_id = dispatch.payload["checkpoint"]["checkpoint_id"]
        _kill9(writer)
        assert writer.returncode == -9
        assert original.read_text(encoding="utf-8") == "original"
        session = open_session(workspace, ScriptedAdapter([]), thread_id="writer")
        try:
            assert session.result(dispatch.turn_id).status is TurnStatus.INTERRUPTED
            assert tuple(receipt.checkpoint_id for receipt in session.checkpoints()) == (checkpoint_id,)
            assert asyncio.run(session.checkpoint_preview(checkpoint_id)).changes == ()
        finally:
            session.close()
    finally:
        _cleanup(writer, store)


@pytest.mark.skipif(not probe_backend().available, reason="no sandbox backend")
def test_fixed_search_worker_reads_while_another_turn_holds_the_write_lease(tmp_path: Path) -> None:
    workspace = _prepare(tmp_path, "checkpoint-read")
    (workspace / "original.txt").write_text("search needle\n", encoding="utf-8")
    write = _tool_resp("write", "write", {"path": "pending.txt", "content": "pending"})
    writer = _start_child(tmp_path, workspace, [write, RESP_DONE], "writer", "hold-write")
    store = _open_store(workspace)
    try:
        _wait_for(
            store,
            "writer",
            writer,
            lambda entries: any(item.kind == ItemKind.TOOL_DISPATCH for item in entries),
            "the writer to acquire the workspace lease",
        )
        search = _tool_resp("search", "search_text", {"pattern": "needle", "path": "original.txt"})
        reader = _start_child(tmp_path, workspace, [search, RESP_DONE], "reader", "search-read-only")
        try:
            stdout, stderr = reader.communicate(timeout=8)
            assert reader.returncode == 1 and json.loads(stdout)["status"] == "completed", stderr
            result = next(item for item in store.read_items("reader") if item.kind == ItemKind.TOOL_RESULT)
            assert result.payload["status"] == "ok"
            assert "original.txt:1: search needle" in result.payload["output"]["text"]
            assert not (workspace / "pending.txt").exists()
        finally:
            if reader.poll() is None:
                reader.kill()
                reader.wait(timeout=5)
    finally:
        _cleanup(writer, store)


@pytest.mark.skipif(not probe_backend().available, reason="no sandbox backend")
@pytest.mark.parametrize("kill_worker", [False, True])
def test_retained_command_receipt_settles_the_exact_interrupted_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kill_worker: bool,
) -> None:
    monkeypatch.setattr(command_sessions_module, "_MAX_RETAINED", 1)
    workspace = _prepare(tmp_path, "command-receipt")
    command = _tool_resp("writer", "bash", {
        "command": (
            "printf x >> proof.txt; while :; do sleep .05; done"
            if kill_worker else "printf x >> proof.txt; printf 'worker finished'"
        ),
        "yield_time_seconds": 0.2 if kill_worker else 1,
    })
    process = _start_child(tmp_path, workspace, [command, RESP_DONE], "writer", "hold-command-result")
    store = _open_store(workspace)
    registered = None
    try:
        items = _wait_for(
            store,
            "writer",
            process,
            lambda entries: any(item.kind == ItemKind.TOOL_DISPATCH for item in entries),
            "the command dispatch to be recorded",
        )
        dispatch = next(item for item in items if item.kind == ItemKind.TOOL_DISPATCH)
        turn_id = dispatch.turn_id
        assert turn_id is not None
        job = command_jobs_dir() / CommandSessions(workspace).workspace_scope() / f"cmd_{dispatch.item_id}"
        marker = job.parent.parent / f"{job.name}.json"
        deadline = time.monotonic() + 10
        if kill_worker:
            while not (workspace / "proof.txt").exists():
                assert process.poll() is None and time.monotonic() < deadline, "worker did not start"
                time.sleep(0.02)
            registered = json.loads(marker.read_bytes())
            worker_pid, birth = registered["host_pid"], registered["owner_birth"]
            assert process_birth_identity(worker_pid) == birth
        else:
            while not ((job / "observed.json").exists() and not marker.exists()):
                assert process.poll() is None and time.monotonic() < deadline, "worker did not settle"
                time.sleep(0.02)
            assert (job / "result.json").exists()
        assert all(item.kind != ItemKind.TOOL_RESULT for item in store.read_items("writer"))
        _kill9(process)
        assert process.returncode == -9

        async def fill_cache(thread: str) -> str | None:
            adapter = ScriptedAdapter(
                [
                    ModelResponse(
                        content="",
                        tool_calls=(
                            ToolCall(
                                "fill",
                                "bash",
                                {
                                    "command": "printf contender",
                                    "yield_time_seconds": 1,
                                },
                            ),
                        ),
                        usage=Usage(1, 1),
                        finish_reason="tool_calls",
                    ),
                    ModelResponse(content="done", tool_calls=(), usage=Usage(1, 1), finish_reason="stop"),
                ]
            )
            session = open_session(
                workspace, adapter, thread_id=thread,
                policy=PermissionPolicy(tools=(ToolRule(pattern="bash", decision="allow"),)),
            )
            try:
                result = await session.submit("start one more command")
                if result.status is TurnStatus.PAUSED:
                    result = await session.resume(result.turn_id, approval={"fill": "allow"})
                assert result.status is TurnStatus.COMPLETED
                (receipt,) = [item for item in session.items() if item.kind == ItemKind.TOOL_RESULT]
                return receipt.payload.get("error", {}).get("code")
            finally:
                await session.aclose()

        if not kill_worker:
            assert asyncio.run(fill_cache("before-recovery")) == "command_session_capacity"
            assert job.exists()

        async def recover() -> None:
            adapter = ScriptedAdapter([
                ModelResponse(content="done", tool_calls=(), usage=Usage(1, 1), finish_reason="stop"),
            ])
            session = open_session(workspace, adapter, thread_id="writer")
            try:
                assert session.result(turn_id).status is TurnStatus.INTERRUPTED
                result = await session.resume(turn_id, confirm=True)
                if kill_worker:
                    assert result.status is TurnStatus.PAUSED and result.unknown_calls == ("writer",)
                    result = await session.resume(turn_id, reconcile={"writer": "failed"})
                assert result.status is TurnStatus.COMPLETED
                results = [item for item in session.items() if item.kind == ItemKind.TOOL_RESULT]
                receipt = results[-1]
                assert receipt.payload["call_id"] == "writer"
                assert receipt.payload["dispatch_id"] == dispatch.item_id
                if kill_worker:
                    assert receipt.payload["status"] == "error"
                    assert receipt.payload["evidence"]["reconciled"] is True
                    assert (workspace / "proof.txt").read_text(encoding="utf-8") == "x"
                    return
                assert len(results) == 1
                assert receipt.payload["evidence"]["recovered_from_worker"] is True
                assert receipt.payload["evidence"]["session_id"] == f"cmd_{dispatch.item_id}"
                assert receipt.payload["evidence"]["exit_code"] == 0
                assert receipt.payload["status"] == "ok"
                assert receipt.payload["output"]["text"].splitlines()[0] == "worker finished"
                assert (workspace / "proof.txt").read_text(encoding="utf-8") == "x"
            finally:
                await session.aclose()

        asyncio.run(recover())
        if kill_worker:
            owner = CommandSessions(
                workspace, dispatch_db_path=store.db_path, dispatch_result=read_committed_command_result,
            )
            # Even an observed, manually reconciled job cannot be retired
            # while the actual worker still holds its registration.
            mark_command_observed(job)
            with pytest.raises(CommandSessionError) as busy:
                owner._evict(job.parent)
            assert busy.value.code == "command_session_capacity"
            assert marker.exists() and owner.get(job.name).status == "running"
            os.kill(worker_pid, signal.SIGKILL)
            deadline = time.monotonic() + 10
            while process_birth_identity(worker_pid) == birth:
                assert time.monotonic() < deadline, "worker survived SIGKILL"
                time.sleep(0.02)
            assert not (job / "result.json").exists()
        assert asyncio.run(fill_cache("after-recovery")) is None
        assert not job.exists()
    finally:
        _cleanup(process, store)
        if registered is not None:
            if process_birth_identity(registered["host_pid"]) == registered["owner_birth"]:
                os.kill(registered["host_pid"], signal.SIGKILL)
            _kill_fixture_group(registered["pgid"], registered["anchor_pid"], registered["anchor_birth"])
