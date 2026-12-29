"""End-to-end checks for interrupted writes, host claims and receipt coverage."""

import asyncio
import stat
from pathlib import Path

import pytest
from typer.testing import CliRunner

from praxis.adapters.sandbox.base import probe_backend
from praxis.interfaces import sdk
from praxis.interfaces.cli import app
from praxis.interfaces.host import _run_job
from praxis.protocol.session import SessionOptions
from praxis.tools.builtins.filesystem import create_write_tool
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


@pytest.mark.parametrize("change", ["edit", "delete", "mode", "same"])
def test_no_blind_replay_after_installed_write(tmp_path: Path, change: str) -> None:
    workspace = _prepare(tmp_path, "writer")
    target = workspace / "draft.txt"
    write = _tool_resp("edit", "write", {"path": target.name, "content": "agent"})
    child = _start_child(tmp_path, workspace, [write], "writer", "after-write")
    try:
        stdout, stderr = child.communicate(timeout=20)
        assert child.returncode == 23, (stdout, stderr)
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()
    assert target.read_bytes() == b"agent"
    if change == "edit":
        target.write_bytes(b"manual edit")
    elif change == "delete":
        target.unlink()
    elif change == "mode":
        target.chmod(0o755)

    def observed():
        return (target.stat().st_ino, target.stat().st_mode, target.read_bytes()) if target.exists() else None

    expected = observed()
    session = sdk.open_session(workspace, sdk.ScriptedAdapter([_response(RESP_DONE)]), thread_id="writer")
    try:
        turn, = session.turns()
        assert turn.status == "interrupted"
        assert not any(i.kind == "tool_result" for i in session.items())
        (dispatch,) = [i for i in session.items() if i.kind == "tool_dispatch"]
        (marker,) = [i for i in session.items() if i.kind == "write_started"]
        assert marker.payload["dispatch_id"] == dispatch.item_id
        result = asyncio.run(session.resume(turn.turn_id, confirm=True))
        assert observed() == expected
        assert (result.status, result.reason, result.unknown_calls) == ("paused", "outcome_unknown", ("edit",))
        assert len([i for i in session.items() if i.kind == "tool_dispatch"]) == 1
        assert session.result(turn.turn_id).unknown_calls == ("edit",)
        if change == "same":
            ticket, = result.pending_resolutions
            script = tmp_path / "done.json"
            script.write_text('[{"content":"resumed safely"}]')
            args = ["--thread", "writer", "--workspace", str(workspace)]
            runner = CliRunner()
            status = runner.invoke(app, ["status", turn.turn_id, *args])
            assert f"--resolve {ticket.resolution_id}=keep_current" in status.output, status.output
            answer = runner.invoke(app, [
                "resume", turn.turn_id, *args, "--scripted", str(script),
                "--resolve", f"{ticket.resolution_id}=keep_current",
            ])
            assert answer.exit_code == 0 and "resumed safely" in answer.output, answer.output
            assert observed() == expected
        if change == "edit":
            ticket, = result.pending_resolutions
            assert ticket.actions == ("keep_current",)
            target.write_bytes(b"second manual edit")
            with pytest.raises(ValueError, match="stale"):
                asyncio.run(session.resume(turn.turn_id, resolutions={ticket.resolution_id: "keep_current"}))
            fresh, = session.result(turn.turn_id).pending_resolutions
            settled = asyncio.run(session.resume(turn.turn_id, resolutions={fresh.resolution_id: "keep_current"}))
            assert settled.status == "completed" and not settled.unknown_calls
            assert target.read_bytes() == b"second manual edit"
            assert session.review_turn(turn.turn_id) == (None, [], True)
    finally:
        session.close()


@pytest.mark.parametrize("manual", [False, True])
def test_unstarted_write_rechecks_the_original_condition(tmp_path: Path, manual: bool) -> None:
    workspace = _prepare(tmp_path, "writer")
    note = workspace / "existing"
    note.write_bytes(b"before")
    write = _tool_resp("edit", "write", {"path": note.name, "content": "agent"})
    read = _tool_resp("read", "read", {"path": note.name})
    child = _start_child(tmp_path, workspace, [read, write], "writer", "hold-write")
    store = _open_store(workspace)
    try:
        def dispatched(item):
            return item.kind == "tool_dispatch" and item.payload["name"] == "write"

        items = _wait_for(store, "writer", child, lambda rows: any(dispatched(i) for i in rows), "dispatch")
        dispatch, = [item for item in items if dispatched(item)]
        _kill9(child)
        assert child.returncode == -9
        assert not any(i.kind == "write_started" for i in store.read_items("writer"))
    finally:
        _cleanup(child, store)
    if manual:
        note.write_bytes(b"manual")
    session = sdk.open_session(workspace, sdk.ScriptedAdapter([_response(RESP_DONE)]), thread_id="writer")
    try:
        result = asyncio.run(session.resume(dispatch.turn_id, confirm=True))
        calls = [item for item in session.items() if dispatched(item)]
        if manual:
            assert (result.status, result.reason) == ("paused", "outcome_unknown")
            assert note.read_bytes() == b"manual" and len(calls) == 1
        else:
            assert result.status == "completed" and note.read_bytes() == b"agent"
            assert len(calls) == 2 and calls[-1].payload["retry_of"] == dispatch.item_id
    finally:
        session.close()


@pytest.mark.parametrize("replacement", ["missing", "same-name"])
def test_resume_does_not_create_or_adopt_workspace(tmp_path: Path, replacement: str) -> None:
    workspace = tmp_path / "original"
    workspace.mkdir()
    db = tmp_path / "external.sqlite"
    session = sdk.open_session(
        workspace,
        sdk.ScriptedAdapter([]),
        thread_id="root",
        db_path=db,
        options=SessionOptions(budget=sdk.Limits(steps=0)),
    )
    try:
        paused = asyncio.run(session.submit("list files"))
        assert paused.status == "paused"
        jobs = sdk.HostJobs(session)
        epoch = max(item.seq for item in session.items() if item.kind == "turn_status")
        queued = jobs.enqueue_resume("test", paused.turn_id, status_seq=epoch, extend={"steps": 2})
        workspace.rename(tmp_path / "original-moved")
        if replacement == "same-name":
            workspace.mkdir()
        asyncio.run(_run_job(jobs, db, queued, None, [_response(RESP_DONE)], 0, lambda: False))
        assert jobs.get("test").state == "rejected"
        assert session.status(paused.turn_id).status == "paused"
        assert not (workspace / ".praxis").exists()
        assert workspace.exists() == (replacement == "same-name")
    finally:
        session.close()


@pytest.mark.parametrize("mode", [0o755, 0o644])
def test_in_place_mode_and_complete_review(tmp_path: Path, mode: int) -> None:
    for name in ("a.sh", "b.sh"):
        (tmp_path / name).write_bytes(b"initial\n")
        (tmp_path / name).chmod(mode)
    patch = "*** Begin Patch\n*** Update File: b.sh\n@@\n-initial\n+updated\n*** End Patch"
    adapter = sdk.ScriptedAdapter([_response(spec) for spec in [
        _tool_resp("read-a", "read", {"path": "a.sh"}),
        _tool_resp("a", "write", {"path": "a.sh", "content": "updated\n"}),
        _tool_resp("b", "apply_patch", {"patch": patch}),
        RESP_DONE,
    ]])
    session = sdk.open_session(tmp_path, adapter, thread_id="writer")
    try:
        result = asyncio.run(session.submit("edit both"))
        assert result.status == "completed"
        for name in ("a.sh", "b.sh"):
            assert (tmp_path / name).read_bytes() == b"updated\n"
            assert stat.S_IMODE((tmp_path / name).stat().st_mode) == mode
        _, files, partial = session.review_turn(result.turn_id)
        assert not partial
        assert [(f.path, f.before_mode, f.after_mode) for f in files] == [
            ("a.sh", mode, mode), ("b.sh", mode, mode),
        ]
    finally:
        session.close()


def test_write_schema_reflects_external_path_admission(tmp_path: Path) -> None:
    for allowed in (True, False):
        definition = create_write_tool(tmp_path, allow_external=allowed).definition
        assert ("external" in definition.description) == allowed
        assert ("external" in definition.input_schema["properties"]["path"]["description"]) == allowed



@pytest.mark.parametrize("write", [True, False])
def test_review_accounts_for_command_write_capability(tmp_path: Path, write: bool) -> None:
    note = tmp_path / "note.txt"
    note.write_text("before")
    command = _tool_resp("c", "bash", {"command": "printf changed > note.txt"}) if write else (
        _tool_resp("c", "search_text", {"path": note.name, "pattern": "before"})
    )
    session = sdk.open_session(
        tmp_path, sdk.ScriptedAdapter([_response(command), _response(RESP_DONE)]), thread_id="review",
        policy=sdk.PermissionPolicy(tools=(sdk.ToolRule(pattern="bash", decision="allow"),)),
    )
    try:
        result = asyncio.run(session.submit("check command"))
        if result.status == "paused":
            result = asyncio.run(session.resume(result.turn_id, approval={"c": "allow"}))
        assert result.status == "completed"
        items = session.items()
        dispatches = [i for i in items if i.kind == "tool_dispatch"]
        receipt, = [i.payload for i in items if i.kind == "tool_result"]
        assert receipt["call_id"] == "c"
        assert receipt["name"] == ("bash" if write else "search_text")
        # Both tools launch a process. Without a sandbox, refusal precedes dispatch.
        if not probe_backend().available:
            assert (receipt["status"], receipt["error"]["code"], receipt["error"]["message"]) == (
                "denied",
                "permission_denied",
                "sandbox_unavailable",
            )
            assert not dispatches and "dispatch_id" not in receipt
            assert note.read_text() == "before"
            assert session.review_turn(result.turn_id) == (None, [], False)
            return

        dispatch, = dispatches
        assert receipt["status"] == "ok"
        assert receipt["dispatch_id"] == dispatch.item_id
        assert note.read_text() == ("changed" if write else "before")
        assert dispatch.payload["workspace_writable"] is write
        assert session.review_turn(result.turn_id) == (None, [], write)
    finally:
        session.close()


def test_partial_patch_keeps_completed_files_without_delivery(tmp_path: Path) -> None:
    (tmp_path / "mismatch.txt").write_text("different\n")
    patch = (
        "*** Begin Patch\n*** Add File: kept.txt\n+kept\n"
        "*** Update File: mismatch.txt\n@@\n-old\n+new\n*** End Patch"
    )
    session = sdk.open_session(tmp_path, sdk.ScriptedAdapter([
        _response(_tool_resp("p", "apply_patch", {"patch": patch})), _response(RESP_DONE),
    ]))
    try:
        result = asyncio.run(session.submit("partially apply"))
        receipt, = [i for i in session.items() if i.kind == "tool_result"]
        assert receipt.payload["status"] == "error"
        assert (tmp_path / "kept.txt").read_text() == "kept\n"
        _, files, partial = session.review_turn(result.turn_id)
        assert [entry.path for entry in files] == ["kept.txt"]
        assert partial
    finally:
        session.close()


@pytest.mark.parametrize("variant", ["restore", "intervening", "backup", "temp", "before-cleanup"])
def test_interrupted_rename_never_overwrites_an_intervening_file(tmp_path: Path, variant: str) -> None:
    root = _prepare(tmp_path, "writer")
    target = root / "draft.txt"
    target.write_bytes(b"original")
    target.chmod(0o755)
    original = target.stat().st_ino
    write = _tool_resp("edit", "write", {"path": target.name, "content": "new"})
    read = _tool_resp("read", "read", {"path": target.name})
    fault = "before-cleanup" if variant == "before-cleanup" else "half-install"
    child = _start_child(tmp_path, root, [read, write], "writer", fault)
    out, err = child.communicate(timeout=20)
    assert child.returncode == 24, (out, err)
    session = sdk.open_session(root, sdk.ScriptedAdapter([_response(RESP_DONE)]), thread_id="writer")
    try:
        turn, = session.turns()
        (dispatch,) = [i for i in session.items() if i.kind == "tool_dispatch" and i.payload["name"] == "write"]
        backup = root / (".praxis-write-old-" + dispatch.item_id)
        staged = root / (".praxis-write-" + dispatch.item_id)
        assert backup.read_bytes() == b"original"
        assert any(i.kind == "write_prepared" for i in session.items())
        paused = asyncio.run(session.resume(turn.turn_id, confirm=True))
        ticket, = paused.pending_resolutions
        if variant == "before-cleanup":
            assert target.read_bytes() == b"new" and not staged.exists()
            assert ticket.actions == ("keep_current",)
            assert ticket.state == "installed"
            return
        assert not target.exists() and staged.read_bytes() == b"new"
        assert ticket.actions == ("restore_original",)
        decision = {ticket.resolution_id: "restore_original"}
        if variant == "restore":
            result = asyncio.run(session.resume(turn.turn_id, resolutions=decision))
            assert result.status == "completed" and not result.unknown_calls
            assert target.stat().st_ino == original and target.read_bytes() == b"original"
            assert stat.S_IMODE(target.stat().st_mode) == 0o755
            assert not backup.exists()
            assert any(i.kind == "write_restore" for i in session.items())
            assert not any(i.payload.get("call_id") == "edit" and i.payload.get("status") == "ok"
                           for i in session.items())
            return
        changed = {"intervening": target, "backup": backup, "temp": staged}[variant]
        changed.write_bytes(b"manual")
        with pytest.raises(ValueError, match="stale"):
            asyncio.run(session.resume(turn.turn_id, resolutions=decision))
        assert changed.read_bytes() == b"manual" and backup.exists()
        assert target.exists() == (variant == "intervening")
        assert "restore_original" not in session.result(turn.turn_id).pending_resolutions[0].actions
    finally:
        session.close()


def test_unread_overwrite_refused_then_succeeds_after_read(tmp_path: Path) -> None:
    target = tmp_path / "note"
    target.write_bytes(b"initial")
    adapter = sdk.ScriptedAdapter([_response(spec) for spec in [
        _tool_resp("blind", "write", {"path": "note", "content": "blind"}),
        _tool_resp("fresh", "read", {"path": "note"}),
        _tool_resp("again", "write", {"path": "note", "content": "approved"}),
        RESP_DONE,
    ]])
    session = sdk.open_session(tmp_path, adapter)
    try:
        result = asyncio.run(session.submit("edit"))
        assert result.status == "completed"
        refused, read, applied = [i.payload for i in session.items() if i.kind == "tool_result"]
        assert refused["status"] == "error" and refused["error"]["code"] == "baseline_required"
        assert "initial" in str(read) and applied["status"] == "ok"
        assert target.read_bytes() == b"approved"
    finally:
        session.close()
