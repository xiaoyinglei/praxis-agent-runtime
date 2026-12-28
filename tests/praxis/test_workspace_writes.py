"""Independent threads and controller processes using the same workspace."""

from __future__ import annotations

import asyncio
import json
import subprocess
import tempfile
import time
from pathlib import Path

import pytest

from praxis.adapters.workspaces.checkpoints import ShadowCheckpoints
from praxis.interfaces.sdk import ScriptedAdapter, open_session
from praxis.protocol.items import ItemKind
from praxis.protocol.policy import PathRule, PermissionPolicy, ToolRule
from tests.praxis.acceptance.test_durable_process_jobs import _tool_result
from tests.praxis.acceptance.test_kill9_command_inflight import _tool_resp
from tests.praxis.acceptance.test_kill9_resume import (
    RESP_DONE,
    _cleanup,
    _open_store,
    _prepare,
    _response,
    _start_child,
    _wait_for,
)


def _write_reply(path: str, content: str) -> list[dict]:
    return [_tool_resp("write", "write", {"path": path, "content": content}), RESP_DONE]


def _finish(proc: subprocess.Popen[bytes]) -> None:
    stdout, stderr = proc.communicate(timeout=20)
    assert proc.returncode == 1 and json.loads(stdout)["status"] == "completed", (stdout, stderr)


def test_writer_rechecks_permissions_after_checkpoint_capture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace = _prepare(tmp_path, "checkpoint-policy")
    destination = workspace / "note.txt"
    destination.write_text("before", encoding="utf-8")
    real_snapshot = ShadowCheckpoints.snapshot

    def revoke_after_snapshot(self, workspace_fd, *, trigger, origin_id):
        checkpoint = real_snapshot(self, workspace_fd, trigger=trigger, origin_id=origin_id)
        policy = PermissionPolicy(filesystem=(PathRule(path="note.txt", access="deny"),))
        (workspace / ".praxis" / "permissions.json").write_text(policy.model_dump_json(), encoding="utf-8")
        return checkpoint

    monkeypatch.setattr(ShadowCheckpoints, "snapshot", revoke_after_snapshot)

    async def run() -> None:
        adapter = ScriptedAdapter([_response(spec) for spec in _write_reply("note.txt", "after")])
        session = open_session(workspace, adapter, thread_id="writer")
        try:
            await session.submit("Edit note.txt")
            items = session.items()
            assert _tool_result(items, "write")["status"] == "denied"
            assert all(item.kind != ItemKind.TOOL_DISPATCH for item in items)
            assert destination.read_text(encoding="utf-8") == "before"
        finally:
            await session.aclose()

    asyncio.run(run())


def test_distinct_threads_serialize_real_writes_by_workspace(tmp_path: Path) -> None:
    workspace = _prepare(tmp_path, "shared")
    other = _prepare(tmp_path, "independent")
    first = _start_child(tmp_path, workspace, _write_reply("same.txt", "first"), "first", "hold-write")
    store = _open_store(workspace)
    contenders: list[subprocess.Popen[bytes]] = []
    try:
        _wait_for(
            store, "first", first, lambda items: any(i.kind == ItemKind.TOOL_DISPATCH for i in items), "first write"
        )
        contenders.append(_start_child(tmp_path, workspace, _write_reply("same.txt", "second"), "second", "second"))
        contenders.append(_start_child(tmp_path, other, _write_reply("same.txt", "other"), "other", "other"))
        _wait_for(
            store, "second", contenders[0], lambda items: any(i.kind == ItemKind.MODEL_RESPONSE for i in items),
            "second write declaration",
        )
        _finish(contenders[1])
        assert (other / "same.txt").read_text() == "other"
        assert all(item.kind != ItemKind.TOOL_DISPATCH for item in store.read_items("second"))
        assert not (workspace / "same.txt").exists()
        (workspace / "release-write").touch()
        _finish(first)
        _finish(contenders[0])
        assert _tool_result(store.read_items("first"), "write")["status"] == "ok"
        # A lease serializes writers. It does not authorize replacing another thread's new file.
        refusal = _tool_result(store.read_items("second"), "write")
        assert refusal["status"] == "error" and refusal["error"]["code"] == "baseline_required"
        assert (workspace / "same.txt").read_text() == "first"
        fresh = _tool_resp("read", "read", {"path": "same.txt"})
        retry = _start_child(tmp_path, workspace, [fresh, *_write_reply("same.txt", "second")], "retry", "retry")
        contenders.append(retry)
        _finish(retry)
        assert _tool_result(store.read_items("retry"), "write")["status"] == "ok"
        assert (workspace / "same.txt").read_text() == "second"
    finally:
        _cleanup(first, store)
        for proc in contenders:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)


def test_child_worktree_and_command_state_stay_stable_when_tmpdir_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from praxis.protocol.floor import command_jobs_dir, host_worktrees_dir

    config = tmp_path / "configuration"
    monkeypatch.setenv("PRAXIS_CONFIG_DIR", str(config))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "first-tmp"))
    jobs = command_jobs_dir()
    children = host_worktrees_dir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "second-tmp"))
    assert command_jobs_dir() == jobs
    assert host_worktrees_dir() == children



@pytest.mark.parametrize("disposition", ["cancel", "restrict", "retarget"])
def test_writer_rechecks_after_acquiring_ownership(tmp_path: Path, disposition: str) -> None:
    workspace = _prepare(tmp_path, "recheck")
    first = _start_child(tmp_path, workspace, _write_reply("first.txt", "first"), "first", "hold-write")
    store = _open_store(workspace)
    second: subprocess.Popen[bytes] | None = None
    path = workspace / "candidate.txt"
    path.symlink_to("original.txt")
    try:
        _wait_for(
            store, "first", first, lambda items: any(i.kind == ItemKind.TOOL_DISPATCH for i in items), "first write"
        )
        second = _start_child(tmp_path, workspace, _write_reply("candidate.txt", "second"), "second", "implicit-policy")
        items = _wait_for(
            store, "second", second, lambda items: any(i.kind == ItemKind.MODEL_RESPONSE for i in items),
            "second write declaration",
        )
        # The contender has already resolved its target and decided while the owner holds the lock.
        time.sleep(0.15)
        assert all(item.kind != ItemKind.TOOL_DISPATCH for item in store.read_items("second"))
        if disposition == "cancel":
            controller = open_session(workspace, ScriptedAdapter([]), thread_id="second")
            try:
                turn_id = items[-1].turn_id
                assert turn_id is not None
                assert controller.request_cancel(turn_id) == "queued"
            finally:
                controller.close()
            stdout, stderr = second.communicate(timeout=10)
            assert second.returncode == 1 and json.loads(stdout)["status"] == "cancelled", stderr
        elif disposition == "restrict":
            policy = PermissionPolicy(filesystem=(PathRule(path="original.txt", access="deny"),))
            (workspace / ".praxis" / "permissions.json").write_text(policy.model_dump_json())
        else:
            path.unlink()
            path.symlink_to("different.txt")
        (workspace / "release-write").touch()
        _finish(first)
        if disposition != "cancel":
            _finish(second)
            result = _tool_result(store.read_items("second"), "write")
            assert result["status"] == "denied", result
        assert not (workspace / "original.txt").exists()
        assert not (workspace / "different.txt").exists()
    finally:
        _cleanup(first, store)
        if second is not None and second.poll() is None:
            second.kill()
            second.wait(timeout=5)


def test_approval_request_does_not_wait_for_workspace_writer(tmp_path: Path) -> None:
    workspace = _prepare(tmp_path, "approval")
    first = _start_child(tmp_path, workspace, _write_reply("first.txt", "first"), "first", "hold-write")
    store = _open_store(workspace)
    try:
        _wait_for(
            store, "first", first, lambda items: any(i.kind == ItemKind.TOOL_DISPATCH for i in items), "first write"
        )

        async def request_approval() -> None:
            adapter = ScriptedAdapter([_response(reply) for reply in _write_reply("pending", "value")])
            policy = PermissionPolicy(tools=(ToolRule(pattern="write", decision="ask"),))
            session = open_session(workspace, adapter, thread_id="approval", policy=policy)
            try:
                result = await asyncio.wait_for(session.submit("request a write"), timeout=4)
                assert result.status.value == "paused" and result.pending_approvals
            finally:
                await session.aclose()

        asyncio.run(request_approval())
        assert not (workspace / "pending").exists()
    finally:
        _cleanup(first, store)


def test_approval_cannot_be_reused_after_write_target_is_replaced(tmp_path: Path) -> None:
    workspace = _prepare(tmp_path, "approval-target")
    alias = workspace / "candidate.txt"
    alias.symlink_to("first.txt")

    async def scenario() -> None:
        adapter = ScriptedAdapter([_response(reply) for reply in _write_reply(alias.name, "new")])
        policy = PermissionPolicy(tools=(ToolRule(pattern="write", decision="ask"),))
        session = open_session(workspace, adapter, thread_id="approval-target", policy=policy)
        try:
            first = await session.submit("request write")
            assert first.pending_approvals
            alias.unlink()
            alias.symlink_to("second.txt")
            second = await session.resume(first.turn_id, approval={"write": "allow"})
            assert second.status.value == "paused"
            assert second.pending_approvals
            assert not (workspace / "first.txt").exists()
            assert not (workspace / "second.txt").exists()
            done = await session.resume(first.turn_id, approval={"write": "allow"})
            assert done.status.value == "completed"
            assert (workspace / "second.txt").read_text() == "new"
        finally:
            await session.aclose()

    asyncio.run(scenario())


def test_command_recovery_scope_is_identical_across_same_inode_spellings(tmp_path: Path) -> None:
    from praxis.tools.builtins.command_sessions import CommandSessions

    workspace = _prepare(tmp_path, "case-sensitive-check")
    alternate = workspace.with_name(workspace.name.upper())
    if not alternate.is_dir() or not alternate.samefile(workspace):
        pytest.skip("workspace filesystem is case-sensitive")
    assert CommandSessions(workspace).workspace_scope() == CommandSessions(alternate).workspace_scope()


def test_write_uses_the_target_committed_before_tool_started(tmp_path: Path) -> None:
    from praxis.protocol.events import ToolStarted

    workspace = _prepare(tmp_path, "write-started")
    alias = workspace / "candidate.txt"
    alias.symlink_to("intended.txt")
    (workspace / ".git").mkdir()
    protected = workspace / ".git" / "protected"
    protected.write_text("original")

    async def scenario() -> None:
        adapter = ScriptedAdapter([_response(reply) for reply in _write_reply(alias.name, "new")])
        session = open_session(workspace, adapter, thread_id="write-started")
        subscription = session.subscribe()

        async def retarget() -> None:
            while not isinstance(await subscription.queue.get(), ToolStarted):
                pass
            alias.unlink()
            alias.symlink_to(protected)

        retargeting = asyncio.create_task(retarget())
        try:
            result = await session.submit("write the requested file")
            assert result.status.value == "completed"
            await asyncio.wait_for(retargeting, timeout=2)
            assert protected.read_text() == "original"
            assert (workspace / "intended.txt").read_text() == "new"
        finally:
            retargeting.cancel()
            await asyncio.gather(retargeting, return_exceptions=True)
            await session.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("tool_name", ["write", "apply_patch", "materialize_skill_asset"])
def test_native_write_cannot_enter_replacement_root_after_tool_started(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool_name: str,
) -> None:
    from praxis.core.events import EventBus
    from praxis.protocol.events import Event, ToolFinished, ToolStarted

    workspace = _prepare(tmp_path, "write-root")
    replacement = _prepare(tmp_path, "replacement")
    original = tmp_path / "original"
    destination = Path("out/file.txt")
    if tool_name == "write":
        calls = [_tool_resp("native", tool_name, {"path": str(destination), "content": "written"})]
    elif tool_name == "apply_patch":
        patch = f"*** Begin Patch\n*** Add File: {destination}\n+patched\n*** End Patch"
        calls = [_tool_resp("native", tool_name, {"patch": patch})]
    else:
        library = tmp_path / "skill-library"
        skill = library / "copy"
        (skill / "scripts").mkdir(parents=True)
        (skill / "SKILL.md").write_text("---\nname: copy\ndescription: Copy a test file\n---\nInstructions\n")
        (skill / "scripts/file.txt").write_text("copied")
        monkeypatch.setenv("SKILL_PATH", str(library))
        destination = Path(".scratch/skills/copy/scripts/file.txt")
        calls = [
            _tool_resp("invoke", "invoke_skill", {"name": "copy"}),
            _tool_resp("native", tool_name, {"skill_id": "copy", "relative_path": "scripts/file.txt"}),
        ]

    emit = EventBus.emit

    def swap_after_start(bus: EventBus, event: Event) -> None:
        emit(bus, event)
        if isinstance(event, ToolStarted) and event.call_id == "native":
            workspace.rename(original)
            replacement.rename(workspace)

    monkeypatch.setattr(EventBus, "emit", swap_after_start)

    async def scenario() -> None:
        adapter = ScriptedAdapter([_response(reply) for reply in [*calls, RESP_DONE]])
        session = open_session(workspace, adapter, db_path=tmp_path / "praxis.sqlite", thread_id="write-root")
        subscription = session.subscribe()
        try:
            result = await session.submit("run the native write")
            assert result.status.value == "completed"
            while not subscription.queue.empty():
                event = subscription.queue.get_nowait()
                if isinstance(event, ToolFinished) and event.call_id == "native":
                    assert not (workspace / destination).exists()
                    assert not (original / destination).exists()
                    assert event.status == "error"
                    return
            pytest.fail("native write did not dispatch and settle")
        finally:
            await session.aclose()

    asyncio.run(scenario())
