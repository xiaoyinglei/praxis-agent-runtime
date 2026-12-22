"""T1 acceptance with separate operating-system processes and one shared WAL."""

from __future__ import annotations

import asyncio
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from praxis.core import permission
from praxis.core.locks import ThreadBusy, thread_execution_lock
from praxis.interfaces.sdk import ItemKind, ModelResponse, ModelToolCall, ScriptedAdapter, Usage, open_session
from praxis.protocol.permission import Decision
from praxis.store.log import Store
from praxis.store.turns import get_turn

_SPAWN_WRITE_CHILD = """
import asyncio
import sys
from pathlib import Path

from praxis.interfaces.sdk import ModelResponse, ModelToolCall, ScriptedAdapter, Usage, open_session

workspace, ready = map(Path, sys.argv[1:])

async def main():
    child_dispatch = asyncio.Event()

    class Adapter(ScriptedAdapter):
        async def stream(self, request):
            if any(message.content == "child worktree task" for message in request.messages):
                child_dispatch.set()
                await asyncio.Event().wait()
                return
            async for event in super().stream(request):
                yield event

    spawn = ModelToolCall("spawn", "spawn_subagent",
                          {"task": "child worktree task", "workspace_mode": "write"})
    adapter = Adapter([
        ModelResponse("", (spawn,), Usage(1, 1), "tool_calls"),
        ModelResponse("parent done", (), Usage(1, 1), "stop"),
    ])
    session = open_session(workspace, adapter, thread_id="parent", enable_subagents=True)
    try:
        # Completion waits for the outstanding write child. Keep both executors alive until SIGKILL.
        parent = asyncio.create_task(session.submit("allocate a write child"))
        await asyncio.wait_for(child_dispatch.wait(), timeout=15)
        assert not parent.done(), parent.result()
        ready.touch()
        await asyncio.Event().wait()
    finally:
        await session.aclose()

asyncio.run(main())
"""

_RESUME = """
import asyncio
import fcntl
import os
import sys
import time
from pathlib import Path

from praxis.core import session as core
from praxis.interfaces.sdk import ConversationBusy, ModelResponse, ScriptedAdapter, Usage, open_session

workspace, turn_id, role = sys.argv[1:]
root = Path(workspace)

def barrier(name):
    (root / f"{name}.ready").touch()
    deadline = time.monotonic() + 15
    while not (root / f"{name}.go").exists():
        if time.monotonic() >= deadline:
            raise RuntimeError(f"timed out at {name}")
        time.sleep(0.01)

if role == "winner":
    transition = core.transition
    def after_running(store, bus, turn_id, status, **kwargs):
        result = transition(store, bus, turn_id, status, **kwargs)
        if status is core.TurnStatus.RUNNING:
            barrier("running")
        return result
    core.transition = after_running

    flock = fcntl.flock
    def counted_flock(fd, operation):
        if operation & fcntl.LOCK_EX:
            with (root / "flocks").open("a") as trace:
                trace.write(f"{os.fstat(fd).st_ino}\\n")
        return flock(fd, operation)
    fcntl.flock = counted_flock

class Adapter(ScriptedAdapter):
    async def stream(self, request):
        if role == "winner":
            barrier("dispatch")
        async for event in super().stream(request):
            yield event

async def main():
    adapter = Adapter([ModelResponse(content="done", tool_calls=(), usage=Usage(1, 1),
                                     finish_reason="stop")])
    session = open_session(root, adapter, thread_id="parent", resume_turn_id=turn_id)
    try:
        try:
            result = await session.resume(turn_id, approval={"write-1": "deny"})
        except ConversationBusy:
            print("busy")
        else:
            print(result.status.value)
    finally:
        await session.aclose()

asyncio.run(main())
"""


def _await_marker(path: Path, proc: subprocess.Popen[str]) -> None:
    deadline = time.monotonic() + 15
    while not path.exists():
        if proc.poll() is not None:
            stdout, stderr = proc.communicate(timeout=5)
            pytest.fail(f"process exited before {path.name}: {proc.returncode}, {stdout}, {stderr}")
        if time.monotonic() >= deadline:
            pytest.fail(f"process did not reach {path.name}")
        time.sleep(0.01)


def _process(code: str, *args: Path | str) -> subprocess.Popen[str]:
    return subprocess.Popen(
        [sys.executable, "-c", code, *(str(arg) for arg in args)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def _cleanup(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is None:
        proc.kill()
    proc.communicate(timeout=10)


def _parent_open(workspace: Path) -> None:
    session = open_session(workspace, ScriptedAdapter([]), thread_id="parent")
    session.close()


def test_parent_sweep_leaves_live_write_worktree_until_sigkill(tmp_path: Path) -> None:
    workspace = tmp_path.resolve() / "parent"
    workspace.mkdir()
    (workspace / ".praxis").mkdir()

    def git(*args: str) -> None:
        subprocess.run(["git", "-C", str(workspace), *args], capture_output=True, check=True)

    git("init", "-q")
    git(
        "-c",
        "user.name=Praxis Test",
        "-c",
        "user.email=praxis@example.invalid",
        "commit",
        "-qm",
        "root",
        "--allow-empty",
    )
    db_path = workspace / ".praxis" / "praxis.sqlite"
    store = Store(db_path)
    ready = tmp_path / "child.ready"
    proc = _process(_SPAWN_WRITE_CHILD, workspace, ready)
    try:
        _await_marker(ready, proc)
        (allocation,) = [item for item in store.read_items("parent") if item.kind == ItemKind.CHILD_ALLOCATION]
        assert allocation.payload["workspace_mode"] == "write"
        child = Path(str(allocation.payload["workspace"]))
        child_thread = str(allocation.payload["child_thread_id"])
        child_turn = str(allocation.payload["child_root_turn_id"])
        assert child != workspace and (child / ".git").is_file()
        with pytest.raises(ThreadBusy):
            with thread_execution_lock(child, child_thread):
                pass
        before = store.read_turn_items(child_turn)
        _parent_open(workspace)
        turn = get_turn(store, child_turn)
        assert turn is not None and turn.status == "running"
        assert store.read_turn_items(child_turn) == before

        os.kill(proc.pid, signal.SIGKILL)
        assert proc.wait(timeout=10) == -signal.SIGKILL
        _parent_open(workspace)
        turn = get_turn(store, child_turn)
        assert turn is not None and turn.status == "interrupted"
        items = store.read_turn_items(child_turn)
        assert [item.payload.get("reason") for item in items if item.kind == ItemKind.TURN_STATUS] == [
            "executor_process_died"
        ]
        _parent_open(workspace)
        assert store.read_turn_items(child_turn) == items
    finally:
        _cleanup(proc)
        store.close()


def test_resume_claim_holds_one_flock_before_running_through_first_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(permission, "decide", lambda *args: Decision.ask("test approval"))
    scripted = ModelResponse(
        content="",
        tool_calls=(ModelToolCall("write-1", "write", {"path": "out.txt", "content": "never"}),),
        usage=Usage(1, 1),
        finish_reason="tool_calls",
    )
    session = open_session(tmp_path, ScriptedAdapter([scripted]), thread_id="parent")
    try:
        paused = asyncio.run(session.submit("test resume ownership"))
        assert paused.status.value == "paused"
        assert paused.pending_approvals[0].call_id == "write-1"
    finally:
        session.close()

    store = Store(tmp_path / ".praxis" / "praxis.sqlite")
    winner = _process(_RESUME, tmp_path, paused.turn_id, "winner")
    try:
        _await_marker(tmp_path / "running.ready", winner)
        before = store.read_turn_items(paused.turn_id)
        loser = _process(_RESUME, tmp_path, paused.turn_id, "loser")
        try:
            stdout, stderr = loser.communicate(timeout=10)
            assert (loser.returncode, stdout.strip()) == (0, "busy"), stderr
            assert store.read_turn_items(paused.turn_id) == before
        finally:
            _cleanup(loser)

        (tmp_path / "running.go").touch()
        _await_marker(tmp_path / "dispatch.ready", winner)
        _parent_open(tmp_path)
        turn = get_turn(store, paused.turn_id)
        assert turn is not None and turn.status == "running"
        lockfile = tmp_path / ".praxis" / "locks" / "parent.lock"
        assert (tmp_path / "flocks").read_text().splitlines() == [str(lockfile.stat().st_ino)]
        assert not (tmp_path / "out.txt").exists()

        (tmp_path / "dispatch.go").touch()
        stdout, stderr = winner.communicate(timeout=10)
        assert (winner.returncode, stdout.strip()) == (0, "completed"), stderr
        items = store.read_turn_items(paused.turn_id)
        assert [item.payload["verdict"] for item in items if item.kind == ItemKind.APPROVAL_DECISION] == ["deny"]
        assert [item.payload["to"] for item in items if item.kind == ItemKind.TURN_STATUS] == [
            "paused",
            "running",
            "completed",
        ]
    finally:
        _cleanup(winner)
        store.close()
