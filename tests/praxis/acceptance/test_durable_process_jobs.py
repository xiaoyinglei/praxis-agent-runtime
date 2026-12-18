"""A new Praxis process can recover real command output and clean hook groups."""

from __future__ import annotations

import json
import os
import shlex
import signal
import subprocess
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from praxis import composition
from praxis.adapters.sandbox.base import probe_backend
from praxis.interfaces.sdk import Item, ItemKind, ScriptedAdapter, open_session
from praxis.process_identity import process_birth_identity
from praxis.protocol.floor import command_jobs_dir
from tests.praxis.acceptance.test_kill9_command_inflight import (
    _running_session,
    _tool_resp,
)
from tests.praxis.acceptance.test_kill9_resume import (
    RESP_DONE,
    _cleanup,
    _kill9,
    _open_store,
    _prepare,
    _sole_running_turn,
    _start_child,
    _status_after_open,
    _wait_for,
)


def _group_members(pgid: int) -> set[int]:
    result = subprocess.run(
        ["/bin/ps", "-A", "-o", "pid=,pgid=,stat="],
        capture_output=True, text=True, check=True, timeout=3,
    )
    return {
        int(pid)
        for pid, group, status in map(str.split, result.stdout.splitlines())
        if int(group) == pgid and not status.startswith("Z")
    }


def _wait_for_group_exit(pgid: int) -> None:
    deadline = time.monotonic() + 5
    while _group_members(pgid):
        assert time.monotonic() < deadline, f"fixture process group {pgid} is still alive"
        time.sleep(0.02)


def _read_pid(path: Path) -> int:
    deadline = time.monotonic() + 10
    while True:
        if path.exists() and (value := path.read_text().strip()).isdigit():
            return int(value)
        assert time.monotonic() < deadline, f"fixture did not write {path.name}"
        time.sleep(0.02)


def _kill_fixture_group(pgid: int, member: int, birth: str | None) -> None:
    try:
        if birth is not None and process_birth_identity(member) == birth and os.getpgid(member) == pgid:
            os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def _tool_result(items: list[Item], call_id: str) -> Mapping[str, Any]:
    return next(
        item.payload
        for item in items
        if item.kind == ItemKind.TOOL_RESULT and item.payload.get("call_id") == call_id
    )


def _manage(
    tmp_path: Path, workspace: Path, session_id: str, thread: str, **arguments: Any,
) -> Mapping[str, Any]:
    proc = _start_child(
        tmp_path, workspace,
        [_tool_resp("manage", "manage_command", {"session_id": session_id, **arguments}), RESP_DONE],
        thread, "manage",
    )
    try:
        stdout, stderr = proc.communicate(timeout=20)
        assert proc.returncode == 1 and stdout and not stderr, (stdout, stderr)
        store = _open_store(workspace)
        try:
            return _tool_result(store.read_items(thread), "manage")
        finally:
            store.close()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


@pytest.mark.skipif(not probe_backend().available, reason="no sandbox backend")
@pytest.mark.parametrize(("action", "shutdown"), [("wait", "kill"), ("cancel", "kill"), ("wait", "close")])
def test_reopen_yielded_command(tmp_path: Path, action: str, shutdown: str) -> None:
    thread = "durable-command"
    workspace = _prepare(tmp_path, thread)
    (workspace / "target.txt").write_text("target\n")
    command = (
        "printf '%s\\n' \"$$\" > command-pid; printf before; "
        "while [ ! -f release ]; do sleep .05; done; "
        "[ -d \"$TMPDIR\" ] && (cd \"$TMPDIR\" && : > proof) || exit 91; "
        "printf after; sleep 30 & exit 7"
    )
    replies = [_tool_resp("c1", "bash", {"command": command, "yield_time_seconds": 0.4})]
    if shutdown == "kill":
        replies.append(_tool_resp("c2", "read", {"path": "target.txt"}))
    proc = _start_child(tmp_path, workspace, [*replies, RESP_DONE], thread, "d" if shutdown == "kill" else "close")
    store = _open_store(workspace)
    pgid: int | None = None
    birth: str | None = None
    try:
        if shutdown == "kill":
            items = _wait_for(
                store, thread, proc,
                lambda it: _running_session(it) is not None
                and sum(item.kind == ItemKind.MODEL_RESPONSE for item in it) >= 2,
                "yielded real command and held subsequent dispatch",
            )
            turn_id = _sole_running_turn(store)
        else:
            stdout, stderr = proc.communicate(timeout=20)
            assert proc.returncode == 1 and json.loads(stdout)["status"] == "completed", (stdout, stderr)
            items = store.read_items(thread)
            turn_id = json.loads(stdout)["turn_id"]
        meta = _running_session(items)
        assert meta is not None
        pgid, session_id = int(meta["pgid"]), str(meta["session_id"])
        assert _read_pid(workspace / "command-pid") == pgid
        birth = process_birth_identity(pgid)
        assert birth is not None
        if shutdown == "kill":
            _kill9(proc)

        first = _manage(tmp_path, workspace, session_id, "first-reader", action="read", max_bytes=3)
        assert first["status"] == "ok", first
        assert first["content"][0]["data"]["text"] == "bef"
        assert first["metadata"]["next_offset"] == 3
        assert first["metadata"]["end_offset"] == 6
        second = _manage(tmp_path, workspace, session_id, "second-reader", action="read", offset=3)
        assert second["content"][0]["data"]["text"] == "ore"
        assert second["metadata"]["next_offset"] == 6

        if action == "wait":
            (workspace / "release").touch()
        result = _manage(tmp_path, workspace, session_id, "command-controller", action=action, wait_seconds=5)
        assert result["status"] == "ok", result
        if action == "wait":
            assert result["metadata"]["status"] == "completed"
            assert result["metadata"]["exit_code"] == 7
            tail = _manage(tmp_path, workspace, session_id, "tail-reader", action="read", offset=6)
            assert tail["content"][0]["data"]["text"] == "after"
            assert tail["metadata"]["next_offset"] == 11
        else:
            assert result["metadata"]["status"] == "cancelled"
        _wait_for_group_exit(pgid)
        expected = "interrupted" if shutdown == "kill" else "completed"
        assert _status_after_open(workspace, thread, turn_id) == expected
    finally:
        _cleanup(proc, store)
        if pgid is not None:
            _kill_fixture_group(pgid, pgid, birth)


def test_startup_sweeps_hook_group_after_its_leader_exits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    thread = "durable-hook"
    workspace = _prepare(tmp_path, thread)
    (workspace / "target.txt").write_text("target\n")
    host = tmp_path / "host"
    host.mkdir(mode=0o700)
    script = host / "hook.sh"
    leader = host / "leader"
    member = host / "member"
    script.write_text(
        "#!/bin/sh\n"
        f"echo $$ > {shlex.quote(str(leader))}\n"
        "/bin/sh -c 'echo $$ > \"$1\"; sleep 30' hook-member " + shlex.quote(str(member)) + " &\n"
        "exit 0\n",
    )
    script.chmod(0o700)
    config = host / "hooks.json"
    config.write_text(json.dumps([{
        "event": "PreToolUse", "name": "orphan", "argv": [str(script)],
        "tool_names": ["read"], "timeout_seconds": 30,
    }]))
    config.chmod(0o600)
    monkeypatch.setenv("PRAXIS_HOOKS_CONFIG", str(config))
    proc = _start_child(
        tmp_path, workspace, [_tool_resp("c1", "read", {"path": "target.txt"}), RESP_DONE],
        thread, "hook",
    )
    store = _open_store(workspace)
    pgid: int | None = None
    child_pid: int | None = None
    birth: str | None = None
    try:
        items = _wait_for(
            store, thread, proc,
            lambda it: any(
                i.kind == ItemKind.HOOK_INVOCATION and i.payload.get("phase") == "started" for i in it
            ),
            "in-flight command hook",
        )
        pgid, child_pid = _read_pid(leader), _read_pid(member)
        birth = process_birth_identity(child_pid)
        assert birth is not None
        deadline = time.monotonic() + 5
        while pgid in _group_members(pgid):
            assert time.monotonic() < deadline, "hook leader did not exit"
            time.sleep(0.02)
        assert child_pid in _group_members(pgid)
        assert not any(item.kind == ItemKind.TOOL_CALL for item in items)
        turn_id = _sole_running_turn(store)

        observer = open_session(workspace, ScriptedAdapter([]), thread_id="live-hook-observer")
        observer.close()
        assert child_pid in _group_members(pgid)
        _kill9(proc)

        # Reuse candidate: even with a currently live anchor PID and matching group
        # numbers, a different birth record cannot authorize a signal.
        marker, = command_jobs_dir().glob("hook_*.json")
        original = marker.read_bytes()
        wrong_birth = json.loads(original)
        wrong_birth["anchor_birth"] += "-stale"
        marker.write_text(json.dumps(wrong_birth))
        assert _status_after_open(workspace, thread, turn_id) == "interrupted"
        assert child_pid in _group_members(pgid)
        assert not marker.exists()
        fd = os.open(marker, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as saved:
            saved.write(original)
        assert _status_after_open(workspace, thread, turn_id) == "interrupted"
        _wait_for_group_exit(pgid)
        assert [
            item.payload.get("phase")
            for item in store.read_items(thread)
            if item.kind == ItemKind.HOOK_INVOCATION
        ] == ["started"]
    finally:
        _cleanup(proc, store)
        if pgid is not None and child_pid is not None:
            _kill_fixture_group(pgid, child_pid, birth)


@pytest.mark.skipif(not probe_backend().available, reason="no sandbox backend")
@pytest.mark.parametrize("substitute_scratch", [False, True])
def test_killed_worker_reclaims_only_its_original_sandbox_scratch(
    tmp_path: Path, substitute_scratch: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    thread = "scratch-recovery"
    workspace = _prepare(tmp_path, thread)
    command = (
        'printf "%s\\n" "$TMPDIR" > scratch-path; : > "$TMPDIR/worker-proof"; '
        'while true; do sleep .05; done'
    )
    proc = _start_child(
        tmp_path, workspace,
        [_tool_resp("c1", "bash", {"command": command, "yield_time_seconds": 0.5}), RESP_DONE],
        thread, "close",
    )
    store = _open_store(workspace)
    pgid: int | None = None
    anchor: int | None = None
    anchor_birth: str | None = None
    try:
        stdout, stderr = proc.communicate(timeout=20)
        assert proc.returncode == 1 and json.loads(stdout)["status"] == "completed", (stdout, stderr)
        meta = _running_session(store.read_items(thread))
        assert meta is not None
        pgid = int(meta["pgid"])
        marker = command_jobs_dir() / f"{meta['session_id']}.json"
        record = json.loads(marker.read_text())
        anchor, anchor_birth = int(record["anchor_pid"]), str(record["anchor_birth"])
        owner, owner_birth = int(record["host_pid"]), str(record["owner_birth"])
        assert process_birth_identity(owner) == owner_birth
        scratch = Path((workspace / "scratch-path").read_text().strip())
        assert (scratch / "worker-proof").is_file()
        if substitute_scratch:
            scratch.rename(scratch.with_name(scratch.name + "-substitution"))
            scratch.mkdir(mode=0o700)
            (scratch / "unrelated").touch()
        os.kill(owner, signal.SIGKILL)
        deadline = time.monotonic() + 5
        while process_birth_identity(owner) == owner_birth:
            assert time.monotonic() < deadline, "worker survived SIGKILL"
            time.sleep(0.02)
        if not substitute_scratch:
            with monkeypatch.context() as patch:
                patch.setattr(composition, "probe_process_group", lambda *_args: None)
                observer = open_session(workspace, ScriptedAdapter([]), thread_id="inconclusive-probe")
                observer.close()
                assert marker.exists() and (scratch / "worker-proof").exists()
                assert _group_members(pgid)
        observer = open_session(workspace, ScriptedAdapter([]), thread_id="scratch-recovery-observer")
        observer.close()
        _wait_for_group_exit(pgid)
        if substitute_scratch:
            assert (scratch / "unrelated").is_file()
        else:
            assert not scratch.exists()
    finally:
        _cleanup(proc, store)
        if pgid is not None and anchor is not None:
            _kill_fixture_group(pgid, anchor, anchor_birth)


@pytest.mark.skipif(not probe_backend().available, reason="no sandbox backend")
def test_reopened_writer_waits_for_detached_workspace_command(tmp_path: Path) -> None:
    workspace = _prepare(tmp_path, "serialized-worker")
    command = "printf live; touch started; while [ ! -f release ]; do sleep .05; done"
    original = _start_child(
        tmp_path, workspace,
        [_tool_resp("c1", "bash", {"command": command, "yield_time_seconds": 0.2}), RESP_DONE],
        "first", "close",
    )
    store = _open_store(workspace)
    writer: subprocess.Popen[bytes] | None = None
    pgid: int | None = None
    birth: str | None = None
    try:
        stdout, stderr = original.communicate(timeout=20)
        assert original.returncode == 1 and json.loads(stdout)["status"] == "completed", stderr
        meta = _running_session(store.read_items("first"))
        assert meta is not None
        session_id, pgid = str(meta["session_id"]), int(meta["pgid"])
        birth = process_birth_identity(pgid)
        writer = _start_child(
            tmp_path, workspace,
            [_tool_resp("write", "write", {"path": "writer.txt", "content": "second"}), RESP_DONE],
            "writer", "writer",
        )
        _wait_for(
            store, "writer", writer,
            lambda items: any(item.kind == ItemKind.MODEL_RESPONSE for item in items),
            "the second thread declared its write",
        )
        read = _manage(tmp_path, workspace, session_id, "reader", action="read")
        assert read["content"][0]["data"]["text"] == "live"
        assert not (workspace / "writer.txt").exists()
        cancelled = _manage(tmp_path, workspace, session_id, "controller", action="cancel")
        assert cancelled["metadata"]["status"] == "cancelled"
        stdout, stderr = writer.communicate(timeout=20)
        assert writer.returncode == 1 and json.loads(stdout)["status"] == "completed", stderr
        assert (workspace / "writer.txt").read_text() == "second"
        _wait_for_group_exit(pgid)
    finally:
        if writer is not None and writer.poll() is None:
            writer.kill()
            writer.wait(timeout=5)
        _cleanup(original, store)
        if pgid is not None:
            _kill_fixture_group(pgid, pgid, birth)


@pytest.mark.skipif(not probe_backend().available, reason="no sandbox backend")
def test_dependency_directories_are_readable_and_executable_but_not_writable(tmp_path: Path) -> None:
    workspace = _prepare(tmp_path, "dependency-floor")
    for name in (".venv", "node_modules"):
        directory = workspace / name
        directory.mkdir()
        script = directory / "run.sh"
        script.write_text("#!/bin/sh\nprintf executable\n")
        script.chmod(0o755)
    command = (
        "set -e; for dir in .venv node_modules; do "
        "cat \"$dir/run.sh\" >/dev/null; test \"$(\"$dir/run.sh\")\" = executable; "
        "if (printf changed > \"$dir/new.txt\") 2>/dev/null; then exit 9; fi; done"
    )
    replies = [
        _tool_resp("deps", "bash", {"command": command}),
        _tool_resp("read-dep", "read", {"path": ".venv/run.sh"}),
        _tool_resp("write-dep", "write", {"path": "node_modules/new.txt", "content": "changed"}),
        RESP_DONE,
    ]
    proc = _start_child(tmp_path, workspace, replies, "dependency-floor", "floor")
    store = _open_store(workspace)
    try:
        stdout, stderr = proc.communicate(timeout=20)
        assert proc.returncode == 1 and json.loads(stdout)["status"] == "completed", stderr
        items = store.read_items("dependency-floor")
        shell = _tool_result(items, "deps")
        assert shell["metadata"]["exit_code"] == 0, shell
        assert _tool_result(items, "read-dep")["status"] == "ok"
        assert _tool_result(items, "write-dep")["status"] == "denied"
        for name in (".venv", "node_modules"):
            assert not (workspace / name / "new.txt").exists()
    finally:
        _cleanup(proc, store)


@pytest.mark.skipif(not probe_backend().available, reason="no sandbox backend")
@pytest.mark.parametrize("mode", ["shell", "script"])
def test_waiting_writer_recovers_foreground_command_after_controller_exit(tmp_path: Path, mode: str) -> None:
    workspace = _prepare(tmp_path, f"foreground-{mode}")
    arguments = (
        {"command": "printf '%s\\n' \"$$\" > command-pid; while :; do sleep .05; done"}
        if mode == "shell"
        else {"command": ("exec python3 - <<'PY'\n"
            "import os, pathlib, time\n"
            "pathlib.Path('command-pid').write_text(str(os.getpid()))\n"
            "while True: time.sleep(.05)\nPY"
        )}
    )
    controller = _start_child(
        tmp_path, workspace,
        [_tool_resp("foreground", "bash", arguments), RESP_DONE], "controller", "foreground",
    )
    store = _open_store(workspace)
    writer: subprocess.Popen[bytes] | None = None
    group: int | None = None
    birth: str | None = None
    try:
        group = _read_pid(workspace / "command-pid")
        birth = process_birth_identity(group)
        assert birth is not None
        writer = _start_child(
            tmp_path, workspace,
            [_tool_resp("write", "write", {"path": "writer.txt", "content": "second"}), RESP_DONE],
            "writer", "writer",
        )
        _wait_for(
            store, "writer", writer,
            lambda items: any(item.kind == ItemKind.MODEL_RESPONSE for item in items),
            "the second thread declared its write",
        )
        _kill9(controller)
        stdout, stderr = writer.communicate(timeout=20)
        assert writer.returncode == 1 and json.loads(stdout)["status"] == "completed", stderr
        assert (workspace / "writer.txt").read_text() == "second"
        assert not _group_members(group)
    finally:
        if writer is not None and writer.poll() is None:
            writer.kill()
            writer.wait(timeout=5)
        _cleanup(controller, store)
        if group is not None:
            _kill_fixture_group(group, group, birth)


@pytest.mark.skipif(not probe_backend().available, reason="no sandbox backend")
@pytest.mark.parametrize("tool", ["shell", "script"])
def test_foreground_completion_preserves_a_replacement_scratch_directory(tmp_path: Path, tool: str) -> None:
    workspace = _prepare(tmp_path, "foreground-scratch")
    arguments = (
        {"command": "touch started; while [ ! -f release ]; do sleep .05; done"}
        if tool == "shell" else
        {"command": ("exec python3 - <<'PY'\n"
            "import time\nfrom pathlib import Path\n"
            "Path('started').touch()\n"
            "while not Path('release').is_file(): time.sleep(.05)\nPY"
        )}
    )
    controller = _start_child(
        tmp_path, workspace,
        [_tool_resp("foreground", "bash", arguments), RESP_DONE], "foreground", "foreground",
    )
    store = _open_store(workspace)
    record = None
    try:
        deadline = time.monotonic() + 10
        while not (workspace / "started").exists():
            assert controller.poll() is None and time.monotonic() < deadline, "foreground command did not start"
            time.sleep(0.02)
        marker, = command_jobs_dir().glob("cmd_*.json")
        record = json.loads(marker.read_bytes())
        scratch = Path(record["scratch"]["path"])
        scratch.rename(scratch.with_name(scratch.name + "-original"))
        scratch.mkdir(mode=0o700)
        sentinel = scratch / "unrelated"
        sentinel.write_text("preserve")
        (workspace / "release").touch()
        stdout, stderr = controller.communicate(timeout=20)
        assert controller.returncode == 1 and json.loads(stdout)["status"] == "completed", stderr
        assert _tool_result(store.read_items("foreground"), "foreground")["metadata"]["exit_code"] == 0
        assert sentinel.read_text() == "preserve"
        assert marker.is_file()
        assert not _group_members(record["pgid"])
    finally:
        _cleanup(controller, store)
        if record is not None:
            _kill_fixture_group(record["pgid"], record["anchor_pid"], record["anchor_birth"])


@pytest.mark.skipif(not probe_backend().available, reason="no sandbox backend")
@pytest.mark.parametrize("failure", ["worker", "worker_and_anchor", "worker_after_state_change"])
def test_waiting_writer_reaps_group_after_detached_worker_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str,
) -> None:
    if failure == "worker_after_state_change":
        monkeypatch.setenv("PRAXIS_STATE_DIR", str(tmp_path / "first-state"))
    workspace = _prepare(tmp_path, "worker-death")
    controller = _start_child(
        tmp_path, workspace,
        [_tool_resp("c1", "bash", {
            "command": "while :; do sleep .05; done",
            "yield_time_seconds": 0.2,
        }), RESP_DONE],
        "controller", "close",
    )
    store = _open_store(workspace)
    writer: subprocess.Popen[bytes] | None = None
    pgid: int | None = None
    anchor: int | None = None
    birth: str | None = None
    leader_birth: str | None = None
    try:
        stdout, stderr = controller.communicate(timeout=20)
        assert controller.returncode == 1 and json.loads(stdout)["status"] == "completed", stderr
        meta = _running_session(store.read_items("controller"))
        assert meta is not None
        pgid = int(meta["pgid"])
        leader_birth = process_birth_identity(pgid)
        marker = command_jobs_dir() / f"{meta['session_id']}.json"
        record = json.loads(marker.read_text())
        anchor, birth = int(record["anchor_pid"]), str(record["anchor_birth"])
        worker = int(record["host_pid"])
        assert process_birth_identity(worker) == record["owner_birth"]
        if failure == "worker_after_state_change":
            monkeypatch.setenv("PRAXIS_STATE_DIR", str(tmp_path / "second-state"))
        writer = _start_child(
            tmp_path, workspace,
            [_tool_resp("write", "write", {"path": "writer.txt", "content": "second"}), RESP_DONE],
            "writer", "writer",
        )
        _wait_for(
            store, "writer", writer,
            lambda items: any(item.kind == ItemKind.MODEL_RESPONSE for item in items),
            "the second thread declared its write",
        )
        assert _group_members(pgid)
        assert not (workspace / "writer.txt").exists()
        if failure == "worker_and_anchor":
            os.kill(anchor, signal.SIGKILL)
            deadline = time.monotonic() + 5
            while process_birth_identity(anchor) == birth:
                assert time.monotonic() < deadline
                time.sleep(0.02)
        os.kill(worker, signal.SIGKILL)
        stdout, stderr = writer.communicate(timeout=20)
        assert writer.returncode == 1 and json.loads(stdout)["status"] == "completed", stderr
        if failure == "worker_and_anchor":
            result = _tool_result(store.read_items("writer"), "write")
            assert result["error_code"] == "workspace_write_unavailable"
            assert not (workspace / "writer.txt").exists()
            assert _group_members(pgid) and marker.exists()
        else:
            assert (workspace / "writer.txt").read_text() == "second"
            assert not _group_members(pgid)
            assert not marker.exists()
    finally:
        if writer is not None and writer.poll() is None:
            writer.kill()
            writer.wait(timeout=5)
        _cleanup(controller, store)
        if pgid is not None and anchor is not None:
            _kill_fixture_group(pgid, anchor, birth)
            _kill_fixture_group(pgid, pgid, leader_birth)


def test_stable_controller_can_read_and_cancel_a_job_in_the_legacy_directory(tmp_path: Path) -> None:
    import asyncio

    from praxis.protocol.floor import legacy_command_jobs_dir
    from praxis.tools.builtins.command_sessions import CommandSessions

    workspace = _prepare(tmp_path, "legacy-job")

    async def scenario() -> None:
        previous = CommandSessions(workspace, jobs_dir=legacy_command_jobs_dir())
        started = await previous.start(
            ("/bin/sh", "-c", "printf legacy; sleep 30"),
            env={"PATH": os.defpath}, timeout_seconds=30, yield_time_seconds=0.2,
        )
        await previous.aclose()
        assert started.status == "running"
        current = CommandSessions(workspace)
        try:
            log = current.read(started.session_id, stream="stdout", offset=0, max_bytes=32)
            assert log.data == "legacy"
        finally:
            assert (await current.cancel(started.session_id)).status == "cancelled"
            await current.aclose()
        assert not (legacy_command_jobs_dir() / f"{started.session_id}.json").exists()

    asyncio.run(scenario())


def test_missing_scratch_retains_evidence_and_allows_another_writer(tmp_path: Path) -> None:
    from praxis.protocol.floor import ensure_host_state_dir
    from praxis.tools.builtins.command_sessions import CommandSessions
    from praxis.tools.builtins.process import scratch_identity, try_job_lock, write_job_record

    workspace = _prepare(tmp_path, "missing-scratch")
    ensure_host_state_dir()
    jobs = command_jobs_dir()
    jobs.mkdir(mode=0o700)
    scope = CommandSessions(workspace).workspace_scope()
    key = "cmd_" + "a" * 32
    scope_directory = jobs / scope
    scope_directory.mkdir(mode=0o700)
    job = scope_directory / key
    job.mkdir(mode=0o700)
    lock = try_job_lock(job / "run.lock")
    assert lock is not None
    lock.close()
    scratch = tmp_path / "praxis-scratch-missing"
    scratch.mkdir(mode=0o700)
    marker = jobs / f"{key}.json"
    birth = process_birth_identity(os.getpid())
    assert birth is not None
    write_job_record(marker, {
        "version": 1, "kind": "command", "phase": "prepared", "workspace_write": True,
        "scope": scope, "session_id": key, "created_at": time.time(), "host_pid": os.getpid(),
        "owner_birth": birth, "scratch": scratch_identity(str(scratch)),
    })
    original = marker.read_bytes()
    scratch.rmdir()

    writer = _start_child(
        tmp_path, workspace,
        [_tool_resp("write", "write", {"path": "writer.txt", "content": "second"}), RESP_DONE],
        "writer", "writer",
    )
    store = _open_store(workspace)
    try:
        stdout, stderr = writer.communicate(timeout=20)
        assert writer.returncode == 1 and json.loads(stdout)["status"] == "completed", stderr
        assert (workspace / "writer.txt").read_text() == "second"
        assert marker.read_bytes() == original
        assert not scratch.exists()
    finally:
        _cleanup(writer, store)
