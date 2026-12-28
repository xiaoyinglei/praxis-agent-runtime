"""Task 15:bash 后台会话 / CommandSessions / manage_command / 孤儿进程组清扫(B20/D13)。

分三层:
1. 真实 worker:并发 start 只开一个、容量上限只淘汰已取回终态者、
   spawn 半路失败收尸;
2. 真实子进程(无沙箱直跑):yield 返回 running + marker 形状/权限、cancel 整组回收;
3. seatbelt 真沙箱(``probe_backend().available`` 才跑)的 B20 三案:
   后台孙进程不绑架返回、yield 登记、cancel 后进程组真的消失。

测试纪律:显式 cancel 或等待终态，确认子进程组被收回。
观察持久结果与锁释放用 ``_wait_driver``。
"""

from __future__ import annotations

import asyncio
import errno
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from praxis import composition
from praxis.adapters.models.scripted import ScriptedAdapter
from praxis.adapters.sandbox.base import probe_backend
from praxis.adapters.sandbox.compile import compile_sandbox, finalize_sandbox
from praxis.core import recovery
from praxis.core.events import EventBus
from praxis.core.locks import WorkspaceWriteLock
from praxis.core.pipeline import ExecCtx
from praxis.process_identity import in_process_group, may_own_process, process_birth_identity
from praxis.protocol.floor import command_jobs_dir
from praxis.protocol.items import ItemKind
from praxis.protocol.messages import ToolCall
from praxis.protocol.permission import PermissionContext
from praxis.protocol.policy import NetworkPolicy, PermissionPolicy
from praxis.protocol.sandbox import ToolExecContext
from praxis.protocol.tools import ToolEffect
from praxis.store.log import ItemEntry, Store, read_committed_command_result
from praxis.store.turns import create_turn
from praxis.tools.builtins import command_sessions as command_sessions_module
from praxis.tools.builtins.command import CommandExecution, create_bash_tool
from praxis.tools.builtins.command_sessions import (
    CommandSessionError,
    CommandSessionHandle,
    CommandSessions,
    create_manage_command_tool,
)
from praxis.tools.builtins.process import (
    command_recovery_claim,
    reclaim_scratch,
    registered_process,
    scratch_identity,
    signal_group,
    try_job_lock,
    write_job_record,
)
from tests.praxis.tool_facts import allow_permission, dispatch

_AVAILABLE = probe_backend().available
_SESSION_ID = re.compile(r"cmd_[0-9a-f]{32}")
_MARKER_ID = "cmd_" + "a" * 32


# ---------------------------------------------------------------------------
# 脚手架:真实 worker 与持久状态
# ---------------------------------------------------------------------------


async def _start_command(sessions: CommandSessions, command: str) -> CommandSessionHandle:
    return await sessions.start(
        ("/bin/bash", "-lc", command),
        env={"PATH": os.defpath},
        timeout_seconds=10,
        yield_time_seconds=0.01,
    )


async def _wait_driver(jobs: Path, session_id: str) -> None:
    """Observe the durable result and await release of the worker's active slot."""
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        matches = list(jobs.glob(f"*/{session_id}/result.json"))
        if matches and not (jobs / f"{session_id}.json").exists():
            lock = try_job_lock(matches[0].parent.parent / "active.lock")
            if lock is not None:
                lock.close()
                return
        await asyncio.sleep(0.02)
    pytest.fail(f"command {session_id} did not settle")


def _write_marker(directory: Path, name: str, **fields: Any) -> Path:
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    payload: dict[str, Any] = {
        "session_id": name,
        "host_pid": 999_998,  # 默认视为已死宿主;存活用例显式覆盖
        "pid": 4242,
        "pgid": 4242,
        "command_prefix": "python -m http.server",
        "created_at": 1.0,
    }
    payload.update(fields)
    path = directory / f"{name}.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    os.chmod(path, 0o600)  # 与宿主写出的 marker 同权限;_read_marker 会拒绝宽松权限
    return path


def _kill_recorder() -> tuple[list[tuple[int, signal.Signals]], Any]:
    killed: list[tuple[int, signal.Signals]] = []

    def kill_group(pgid: int, sig: signal.Signals) -> bool:
        killed.append((pgid, sig))
        return True

    return killed, kill_group


def _group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        listing = subprocess.run(
            ["/bin/ps", "-A", "-o", "pgid=,stat="], capture_output=True, text=True, check=True, timeout=5,
        )
        return any(
            int(group) == pgid and not status.startswith("Z")
            for group, status in map(str.split, listing.stdout.splitlines())
        )
    return True


def _wait_group_dead(pgid: int, budget: float = 5.0) -> None:
    deadline = time.monotonic() + budget
    while _group_alive(pgid):
        assert time.monotonic() < deadline, f"process group {pgid} survived cancellation"
        time.sleep(0.05)


# ---------------------------------------------------------------------------
# 常量与 schema
# ---------------------------------------------------------------------------


def test_capacity_constants_are_literal() -> None:
    assert command_sessions_module._MAX_RUNNING == 1
    assert command_sessions_module._MAX_RETAINED == 32


def test_delivery_command_docs_distinguish_candidate_from_live_git(tmp_path: Path) -> None:
    description = create_bash_tool(tmp_path, isolated=True).definition.description
    assert ".git" in description and "preview_changes" in description
    assert "network_domains" not in description
    assert "preview_changes" not in create_bash_tool(tmp_path).definition.description


def test_bash_yield_schema_bounds(tmp_path: Path) -> None:
    tool = create_bash_tool(tmp_path)
    tool.validate_input({"command": "true", "yield_time_seconds": 0.001})
    tool.validate_input({"command": "true", "yield_time_seconds": 60})
    with pytest.raises(ValueError):
        tool.validate_input({"command": "true", "yield_time_seconds": 0})
    with pytest.raises(ValueError):
        tool.validate_input({"command": "true", "yield_time_seconds": 61})


def test_manage_command_policy_surface_and_schema_defaults(tmp_path: Path) -> None:
    sessions = CommandSessions(tmp_path)
    tool = create_manage_command_tool(sessions)
    assert tool.definition.name == "manage_command"
    assert tool.static_effects == frozenset({ToolEffect.READ_WORKSPACE})
    assert tool.timeout_seconds == 65
    assert tool.max_model_output_bytes == 150_000
    use = tool.resolve_use({"session_id": "cmd_x", "action": "status"})
    assert use.effects == frozenset({ToolEffect.READ_WORKSPACE})
    assert use.targets[0].value == str(tmp_path.resolve())
    properties = tool.definition.input_schema["properties"]
    assert properties["action"]["enum"] == ("status", "wait", "cancel", "read")  # type: ignore[index]
    assert properties["wait_seconds"]["default"] == 10  # type: ignore[index]
    assert properties["max_bytes"]["default"] == 16_000  # type: ignore[index]
    assert properties["stream"]["default"] == "stdout"  # type: ignore[index]
    assert properties["offset"]["default"] == 0  # type: ignore[index]


def test_yield_without_owner_fails_loud(tmp_path: Path) -> None:
    """M6:没有 CommandSessions owner 时不得静默退化成前台阻塞。"""

    async def scenario() -> Any:
        return await create_bash_tool(tmp_path).run(
            {"command": "sleep 20", "yield_time_seconds": 0.5}, ToolExecContext()
        )

    result = asyncio.run(scenario())
    assert result.error is not None
    assert result.error.code == "command_session_unavailable"


def test_manage_command_marker_without_session_is_lost(tmp_path: Path) -> None:
    """marker 在(崩溃前登记过)但本进程无终态 → command_session_lost,不是 not_found。"""
    jobs = tmp_path / "jobs"
    name = "cmd_" + "a" * 32
    _write_marker(jobs, name)

    async def scenario() -> Any:
        sessions = CommandSessions(tmp_path, jobs_dir=jobs)
        try:
            return await create_manage_command_tool(sessions).run(
                {"session_id": name, "action": "status"}, ToolExecContext()
            )
        finally:
            await sessions.aclose()

    result = asyncio.run(scenario())
    assert result.error is not None
    assert result.error.code == "command_session_lost"


def test_manage_command_unknown_session(tmp_path: Path) -> None:
    async def scenario() -> Any:
        sessions = CommandSessions(tmp_path, jobs_dir=tmp_path / "jobs")
        try:
            return await create_manage_command_tool(sessions).run(
                {"session_id": "cmd_" + "0" * 32, "action": "status"}, ToolExecContext()
            )
        finally:
            await sessions.aclose()

    result = asyncio.run(scenario())
    assert result.error is not None
    assert result.error.code == "command_session_not_found"


# ---------------------------------------------------------------------------
# 并发/容量/关闭语义
# ---------------------------------------------------------------------------


def test_concurrent_start_never_double_opens(tmp_path: Path) -> None:
    async def scenario() -> list[Any]:
        jobs = tmp_path / "jobs"
        sessions = CommandSessions(tmp_path, jobs_dir=jobs)
        second = CommandSessions(tmp_path, jobs_dir=jobs)
        results = await asyncio.gather(
            _start_command(sessions, "sleep 20"),
            _start_command(second, "sleep 20"),
            return_exceptions=True,
        )
        for handle in results:
            if isinstance(handle, CommandSessionHandle):
                assert (await second.cancel(handle.session_id)).status == "cancelled"
        return results

    results = asyncio.run(scenario())
    handles = [r for r in results if isinstance(r, CommandSessionHandle)]
    errors = [r for r in results if isinstance(r, CommandSessionError)]
    assert len(handles) == 1
    assert len(errors) == 1
    assert errors[0].code == "command_session_busy"


def test_capacity_rejects_when_all_unobserved(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.setattr(command_sessions_module, "_MAX_RETAINED", 2)

    async def scenario() -> str:
        jobs = tmp_path / "jobs"
        sessions = CommandSessions(tmp_path, jobs_dir=jobs)
        for index in range(2):
            gate = f"release-{index}"
            handle = await _start_command(sessions, f"while [ ! -f {gate} ]; do sleep .05; done")
            assert handle.status == "running"
            (tmp_path / gate).touch()
            await _wait_driver(jobs, handle.session_id)
        await sessions.aclose()
        with pytest.raises(CommandSessionError) as error:
            await _start_command(CommandSessions(tmp_path, jobs_dir=jobs), "true")
        return error.value.code

    assert asyncio.run(scenario()) == "command_session_capacity"


def test_observed_terminal_is_evictable(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.setattr(command_sessions_module, "_MAX_RETAINED", 2)

    async def scenario() -> None:
        jobs = tmp_path / "jobs"
        sessions = CommandSessions(tmp_path, jobs_dir=jobs)
        for index in range(2):
            gate = f"release-{index}"
            handle = await _start_command(sessions, f"while [ ! -f {gate} ]; do sleep .05; done")
            assert handle.status == "running"
            (tmp_path / gate).touch()
            await _wait_driver(jobs, handle.session_id)
            view = await sessions.wait(handle.session_id, 1.0)
            assert view.status == "completed"
        third = await _start_command(sessions, "sleep 20")
        assert third.status == "running"
        assert (await sessions.cancel(third.session_id)).status == "cancelled"

    asyncio.run(scenario())


def test_capacity_skips_foreground_job_before_marker_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(command_sessions_module, "_MAX_RETAINED", 1)
    workspace = tmp_path / "workspace"
    (workspace / ".praxis").mkdir(parents=True)
    jobs = tmp_path / "jobs"
    scratch = tmp_path / "praxis-scratch-foreground"
    scratch.mkdir(mode=0o700)
    sessions = CommandSessions(workspace, jobs_dir=jobs)
    register = command_sessions_module.registered_process

    async def scenario() -> None:
        retired = await _start_command(sessions, "true")
        await _wait_driver(jobs, retired.session_id)
        assert (await sessions.wait(retired.session_id, 1.0)).status == "completed"
        scope = jobs / sessions.workspace_scope()

        def collect_before_marker(*args: Any, **kwargs: Any) -> Any:
            marker = kwargs["marker"]
            assert not marker.exists()
            sessions._evict(scope)
            assert not (scope / retired.session_id).exists()
            with pytest.raises(CommandSessionError) as error:
                sessions._evict(scope)
            assert error.value.code == "command_session_capacity"
            assert (scope / marker.stem).is_dir()
            return register(*args, **kwargs)

        monkeypatch.setattr(command_sessions_module, "registered_process", collect_before_marker)
        fd = os.open(workspace, os.O_RDONLY | os.O_DIRECTORY)
        try:
            async with sessions.register_foreground(
                ("/usr/bin/true",), cwd=workspace, env={"PATH": os.defpath},
                scratch=str(scratch), workspace_write_fd=fd,
            ) as owned:
                assert await owned.process.wait() == 0
        finally:
            os.close(fd)

    asyncio.run(scenario())


def test_linked_receipt_requires_exact_window_and_original_database(tmp_path: Path) -> None:
    database = tmp_path / "thread.sqlite"
    store = Store(database)
    jobs = tmp_path / "jobs"
    owner = CommandSessions(
        tmp_path, jobs_dir=jobs, dispatch_db_path=database, dispatch_result=read_committed_command_result,
    )
    info = database.stat()
    db_identity = info.st_dev, info.st_ino

    async def finish(dispatch_id: str) -> str:
        handle = await owner.start(
            ("/usr/bin/true",), env={"PATH": os.defpath},
            timeout_seconds=5, yield_time_seconds=1, dispatch_item_id=dispatch_id,
        )
        await _wait_driver(jobs, handle.session_id)
        assert owner.retained_result(dispatch_id) is not None
        return handle.session_id

    try:
        create_turn(store, turn_id="turn", thread_id="thread", binding={})
        (dispatch,) = store.append_items(
            "thread",
            "turn",
            [
                ItemEntry(ItemKind.TOOL_DISPATCH, {"permission": allow_permission(), "call_id": "call", "name": "bash", "declaration_seq": 1}),
            ],
        )
        session_id = asyncio.run(finish(dispatch.item_id))
        result = {
            "call_id": "call",
            "name": "bash",
            "status": "ok",
            "dispatch_id": dispatch.item_id,
            "evidence": {"session_id": session_id},
        }
        store.append_items(
            "thread",
            "turn",
            [
                ItemEntry(ItemKind.TOOL_RESULT, {**result, "declaration_seq": 2}),
            ],
        )
        assert read_committed_command_result(database, db_identity, dispatch.item_id) is None
        store.append_items(
            "thread",
            "turn",
            [
                ItemEntry(ItemKind.TOOL_RESULT, {**result, "declaration_seq": 1}),
            ],
        )
        assert read_committed_command_result(database, db_identity, dispatch.item_id) is not None
    finally:
        store.close()

    original = tmp_path / "original.sqlite"
    database.rename(original)
    shutil.copyfile(original, database)
    rebound = CommandSessions(
        tmp_path, jobs_dir=jobs, dispatch_db_path=database, dispatch_result=read_committed_command_result,
    )
    assert read_committed_command_result(database, db_identity, dispatch.item_id) is None
    assert rebound.retained_result(dispatch.item_id) is None
    dispatch_record = jobs / rebound.workspace_scope() / session_id / "dispatch.json"
    dispatch_record.unlink()
    assert rebound.retained_result(dispatch.item_id) is None


def test_aclose_is_idempotent_and_detaches_running(tmp_path: Path) -> None:
    async def scenario() -> None:
        jobs = tmp_path / "jobs"
        sessions = CommandSessions(tmp_path, jobs_dir=jobs)
        handle = await _start_command(sessions, "sleep 20")
        assert handle.status == "running"
        await sessions.aclose()
        await sessions.aclose()
        reopened = CommandSessions(tmp_path, jobs_dir=jobs)
        try:
            assert reopened.get(handle.session_id).status == "running"
        finally:
            assert (await reopened.cancel(handle.session_id)).status == "cancelled"

    asyncio.run(scenario())


def test_start_after_aclose_cannot_execute(tmp_path: Path) -> None:
    jobs = tmp_path / "jobs"

    async def scenario() -> None:
        sessions = CommandSessions(tmp_path, jobs_dir=jobs)
        await sessions.aclose()
        with pytest.raises(CommandSessionError) as excinfo:
            await _start_command(sessions, "touch unintended")
        assert excinfo.value.code == "command_session_unavailable"
        assert list(jobs.glob("*.json")) == []
        assert not (tmp_path / "unintended").exists()

    asyncio.run(scenario())


def test_worker_is_not_lost_until_its_recovery_lock_is_released(tmp_path: Path) -> None:
    sessions = CommandSessions(tmp_path, jobs_dir=tmp_path / "jobs")
    job = tmp_path / "worker"
    job.mkdir(mode=0o700)
    command_sessions_module.write_job_record(job / "started.json", {"pid": 42})
    lock = command_sessions_module.try_job_lock(job / "run.lock")
    assert lock is not None
    with lock:
        assert sessions._snapshot(job, output=False).status == "running"
    assert sessions._snapshot(job, output=False).status == "lost"


def test_killed_worker_marks_outcome_lost_and_sweeps_group(tmp_path: Path) -> None:
    async def scenario() -> None:
        jobs = tmp_path / "jobs"
        sessions = CommandSessions(tmp_path, jobs_dir=jobs)
        handle = await _start_command(sessions, "sleep 20")
        marker = jobs / f"{handle.session_id}.json"
        record = json.loads(marker.read_text())
        try:
            assert may_own_process(record["host_pid"], record["owner_birth"])
            os.kill(record["host_pid"], signal.SIGKILL)
            assert (await sessions.wait(handle.session_id, 5)).status == "lost"
            summaries = recovery.sweep_orphan_command_jobs(
                jobs, kill_group=signal_group, owner_identity=may_own_process, group_identity=in_process_group,
                command_claim=command_recovery_claim,
            )
            assert [s.state for s in summaries] == ["killed"]
            assert not marker.exists()
            _wait_group_dead(handle.pgid)
        finally:
            if in_process_group(record["anchor_pid"], handle.pgid, record["anchor_birth"]):
                signal_group(handle.pgid, signal.SIGKILL)

    asyncio.run(scenario())


# ---------------------------------------------------------------------------
# 真实子进程:yield 登记 / marker 形状 / 单开 / cancel 整组回收
# ---------------------------------------------------------------------------


def test_foreground_metadata_carries_pid_state(tmp_path: Path) -> None:
    async def scenario() -> Any:
        sessions = CommandSessions(tmp_path, jobs_dir=tmp_path / "jobs")
        try:
            return await create_bash_tool(tmp_path, sessions=sessions).run(
                {"command": "true"}, ToolExecContext()
            )
        finally:
            await sessions.aclose()

    result = asyncio.run(scenario())
    assert result.evidence["exit_code"] == 0
    assert result.evidence["state"] == "completed"  # R-T15-10:与视图 status 同一词汇
    assert isinstance(result.evidence["pid"], int)
    assert result.evidence["pgid"] == result.evidence["pid"]


def test_yield_returns_running_registers_marker_and_cancel_reaps(tmp_path: Path) -> None:
    jobs = tmp_path / "jobs"

    async def scenario() -> tuple[Any, Any, bool, bool]:
        sessions = CommandSessions(tmp_path, jobs_dir=jobs)
        try:
            bash = create_bash_tool(tmp_path, sessions=sessions)
            manage = create_manage_command_tool(sessions)
            result = await bash.run(
                {"command": "sleep 20", "yield_time_seconds": 0.5}, ToolExecContext()
            )
            session_id = result.evidence["session_id"]
            marker = jobs / f"{session_id}.json"
            pgid = int(result.evidence["pgid"])
            exists_before = marker.exists()
            cancelled = await manage.run(
                {"session_id": session_id, "action": "cancel"}, ToolExecContext()
            )
            _wait_group_dead(pgid)
            return result, cancelled, exists_before, marker.exists()
        finally:
            await sessions.aclose()

    result, cancelled, exists_before, exists_after = asyncio.run(scenario())
    assert result.evidence["state"] == "running"
    assert _SESSION_ID.fullmatch(str(result.evidence["session_id"]))
    assert exists_before
    assert cancelled.status == "ok", cancelled.error.code
    assert cancelled.evidence["status"] == "cancelled"
    assert not exists_after


def test_marker_and_jobs_dir_have_private_modes(tmp_path: Path) -> None:
    jobs = tmp_path / "jobs"

    async def scenario() -> tuple[int, int, dict[str, Any]]:
        sessions = CommandSessions(tmp_path, jobs_dir=jobs)
        try:
            result = await create_bash_tool(tmp_path, sessions=sessions).run(
                {"command": "sleep 20", "yield_time_seconds": 0.3}, ToolExecContext()
            )
            marker = jobs / f"{result.evidence['session_id']}.json"
            payload = json.loads(marker.read_text(encoding="utf-8"))
            assert payload["owner_birth"] == process_birth_identity(payload["host_pid"])
            assert in_process_group(payload["anchor_pid"], payload["pgid"], payload["anchor_birth"])
            modes = jobs.stat().st_mode & 0o777, marker.stat().st_mode & 0o777
            await sessions.cancel(marker.stem)
            return (*modes, payload)
        finally:
            await sessions.aclose()

    dir_mode, marker_mode, payload = asyncio.run(scenario())
    assert dir_mode == 0o700
    assert marker_mode == 0o600
    assert set(payload) == {
        "session_id",
        "host_pid",
        "pid",
        "pgid",
        "created_at",
        "version",
        "kind",
        "owner_birth",
        "anchor_pid",
        "anchor_birth",
        "phase",
        "scope",
        "scratch",
        "workspace_write",
    }
    assert _SESSION_ID.fullmatch(payload["session_id"])
    assert payload["host_pid"] != os.getpid()
    assert payload["pid"] == payload["pgid"]


def test_terminal_within_yield_window_returns_exit_and_leaves_no_marker(tmp_path: Path) -> None:
    jobs = tmp_path / "jobs"

    async def scenario() -> Any:
        sessions = CommandSessions(tmp_path, jobs_dir=jobs)
        try:
            return await create_bash_tool(tmp_path, sessions=sessions).run(
                {"command": "echo fast; exit 3", "yield_time_seconds": 10}, ToolExecContext()
            )
        finally:
            await sessions.aclose()

    result = asyncio.run(scenario())
    assert result.evidence["state"] == "completed"
    assert result.evidence["exit_code"] == 3
    assert "fast" in result.output["text"]
    assert list(jobs.glob("*.json")) == []


def test_only_one_running_session_rejects_second_bash(tmp_path: Path) -> None:
    async def scenario() -> tuple[Any, Any]:
        sessions = CommandSessions(tmp_path, jobs_dir=tmp_path / "jobs")
        try:
            bash = create_bash_tool(tmp_path, sessions=sessions)
            first = await bash.run(
                {"command": "sleep 20", "yield_time_seconds": 0.2}, ToolExecContext()
            )
            second = await bash.run(
                {"command": "echo nope", "yield_time_seconds": 0.2}, ToolExecContext()
            )
            await create_manage_command_tool(sessions).run(
                {"session_id": first.evidence["session_id"], "action": "cancel"},
                ToolExecContext(),
            )
            return first, second
        finally:
            await sessions.aclose()

    first, second = asyncio.run(scenario())
    assert first.evidence["state"] == "running"
    assert second.error is not None
    assert second.error.code == "command_session_busy"


def test_yield_wait_cancel_does_not_cancel_running_command(tmp_path: Path) -> None:
    """R-T15-4:取消等待(bash 的 yield 窗口)不得连带取消命令——那是 cancel 的职责。"""
    jobs = tmp_path / "jobs"

    async def scenario() -> tuple[Any, Any]:
        sessions = CommandSessions(tmp_path, jobs_dir=jobs)
        try:
            bash = create_bash_tool(tmp_path, sessions=sessions)
            manage = create_manage_command_tool(sessions)
            task = asyncio.create_task(
                bash.run({"command": "sleep 20", "yield_time_seconds": 30}, ToolExecContext())
            )
            deadline = time.monotonic() + 5
            while not list(jobs.glob("*/cmd_*/started.json")) and time.monotonic() < deadline:
                await asyncio.sleep(0.02)
            readiness = list(jobs.glob("*/cmd_*/started.json"))
            assert readiness, "background session did not commit readiness"
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            session_id = readiness[0].parent.name
            status = await manage.run(
                {"session_id": session_id, "action": "status"}, ToolExecContext()
            )
            cancelled = await manage.run(
                {"session_id": session_id, "action": "cancel"}, ToolExecContext()
            )
            return status, cancelled
        finally:
            await sessions.aclose()

    status, cancelled = asyncio.run(scenario())
    assert status.evidence["status"] == "running"
    assert cancelled.evidence["status"] == "cancelled"


def test_manage_wait_returns_running_then_terminal(tmp_path: Path) -> None:
    async def scenario() -> tuple[Any, Any, Path]:
        sessions = CommandSessions(tmp_path, jobs_dir=tmp_path / "jobs")
        try:
            bash = create_bash_tool(tmp_path, sessions=sessions)
            manage = create_manage_command_tool(sessions)
            started = await bash.run(
                {"command": "sleep 0.4", "yield_time_seconds": 0.05}, ToolExecContext()
            )
            session_id = started.evidence["session_id"]
            still_running = await manage.run(
                {"session_id": session_id, "action": "wait", "wait_seconds": 0.05},
                ToolExecContext(),
            )
            finished = await manage.run(
                {"session_id": session_id, "action": "wait", "wait_seconds": 5},
                ToolExecContext(),
            )
            return still_running, finished, tmp_path / "jobs" / f"{session_id}.json"
        finally:
            await sessions.aclose()

    still_running, finished, marker = asyncio.run(scenario())
    assert still_running.evidence["status"] == "running"
    assert finished.evidence["status"] == "completed"
    assert finished.evidence["exit_code"] == 0
    assert not marker.exists()


@pytest.mark.parametrize(("word", "budget"), [("hello", 5), ("你", 1)])
def test_manage_read_returns_window_and_cursor(tmp_path: Path, word: str, budget: int) -> None:
    """R-T15-10:action=read 真接 CommandSessions.read(不再有无消费者的 schema)。"""

    async def scenario() -> tuple[Any, Any]:
        sessions = CommandSessions(tmp_path, jobs_dir=tmp_path / "jobs")
        try:
            bash = create_bash_tool(tmp_path, sessions=sessions)
            manage = create_manage_command_tool(sessions)
            started = await bash.run(
                {"command": f"echo {word}-read; sleep 20", "yield_time_seconds": 0.3},
                ToolExecContext(),
            )
            session_id = started.evidence["session_id"]
            first = await manage.run(
                {"session_id": session_id, "action": "read", "offset": 0, "max_bytes": budget},
                ToolExecContext(),
            )
            rest = await manage.run(
                {
                    "session_id": session_id,
                    "action": "read",
                    "offset": first.evidence["next_offset"],
                    "max_bytes": 16_000,
                },
                ToolExecContext(),
            )
            await manage.run(
                {"session_id": session_id, "action": "cancel"}, ToolExecContext()
            )
            return first, rest
        finally:
            await sessions.aclose()

    first, rest = asyncio.run(scenario())
    assert first.output["text"] == word
    assert first.evidence["next_offset"] == len(word.encode())
    assert rest.output["text"].startswith("-read")
    assert isinstance(first.evidence["end_offset"], int)


def test_running_log_is_bounded_and_reports_truncation(tmp_path: Path) -> None:
    async def scenario() -> None:
        sessions = CommandSessions(tmp_path, jobs_dir=tmp_path / "jobs")
        command = await _start_command(sessions, 'printf "%020000d" 0; sleep 20')
        deadline = time.monotonic() + 4
        try:
            while True:
                chunk = sessions.read(command.session_id, stream="stdout", offset=15998, max_bytes=10)
                if chunk.truncated:
                    break
                assert time.monotonic() < deadline, "running log did not report truncation"
                await asyncio.sleep(0.02)
            assert sessions.get(command.session_id).status == "running"
            assert chunk.data == "00"
            assert chunk.end_offset == chunk.next_offset == 16000
        finally:
            assert (await sessions.cancel(command.session_id)).status == "cancelled"

    asyncio.run(scenario())


def test_registered_launch_does_not_execute_when_readiness_commit_fails(tmp_path: Path) -> None:
    marker = tmp_path / "jobs" / f"{_MARKER_ID}.json"
    effect = tmp_path / "unexpected-command"
    group = 0

    def fail_readiness(pgid: int) -> None:
        nonlocal group
        group = pgid
        assert marker.exists()
        assert not effect.exists()
        raise OSError("readiness commit failed")

    async def scenario() -> None:
        with pytest.raises(OSError, match="readiness commit failed"):
            async with registered_process(
                ("/usr/bin/touch", str(effect)), cwd=tmp_path, env={"PATH": os.defpath},
                marker=marker, kind="command", stdin=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL, before_release=fail_readiness,
            ):
                pytest.fail("failed launch entered the command body")

    asyncio.run(scenario())
    assert not marker.exists()
    assert not effect.exists()
    assert group > 0
    _wait_group_dead(group)


def test_prepared_scratch_stays_owned_through_worker_lock_transfer(tmp_path: Path) -> None:
    jobs = tmp_path / "jobs"
    scope = "a" * 64
    job = jobs / scope / _MARKER_ID
    jobs.mkdir(mode=0o700)
    job.parent.mkdir(mode=0o700)
    job.mkdir(mode=0o700)
    scratch = tmp_path / "praxis-scratch-prepared"
    scratch.mkdir(mode=0o700)
    (scratch / "proof").touch()
    marker = jobs / f"{_MARKER_ID}.json"
    lock = try_job_lock(job / "run.lock")
    assert lock is not None
    killed, kill_group = _kill_recorder()
    with lock:
        write_job_record(marker, {
            "version": 1, "kind": "command", "phase": "prepared", "scope": scope,
            "session_id": _MARKER_ID, "host_pid": os.getpid(), "created_at": time.time(),
            "owner_birth": process_birth_identity(os.getpid()), "scratch": scratch_identity(str(scratch)),
        })
        live = recovery.sweep_orphan_command_jobs(
            jobs, kill_group=kill_group, owner_identity=may_own_process,
            group_identity=in_process_group, command_claim=command_recovery_claim, reclaim_scratch=reclaim_scratch,
        )
        assert [s.state for s in live] == ["other_host"]
        assert scratch.exists() and marker.exists()
    stale = recovery.sweep_orphan_command_jobs(
        jobs, kill_group=kill_group, owner_identity=may_own_process,
        group_identity=in_process_group, command_claim=command_recovery_claim, reclaim_scratch=reclaim_scratch,
    )
    assert [s.state for s in stale] == ["stale"]
    assert not scratch.exists() and not marker.exists()
    assert (job / "observed.json").is_file()
    assert killed == []


@pytest.mark.parametrize("issued", [False, True])
def test_sweep_reloads_marker_after_worker_registers_then_dies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, issued: bool,
) -> None:
    jobs = tmp_path / "jobs"
    scope = "a" * 64
    job = jobs / scope / _MARKER_ID
    jobs.mkdir(mode=0o700)
    job.parent.mkdir(mode=0o700)
    job.mkdir(mode=0o700)
    marker = jobs / f"{_MARKER_ID}.json"
    ready = tmp_path / "released"
    held = try_job_lock(job / "run.lock")
    assert held is not None
    bootstrap = """
import asyncio, os, sys, time
from pathlib import Path
from praxis.process_identity import process_birth_identity
from praxis.tools.builtins.process import registered_process, write_job_record

def before_release(pid):
    if sys.argv[6] == "True":
        write_job_record(Path(sys.argv[5]) / "started.json", {
            "pid": pid, "worker_pid": os.getpid(), "worker_birth": process_birth_identity(os.getpid()),
        })
    else:
        Path(sys.argv[3]).touch()
        time.sleep(40)

async def run():
    async with registered_process(
        ("/bin/sleep", "40"), cwd=Path.cwd(), env={"PATH": os.defpath},
        marker=Path(sys.argv[1]), kind="command", stdin=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL, retained={"scope": sys.argv[2], "scratch": None},
        before_release=before_release,
    ):
        Path(sys.argv[3]).touch()
        await asyncio.sleep(40)

with os.fdopen(int(sys.argv[4]), "rb"):
    assert os.read(0, 1) == b"1"
    asyncio.run(run())
"""
    with held:
        write_job_record(marker, {
            "version": 1, "kind": "command", "phase": "prepared", "scope": scope,
            "session_id": _MARKER_ID, "host_pid": os.getpid(), "created_at": time.time(),
            "owner_birth": process_birth_identity(os.getpid()), "scratch": None,
        })
        worker = subprocess.Popen(
            [
                sys.executable, "-c", bootstrap, str(marker), scope, str(ready),
                str(held.fileno()), str(job), str(issued),
            ],
            stdin=subprocess.PIPE, pass_fds=(held.fileno(),),
        )
    original_read = recovery._read_marker
    registered: dict[str, Any] = {}

    def finish_launch_after_first_read(path: Path) -> dict[str, Any] | None:
        record = original_read(path)
        if record is not None and record.get("phase") == "prepared" and not registered:
            assert worker.stdin is not None
            worker.stdin.write(b"1")
            worker.stdin.flush()
            deadline = time.monotonic() + 5
            while not ready.exists():
                assert worker.poll() is None and time.monotonic() < deadline
                time.sleep(0.01)
            registered.update(json.loads(marker.read_text()))
            assert in_process_group(registered["anchor_pid"], registered["pgid"], registered["anchor_birth"])
            worker.kill()
            assert worker.wait(timeout=5) == -signal.SIGKILL
        return record

    monkeypatch.setattr(recovery, "_read_marker", finish_launch_after_first_read)

    def guarded_signal(pgid: int, sig: signal.Signals) -> bool:
        with command_recovery_claim(marker, scope) as competitor:
            assert competitor is None, "reconciliation dropped the run lock before signaling"
        return signal_group(pgid, sig)

    try:
        summaries = recovery.sweep_orphan_command_jobs(
            jobs, kill_group=guarded_signal, owner_identity=may_own_process,
            group_identity=in_process_group, command_claim=command_recovery_claim, reclaim_scratch=reclaim_scratch,
        )
        assert len(summaries) == 1
        assert summaries[0].state in (("killed",) if issued else ("stale", "killed"))
        assert registered and not marker.exists()
        assert (job / "observed.json").exists() is not issued
        _wait_group_dead(registered["pgid"])
    finally:
        if worker.poll() is None:
            worker.kill()
            worker.wait(timeout=5)
        if worker.stdin is not None:
            worker.stdin.close()
        if registered and in_process_group(registered["anchor_pid"], registered["pgid"], registered["anchor_birth"]):
            signal_group(registered["pgid"], signal.SIGKILL)


def test_failed_worker_bootstrapping_does_not_consume_capacity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(command_sessions_module, "_MAX_RETAINED", 1)
    jobs = tmp_path / "jobs"

    async def scenario() -> None:
        sessions = CommandSessions(tmp_path, jobs_dir=jobs)
        with monkeypatch.context() as startup:
            startup.setattr(command_sessions_module, "TRUSTED_PYTHON", "/usr/bin/true")
            with pytest.raises(CommandSessionError) as error:
                await _start_command(sessions, "touch should-not-launch")
            assert error.value.code == "command_session_unavailable"
        assert not (tmp_path / "should-not-launch").exists()
        summaries = recovery.sweep_orphan_command_jobs(
            jobs, kill_group=signal_group, owner_identity=may_own_process,
            group_identity=in_process_group, command_claim=command_recovery_claim, reclaim_scratch=reclaim_scratch,
        )
        assert [s.state for s in summaries] == ["stale"]
        assert not list(jobs.glob("*.json"))

        healthy = await _start_command(sessions, "sleep 20")
        assert healthy.status == "running"
        assert (await sessions.cancel(healthy.session_id)).status == "cancelled"

    asyncio.run(scenario())


@pytest.mark.parametrize("receipt_before_cancel", [False, True])
def test_startup_timeout_orders_cancellation_against_readiness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, receipt_before_cancel: bool,
) -> None:
    jobs = tmp_path / "jobs"
    waiting = tmp_path / "worker-waiting"
    release = tmp_path / "release-worker"
    effect = tmp_path / "unexpected-command"
    # Gate the actual worker in its own interpreter. Keep the immutable bundle
    # intact and synchronize on readiness publication, independent of source layout.
    bootstrap = f"""
import asyncio, sys, time
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from praxis.tools.builtins import command_worker as worker

publish = worker.write_job_record
attach = worker.CommandExecution.attach

def publish_after_release(path, record):
    if path.name == "started.json":
        Path({str(waiting)!r}).touch()
        deadline = time.monotonic() + 5
        while not Path({str(release)!r}).exists():
            if time.monotonic() >= deadline:
                raise TimeoutError("test barrier")
            time.sleep(0.01)
    publish(path, record)

async def attach_after_effect(*args, **kwargs):
    for _ in range(40):
        if Path({str(effect)!r}).exists():
            break
        await asyncio.sleep(0.01)
    return await attach(*args, **kwargs)

worker.write_job_record = publish_after_release
worker.CommandExecution.attach = staticmethod(attach_after_effect)
worker.main(*sys.argv[2:])
"""
    monkeypatch.setattr(command_sessions_module, "WORKER_BOOTSTRAP", bootstrap)
    if receipt_before_cancel:
        original_cancel = CommandSessions._request_cancel

        def allow_dispatch_then_cancel(job: Path) -> None:
            release.touch()
            deadline = time.monotonic() + 5
            while not effect.exists():
                assert time.monotonic() < deadline
                time.sleep(0.01)
            original_cancel(job)

        monkeypatch.setattr(CommandSessions, "_request_cancel", staticmethod(allow_dispatch_then_cancel))

    async def scenario() -> None:
        created = time.monotonic()
        sessions = CommandSessions(
            tmp_path, jobs_dir=jobs,
            clock=lambda: 20.0 if waiting.exists() else time.monotonic() - created,
        )
        try:
            result = await create_bash_tool(tmp_path, sessions=sessions).run(
                {"command": f"touch {effect.name}", "yield_time_seconds": 0.01}, ToolExecContext(),
            )
            matches = list(jobs.glob("*/cmd_*/cancel.json"))
            assert waiting.exists() and len(matches) == 1
            job = matches[0].parent
            if receipt_before_cancel:
                assert result.error.code == "command_outcome_unknown"
                assert result.evidence["session_id"] == job.name
            else:
                assert result.error.code == "command_session_unavailable"
                assert "session_id" not in result.evidence
                assert not (job / "started.json").exists()
        finally:
            release.touch()
        await _wait_driver(jobs, job.name)
        assert effect.exists() is receipt_before_cancel
        if receipt_before_cancel:
            view = sessions.get(job.name)
            assert view.status in ("completed", "cancelled")

    asyncio.run(scenario())


# ---------------------------------------------------------------------------
# 文件系统卫生(R-T15-9)
# ---------------------------------------------------------------------------


def test_start_rejects_symlinked_jobs_dir(tmp_path: Path) -> None:
    target = tmp_path / "elsewhere"
    target.mkdir()
    link = tmp_path / "jobs"
    link.symlink_to(target, target_is_directory=True)
    async def scenario() -> None:
        sessions = CommandSessions(tmp_path, jobs_dir=link)
        with pytest.raises(CommandSessionError) as excinfo:
            await _start_command(sessions, "touch unintended")
        assert excinfo.value.code == "command_session_unavailable"
        assert not (tmp_path / "unintended").exists()
        assert list(target.glob("*.json")) == []

    asyncio.run(scenario())


def test_sweep_rejects_symlink_marker(tmp_path: Path, monkeypatch: Any) -> None:
    name = "cmd_" + "a" * 32
    jobs = tmp_path / "jobs"
    outside = tmp_path / "outside"
    outside.mkdir()
    target = outside / "real.json"
    _write_marker(jobs, name)
    (jobs / f"{name}.json").rename(target)
    link = jobs / f"{name}.json"
    link.symlink_to(target)
    monkeypatch.setattr(recovery, "_host_alive", lambda pid: False)
    killed, kill_group = _kill_recorder()

    summaries = recovery.sweep_orphan_command_jobs(jobs, kill_group=kill_group)

    assert killed == []
    assert [(s.session_id, s.state) for s in summaries] == [(name, "corrupt")]
    assert not link.exists()  # symlink 本身被删
    assert target.exists()  # 目标文件未被跟随/删除


# ---------------------------------------------------------------------------
# spawn 半路失败收尸(M2)
# ---------------------------------------------------------------------------


def test_spawn_failure_after_process_start_kills_group(
    tmp_path: Path, monkeypatch: Any
) -> None:
    created: list[asyncio.subprocess.Process] = []
    real_exec = asyncio.create_subprocess_exec

    async def record_exec(*args: Any, **kwargs: Any) -> Any:
        process = await real_exec(*args, **kwargs)
        created.append(process)
        return process

    def failing_create_task(coro: Any, **kwargs: Any) -> Any:
        coro.close()
        raise RuntimeError("task creation failed")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", record_exec)
    monkeypatch.setattr(asyncio, "create_task", failing_create_task)

    async def scenario() -> None:
        with pytest.raises(RuntimeError):
            await CommandExecution.spawn(
                argv=("/bin/bash", "-lc", "sleep 30"), cwd=tmp_path, env=None
            )

    asyncio.run(scenario())
    assert created
    assert created[0].returncode is not None  # 收尸完成:主进程已回收


# ---------------------------------------------------------------------------
# 孤儿清扫(PID 复用 / 宿主存活门;全部 monkeypatch,不碰真实进程)
# ---------------------------------------------------------------------------


def test_sweep_leaves_other_host_marker_untouched(tmp_path: Path) -> None:
    """R-T15-6:宿主仍活着 = 另一个活会话,绝不 killpg、不删 marker。"""
    marker = _write_marker(tmp_path, _MARKER_ID, host_pid=os.getpid())
    killed, kill_group = _kill_recorder()
    assert recovery._host_alive(os.getpid()) is True  # 真实实现:本进程必然存活

    summaries = recovery.sweep_orphan_command_jobs(tmp_path, kill_group=kill_group)

    assert killed == []
    assert summaries[0].state == "other_host"
    assert marker.exists()


def test_sweep_does_not_kill_recycled_pid(tmp_path: Path, monkeypatch: Any) -> None:
    marker = _write_marker(tmp_path, _MARKER_ID, host_pid=999_998)
    monkeypatch.setattr(recovery, "_host_alive", lambda pid: False)
    monkeypatch.setattr(recovery, "_probe_process", lambda pid: (4242, "/usr/bin/other-program"))
    killed, kill_group = _kill_recorder()

    summaries = recovery.sweep_orphan_command_jobs(tmp_path, kill_group=kill_group)

    assert killed == []
    assert len(summaries) == 1 and summaries[0].state == "stale"
    assert not marker.exists()


def test_sweep_pgid_mismatch_is_stale(tmp_path: Path, monkeypatch: Any) -> None:
    marker = _write_marker(tmp_path, _MARKER_ID, host_pid=999_998)
    monkeypatch.setattr(recovery, "_host_alive", lambda pid: False)
    monkeypatch.setattr(
        recovery, "_probe_process", lambda pid: (7777, "python -m http.server 8000")
    )
    killed, kill_group = _kill_recorder()

    summaries = recovery.sweep_orphan_command_jobs(tmp_path, kill_group=kill_group)

    assert killed == []
    assert summaries[0].state == "stale"
    assert not marker.exists()


def test_sweep_kills_matching_group_with_term_then_kill(
    tmp_path: Path, monkeypatch: Any
) -> None:
    marker = _write_marker(tmp_path, _MARKER_ID, host_pid=999_998)
    monkeypatch.setattr(recovery, "_host_alive", lambda pid: False)
    monkeypatch.setattr(
        recovery, "_probe_process", lambda pid: (4242, "python -m http.server 8000")
    )
    monkeypatch.setattr(recovery, "_ORPHAN_TERM_GRACE_SECONDS", 0.0)
    killed, kill_group = _kill_recorder()

    summaries = recovery.sweep_orphan_command_jobs(tmp_path, kill_group=kill_group)

    assert killed == [(4242, signal.SIGTERM), (4242, signal.SIGKILL)]
    assert summaries[0].state == "killed"
    assert not marker.exists()


def test_sweep_corrupt_marker_is_removed(tmp_path: Path, monkeypatch: Any) -> None:
    corrupt = tmp_path / "cmd_broken.json"
    corrupt.write_text("{not json", encoding="utf-8")
    monkeypatch.setattr(recovery, "_host_alive", lambda pid: False)
    monkeypatch.setattr(recovery, "_probe_process", lambda pid: (1, "unused"))
    killed, kill_group = _kill_recorder()

    summaries = recovery.sweep_orphan_command_jobs(tmp_path, kill_group=kill_group)

    assert killed == []
    assert [(s.session_id, s.state) for s in summaries] == [("cmd_broken", "corrupt")]
    assert not corrupt.exists()


def test_sweep_marker_io_failure_preserves_recovery_proof(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    marker = tmp_path / f"{_MARKER_ID}.json"
    write_job_record(marker, {
        "version": 1, "kind": "command", "phase": "prepared", "session_id": _MARKER_ID,
        "scope": "a" * 64, "created_at": 0, "host_pid": os.getpid(), "owner_birth": "test",
    })
    before = marker.read_bytes()
    open_file = os.open

    def with_io_error(path: Any, *args: Any, **kwargs: Any) -> int:
        if path == marker:
            raise OSError(errno.EIO, "temporarily unavailable")
        return open_file(path, *args, **kwargs)

    monkeypatch.setattr(recovery.os, "open", with_io_error)
    killed, kill_group = _kill_recorder()
    (summary,) = recovery.sweep_orphan_command_jobs(tmp_path, kill_group=kill_group)
    assert summary.state == "untouchable"
    assert not killed
    assert marker.read_bytes() == before


def test_sweep_probe_failure_is_untouchable_and_keeps_marker(
    tmp_path: Path, monkeypatch: Any
) -> None:
    marker = _write_marker(tmp_path, _MARKER_ID, host_pid=999_998)
    monkeypatch.setattr(recovery, "_host_alive", lambda pid: False)

    def boom(pid: int) -> tuple[int, str]:
        raise OSError("ps unavailable")

    monkeypatch.setattr(recovery, "_probe_process", boom)
    killed, kill_group = _kill_recorder()

    summaries = recovery.sweep_orphan_command_jobs(tmp_path, kill_group=kill_group)

    assert killed == []
    assert summaries[0].state == "untouchable"
    assert marker.exists()  # 保留登记,下次清扫可重试


def test_sweep_missing_process_is_stale(tmp_path: Path, monkeypatch: Any) -> None:
    marker = _write_marker(tmp_path, _MARKER_ID, host_pid=999_998)
    monkeypatch.setattr(recovery, "_host_alive", lambda pid: False)
    monkeypatch.setattr(recovery, "_probe_process", lambda pid: None)
    killed, kill_group = _kill_recorder()

    summaries = recovery.sweep_orphan_command_jobs(tmp_path, kill_group=kill_group)

    assert killed == []
    assert summaries[0].state == "stale"
    assert not marker.exists()


def test_sweep_missing_jobs_dir_is_noop(tmp_path: Path) -> None:
    killed, kill_group = _kill_recorder()
    assert (
        recovery.sweep_orphan_command_jobs(tmp_path / "absent", kill_group=kill_group) == ()
    )


@pytest.mark.parametrize("evidence", ["missing", "marker", "job", "dangling marker"])
def test_foreign_workspace_writer_route_requires_missing_job_evidence(tmp_path: Path, evidence: str) -> None:
    workspace = tmp_path / "workspace"
    state = workspace / ".praxis"
    state.mkdir(parents=True)
    route = state / "workspace-writer.json"
    scope = "a" * 64
    jobs = tmp_path / "old-jobs"
    job = jobs / scope / _MARKER_ID
    job.parent.mkdir(parents=True, mode=0o700)
    marker = jobs / f"{_MARKER_ID}.json"
    write_job_record(route, {"marker": str(marker), "scope": scope})
    if evidence == "marker":
        write_job_record(marker, {})
    elif evidence == "job":
        job.mkdir(mode=0o700)
    elif evidence == "dangling marker":
        marker.symlink_to(jobs / "missing")

    with WorkspaceWriteLock(workspace) as lease:
        assert lease.try_acquire()
        if evidence == "missing":
            assert composition._sweep_workspace_writers(CommandSessions(workspace), lease.fd)
            assert not route.exists()
        else:
            with pytest.raises(OSError, match="invalid workspace writer route"):
                composition._sweep_workspace_writers(CommandSessions(workspace), lease.fd)
            assert route.exists()


# ---------------------------------------------------------------------------
# composition 装配(M9):sessions 同时注入 bash / manage_command、打开时清扫、close 收尾
# ---------------------------------------------------------------------------


def test_composition_wires_sessions_sweep_and_close(tmp_path: Path, monkeypatch: Any) -> None:
    recorded: dict[str, Any] = {}

    def fake_sweep(**kwargs: Any) -> tuple[Any, ...]:
        recorded.update(kwargs)
        return ()

    monkeypatch.setattr(composition, "sweep_orphan_command_jobs", fake_sweep)
    session = composition.build_session(
        tmp_path, ScriptedAdapter([]), thread_id="t15-composition"
    )
    marker: Path | None = None
    pgid = 0
    try:
        tools = session._tools  # noqa: SLF001 — 装配覆盖:检查同一实例注入两个工具
        assert "bash" in tools and "manage_command" in tools
        assert recorded.get("kill_group") is signal_group

        async def drive() -> tuple[Any, Any]:
            started = await tools["bash"].run(
                {"command": "sleep 20", "yield_time_seconds": 0.2}, ToolExecContext()
            )
            status = await tools["manage_command"].run(
                {"session_id": started.evidence["session_id"], "action": "status"},
                ToolExecContext(),
            )
            return started, status

        started, status = asyncio.run(drive())
        assert status.evidence["status"] == "running"  # 两个工具共享同一注册表
        pgid = int(started.evidence["pgid"])
        marker = command_jobs_dir() / f"{started.evidence['session_id']}.json"
        assert marker.exists()
    finally:
        session.close()
    assert marker is not None and marker.exists()
    reopened = CommandSessions(tmp_path)
    assert asyncio.run(reopened.cancel(marker.stem)).status == "cancelled"
    assert not marker.exists()
    _wait_group_dead(pgid)


# ---------------------------------------------------------------------------
# seatbelt 真沙箱三案(R-T15-5;B20 行为对照实测)
# ---------------------------------------------------------------------------


def _sandbox_ctx(store: Store, workspace: Path, sessions: CommandSessions) -> ExecCtx:
    policy = PermissionPolicy(network=NetworkPolicy(decision="allow"))
    turn = create_turn(store, turn_id="turn-1", thread_id="thread-1", binding={})
    tools = {
        "bash": create_bash_tool(workspace, sessions=sessions),
        "manage_command": create_manage_command_tool(sessions),
    }
    return ExecCtx(
        store=store,
        bus=EventBus(),
        workspace=workspace,
        tools=tools,
        permissions=PermissionContext(
            workspace=str(workspace),
            policy=policy,
            mode="bypass",
            sandbox=probe_backend(),
        ),
        turn_id=turn.turn_id,
        thread_id="thread-1",
        policy_revision=policy.revision,
        compile_sandbox=compile_sandbox,
        finalize_sandbox=finalize_sandbox,
    )


@pytest.mark.skipif(not _AVAILABLE, reason="real bash needs a sandbox backend")
def test_sandbox_background_grandchild_does_not_hold_return(
    store: Store, workspace: Path, tmp_path: Path
) -> None:
    """B20 主案:后台孙进程持管道,主命令退出即返回(旧实现拖到 EOF/硬超时)。"""

    async def scenario() -> tuple[Any, float]:
        sessions = CommandSessions(workspace, jobs_dir=tmp_path / "jobs")
        try:
            ctx = _sandbox_ctx(store, workspace, sessions)
            started = time.monotonic()
            result = await dispatch(
                ToolCall(
                    "c1",
                    "bash",
                    {"command": "sleep 30 & echo done", "timeout_seconds": 20},
                ),
                ctx,
            )
            return result, time.monotonic() - started
        finally:
            await sessions.aclose()

    result, elapsed = asyncio.run(scenario())
    assert result.evidence["exit_code"] == 0
    assert result.evidence["timed_out"] is False
    assert "done" in result.output["text"]
    assert elapsed < 8.0


@pytest.mark.skipif(not _AVAILABLE, reason="real bash needs a sandbox backend")
def test_sandbox_yield_returns_running_and_registers_marker(
    store: Store, workspace: Path, tmp_path: Path
) -> None:
    jobs = tmp_path / "jobs"

    async def scenario() -> tuple[Any, bool]:
        sessions = CommandSessions(workspace, jobs_dir=jobs)
        try:
            ctx = _sandbox_ctx(store, workspace, sessions)
            result = await dispatch(
                ToolCall("c1", "bash", {"command": "sleep 20", "yield_time_seconds": 0.5}),
                ctx,
            )
            session_id = str(result.evidence["session_id"])
            exists = (jobs / f"{session_id}.json").exists()
            await sessions.cancel(session_id)
            return result, exists
        finally:
            await sessions.aclose()

    result, existed = asyncio.run(scenario())
    assert result.evidence["state"] == "running"
    assert _SESSION_ID.fullmatch(str(result.evidence["session_id"]))
    assert existed
    assert list(jobs.glob("*.json")) == []  # cancel 后 marker 清空


@pytest.mark.skipif(not _AVAILABLE, reason="real bash needs a sandbox backend")
def test_sandbox_cancel_reaps_group_and_removes_marker(
    store: Store, workspace: Path, tmp_path: Path
) -> None:
    jobs = tmp_path / "jobs"

    async def scenario() -> tuple[Any, bool, bool]:
        sessions = CommandSessions(workspace, jobs_dir=jobs)
        try:
            ctx = _sandbox_ctx(store, workspace, sessions)
            started = await dispatch(
                ToolCall("c1", "bash", {"command": "sleep 20", "yield_time_seconds": 0.5}),
                ctx,
            )
            session_id = started.evidence["session_id"]
            pgid = int(started.evidence["pgid"])
            marker = jobs / f"{session_id}.json"
            assert marker.exists()
            cancelled = await dispatch(
                ToolCall(
                    "c2",
                    "manage_command",
                    {"session_id": session_id, "action": "cancel"},
                ),
                ctx,
            )
            _wait_group_dead(pgid)
            return cancelled, marker.exists(), _group_alive(pgid)
        finally:
            await sessions.aclose()

    cancelled, marker_exists, alive = asyncio.run(scenario())
    assert cancelled.evidence["status"] == "cancelled"
    assert marker_exists is False
    assert alive is False


def test_manage_command_accepts_integral_float_read_bounds(tmp_path: Path) -> None:
    async def scenario() -> None:
        sessions = CommandSessions(tmp_path, jobs_dir=tmp_path / "jobs")
        started = await _start_command(sessions, "printf 012345")
        try:
            await sessions.wait(started.session_id, 5)
            tool = create_manage_command_tool(sessions)
            result = await tool.run(
                {"session_id": started.session_id, "action": "read", "offset": 2.0, "max_bytes": 2.0},
                ToolExecContext(),
            )
            assert result.output["text"] == "23"
            assert type(result.evidence["next_offset"]) is int
        finally:
            await sessions.aclose()

    asyncio.run(scenario())


def test_terminal_preview_survives_reopen_without_changing_log_offsets(tmp_path: Path) -> None:
    async def scenario() -> None:
        jobs = tmp_path / "jobs"
        owner = CommandSessions(tmp_path, jobs_dir=jobs)
        script = tmp_path / "build.py"
        script.write_text(
            "import sys, time\n"
            "print('begin' + '界' * 30000, flush=True)\n"
            "time.sleep(.5)\n"
            "print('finish')\n"
            "print('error' + 'x' * 100000 + 'last-error', file=sys.stderr)\n"
            "sys.exit(17)\n"
        )
        try:
            started = await create_bash_tool(tmp_path, sessions=owner).run(
                {"command": "python3 build.py", "yield_time_seconds": 0.01}, ToolExecContext()
            )
            sid = started.evidence["session_id"]
        finally:
            await owner.aclose()
        reopened = CommandSessions(tmp_path, jobs_dir=jobs)
        try:
            result = await create_manage_command_tool(reopened).run(
                {"action": "wait", "session_id": sid, "wait_seconds": 5}, ToolExecContext()
            )
            assert result.evidence["exit_code"] == 17 and result.evidence["truncated"]
            assert result.output["text"].startswith("begin") and result.output["text"].endswith("last-error\n")
            assert "finish" in result.output["text"] and "�" not in result.output["text"]
            assert result.output["text"].count("output truncated") == 2
            prefix = reopened.read(sid, stream="stderr", offset=15996, max_bytes=20)
            assert prefix.data == "xxxx" and prefix.next_offset == prefix.end_offset == 16000
        finally:
            await reopened.aclose()

    asyncio.run(scenario())


def test_managed_wait_and_read_expose_command_timeout(tmp_path: Path) -> None:
    async def scenario() -> None:
        sessions = CommandSessions(tmp_path, jobs_dir=tmp_path / "jobs")
        try:
            started = await create_bash_tool(tmp_path, sessions=sessions).run(
                {"command": "sleep 10", "yield_time_seconds": 0.01, "timeout_seconds": 1}, ToolExecContext()
            )
            manage = create_manage_command_tool(sessions)
            for action in ("wait", "read"):
                result = await manage.run(
                    {"session_id": started.evidence["session_id"], "action": action}, ToolExecContext()
                )
                assert result.evidence["status"] == "completed"
                assert result.evidence["timed_out"] is True
        finally:
            await sessions.aclose()

    asyncio.run(scenario())
