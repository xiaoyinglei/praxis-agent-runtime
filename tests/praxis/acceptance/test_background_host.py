"""The public Praxis CLI and detached worker share durable turn facts."""

from __future__ import annotations

import asyncio
import fcntl
import json
import os
import signal
import sqlite3
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from hashlib import sha256
from pathlib import Path

import pytest

from praxis.interfaces.sdk import (
    HostJob,
    HostJobs,
    ItemKind,
    ModelResponse,
    PermissionPolicy,
    ScriptedAdapter,
    Session,
    ToolCall,
    ToolRule,
    Turn,
    Usage,
    load_scripted_responses,
    open_session,
    open_session_controls,
)


class HostCLI:
    def __init__(self, root: Path) -> None:
        self.workspace = root / "workspace"
        self.workspace.mkdir()
        self.db = self.workspace / ".praxis" / "praxis.sqlite"
        self.env = {**os.environ, "PRAXIS_CONFIG_DIR": str(root / "config")}
        for name in ("PRAXIS_MODEL_ID", "PRAXIS_BASE_URL", "PRAXIS_API_KEY", "OPENAI_API_KEY"):
            self.env.pop(name, None)
        self.prefix = [sys.executable, str(Path(sys.executable).with_name("praxis"))]

    def args(self, *command: str) -> list[str]:
        return [*self.prefix, *command, "--workspace", str(self.workspace)]

    def status_in(self, state: str) -> dict[str, object] | None:
        status = json.loads(self.run("host", "status"))
        return status if status["state"] == state else None

    def run(self, *command: str, code: int = 0) -> str:
        result = subprocess.run(self.args(*command), env=self.env, capture_output=True, text=True, timeout=20)
        assert result.returncode == code, (result.args, result.stdout, result.stderr)
        return result.stdout


@pytest.fixture
def cli(tmp_path: Path) -> Iterator[HostCLI]:
    client = HostCLI(tmp_path)
    try:
        yield client
    finally:
        status = subprocess.run(
            client.args("host", "status"), env=client.env, capture_output=True, text=True, timeout=15,
        )
        if status.returncode == 0:
            meta = json.loads(status.stdout)
            if meta["state"] in ("running", "stopping"):
                stop = subprocess.run(
                    client.args("host", "stop"), env=client.env, capture_output=True, text=True, timeout=15,
                )
                if stop.returncode != 0:
                    try:
                        os.killpg(meta["pid"], signal.SIGKILL)
                    except ProcessLookupError:
                        pass


def test_concurrent_launchers_report_one_detached_worker(cli: HostCLI, tmp_path: Path) -> None:
    script = tmp_path / "model.json"
    script.write_text('[{"content":"hello from host"}]', encoding="utf-8")
    alias = tmp_path / "alias.sqlite"
    alias.symlink_to(cli.db)
    commands = [
        cli.args("host", "start", "--scripted", str(script)),
        cli.args("host", "start", "--scripted", str(script), "--db-path", str(alias)),
    ]
    with (
        subprocess.Popen(commands[0], env=cli.env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as a,
        subprocess.Popen(commands[1], env=cli.env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as b,
    ):
        a_out, a_err = a.communicate(timeout=15)
        b_out, b_err = b.communicate(timeout=15)
    assert a.returncode == b.returncode == 0, (a_out, a_err, b_out, b_err)
    first, second = json.loads(a_out), json.loads(b_out)
    assert {first["outcome"], second["outcome"]} == {"ready", "already-running"}
    status = json.loads(cli.run("host", "status"))
    assert status["state"] == "running"
    assert status["pid"] not in {a.pid, b.pid}
    assert status["generation"] == first["generation"] == second["generation"]
    assert status["pid"] == first["pid"] == second["pid"]
    assert os.getpgid(status["pid"]) == status["pid"]
    assert os.getsid(status["pid"]) == status["pid"]
    stopped = json.loads(cli.run("host", "stop"))
    assert stopped["state"] == "stopped"
    assert stopped["exit_code"] == 0
    assert stopped["generation"] == status["generation"]


def _wait_for[T](predicate: Callable[[], T | None], timeout: float = 10) -> T:

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        found = predicate()
        if found is not None:
            return found
        time.sleep(0.02)
    pytest.fail("timed out waiting for durable host facts")


def _turn_with_status(controls: Session, status: str) -> Turn | None:
    return next((turn for turn in controls.turns() if turn.status == status), None)


def test_steer_and_approval_continue_the_same_background_turn(cli: HostCLI, tmp_path: Path) -> None:
    script = tmp_path / "model.json"
    content = "approved via the control client\n"
    script.write_text(
        json.dumps(
            [
                {
                    "content": "",
                    "tool_calls": [
                        {
                            "type": "tool_call",
                            "call_id": "write-note",
                            "name": "write",
                            "input": {"path": "note.txt", "content": content},
                        }
                    ],
                },
                {"content": "the note is ready"},
            ]
        ),
        encoding="utf-8",
    )
    host_script = tmp_path / "background.json"
    host_script.write_text(
        json.dumps(
            [
                {
                    "content": "",
                    "tool_calls": [
                        {
                            "type": "tool_call",
                            "call_id": "old-write",
                            "name": "write",
                            "input": {"path": "note.txt", "content": "stale"},
                        }
                    ],
                },
                *json.loads(script.read_text(encoding="utf-8")),
            ]
        ),
        encoding="utf-8",
    )
    (cli.db.parent).mkdir()
    policy = PermissionPolicy(tools=(ToolRule(pattern="write", decision="ask"),))
    (cli.db.parent / "permissions.json").write_text(policy.model_dump_json(), encoding="utf-8")
    cli.run("host", "start", "--scripted", str(host_script), "--scripted-delay", "2")
    receipt = json.loads(cli.run("run", "Write the requested note.", "--background", "--thread", "note"))
    assert receipt["state"] == "queued"
    controls = open_session_controls(cli.workspace, thread_id="note", read_only=True)
    try:
        turn = _wait_for(lambda: _turn_with_status(controls, "running"))
        cli.run("steer", "Use the approved content exactly.", "--expected-turn-id", turn.turn_id, "--thread", "note")
        paused = _wait_for(lambda: _turn_with_status(controls, "paused"))
        assert paused.turn_id == turn.turn_id
        (approval,) = controls.result(turn.turn_id).pending_approvals
        assert approval.call_id == "write-note"
        stale = [item for item in controls.items() if item.payload.get("call_id") == "old-write"]
        assert not any(item.kind == ItemKind.TOOL_DISPATCH for item in stale)
        assert [item.payload["status"] for item in stale if item.kind == ItemKind.TOOL_RESULT] == ["not_executed"]
        cursor = max(item.seq for item in controls.items())
        note = cli.workspace / "note.txt"
        assert not note.exists()
        blocked = json.loads(cli.run("run", "Wait behind this pause.", "--background", "--thread", "note"))
        cli.run("run", "Run in a different thread.", "--background", "--thread", "other")
        other = open_session_controls(cli.workspace, thread_id="other", read_only=True)
        try:
            assert _wait_for(lambda: _turn_with_status(other, "paused")).turn_id != turn.turn_id
            assert len(controls.turns()) == 1
            assert blocked["job_id"] > receipt["job_id"]
        finally:
            other.close()
        cli.run("approve", turn.turn_id, str(approval.request_seq), "allow", "--thread", "note")
        completed = _wait_for(lambda: _turn_with_status(controls, "completed"))
        assert completed.turn_id == turn.turn_id
        assert controls.result(turn.turn_id).output == "the note is ready"
        assert note.read_text(encoding="utf-8") == content
        trace = [item for item in controls.items() if item.turn_id == turn.turn_id]
        assert [item.payload["text"] for item in trace if item.kind == ItemKind.USER_MESSAGE] == [
            "Write the requested note.",
        ]
        assert [item.payload["text"] for item in trace if item.kind == ItemKind.STEERING] == [
            "Use the approved content exactly.",
        ]
        (consumed,) = [item for item in trace if item.kind == ItemKind.APPROVAL_CONSUMED]
        assert consumed.payload["request_seq"] == approval.request_seq
        assert consumed.seq > cursor
        assert "the note is ready" in cli.run("status", turn.turn_id, "--after-seq", str(cursor))
        print(json.dumps({
            "thread_id": turn.thread_id, "turn_id": turn.turn_id, "approval_request_seq": approval.request_seq,
            "cursor_before_approval": cursor, "file_before_approval": None, "file_after_sha256": sha256(
                note.read_bytes(),
            ).hexdigest(), "items": [[item.seq, item.kind] for item in trace],
        }))
    finally:
        controls.close()

    parity = tmp_path / "sdk"
    parity.mkdir()
    with_sdk = open_session(parity, ScriptedAdapter(load_scripted_responses(script)), policy=policy)
    try:
        sdk_paused = asyncio.run(with_sdk.submit("Write the requested note."))
        sdk_completed = asyncio.run(with_sdk.resume(sdk_paused.turn_id, approval={"write-note": "allow"}))
        assert sdk_completed.output == "the note is ready"
        assert (parity / "note.txt").read_text(encoding="utf-8") == content
    finally:
        with_sdk.close()

    foreground_root = tmp_path / "foreground"
    foreground_root.mkdir()
    foreground = HostCLI(foreground_root)
    foreground.db.parent.mkdir()
    (foreground.db.parent / "permissions.json").write_text(policy.model_dump_json(), encoding="utf-8")
    foreground.run("run", "Write the requested note.", "--scripted", str(script), code=2)
    with_foreground = open_session_controls(foreground.workspace, thread_id="default", read_only=True)
    try:
        (foreground_turn,) = with_foreground.turns()
        (foreground_approval,) = with_foreground.result(foreground_turn.turn_id).pending_approvals
        assert foreground_approval.call_id == "write-note"
        resume_script = tmp_path / "foreground-resume.json"
        resume_script.write_text('[{"content":"the note is ready"}]', encoding="utf-8")
        foreground.run("resume", foreground_turn.turn_id, "--allow", "write-note", "--scripted", str(resume_script))
        assert with_foreground.result(foreground_turn.turn_id).output == "the note is ready"
        assert (foreground.workspace / "note.txt").read_text(encoding="utf-8") == content
    finally:
        with_foreground.close()


def test_killed_worker_requires_explicit_confirm_after_reopen(cli: HostCLI, tmp_path: Path) -> None:
    script = tmp_path / "model.json"
    script.write_text('[{"content":"recovered the original turn"}]', encoding="utf-8")
    initial = json.loads(cli.run("host", "start", "--scripted", str(script), "--scripted-delay", "20"))
    client_receipt = json.loads(cli.run("run", "Recover this exact input.", "--background", "--thread", "crash"))
    controls = open_session_controls(cli.workspace, thread_id="crash")
    try:
        turn = _wait_for(lambda: _turn_with_status(controls, "running"))
        os.kill(initial["pid"], signal.SIGKILL)
        dead = _wait_for(lambda: cli.status_in("dead"))
        assert dead["generation"] == initial["generation"]
        reopened = json.loads(cli.run("host", "start", "--scripted", str(script)))
        assert reopened["generation"] != initial["generation"]
        assert "interrupted" in cli.run("status", turn.turn_id, "--thread", "crash")
        cli.run("resume", turn.turn_id, "--thread", "crash", "--background", code=3)
        assert controls.status(turn.turn_id).status == "interrupted"
        assert len(controls.turns()) == 1
        assert [item.kind for item in controls.items()].count(ItemKind.MODEL_RESPONSE) == 0
        receipt = json.loads(cli.run("resume", turn.turn_id, "--thread", "crash", "--background", "--confirm"))
        assert receipt["turn_id"] == turn.turn_id
        assert _wait_for(lambda: _turn_with_status(controls, "completed")).turn_id == turn.turn_id
        assert controls.result(turn.turn_id).output == "recovered the original turn"
        original_job = next(
            job for job in HostJobs(controls).list("finished") if job.job_id == client_receipt["job_id"]
        )
        assert original_job.turn_id == turn.turn_id
        assert [item.payload["text"] for item in controls.items() if item.kind == ItemKind.USER_MESSAGE] == [
            "Recover this exact input.",
        ]
        print(json.dumps({
            "thread_id": turn.thread_id, "turn_id": turn.turn_id, "sent_signal": signal.SIGKILL,
            "generation_before": initial["generation"], "generation_after": reopened["generation"],
            "unconfirmed_resume_exit": 3, "original_job_id": original_job.job_id, "confirmed_job": receipt,
            "items": [[item.seq, item.kind, item.payload.get("to")] for item in controls.items()],
        }))
    finally:
        controls.close()


def test_live_host_detects_a_foreground_executor_death(cli: HostCLI, tmp_path: Path) -> None:
    script = tmp_path / "model.json"
    script.write_text('[{"content":"same turn recovered"}]', encoding="utf-8")
    host = json.loads(cli.run("host", "start", "--scripted", str(script)))
    child = """
import asyncio
import sys
from pathlib import Path

from praxis.interfaces.sdk import ModelResponse, ScriptedAdapter, Usage, open_session

adapter = ScriptedAdapter([ModelResponse(content="foreground", tool_calls=(), usage=Usage(0, 0), finish_reason="stop")],
                          delay_seconds=30)
session = open_session(Path(sys.argv[1]), adapter, thread_id="foreground")
asyncio.run(session.submit("Keep my original input."))
"""
    foreground = subprocess.Popen(
        [sys.executable, "-c", child, str(cli.workspace)], env=cli.env, start_new_session=True,
        stdin=subprocess.DEVNULL,
    )
    controls = open_session_controls(cli.workspace, thread_id="foreground", read_only=True)
    try:
        turn = _wait_for(lambda: _turn_with_status(controls, "running"))
        initial = cli.status_in("running")
        assert initial is not None

        def heartbeat_after_start() -> bool | None:
            status = cli.status_in("running")
            if status is not None and float(str(status["heartbeat_at"])) > float(str(initial["heartbeat_at"])):
                return True
            return None

        assert _wait_for(heartbeat_after_start)
        assert controls.status(turn.turn_id).status == "running"
        foreground.kill()
        assert foreground.wait(timeout=5) == -signal.SIGKILL
        assert _wait_for(lambda: _turn_with_status(controls, "interrupted"), timeout=5).turn_id == turn.turn_id
        assert json.loads(cli.run("host", "status"))["generation"] == host["generation"]
        cli.run("resume", turn.turn_id, "--thread", "foreground", "--background", "--confirm")
        assert _wait_for(lambda: _turn_with_status(controls, "completed")).turn_id == turn.turn_id
        assert controls.result(turn.turn_id).output == "same turn recovered"
        assert [item.payload["text"] for item in controls.items() if item.kind == ItemKind.USER_MESSAGE] == [
            "Keep my original input.",
        ]
    finally:
        controls.close()
        if foreground.poll() is None:
            foreground.kill()
            foreground.wait(timeout=5)


def test_foreground_resume_does_not_transfer_a_later_pause_to_host(cli: HostCLI, tmp_path: Path) -> None:
    script = tmp_path / "model.json"
    foreground_script = tmp_path / "foreground.json"
    first_call = {
        "content": "",
        "tool_calls": [
            {
                "type": "tool_call",
                "call_id": "first",
                "name": "write",
                "input": {"path": "first.txt", "content": "one"},
            },
        ],
    }
    second_call = {
        "content": "",
        "tool_calls": [
            {
                "type": "tool_call",
                "call_id": "second",
                "name": "write",
                "input": {"path": "second.txt", "content": "two"},
            },
        ],
    }
    script.write_text(json.dumps([first_call, second_call, {"content": "finished"}]), encoding="utf-8")
    foreground_script.write_text(json.dumps([second_call]), encoding="utf-8")
    cli.db.parent.mkdir()
    policy = PermissionPolicy(tools=(ToolRule(pattern="write", decision="ask"),))
    (cli.db.parent / "permissions.json").write_text(policy.model_dump_json(), encoding="utf-8")
    cli.run("host", "start", "--scripted", str(script))
    cli.run("run", "Please write both notes.", "--background")
    controls = open_session_controls(cli.workspace, thread_id="default", read_only=True)
    try:
        turn = _wait_for(lambda: _turn_with_status(controls, "paused"))
        cli.run("resume", turn.turn_id, "--allow", "first", "--scripted", str(foreground_script), code=2)
        (request,) = controls.result(turn.turn_id).pending_approvals
        assert request.call_id == "second"
        cli.run("approve", turn.turn_id, str(request.request_seq), "allow")
        status = cli.status_in("running")
        assert status is not None

        def next_heartbeat() -> dict[str, object] | None:
            current = cli.status_in("running")
            if current is not None and float(str(current["heartbeat_at"])) > float(str(status["heartbeat_at"])):
                return current
            return None

        _wait_for(next_heartbeat)
        assert controls.status(turn.turn_id).status == "paused"
        assert not (cli.workspace / "second.txt").exists()
        cli.run("resume", turn.turn_id, "--background")
        assert _wait_for(lambda: _turn_with_status(controls, "completed")).turn_id == turn.turn_id
        assert (cli.workspace / "first.txt").read_text(encoding="utf-8") == "one"
        assert (cli.workspace / "second.txt").read_text(encoding="utf-8") == "two"
    finally:
        controls.close()


def test_idle_recovery_keeps_heartbeat_during_another_sqlite_write(cli: HostCLI, tmp_path: Path) -> None:
    script = tmp_path / "model.json"
    script.write_text('[{"content":"ready"}]', encoding="utf-8")
    cli.run("host", "start", "--scripted", str(script))
    writer = sqlite3.connect(cli.db)
    try:
        writer.execute("BEGIN IMMEDIATE")
        initial = cli.status_in("running")
        assert initial is not None
        last = float(str(initial["heartbeat_at"]))

        def next_tick() -> float | None:
            status = cli.status_in("running")
            if status is not None and (timestamp := float(str(status["heartbeat_at"]))) > last:
                return timestamp
            return None

        last = _wait_for(next_tick, timeout=4)
        _wait_for(next_tick, timeout=4)
    finally:
        writer.close()


def test_sigterm_stops_admission_and_settles_active_turn(cli: HostCLI, tmp_path: Path) -> None:
    script = tmp_path / "model.json"
    script.write_text('[{"content":"completed after host restart"}]', encoding="utf-8")
    initial = json.loads(cli.run("host", "start", "--scripted", str(script), "--scripted-delay", "20"))
    cli.run("run", "Stop me.", "--background")
    controls = open_session_controls(cli.workspace, thread_id="default", read_only=True)
    try:
        turn = _wait_for(lambda: _turn_with_status(controls, "running"))
        os.kill(initial["pid"], signal.SIGTERM)
        stopped = _wait_for(lambda: cli.status_in("stopped"))
        assert stopped["exit_code"] == 0
        assert stopped["generation"] == initial["generation"]
        assert controls.status(turn.turn_id).status == "interrupted"
        assert controls.result(turn.turn_id).reason == "executor_stopped"
        cli.run("run", "Reject new work.", "--background", code=1)
        cli.run("host", "start", "--scripted", str(script))
        cli.run("resume", turn.turn_id, "--confirm", "--background")
        completed = _wait_for(lambda: _turn_with_status(controls, "completed"))
        assert completed.turn_id == turn.turn_id
        assert controls.result(turn.turn_id).output == "completed after host restart"
        assert len(controls.turns()) == 1
        assert [item.payload["text"] for item in controls.items() if item.kind == ItemKind.USER_MESSAGE] == [
            "Stop me.",
        ]
    finally:
        controls.close()


def test_invalid_queued_workspace_policy_is_rejected_without_running(cli: HostCLI, tmp_path: Path) -> None:
    script = tmp_path / "model.json"
    script.write_text('[{"content":"the healthy workspace still runs"}]', encoding="utf-8")
    broken = tmp_path / "broken"
    (broken / ".praxis").mkdir(parents=True)
    submission = open_session_controls(broken, thread_id="broken-thread", db_path=cli.db)
    try:
        job = HostJobs(submission).enqueue_start("bad-workspace-policy", "Do not start.")
        execution = open_session(
            broken,
            ScriptedAdapter(
                [
                    ModelResponse(
                        content="",
                        tool_calls=(ToolCall("write", "write", {"path": "done.txt", "content": "done"}),),
                        usage=Usage(0, 0),
                        finish_reason="tool_calls",
                    ),
                    ModelResponse(content="finished", tool_calls=(), usage=Usage(0, 0), finish_reason="stop"),
                ]
            ),
            thread_id="stale-thread",
            db_path=cli.db,
            policy=PermissionPolicy(tools=(ToolRule(pattern="write", decision="ask"),)),
        )
        try:
            paused = asyncio.run(execution.submit("Foreground starts this turn."))
            seq = execution.status_seq(paused.turn_id)
            assert seq is not None
            (request,) = paused.pending_approvals
            execution.record_approval(paused.turn_id, request.request_seq, "allow")
            stale = HostJobs(execution).enqueue_resume(
                "stale-resume", paused.turn_id, status_seq=seq, approval_request_seq=request.request_seq,
            )
            asyncio.run(execution.resume(paused.turn_id, approval={"write": "allow"}))
        finally:
            execution.close()
        (broken / ".praxis" / "permissions.json").write_text("{broken JSON", encoding="utf-8")
        cli.run("host", "start", "--scripted", str(script))
        cli.run("run", "A different workspace can start.", "--background")

        def rejected_job() -> HostJob | None:
            candidate = HostJobs(submission).get(job.request_key)
            return candidate if candidate is not None and candidate.state == "rejected" else None

        rejected = _wait_for(rejected_job, timeout=5)
        assert rejected.rejection and "assembly_failed" in rejected.rejection
        assert rejected.turn_id is None
        assert not submission.turns()
        stale_rejected = _wait_for(lambda: next(
            (entry for entry in HostJobs(submission).list("rejected") if entry.job_id == stale.job_id), None,
        ))
        assert stale_rejected.rejection and "resume epoch is stale" in stale_rejected.rejection
        good = open_session_controls(cli.workspace, thread_id="default", read_only=True)
        try:
            turn = _wait_for(lambda: _turn_with_status(good, "completed"))
            assert good.result(turn.turn_id).output == "the healthy workspace still runs"
        finally:
            good.close()
    finally:
        submission.close()


@pytest.mark.parametrize("stall", ["executor", "event_loop"])
def test_worker_outlives_closed_handshake_and_bounds_shutdown(cli: HostCLI, tmp_path: Path, stall: str) -> None:
    script = tmp_path / "model.json"
    script.write_text('[{"content":"worker survived the disconnected launcher"}]', encoding="utf-8")
    child = f"stall = {stall!r}\n" + """
import asyncio
import threading
import time

from praxis.interfaces import host

serve = host._serve

async def with_blocked_executor(*args):
    loop = asyncio.get_running_loop()
    loop.run_in_executor(None, threading.Event().wait)
    await serve(*args)

send = host.ReadyPipe.send

def with_stalled_loop(pipe, outcome, **fields):
    send(pipe, outcome, **fields)
    if outcome == "ready":
        time.sleep(45)

if stall == "executor":
    host._serve = with_blocked_executor
else:
    host.ReadyPipe.send = with_stalled_loop
host._SHUTDOWN_GRACE = 1
raise SystemExit(host.main())
"""
    read_fd, write_fd = os.pipe()
    os.close(read_fd)
    try:
        worker = subprocess.Popen(
            [
                sys.executable, "-c", child, "--workspace", str(cli.workspace), "--db-path", str(cli.db),
                "--generation", "a" * 32, "--ready-fd", str(write_fd), "--scripted", str(script),
            ],
            env=cli.env, start_new_session=True, pass_fds=(write_fd,), stdin=subprocess.DEVNULL,
        )
    finally:
        os.close(write_fd)
    try:
        ready = _wait_for(lambda: cli.status_in("running"))
        assert ready["pid"] == worker.pid
        if stall == "executor":
            cli.run("run", "Run after the launcher left.", "--background")
            controls = open_session_controls(cli.workspace, thread_id="default", read_only=True)
            try:
                completed = _wait_for(lambda: _turn_with_status(controls, "completed"))
                assert controls.result(completed.turn_id).output == "worker survived the disconnected launcher"
            finally:
                controls.close()
        stopped = json.loads(cli.run("host", "stop", code=1))
        assert stopped["state"] == "error"
        assert stopped["error_code"] == "shutdown_timeout"
        assert stopped["exit_code"] == worker.wait(timeout=2) == -signal.SIGKILL
    finally:
        if worker.poll() is None:
            os.killpg(worker.pid, signal.SIGKILL)
            worker.wait(timeout=5)



def test_a_transient_lock_probe_does_not_prevent_starting(cli: HostCLI, tmp_path: Path) -> None:
    script = tmp_path / "model.json"
    script.write_text('[{"content":"ready"}]', encoding="utf-8")
    cli.db.parent.mkdir()
    with cli.db.with_name("praxis.sqlite.host.lock").open("w") as probe:
        fcntl.flock(probe.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        launcher = subprocess.Popen(
            cli.args("host", "start", "--scripted", str(script)), env=cli.env,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        try:
            with pytest.raises(subprocess.TimeoutExpired):
                launcher.wait(timeout=2)
        finally:
            fcntl.flock(probe.fileno(), fcntl.LOCK_UN)
        out, err = launcher.communicate(timeout=12)
        assert launcher.returncode == 0, (out, err)
        assert json.loads(out)["outcome"] == "ready"
