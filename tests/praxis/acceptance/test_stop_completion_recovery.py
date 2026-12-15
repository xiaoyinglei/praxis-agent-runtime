"""Exercise trusted Stop commands across actual host crashes."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from praxis.core import turn as turn_runtime
from praxis.interfaces.sdk import (
    HostJobs,
    Item,
    ItemKind,
    ModelResponse,
    ScriptedAdapter,
    TurnStatus,
    Usage,
    open_session,
    open_session_controls,
)
from praxis.process_identity import process_group_has_live_members
from tests.praxis.acceptance.test_kill9_resume import _cleanup, _kill9, _open_store, _sole_running_turn, _wait_for

_THREAD = "stop-crash"
_ANSWER = "The local work is complete."
_HOOK_COMMAND = """\
import json
import os
import sys
import time
from pathlib import Path

request = json.load(sys.stdin)
with open("runs.jsonl", "a", encoding="utf-8") as log:
    log.write(json.dumps({"pid": os.getpid(), "request": request}) + "\\n")

mode = sys.argv[1]
if mode == "in_flight":
    time.sleep(40)
if mode == "wait_to_allow":
    while not Path("release").exists():
        time.sleep(0.02)
if mode == "successive_feedback" and request["answer"] != "Both checks passed.":
    feedback = "Report the second check." if request["stop_hook_active"] else "Report the first check."
    print(json.dumps({"block": True, "feedback": feedback}))
elif mode == "block_then_allow" and not request["stop_hook_active"]:
    print(json.dumps({"block": True, "feedback": "Include the observed check result."}))
else:
    print(json.dumps({"block": False}))
"""


def _response(answer: str = _ANSWER) -> ModelResponse:
    return ModelResponse(answer, (), Usage(1, 1), "stop")


def _workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, *, timeout: float = 30,
) -> tuple[Path, Path]:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (workspace / ".praxis").mkdir()
    host = tmp_path / "host"
    host.mkdir(mode=0o700)
    command = host / "stop_command.py"
    command.write_text(_HOOK_COMMAND, encoding="utf-8")
    config = host / "hooks.json"
    config.write_text(json.dumps([{
        "event": "Stop", "name": "check_completion",
        "argv": [sys.executable, str(command), mode], "timeout_seconds": timeout,
    }]), encoding="utf-8")
    config.chmod(0o600)
    monkeypatch.setenv("PRAXIS_HOOKS_CONFIG", str(config))
    return workspace, host / "runs.jsonl"


def _runs(log: Path) -> list[dict[str, Any]]:
    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]


def _stop_items(items: Sequence[Item]) -> list[Item]:
    return [
        item for item in items
        if item.kind == ItemKind.HOOK_INVOCATION and item.payload.get("event") == "Stop"
    ]


def _run_crash_driver(workspace: Path, phase: str) -> None:
    async def run() -> None:
        session = open_session(workspace, ScriptedAdapter([_response()]), thread_id=_THREAD)
        try:
            if phase == "settled":
                real_settle_hook = turn_runtime.settle_hook

                async def hold_after_receipt(*args: Any, **kwargs: Any) -> Any:
                    await real_settle_hook(*args, **kwargs)
                    # The real runner has exited and the real settlement transaction
                    # is visible to the parent. Hold the driver before completion.
                    await asyncio.Event().wait()

                turn_runtime.settle_hook = hold_after_receipt
            result = await session.submit("Finish the local work.")
            raise AssertionError(f"driver unexpectedly returned {result.status}")
        finally:
            await session.aclose()

    asyncio.run(run())


@pytest.mark.parametrize("phase", ("started", "settled"))
def test_stop_hook_survives_host_sigkill(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, phase: str,
) -> None:
    workspace, log = _workspace(tmp_path, monkeypatch, "in_flight" if phase == "started" else "allow")
    process = subprocess.Popen(
        [sys.executable, "-m", __name__, str(workspace), phase],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    store = _open_store(workspace)
    hook_pid = None
    try:
        items = _wait_for(
            store, _THREAD, process,
            lambda events: bool(_runs(log)) and any(item.payload["phase"] == phase for item in _stop_items(events)),
            f"Stop hook {phase} with a real process invocation",
        )
        turn_id = _sole_running_turn(store)
        first_run, = _runs(log)
        hook_pid = first_run["pid"]
        if phase == "started":
            assert os.getpgid(hook_pid) == hook_pid
            assert process_group_has_live_members(hook_pid) is True
        hooks = _stop_items(items)
        assert [item.payload["phase"] for item in hooks] == (
            ["started"] if phase == "started" else ["started", "settled"]
        )
        invocation = str(hooks[0].payload["invocation_id"])
        candidate, = [item for item in items if item.kind == ItemKind.COMPLETION_CANDIDATE]
        assert candidate.payload["hooks"] == (invocation,)
        assert first_run["request"] == {
            "turn_id": turn_id, "answer": _ANSWER,
            "version": candidate.payload["version"], "stop_hook_active": False,
        }
        _kill9(process)
    except BaseException:
        if hook_pid is not None and phase == "started":
            try:
                os.killpg(hook_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        raise
    finally:
        _cleanup(process, store)

    async def reopen() -> None:
        empty = ScriptedAdapter([])
        session = open_session(workspace, empty, thread_id=_THREAD, resume_turn_id=turn_id)
        try:
            assert session.status(turn_id).status == TurnStatus.INTERRUPTED
            if phase == "started":
                async with asyncio.timeout(10):
                    while process_group_has_live_members(hook_pid) is not False:
                        await asyncio.sleep(0.05)
            resumed = await session.resume(turn_id, confirm=True)
            if phase == "started":
                assert resumed.status is TurnStatus.PAUSED
                assert resumed.reason == "stop_hook_unresolved"
                assert resumed.unknown_calls == (invocation,)
                assert session.result(turn_id).unknown_calls == (invocation,)
                assert [item.payload["phase"] for item in _stop_items(session.items())] == ["started"]
                with pytest.raises(ValueError, match="reconcile"):
                    await session.resume(turn_id)
                resumed = await session.resume(turn_id, reconcile={invocation: "ok"})

            assert resumed.status is TurnStatus.COMPLETED
            assert resumed.output == _ANSWER
            assert resumed.unknown_calls == ()
            assert empty.last_request is None
            assert _runs(log) == [first_run]
            started, settled = _stop_items(session.items())
            assert started.payload["invocation_id"] == settled.payload["invocation_id"] == invocation
            assert settled.payload["status"] == "allowed"
            if phase == "started":
                assert settled.payload["source"] == "operator"
            assert sum(item.kind == ItemKind.MODEL_RESPONSE for item in session.items()) == 1
        finally:
            await session.aclose()

    try:
        asyncio.run(reopen())
    except BaseException:
        if phase == "started":
            try:
                os.killpg(hook_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        raise


def test_stop_hook_feedback_reaches_next_model_request(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    workspace, log = _workspace(tmp_path, monkeypatch, "block_then_allow")
    adapter = ScriptedAdapter([_response(), _response("The configured check passed.")])

    async def run() -> None:
        session = open_session(workspace, adapter, thread_id=_THREAD)
        try:
            result = await session.submit("Finish the local work.")
            assert result.status is TurnStatus.COMPLETED
            assert result.output == "The configured check passed."
            first, second = [run["request"] for run in _runs(log)]
            assert first["stop_hook_active"] is False
            assert second["stop_hook_active"] is True
            assert first["answer"] == _ANSWER
            assert second["answer"] == result.output
            invocation_ids = [
                item.payload["invocation_id"] for item in _stop_items(session.items())
                if item.payload["phase"] == "started"
            ]
            assert len(set(invocation_ids)) == 2
            request = adapter.last_request
            assert request is not None
            assert any("Include the observed check result." in message.content for message in request.messages)
        finally:
            await session.aclose()

    asyncio.run(run())


def test_new_stop_feedback_can_progress_without_a_delivery_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace, log = _workspace(tmp_path, monkeypatch, "successive_feedback")
    adapter = ScriptedAdapter([_response(), _response("First check passed."), _response("Both checks passed.")])

    async def run() -> None:
        session = open_session(workspace, adapter, thread_id=_THREAD)
        try:
            result = await session.submit("Check local work.")
            assert result.status is TurnStatus.COMPLETED
            requests = [entry["request"] for entry in _runs(log)]
            assert len({request["version"] for request in requests}) == 3
            feedback = [item.payload["text"] for item in session.items() if item.kind == ItemKind.COMPLETION_FEEDBACK]
            assert len(feedback) == 2
            assert "Report the first check." in feedback[0] and "Report the second check." in feedback[1]
        finally:
            await session.aclose()

    asyncio.run(run())


def test_host_settles_a_timed_out_stop_once_by_resolution_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace, log = _workspace(tmp_path, monkeypatch, "in_flight", timeout=1)

    async def run() -> None:
        session = open_session(workspace, ScriptedAdapter([_response()]), thread_id=_THREAD)
        try:
            paused = await session.submit("Finish the local work.")
            assert paused.reason == "stop_hook_unresolved"
            ticket, = paused.pending_resolutions
            assert ticket.hook and "confirm_ok" in ticket.actions
            jobs = HostJobs(session)
            job = jobs.enqueue_resume(
                "settle-stop", paused.turn_id, status_seq=session.status_seq(paused.turn_id),
                resolutions={ticket.resolution_id: "confirm_ok"},
            )
            finished = await jobs.run(job.job_id)
            assert finished.state == "finished" and await jobs.run(job.job_id) == finished
            assert session.result(paused.turn_id).status == TurnStatus.COMPLETED
            assert len(_runs(log)) == 1
        finally:
            await session.aclose()

    asyncio.run(run())


def test_operator_cancels_paused_stop_without_claiming_an_outcome(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace, log = _workspace(tmp_path, monkeypatch, "in_flight", timeout=1)

    async def run() -> None:
        session = open_session(workspace, ScriptedAdapter([_response()]), thread_id=_THREAD)
        try:
            paused = await session.submit("Finish the local work.")
            assert (paused.status, paused.reason) == (TurnStatus.PAUSED, "stop_hook_unresolved")
            invocation, = paused.unknown_calls
        finally:
            await session.aclose()
        controls = open_session_controls(workspace, thread_id=_THREAD)
        try:
            assert controls.request_cancel(paused.turn_id) == "cancelled"
            result = controls.result(paused.turn_id)
            assert result.status is TurnStatus.CANCELLED and result.unknown_calls == (invocation,)
            assert sum(item.kind == ItemKind.MODEL_RESPONSE for item in controls.items()) == 1
            launched, = _runs(log)
            assert process_group_has_live_members(launched["pid"]) is False
        finally:
            await controls.aclose()

    asyncio.run(run())


@pytest.mark.parametrize("control", ("cancel", "steer_turn", "steer_thread"))
def test_late_control_reaches_turn_before_completion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, control: str,
) -> None:
    workspace, log = _workspace(tmp_path, monkeypatch, "wait_to_allow")
    steering = "Keep the generated report for review."
    revised_answer = "The generated report is ready for review."
    adapter = ScriptedAdapter([_response(), _response(revised_answer)])

    async def run() -> None:
        session = open_session(workspace, adapter, thread_id=_THREAD)
        controls = open_session_controls(workspace, thread_id=_THREAD)
        task = asyncio.create_task(session.submit("Finish the local work."))
        release = log.with_name("release")
        try:
            async with asyncio.timeout(10):
                while not _runs(log):
                    assert not task.done(), task.result()
                    await asyncio.sleep(0.01)
            turn_id = _sole_running_turn(controls.store)
            if control == "cancel":
                assert controls.request_cancel(turn_id) == "queued"
            else:
                controls.steer(steering, expected_turn_id=turn_id if control == "steer_turn" else None)

            release.touch()
            result = await task
            if control == "cancel":
                assert result.status is TurnStatus.CANCELLED
                assert result.reason == "cancelled_by_user"
                assert len(_runs(log)) == 1
            else:
                assert result.status is TurnStatus.COMPLETED
                assert result.output == revised_answer
                assert len(_runs(log)) == 2
                assert adapter.last_request is not None
                assert any(steering in message.content for message in adapter.last_request.messages)
        finally:
            release.touch(exist_ok=True)
            await asyncio.gather(task, return_exceptions=True)
            controls.close()
            await session.aclose()

    asyncio.run(run())


if __name__ == "__main__":
    _run_crash_driver(Path(sys.argv[1]), sys.argv[2])
