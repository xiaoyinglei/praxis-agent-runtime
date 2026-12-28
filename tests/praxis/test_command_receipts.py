"""A missing terminal fact is an error even if the user requested cancellation."""

import asyncio
import contextlib
import json
import os
from types import SimpleNamespace

import pytest

from praxis.core.context import to_messages
from praxis.core.working_state import WorkingState
from praxis.protocol.items import Item, ItemKind
from praxis.protocol.messages import ToolCall
from praxis.protocol.sandbox import ToolExecContext
from praxis.tools.builtins import command_worker
from praxis.tools.builtins.command_sessions import CommandSessions, create_manage_command_tool
from praxis.tools.builtins.process import finish_drain, private_directory, write_job_record
from tests.praxis.tool_facts import allow_permission, dispatched, model, settled

SESSION_ID = "cmd_" + "a" * 32


def _private_job(root):
    jobs = private_directory(root / "jobs")
    sessions = CommandSessions(root, jobs_dir=jobs)
    scope = private_directory(jobs / sessions.workspace_scope())
    return sessions, private_directory(scope / SESSION_ID)


@pytest.mark.parametrize("action", ["status", "wait", "read", "cancel"])
def test_lost_command_is_not_success_and_private_diagnostics_stay_private(tmp_path, action):
    sessions, job = _private_job(tmp_path)
    write_job_record(
        job / "result.json",
        {
            "status": "lost",
            "failure_stage": "flush_logs",
            "error_type": "OSError",
        },
    )
    tool = create_manage_command_tool(sessions)
    result = asyncio.run(tool.run({"session_id": SESSION_ID, "action": action}, ToolExecContext()))
    assert result.status == "error" and result.error.code == "command_session_lost"
    assert result.evidence == {"session_id": SESSION_ID, "status": "lost"}
    call = ToolCall("lost", "manage_command", {"session_id": SESSION_ID, "action": action})
    declaration = model(1, call)
    attempt = dispatched(2, declaration, call)
    receipt = settled(
        3, declaration, call, attempt, status="error", **result.public(call.call_id).value(), evidence=result.evidence
    )
    message = to_messages([declaration, attempt, receipt])[-1]
    assert message.result.error.code == "command_session_lost"
    assert "OSError" not in message.content and "flush_logs" not in message.content
    assert "evidence" not in message.content and "status" not in message.result.to_dict()


def test_lost_command_no_longer_appears_as_running_after_reopen():
    def item(seq, kind, payload, item_id=None):
        return Item(item_id or str(seq), "thread", "turn", seq, kind, payload, 0)

    def declare(seq, name):
        return item(
            seq,
            ItemKind.MODEL_RESPONSE,
            {
                "tool_calls": [{"type": "tool_call", "name": name, "input": {}, "call_id": "c"}],
            },
        )

    items = [
        declare(1, "bash"),
        item(
            2,
            ItemKind.TOOL_DISPATCH,
            {"permission": allow_permission(), "declaration_seq": 1, "source": "builtin", "name": "bash", "call_id": "c", "input": {}},
            SESSION_ID[4:],
        ),
        item(
            3,
            ItemKind.TOOL_RESULT,
            {
                "name": "bash",
                "call_id": "c",
                "dispatch_id": SESSION_ID[4:],
                "declaration_seq": 1,
                "output": {"session_id": SESSION_ID, "state": "running"},
                "status": "ok",
                "evidence": {"session_id": SESSION_ID, "state": "running"},
            },
        ),
        declare(4, "manage_command"),
        item(
            5,
            ItemKind.TOOL_DISPATCH,
            {"permission": allow_permission(), "declaration_seq": 4, "source": "builtin", "name": "manage_command", "call_id": "c", "input": {}},
        ),
        item(
            6,
            ItemKind.TOOL_RESULT,
            {
                "name": "manage_command",
                "call_id": "c",
                "dispatch_id": "5",
                "declaration_seq": 4,
                "status": "error",
                "error": {"code": "command_session_lost", "message": "session lost"},
                "evidence": {"session_id": SESSION_ID, "status": "lost"},
            },
        ),
    ]
    live = WorkingState("turn", items[:3])
    assert SESSION_ID in live.commands
    live.observe(items)
    replayed = WorkingState("turn", items)
    assert live.commands == replayed.commands == {}
    assert "command_session_lost" in replayed.notes([], None)


def test_worker_cancel_failure_records_only_stage_and_safe_class(tmp_path, monkeypatch):
    _, job = _private_job(tmp_path)
    identity = tmp_path.stat()
    request = {
        "argv": ["hidden-command"],
        "cwd": str(tmp_path),
        "env": {"HIDDEN": "secret"},
        "timeout_seconds": 10,
        "workspace_identity": [identity.st_dev, identity.st_ino],
        "retained": {},
    }

    @contextlib.asynccontextmanager
    async def group(*args, **kwargs):
        yield SimpleNamespace(process=SimpleNamespace(pid=100), signal=None)

    attempts = []

    class FailingExecution:
        @staticmethod
        async def attach(*args, **kwargs):
            return FailingExecution()

        async def wait_terminal(self, timeout):
            await asyncio.Event().wait()

        async def cancel(self):
            attempts.append("cancel")
            raise PermissionError("hidden-command secret")

    monkeypatch.setattr(command_worker, "registered_process", group)
    monkeypatch.setattr(command_worker, "CommandExecution", FailingExecution)
    write_job_record(job / "cancel.json", {})
    request_fd, writer = os.pipe()
    with os.fdopen(writer, "w") as stream:
        json.dump(request, stream)
    mask = os.umask(0o077)
    try:
        command_worker.main(str(job), str(request_fd), str(os.open(os.devnull, 0)), str(os.open(os.devnull, 0)))
    finally:
        os.umask(mask)
    data = (job / "result.json").read_text()
    outcome = json.loads(data)
    assert attempts == ["cancel"]
    assert outcome["status"] == "lost"
    assert outcome["failure_stage"] == "cancel"
    assert outcome["error_type"] == "PermissionError"
    assert "secret" not in data and "hidden-command" not in data and str(tmp_path) not in data


def test_completed_drain_failure_is_not_reported_as_success():
    async def fail():
        raise OSError("log unavailable")

    async def scenario():
        task = asyncio.create_task(fail())
        await asyncio.wait([task])
        try:
            with pytest.raises(OSError, match="log unavailable"):
                await finish_drain(task)
        finally:
            task.exception()

    asyncio.run(scenario())
