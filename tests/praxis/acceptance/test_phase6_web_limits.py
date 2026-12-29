"""Verify Web limits through the public clients and a detached worker."""

from __future__ import annotations

import asyncio
import json
import subprocess
from pathlib import Path

import pytest

from praxis.interfaces.sdk import (
    HostJobs,
    ItemKind,
    Limits,
    ModelResponse,
    PermissionPolicy,
    ScriptedAdapter,
    TurnStatus,
    Usage,
    load_web_limits,
    open_session,
    open_session_controls,
)
from praxis.protocol.session import SessionOptions
from tests.praxis.acceptance.test_background_host import HostCLI, _wait_for

_THREAD = "web-limits"
_BLOCKED = "blocked.example.invalid"


def _write_json(path: Path, value: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def _host_limits(cli: HostCLI, turn_requests: int) -> Path:
    return _write_json(
        Path(cli.env["PRAXIS_CONFIG_DIR"]) / "web.json",
        {"version": 1, "limits": {"turn_requests": turn_requests}, "browser": {"browser_requests": 5}},
    )


def _run(cli: HostCLI, *command: str, code: int = 0, stdin: str = "") -> subprocess.CompletedProcess[str]:
    completed = subprocess.run(
        cli.args(*command), env=cli.env, input=stdin, capture_output=True, text=True, timeout=20, check=False,
    )
    assert completed.returncode == code, (completed.args, completed.stdout, completed.stderr)
    assert "Traceback (most recent call last)" not in completed.stderr
    return completed


@pytest.mark.parametrize("command", ["run", "chat"])
@pytest.mark.parametrize("malformed", [False, True])
def test_web_limits_are_applied_before_public_cli_sampling(tmp_path: Path, command: str, malformed: bool) -> None:
    cli = HostCLI(tmp_path)
    _host_limits(cli, 9)
    limits = _write_json(tmp_path / "env-limits.json", {"turn_requests": True if malformed else 3})
    cli.env["PRAXIS_WEB_LIMITS"] = str(limits)
    model = _write_json(tmp_path / "script.json", [{"content": "local model answered"}])
    args = (command, "Read the local fixture.") if command == "run" else (command,)
    result = _run(
        cli, *args, "--thread", _THREAD, "--scripted", str(model),
        code=1 if malformed else 0, stdin="Read the local fixture.\n/exit\n" if command == "chat" else "",
    )
    if malformed:
        assert str(limits) in result.stderr and "turn_requests" in result.stderr
        assert "local model answered" not in result.stdout
        if cli.db.exists():
            controls = open_session_controls(cli.workspace, thread_id=_THREAD, read_only=True)
            try:
                assert controls.turns() == []
            finally:
                controls.close()
        return
    assert "local model answered" in result.stdout
    controls = open_session_controls(cli.workspace, thread_id=_THREAD, read_only=True)
    try:
        (turn,) = controls.turns()
        assert turn.status == TurnStatus.COMPLETED
        assert turn.binding["budget"] == {"web_requests": 3, "browser_requests": 64}
    finally:
        controls.close()


def test_explicit_sdk_budget_precedes_loaded_limits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cli = HostCLI(tmp_path)
    host_config = _host_limits(cli, 9)
    monkeypatch.setenv("PRAXIS_CONFIG_DIR", str(host_config.parent))
    explicit_file = _write_json(tmp_path / "explicit.json", {"limits": {"turn_requests": 7}})
    assert load_web_limits().turn_requests == 9
    assert load_web_limits(explicit_file).turn_requests == 7
    env_file = _write_json(tmp_path / "env.json", {"turn_requests": 1})
    monkeypatch.setenv("PRAXIS_WEB_LIMITS", str(env_file))
    assert load_web_limits(explicit_file).turn_requests == 1
    adapter = ScriptedAdapter([ModelResponse("done", (), Usage(1, 1), "stop")])
    session = open_session(
        cli.workspace,
        adapter,
        thread_id=_THREAD,
        options=SessionOptions(budget=Limits(web_requests=2, browser_requests=4)),
    )
    try:
        result = asyncio.run(session.submit("Use the explicit budget."))
        assert result.status is TurnStatus.COMPLETED
        assert session.status(result.turn_id).binding["budget"] == {"web_requests": 2, "browser_requests": 4}
    finally:
        session.close()
    _write_json(env_file, {"turn_requests": 0})
    unused = ScriptedAdapter([])
    with pytest.raises(ValueError, match="env.json.*turn_requests"):
        open_session(cli.workspace, unused, options=SessionOptions(budget=Limits(web_requests=2)))
    assert unused.last_request is None


def test_public_resume_reuses_original_web_budget_and_workspace_policy(tmp_path: Path) -> None:
    cli = HostCLI(tmp_path)
    _host_limits(cli, 9)
    limits = _write_json(tmp_path / "env-limits.json", {"turn_requests": 1})
    cli.env["PRAXIS_WEB_LIMITS"] = str(limits)
    declared = PermissionPolicy.model_validate({
        "tools": [{"pattern": "web_search", "decision": "allow"}, {"pattern": "write", "decision": "ask"}],
        "network": {"decision": "ask", "denied_domains": [_BLOCKED]},
    })
    _write_json(cli.db.parent / "permissions.json", declared.model_dump(mode="json"))
    initial = _write_json(
        tmp_path / "initial.json",
        [
            {
                "content": "",
                "tool_calls": [
                    # The host has no search provider, so the normal dispatch settles before any network access.
                    {
                        "type": "tool_call",
                        "call_id": "search-first",
                        "name": "web_search",
                        "input": {"query": "synthetic initial search"},
                    },
                    {
                        "type": "tool_call",
                        "call_id": "approve-write",
                        "name": "write",
                        "input": {"path": "origin.txt", "content": "approved"},
                    },
                ],
            },
        ],
    )
    _run(cli, "run", "Use the original permissions.", "--tool-mode", "full", "--thread", _THREAD,
         "--scripted", str(initial), code=2)
    controls = open_session_controls(cli.workspace, thread_id=_THREAD, read_only=True)
    try:
        (turn,) = controls.turns()
        (approval,) = controls.result(turn.turn_id).pending_approvals
        assert approval.call_id == "approve-write"
        assert turn.binding["budget"] == {"web_requests": 1, "browser_requests": 64}
        first, = [item for item in controls.items() if item.kind == ItemKind.TOOL_RESULT]
        assert (first.payload["call_id"], first.payload["error"]["code"]) == ("search-first", "web_search_unconfigured")

        caller_root = tmp_path / "caller"
        caller_root.mkdir()
        caller = HostCLI(caller_root)
        caller.env.update(cli.env)
        # The caller's declaration would ask rather than deny this fixture URL. Both paths avoid egress.
        _write_json(caller.db.parent / "permissions.json", PermissionPolicy().model_dump(mode="json"))
        resumed = _write_json(
            tmp_path / "resumed.json",
            [
                {
                    "content": "",
                    "tool_calls": [
                        {
                            "type": "tool_call",
                            "call_id": "blocked-url",
                            "name": "web_fetch",
                            "input": {"url": f"https://{_BLOCKED}/"},
                        },
                        {
                            "type": "tool_call",
                            "call_id": "search-later",
                            "name": "web_search",
                            "input": {"query": "synthetic followup"},
                        },
                    ],
                },
                {"content": "resumed the original turn"},
            ],
        )
        args = (
            "resume", turn.turn_id, "--thread", _THREAD, "--db-path", str(cli.db),
            "--allow", approval.call_id, "--scripted", str(resumed),
        )
        cursor = controls.items()[-1].seq
        _write_json(limits, {"turn_requests": 0})
        refused = _run(caller, *args, code=1)
        assert str(limits) in refused.stderr and "turn_requests" in refused.stderr
        assert controls.status(turn.turn_id).status == TurnStatus.PAUSED
        assert controls.items(after_seq=cursor) == []

        _write_json(limits, {"turn_requests": 8})
        completed = _run(caller, *args)
        assert "resumed the original turn" in completed.stdout
        assert controls.status(turn.turn_id).status == TurnStatus.COMPLETED
        assert controls.turn_budget_limits(turn.turn_id).web_requests == 1
        assert [item.turn_id for item in controls.items() if item.kind == ItemKind.USER_MESSAGE] == [turn.turn_id]
        assert (cli.workspace / "origin.txt").read_text(encoding="utf-8") == "approved"
        assert not (caller.workspace / "origin.txt").exists()

        items = controls.items()
        results = {item.payload["call_id"]: item.payload for item in items if item.kind == ItemKind.TOOL_RESULT}
        assert results["blocked-url"]["status"] == "denied"
        assert "network denied" in results["blocked-url"]["error"]["message"]
        assert results["search-later"]["error"]["code"] == "web_request_budget_exceeded"
        assert [item.payload["call_id"] for item in items if item.kind == ItemKind.TOOL_DISPATCH] == [
            "search-first",
            "approve-write",
        ]
    finally:
        controls.close()


@pytest.mark.parametrize("malformed", [False, True])
def test_detached_host_applies_web_limits_when_assembling_a_job(tmp_path: Path, malformed: bool) -> None:
    cli = HostCLI(tmp_path)
    _host_limits(cli, 9)
    limits = _write_json(tmp_path / "env-limits.json", {"turn_requests": 0 if malformed else 6})
    cli.env["PRAXIS_WEB_LIMITS"] = str(limits)
    model = _write_json(tmp_path / "script.json", [{"content": "worker answered"}])
    started = json.loads(_run(cli, "host", "start", "--scripted", str(model)).stdout)
    assert started["outcome"] == "ready"
    try:
        queued = json.loads(_run(cli, "run", "Apply worker limits.", "--background", "--thread", _THREAD).stdout)
        assert queued["state"] == "queued"
        controls = open_session_controls(cli.workspace, thread_id=_THREAD, read_only=True)
        try:
            ledger = HostJobs(controls)
            state = "rejected" if malformed else "finished"
            job = _wait_for(
                lambda: next((row for row in ledger.list(state) if row.job_id == queued["job_id"]), None),
            )
            if malformed:
                assert job.turn_id is None and controls.turns() == []
                assert job.rejection is not None and "assembly_failed" in job.rejection
                assert str(limits) in job.rejection and "turn_requests" in job.rejection
            else:
                (turn,) = controls.turns()
                assert job.turn_id == turn.turn_id and turn.status == TurnStatus.COMPLETED
                assert turn.binding["budget"] == {"web_requests": 6, "browser_requests": 64}
                assert controls.result(turn.turn_id).output == "worker answered"
        finally:
            controls.close()
    finally:
        stopped = json.loads(_run(cli, "host", "stop").stdout)
        assert stopped["state"] == "stopped"
