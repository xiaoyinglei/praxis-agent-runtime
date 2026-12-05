"""Public CLI failures and exact resumable turn selection through a real process."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from praxis.core.events import EventBus
from praxis.core.statemachine import TurnStatus, transition
from praxis.interfaces.sdk import ItemKind, open_session_controls
from praxis.store.log import ItemEntry
from praxis.store.turns import create_turn


@pytest.fixture
def cli_workspace(tmp_path: Path) -> Path:
    path = tmp_path / "workspace"
    path.mkdir()
    return path


def _cli(*args: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(Path(sys.executable).with_name("praxis")), *args],
        env={**os.environ, "NO_COLOR": "1", "TERM": "dumb", **(env or {})},
        capture_output=True, text=True, timeout=20, check=False,
    )


def _expect(result: subprocess.CompletedProcess[str], code: int) -> None:
    assert result.returncode == code, (result.args, result.stdout, result.stderr)
    assert "Traceback (most recent call last)" not in result.stderr
    if code == 1:
        assert "Usage:" not in result.stderr


def _script(tmp_path: Path, answer: str = "scripted reply") -> str:
    path = tmp_path / "response.json"
    path.write_text(json.dumps([{"content": answer}]), encoding="utf-8")
    return str(path)


@pytest.mark.parametrize("operation", [("run", "hello"), ("resume", "unknown-id"), ("resume", "--last")])
def test_corrupt_database_fails_with_cause_without_traceback(
    cli_workspace: Path, tmp_path: Path, operation: tuple[str, ...],
) -> None:
    database = tmp_path / "corrupt.sqlite"
    database.write_bytes(b"This is not a SQLite database.")
    result = _cli(
        *operation, "--workspace", str(cli_workspace), "--db-path", str(database), "--scripted", _script(tmp_path),
    )
    _expect(result, 1)
    assert "is not a database" in result.stderr
    assert str(database) in result.stderr


def test_unreadable_database_is_a_runtime_error(cli_workspace: Path, tmp_path: Path) -> None:
    database = tmp_path / "unreadable.sqlite"
    database.touch(mode=0o600)
    database.chmod(0)
    try:
        if os.access(database, os.R_OK):
            pytest.skip("test process can read mode-000 files")
        result = _cli(
            "resume", "--last", "--workspace", str(cli_workspace), "--db-path", str(database),
            "--scripted", _script(tmp_path),
        )
        _expect(result, 1)
        assert str(database) in result.stderr
        assert "unable to open database" in result.stderr or "permission denied" in result.stderr.lower()
    finally:
        database.chmod(0o600)


def test_resume_last_uses_requested_thread_and_ignores_newer_completed_turn(
    cli_workspace: Path, tmp_path: Path,
) -> None:
    script = _script(tmp_path, "selected target completed")
    base = ("--workspace", str(cli_workspace), "--scripted", script)
    paused = _cli("run", "target", *base, "--thread", "selected", "--max-steps", "0")
    _expect(paused, 2)
    assert (match := re.search(r"turn (\w+) paused \(budget_exhausted\)", paused.stdout)) is not None
    paused_id = match[1]
    _expect(_cli("run", "a newer completed turn", *base, "--thread", "selected"), 0)
    _expect(_cli("run", "other thread", *base, "--thread", "foreign", "--max-steps", "0"), 2)

    resumed = _cli("resume", "--last", *base, "--thread", "selected", "--extend-steps", "1")
    _expect(resumed, 0)
    assert "selected target completed" in resumed.stdout
    assert paused_id in resumed.stdout
    status = _cli("status", paused_id, "--workspace", str(cli_workspace), "--thread", "selected")
    _expect(status, 0)
    assert "status:  completed" in status.stdout


@pytest.mark.parametrize("arguments", [(), ("known-id", "--last")])
def test_resume_requires_one_selection(
    cli_workspace: Path, arguments: tuple[str, ...],
) -> None:
    result = _cli("resume", *arguments, "--workspace", str(cli_workspace))
    _expect(result, 3)
    assert "choose a Turn ID or --last" in result.stderr


def test_explicit_last_with_no_resumable_turn_gives_a_usage_diagnostic(
    cli_workspace: Path, tmp_path: Path,
) -> None:
    base = ("--workspace", str(cli_workspace), "--scripted", _script(tmp_path))
    _expect(_cli("run", "complete immediately", *base), 0)
    result = _cli("resume", "--last", *base)
    _expect(result, 3)
    assert "no paused or interrupted Turn" in result.stderr


def test_resume_last_requires_confirmation_for_the_newest_interrupted_turn(
    cli_workspace: Path, tmp_path: Path,
) -> None:
    script = _script(tmp_path, "interrupted input completed")
    base = ("--workspace", str(cli_workspace), "--scripted", script)
    _expect(_cli("run", "older paused input", *base, "--max-steps", "0"), 2)
    controls = open_session_controls(cli_workspace, thread_id="default")
    turn_id = "latest-interrupted"
    try:
        create_turn(controls.store, turn_id=turn_id, thread_id=controls.thread_id, binding={})
        controls.store.append_items(
            controls.thread_id, turn_id, [ItemEntry(ItemKind.USER_MESSAGE, {"text": "interrupted input"})],
        )
        transition(controls.store, EventBus(), turn_id, TurnStatus.INTERRUPTED, reason="fixture process exited")
    finally:
        controls.close()

    refused = _cli("resume", "--last", *base)
    _expect(refused, 3)
    assert turn_id in refused.stderr and "confirm" in refused.stderr.lower()
    completed = _cli("resume", "--last", *base, "--confirm")
    _expect(completed, 0)
    assert turn_id in completed.stdout and "interrupted input completed" in completed.stdout


@pytest.mark.parametrize("operation", ["status", "stop"])
def test_host_control_filesystem_failure_is_a_runtime_error(
    cli_workspace: Path, tmp_path: Path, operation: str,
) -> None:
    database = tmp_path / "host.sqlite"
    lock = database.with_name(f"{database.name}.host.lock")
    lock.mkdir()
    result = _cli("host", operation, "--workspace", str(cli_workspace), "--db-path", str(database))
    _expect(result, 1)
    assert "is a directory" in result.stderr.lower()
    assert str(lock) in result.stderr


def test_background_queue_without_worker_has_recovery_command(cli_workspace: Path) -> None:
    result = _cli("run", "work later", "--workspace", str(cli_workspace), "--background")
    _expect(result, 1)
    assert "praxis host start" in result.stderr


def test_detached_worker_startup_reports_runtime_cause(cli_workspace: Path, tmp_path: Path) -> None:
    database = tmp_path / "corrupt-worker.sqlite"
    database.write_bytes(b"This is not a SQLite database.")
    result = _cli(
        "host", "start", "--workspace", str(cli_workspace), "--db-path", str(database),
        "--scripted", _script(tmp_path),
    )
    _expect(result, 1)
    receipt = json.loads(result.stdout)
    assert receipt["outcome"] == "error"
    assert receipt["error_code"] == "startup_failed"
    assert "is not a database" in result.stderr
    assert "praxis host status" in result.stderr


def test_mcp_configuration_failure_is_distinct_from_cli_usage(cli_workspace: Path, tmp_path: Path) -> None:
    config = tmp_path / "mcp.yaml"
    config.write_text("[malformed", encoding="utf-8")
    config.chmod(0o600)
    result = _cli("mcp", "status", "--workspace", str(cli_workspace), env={"PRAXIS_MCP_CONFIG": str(config)})
    _expect(result, 1)
    assert "configuration must be valid YAML" in result.stderr
    _expect(_cli("mcp", "status", "--unrecognized-option"), 3)


def test_web_provider_parameter_is_usage_and_bad_configuration_is_runtime(tmp_path: Path) -> None:
    config = tmp_path / "web.json"
    config.write_text('{"version": 1, "provider": "unrecognized"}', encoding="utf-8")
    result = _cli("web", "status", env={"PRAXIS_CONFIG_DIR": str(tmp_path)})
    _expect(result, 1)
    assert "provider" in result.stderr
    _expect(_cli("web", "login", "unrecognized"), 3)


def test_operator_verification_failure_is_not_a_usage_error(cli_workspace: Path) -> None:
    result = _cli(
        "delivery", "verify", "--check", "unset", "--current",
        "--workspace", str(cli_workspace), "--thread", "default",
    )
    _expect(result, 1)
    assert "verification check" in result.stdout + result.stderr
