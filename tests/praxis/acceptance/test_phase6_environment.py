"""Phase 6 local failure receipts through the CLI and SDK."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from contextlib import closing
from importlib.metadata import version
from pathlib import Path

import httpx

from praxis.adapters.models.openai_compat import OpenAICompatAdapter
from praxis.interfaces.sdk import ItemKind, Limits, ModelSpec, open_session, open_session_controls
from praxis.protocol.session import SessionOptions
from tests.praxis.acceptance.test_background_host import HostCLI

_NO_SPACE = """\
import errno
import os
import sys

from praxis.interfaces.cli import app

real_open = os.open
real_fsync = os.fsync
write_fds = set()

def track_write(file, *args, **kwargs):
    fd = real_open(file, *args, **kwargs)
    if isinstance(file, (str, bytes, os.PathLike)) and os.path.basename(os.fsdecode(file)).startswith('.praxis-write-'):
        write_fds.add(fd)
    return fd

def fail_write(fd):
    if fd in write_fds:
        write_fds.remove(fd)
        raise OSError(errno.ENOSPC, 'fixture: no space during atomic file flush')
    return real_fsync(fd)

os.open = track_write
os.fsync = fail_write
sys.argv = ['praxis', *sys.argv[1:]]
app()
"""


def test_offline_install_without_a_wheel_is_reported_by_a_real_process(tmp_path: Path) -> None:
    environment = tmp_path / "venv"
    subprocess.run([sys.executable, "-m", "venv", str(environment)], cwd=tmp_path,
                   capture_output=True, text=True, timeout=30, check=True)
    wheelhouse = tmp_path / "wheelhouse"
    wheelhouse.mkdir()
    requirement = f"praxis-agent=={version('praxis-agent')}"
    result = subprocess.run(
        [str(environment / "bin" / "python"), "-I", "-m", "pip", "--isolated", "install",
         "--dry-run", "--disable-pip-version-check", "--no-index", "--no-cache-dir", "--find-links", str(wheelhouse),
         requirement],
        env={**os.environ, "PIP_CONFIG_FILE": os.devnull}, capture_output=True, text=True,
        timeout=20, check=False, cwd=tmp_path,
    )
    assert result.returncode == 1, (result.stdout, result.stderr)
    assert str(wheelhouse) in result.stdout
    assert f"No matching distribution found for {requirement}" in result.stderr


def test_corrupt_database_cannot_replace_the_healthy_database_or_change_workspace_bytes(tmp_path: Path) -> None:
    cli = HostCLI(tmp_path)
    script = tmp_path / "reply.json"
    script.write_text('[{"content":"existing conversation"}]')
    note = cli.workspace / "note.txt"
    note.write_bytes(b"original workspace file\n")
    cli.run("run", "Remember the original input.", "--scripted", str(script))
    with closing(open_session_controls(cli.workspace, thread_id="default", read_only=True)) as controls:
        old_turn, = controls.turns()
        old_items = controls.items()
    corrupt = tmp_path / "corrupt.sqlite"
    corrupt.write_bytes(b"damaged SQLite bytes from a different volume")
    result = subprocess.run(
        cli.args("run", "Attempt to open damaged storage.", "--db-path", str(corrupt), "--scripted", str(script)),
        env=cli.env, capture_output=True, text=True, timeout=20, check=False,
    )
    assert result.returncode == 1, (result.stdout, result.stderr)
    assert str(corrupt) in result.stderr and "is not a database" in result.stderr
    assert "Traceback" not in result.stderr
    assert corrupt.read_bytes() == b"damaged SQLite bytes from a different volume"
    assert note.read_bytes() == b"original workspace file\n"
    with closing(open_session_controls(cli.workspace, thread_id="default", read_only=True)) as controls:
        assert controls.turns() == [old_turn]
        assert controls.items() == old_items
        assert controls.result(old_turn.turn_id).output == "existing conversation"
        assert controls.verify().ok


def test_offline_provider_rejection_is_durable_and_has_a_single_budget_settlement(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    thread = "offline-provider"
    requests: list[httpx.Request] = []

    def reject(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(401, json={"error": {"message": "synthetic provider rejection"}})

    async def submit() -> str:
        async with httpx.AsyncClient(transport=httpx.MockTransport(reject), trust_env=False) as client:
            adapter = OpenAICompatAdapter(
                ModelSpec(model_id="fixture", base_url="https://offline.example.invalid/v1", max_output_tokens=32),
                api_key="fixture-credential", http_client=client,
            )
            session = open_session(
                workspace, adapter, thread_id=thread, tools=(), options=SessionOptions(budget=Limits(tokens=10_000))
            )
            try:
                result = await session.submit("record this provider failure")
                assert result.status.value == "interrupted"
                return result.turn_id
            finally:
                await session.aclose()

    turn_id = asyncio.run(submit())
    request, = requests
    assert request.method == "POST" and request.url.path == "/v1/chat/completions"
    assert {"role": "user", "content": "record this provider failure"} in json.loads(request.content)["messages"]
    with closing(open_session_controls(workspace, thread_id=thread, read_only=True)) as controls:
        result = controls.result(turn_id)
        assert result.status.value == "interrupted"
        assert result.reason == (
            "model_unavailable:authentication: Provider authentication failed. (AuthenticationError) "
            "[not_retryable:authentication]"
        )
        items = controls.items()
        budget_receipts = [item for item in items if item.kind in (
            ItemKind.MODEL_BUDGET_CLAIM, ItemKind.MODEL_BUDGET_DISPATCH, ItemKind.MODEL_BUDGET_SETTLED,
        )]
        assert [item.kind for item in budget_receipts] == [
            ItemKind.MODEL_BUDGET_CLAIM, ItemKind.MODEL_BUDGET_DISPATCH, ItemKind.MODEL_BUDGET_SETTLED,
        ]
        assert len({item.payload["claim_id"] for item in budget_receipts}) == 1
        assert budget_receipts[-1].payload["outcome"] == "unknown"
        attempt, = [item for item in items if item.kind == ItemKind.MODEL_ATTEMPT]
        assert attempt.payload["kind"] == "authentication" and attempt.payload["outcome"] == "failed"
        assert "fixture-credential" not in repr(items)
        assert controls.verify().ok


def test_atomic_write_enospc_keeps_prior_bytes_and_records_failed_tool(tmp_path: Path) -> None:
    cli = HostCLI(tmp_path)
    note = cli.workspace / "note.txt"
    note.write_bytes(b"previous bytes\n")
    script = tmp_path / "write.json"
    script.write_text(
        json.dumps(
            [
                {
                    "content": "",
                    "tool_calls": [
                        {"type": "tool_call", "call_id": "baseline", "name": "read", "input": {"path": "note.txt"}}
                    ],
                },
                {
                    "content": "",
                    "tool_calls": [
                        {
                            "type": "tool_call",
                            "call_id": "write-note",
                            "name": "write",
                            "input": {"path": "note.txt", "content": "replacement"},
                        }
                    ],
                },
                {"content": "response after the write attempt"},
            ]
        )
    )
    args = ("run", "Write a replacement note.", "--scripted", str(script))
    result = subprocess.run(
        [sys.executable, "-c", _NO_SPACE, *cli.args(*args)[2:]], env=cli.env, capture_output=True,
        text=True, timeout=20, check=False,
    )
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert "response after the write attempt" in result.stdout
    assert note.read_bytes() == b"previous bytes\n"
    assert not list(cli.workspace.rglob(".praxis-write-*"))
    with closing(open_session_controls(cli.workspace, thread_id="default", read_only=True)) as controls:
        old_turn, = controls.turns()
        baseline, failed_tool = [item for item in controls.items() if item.kind == ItemKind.TOOL_RESULT]
        assert (baseline.payload["call_id"], baseline.payload["status"]) == ("baseline", "ok")
        assert failed_tool.payload["call_id"] == "write-note"
        assert failed_tool.payload["status"] == "error"
        assert "fixture: no space during atomic file flush" in repr(failed_tool.payload)
        assert controls.verify().ok

    cli.run(*args)
    assert note.read_bytes() == b"replacement"
    with closing(open_session_controls(cli.workspace, thread_id="default", read_only=True)) as controls:
        assert controls.result(old_turn.turn_id).output == "response after the write attempt"
        assert failed_tool in controls.items()
        assert controls.verify().ok
