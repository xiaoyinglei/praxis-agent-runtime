"""Recover current-protocol WAL and SQLite backups in independent client processes."""

from __future__ import annotations

import json
import subprocess
import sys
from contextlib import closing
from pathlib import Path

from praxis.interfaces.sdk import HostJobs, open_channels, open_session_controls
from tests.praxis.acceptance.test_background_host import HostCLI, _wait_for

_THREAD = "original-delivery"
_ROOT = Path(__file__).resolve().parents[3]
_SEED = """\
import asyncio
import json
import shutil
import socket
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import praxis
from praxis.adapters.channels.providers import ProviderClient
from praxis.interfaces.sdk import (
    ChannelRegistration, ModelResponse, ToolCall, PublicationRequest,
    ScriptedAdapter, Usage, open_channels, open_session,
)
from praxis.protocol.channels import DeliveryOutcome

archive, workspace, raw_copy, backup = map(Path, sys.argv[1:])
assert Path(praxis.__file__).resolve().is_relative_to(archive.resolve())
def deny_network(*args, **kwargs):
    raise AssertionError("original fixture must remain offline")
socket.getaddrinfo = deny_network

class LocalPublication(ProviderClient):
    async def publish(self, source, intent, *, authorize):
        await authorize(True)
        return DeliveryOutcome("sent", remote_id="41")

async def seed():
    directory = workspace / ".praxis"
    policy = directory / "permissions.json"
    directory.mkdir()
    policy.write_text('{"tools":[{"pattern":"write","decision":"ask"}]}')
    thread = "original-delivery"
    done = ModelResponse("original response", (), Usage(2, 5), "stop")
    call = ToolCall("approved-write", "write", {"path":"note.txt","content":"approved after restart"})
    waiting = ModelResponse("", (call,), Usage(3, 5), "tool_calls")
    session = open_session(workspace, ScriptedAdapter([done, waiting]), thread_id=thread)
    channels = open_channels(workspace, outbox_provider=LocalPublication())
    database = directory / "praxis.sqlite"
    try:
        with closing(sqlite3.connect(database)) as reader:
            assert reader.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
            reader.execute("BEGIN")
            reader.execute("SELECT count(*) FROM items").fetchone()
            finished = await session.submit("original conversation")
            paused = await session.submit("preserve this approval")
            approval, = paused.pending_approvals
            assert finished.status == "completed" and paused.status == "paused"
            channels.register(ChannelRegistration.model_validate({
                "source": {
                    "source_id":"github", "kind":"github", "repository":"fixture/recovery",
                    "webhook_secret_env":"TEST_RECOVERY_SIGNING",
                    "outbound_token_env":"TEST_RECOVERY_BEARER", "outbound_principal":"10",
                },
                "routes":[{"destination":"github:fixture/recovery:9", "thread_id":thread,
                           "grants":[{"principal":"8", "operations":["open_pr"]}]}],
                "ceiling":{},
            }))
            request = PublicationRequest(
                source_id="github", destination="github:fixture/recovery:9", principal="8",
                kind="open_pr", base="main", title="Historical preview", body="Local only",
            )
            draft = channels.publication.prepare(request)
            operation = draft["operation_id"]
            assert channels.publication.approve(operation)["state"] == "queued"
            assert await channels.outbox.deliver_one()
            row, = channels.outbox.list()
            assert row["state"] == "sent" and row["send_attempts"] == 1 and row["remote_id"] == "41"
            wal = Path(str(database) + "-wal")
            assert wal.stat().st_size > 32
            shutil.copyfile(database, raw_copy)
            shutil.copyfile(wal, Path(str(raw_copy) + "-wal"))
            with closing(sqlite3.connect(database)) as source, closing(sqlite3.connect(backup)) as destination:
                source.backup(destination)
            return {"completed":finished.turn_id,"paused":paused.turn_id,
                    "approval_seq":approval.request_seq,"outbox":row,
                    "archive":str(Path(praxis.__file__).resolve())}
    finally:
        channels.close()
        await session.aclose()

print(json.dumps(asyncio.run(seed())))
"""


def _git(workspace: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(workspace), *args], capture_output=True, text=True, check=True, timeout=20,
    ).stdout.strip()


def test_wal_and_sqlite_backup_keep_history_and_resume_approval(tmp_path: Path) -> None:
    cli = HostCLI(tmp_path)
    archive = _ROOT
    _git(cli.workspace, "init", "-q", "-b", "feature")
    _git(
        cli.workspace,
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.invalid",
        "commit",
        "--allow-empty",
        "-qm",
        "Recovery fixture",
    )
    _git(cli.workspace, "remote", "add", "origin", "https://github.com/fixture/recovery.git")
    head = _git(cli.workspace, "rev-parse", "HEAD")
    raw = tmp_path / "copied-wal.sqlite"
    backup = tmp_path / "restored.sqlite"
    env = {
        **cli.env,
        "PYTHONPATH": str(archive),
        "PRAXIS_DISABLE_DOTENV": "1",
        "TEST_RECOVERY_SIGNING": "synthetic-recovery",
        "TEST_RECOVERY_BEARER": "synthetic-recovery",
    }
    original = subprocess.run(
        [sys.executable, "-c", _SEED, str(archive), str(cli.workspace), str(raw), str(backup)],
        cwd=archive,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert original.returncode == 0, original.stderr
    expected = json.loads(original.stdout)
    assert Path(expected["archive"]).is_relative_to(archive.resolve())
    assert Path(str(raw) + "-wal").stat().st_size > 32
    original_policy = (cli.workspace / ".praxis" / "permissions.json").read_bytes()
    for database in (raw, backup):
        output = cli.run(
            "status", expected["completed"], "--thread", _THREAD, "--db-path", str(database), "--after-seq", "0",
        )
        assert "original response" in output
        with closing(open_session_controls(cli.workspace, thread_id=_THREAD, db_path=database,
                                           read_only=True)) as controls:
            assert controls.result(expected["completed"]).output == "original response"
            approval, = controls.result(expected["paused"]).pending_approvals
            assert approval.request_seq == expected["approval_seq"] and approval.call_id == "approved-write"
            assert controls.verify().ok
        assert json.loads(cli.run("channels", "outbox", "list", "--db-path", str(database))) == [expected["outbox"]]

    script = tmp_path / "current.json"
    # The host positions the scripted model after the response already stored on this Turn.
    script.write_text(
        '[{"content":"original response slot"},{"content":"current worker resumed the original approval"}]'
    )
    cli.run("host", "start", "--db-path", str(backup), "--scripted", str(script))
    try:
        cli.run(
            "approve", expected["paused"], str(expected["approval_seq"]), "allow",
            "--thread", _THREAD, "--db-path", str(backup),
        )
        receipt = json.loads(cli.run("resume", expected["paused"], "--background", "--db-path", str(backup)))
        with closing(open_session_controls(cli.workspace, thread_id=_THREAD, db_path=backup)) as controls:
            jobs = HostJobs(controls)
            finished = _wait_for(lambda: next((
                job for job in jobs.list("finished") if job.job_id == receipt["job_id"]
            ), None))
            assert finished.turn_id == expected["paused"]
            resumed = controls.result(finished.turn_id)
            assert resumed.status.value == "completed", resumed.reason
            assert resumed.output == "current worker resumed the original approval"
            consumed, = [item for item in controls.items() if item.kind == "approval_consumed"]
            assert consumed.payload["request_seq"] == expected["approval_seq"]
            assert controls.verify().ok
    finally:
        assert json.loads(cli.run("host", "stop", "--db-path", str(backup)))["state"] == "stopped"
    channels = open_channels(cli.workspace, db_path=backup)
    try:
        assert channels.outbox.list() == [expected["outbox"]]
        restored, = channels.publication.list()
        assert restored["target"]["head_sha"] == head and restored["state"] == "sent"
    finally:
        channels.close()
    assert (cli.workspace / "note.txt").read_text() == "approved after restart"
    assert (cli.workspace / ".praxis" / "permissions.json").read_bytes() == original_policy
