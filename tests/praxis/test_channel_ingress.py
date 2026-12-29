"""Signed webhook traffic through the real local HTTP and host queue surfaces."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import os
import socket
import subprocess
import sys
import time
from contextlib import AsyncExitStack, contextmanager
from dataclasses import replace
from pathlib import Path

import httpx
import pytest

from praxis.adapters.mcp import manager as mcp_manager
from praxis.adapters.mcp.config import HttpServerConfig
from praxis.core import pipeline
from praxis.core.memory import _source_history_tx
from praxis.interfaces.host import _run_job
from praxis.interfaces.sdk import (
    BudgetTracker,
    ChannelForbiddenError,
    HostJobs,
    Limits,
    ModelResponse,
    PermissionPolicy,
    ScriptedAdapter,
    Session,
    ToolCall,
    ToolRule,
    Usage,
    channel_resume_ceiling,
    open_channels,
    open_session,
    open_session_controls,
)
from praxis.protocol.session import SessionOptions
from praxis.tools.builtins.filesystem import create_read_tool

_GITHUB_SECRET = "test-github-signer"
_FEISHU_KEY = "test-feishu-key"
_FEISHU_TOKEN = "test-feishu-verification"


def _cli(workspace: Path, *args: str) -> list[str]:
    return [sys.executable, str(Path(sys.executable).with_name("praxis")), "channels",
            *args, "--workspace", str(workspace)]


def _register(
    workspace: Path, kind: str, *, operations: tuple[str, ...] = ("input",), network_allowed: bool = False,
) -> None:
    if kind == "github":
        provider = {"repository": "team/app", "webhook_secret_env": "TEST_CHANNEL_GH", "outbound_principal": "42"}
        destination, principal = "github:team/app:9", "10"
    else:
        provider = {"chats": ["chat9"], "app_id": "app1", "encrypt_key_env": "TEST_CHANNEL_FEISHU_KEY",
                    "verification_token_env": "TEST_CHANNEL_FEISHU_TOKEN"}
        destination, principal = "feishu:chat9:root1", "open1"
    config = workspace / f"{kind}.json"
    config.write_text(json.dumps({
        "source": {"source_id": kind, "kind": kind, **provider},
        "routes": [{"destination": destination, "thread_id": "channel-root",
                    "grants": [{"principal": principal, "operations": list(operations)}]}],
        "ceiling": {"profile": "read-only", "network": {"decision": "allow" if network_allowed else "ask"}},
    }))
    result = subprocess.run(_cli(workspace, "source", "register", str(config)),
                            capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr


@contextmanager
def _serve(workspace: Path, *, fault: str | None = None):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    env = {**os.environ, "TEST_CHANNEL_GH": _GITHUB_SECRET, "TEST_CHANNEL_FEISHU_KEY": _FEISHU_KEY,
           "TEST_CHANNEL_FEISHU_TOKEN": _FEISHU_TOKEN}
    argv = (
        [sys.executable, "-c", _CRASH_SERVER, str(workspace), str(port), fault]
        if fault is not None else _cli(workspace, "serve", "--port", str(port))
    )
    with subprocess.Popen(argv, env=env,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as process:
        try:
            with httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=3) as client:
                until = time.monotonic() + 12
                while time.monotonic() < until and process.poll() is None:
                    try:
                        if client.get("/").status_code == 404:
                            break
                    except httpx.ConnectError:
                        time.sleep(0.03)
                else:
                    if process.poll() is None:
                        process.terminate()
                    _, error = process.communicate(timeout=5)
                    pytest.fail(f"channel server failed to bind: {error}")
                yield client
        finally:
            if process.poll() is None:
                process.terminate()
            process.communicate(timeout=10)


def _github(*, delivery: str = "delivery-1", repository: str = "team/app", number: int = 9,
            text: str = "inspect the project", principal: int = 10, item_id: int = 701):
    raw = json.dumps({
        "repository": {"full_name": repository}, "sender": {"type": "User", "id": principal},
        "action": "created", "issue": {"number": number},
        "comment": {"id": item_id, "body": text, "user": {"id": principal}},
    }).encode()
    return raw, {"X-GitHub-Delivery": delivery, "X-GitHub-Event": "issue_comment",
                 "X-Hub-Signature-256": "sha256=" + hmac.new(_GITHUB_SECRET.encode(), raw, "sha256").hexdigest()}


def _feishu(*, chat: str = "chat9", event_id: str = "evt1", offset: int = 0):
    raw = json.dumps({
        "header": {"token": _FEISHU_TOKEN, "app_id": "app1", "event_type": "im.message.receive_v1",
                   "event_id": event_id},
        "event": {"sender": {"sender_type": "user", "sender_id": {"open_id": "open1"}},
                  "message": {"chat_id": chat, "message_id": "message1", "root_id": "root1",
                              "message_type": "text", "content": '{"text":"inspect the project"}'}},
    }).encode()
    timestamp, nonce = str(int(time.time()) + offset), "nonce1"
    digest = hashlib.sha256(timestamp.encode() + nonce.encode() + _FEISHU_KEY.encode() + raw).hexdigest()
    return raw, {"X-Lark-Request-Timestamp": timestamp, "X-Lark-Request-Nonce": nonce, "X-Lark-Signature": digest}


def _post(client: httpx.Client, kind: str, event: tuple[bytes, dict[str, str]]) -> httpx.Response:
    raw, headers = event
    return client.post(f"/events/{kind}", content=raw, headers=headers)



def _response(text: str, *calls: ToolCall) -> ModelResponse:
    return ModelResponse(text, calls, Usage(0, 0), "tool_calls" if calls else "stop")


def test_signed_github_receipt_and_delivery_aliases_share_one_job(tmp_path: Path) -> None:
    _register(tmp_path, "github")
    with _serve(tmp_path) as client:
        raw, headers = _github()
        withheld = _post(client, "github", (raw + b" ", headers))
        assert withheld.status_code == 401
        first = _post(client, "github", (raw, headers))
        assert first.status_code == 200
        assert first.json()["status"] == "accepted"
        assert _post(client, "github", (raw, headers)).json() == first.json()
        assert _post(client, "github", _github(delivery="unsigned-alias")).json() == first.json()
        conflict = _post(client, "github", _github(delivery="unsigned-alias", text="different"))
        assert conflict.status_code == 409
        for bad in (_github(repository="other/app"), _github(number=10), _github(principal=11)):
            denied = _post(client, "github", bad)
            assert denied.status_code == 403
            assert "channel-root" not in denied.text
        echo = _post(client, "github", _github(delivery="echo", principal=42))
        assert echo.status_code == 403
    controls = open_session_controls(tmp_path, thread_id="channel-root")
    try:
        jobs = HostJobs(controls).list("queued")
        assert len(jobs) == 1 and not controls.turns()
        assert jobs[0].job_id == first.json()["job_id"]
    finally:
        controls.close()


def test_signed_feishu_scope_time_and_challenge(tmp_path: Path) -> None:
    _register(tmp_path, "feishu")
    with _serve(tmp_path) as client:
        challenge = client.post("/events/feishu", json={"type": "url_verification", "challenge": "sample",
                                                       "token": _FEISHU_TOKEN})
        assert challenge.status_code == 200 and challenge.json() == {"challenge": "sample"}
        assert _post(client, "feishu", _feishu(chat="elsewhere")).status_code == 403
        assert _post(client, "feishu", _feishu(offset=-1200)).status_code == 401
        raw, headers = _feishu()
        assert _post(client, "feishu", (raw, {})).status_code == 401
        received = _post(client, "feishu", (raw, headers))
        assert received.status_code == 200
        assert _post(client, "feishu", (raw, headers)).json() == received.json()
        assert _post(client, "feishu", _feishu(event_id="evt2")).json() == received.json()


@pytest.mark.parametrize("revoke", [False, True])
def test_channel_revision_revokes_already_queued_work(tmp_path: Path, revoke: bool) -> None:
    _register(tmp_path, "github")
    with _serve(tmp_path) as client:
        accepted = _post(client, "github", _github()).json()
        if revoke:
            command = subprocess.run(_cli(tmp_path, "source", "revoke", "github"),
                                     capture_output=True, text=True, timeout=12)
            assert command.returncode == 0, command.stderr
        else:
            _register(tmp_path, "github", operations=("evidence",))
        denied = _post(client, "github", _github())
        assert denied.status_code == 403 and "channel-root" not in denied.text

    async def run() -> None:
        adapter = ScriptedAdapter([_response("should not run")])
        session = open_session(tmp_path, adapter, thread_id="channel-root", tools=())
        try:
            job = await HostJobs(session).run(accepted["job_id"])
            assert job.state == "rejected" and job.turn_id is None
            assert not session.turns()
        finally:
            await session.aclose()

    asyncio.run(run())


_CRASH_SERVER = """\
import os
import signal
import sys
from pathlib import Path

import uvicorn

from praxis.core import channels as core
from praxis.interfaces.channel_webhook import application
from praxis.interfaces.sdk import open_channels

workspace, port, boundary = sys.argv[1:]

if boundary == "before_commit":
    remember = core.remember_delivery_tx
    def crash(*args, **kwargs):
        remember(*args, **kwargs)
        os.kill(os.getpid(), signal.SIGKILL)
    core.remember_delivery_tx = crash
else:
    receive = core.Channels.receive
    def crash(self, *args, **kwargs):
        receive(self, *args, **kwargs)
        os.kill(os.getpid(), signal.SIGKILL)
    core.Channels.receive = crash

uvicorn.run(application(open_channels(Path(workspace))), host="127.0.0.1", port=int(port), access_log=False)
"""


@pytest.mark.parametrize("boundary", ["before_commit", "before_ack"])
def test_receipt_and_job_survive_http_owner_death_atomically(tmp_path: Path, boundary: str) -> None:
    _register(tmp_path, "github")
    with _serve(tmp_path, fault=boundary) as client, pytest.raises(httpx.TransportError):
        _post(client, "github", _github())
    controls = open_session_controls(tmp_path, thread_id="channel-root")
    try:
        ledger = HostJobs(controls)
        prior = ledger.list("queued")
        assert len(prior) == int(boundary == "before_ack")
        with _serve(tmp_path) as client:
            receipt = _post(client, "github", _github())
            assert receipt.status_code == 200
            assert _post(client, "github", _github()).json() == receipt.json()
        assert len(ledger.list("queued")) == 1
        assert not controls.turns()
        if prior:
            assert prior[0].job_id == receipt.json()["job_id"]
    finally:
        controls.close()


@pytest.mark.parametrize("revoke", [False, True])
def test_steer_is_exact_and_revocation_precedes_next_projection(tmp_path: Path, revoke: bool) -> None:
    _register(tmp_path, "github", operations=("input", "steer"))
    with _serve(tmp_path) as client:
        received = _post(client, "github", _github()).json()

        async def run() -> None:
            model_at_barrier = asyncio.Event()
            release_model = asyncio.Event()
            wire_text: list[str] = []

            class BarrierAdapter(ScriptedAdapter):
                async def stream(self, req):
                    wire_text.append(str(req.messages))
                    if len(wire_text) == 1:
                        model_at_barrier.set()
                        await asyncio.wait_for(release_model.wait(), 10)
                    async for event in super().stream(req):
                        yield event

            # A declaration advances the loop even when the tool is unavailable.
            adapter = BarrierAdapter(
                [
                    _response("", ToolCall(call_id="continue", name="unavailable", input={})),
                    _response("done"),
                ]
            )
            session = open_session(tmp_path, adapter, thread_id="channel-root", tools=())
            ledger = HostJobs(session)
            running = asyncio.create_task(ledger.run(received["job_id"]))
            try:
                await asyncio.wait_for(model_at_barrier.wait(), 5)
                (turn,) = session.turns()
                wrong = await asyncio.to_thread(
                    _post, client, "github",
                    _github(delivery="bad-steer", text="/steer nonexistent hidden", item_id=901),
                )
                assert wrong.status_code == 403
                steered = await asyncio.to_thread(
                    _post, client, "github",
                    _github(
                        delivery="steer", text=f"/steer {turn.turn_id} exact-steer-sentinel", item_id=902,
                    ),
                )
                assert steered.status_code == 200 and steered.json()["turn_id"] == turn.turn_id
                if revoke:
                    await asyncio.to_thread(_register, tmp_path, "github", operations=("input",))
                release_model.set()
                await asyncio.wait_for(running, 5)
                if revoke:
                    assert len(wire_text) == 1 and "exact-steer-sentinel" not in wire_text[0]
                    assert session.turns()[0].status == "failed"
                else:
                    assert len(wire_text) == 2 and "exact-steer-sentinel" in wire_text[1]
                    assert session.turns()[0].status == "completed"
            finally:
                release_model.set()
                await asyncio.gather(running, return_exceptions=True)
                await session.aclose()

        asyncio.run(run())


def test_local_cancel_releases_paused_revoked_channel_queue(tmp_path: Path) -> None:
    _register(tmp_path, "github")
    with _serve(tmp_path) as client:
        accepted = _post(client, "github", _github()).json()
    frame = _response("", ToolCall("denied-write", "write", {"path": "blocked.txt", "content": "blocked"}))

    async def run() -> None:
        first = open_session(
            tmp_path, ScriptedAdapter([frame]), thread_id="channel-root", options=SessionOptions(budget=Limits(steps=1))
        )
        try:
            job = await HostJobs(first).run(accepted["job_id"])
            turn_id = job.turn_id
            assert turn_id is not None and first.turns()[0].status == "paused"
            wires_before = first.model_response_count(turn_id)
        finally:
            await first.aclose()
        channels = open_channels(tmp_path)
        try:
            channels.revoke("github")
        finally:
            channels.close()
        session = open_session(tmp_path, ScriptedAdapter([_response("local job completed")]), thread_id="channel-root")
        try:
            ledger = HostJobs(session)
            local = ledger.enqueue_start("local-after-revoke", "continue local work")
            assert not ledger.is_dispatchable(local)
            with pytest.raises(ChannelForbiddenError):
                await session.resume(turn_id, extend={"steps": 1})
            command = subprocess.run(
                [*_cli(tmp_path)[:2], "cancel", turn_id, "--thread", "channel-root", "--workspace", str(tmp_path)],
                capture_output=True, text=True, timeout=12,
            )
            assert command.returncode == 0, command.stderr
            assert session.status(turn_id).status == "cancelled"
            assert session.model_response_count(turn_id) == wires_before
            finished = await ledger.run(local.job_id)
            assert finished.state == "finished" and finished.turn_id and finished.turn_id != turn_id
            assert session.result(finished.turn_id).output == "local job completed"
        finally:
            await session.aclose()

    asyncio.run(run())


def test_registered_ceiling_survives_direct_resume_and_revocation(tmp_path: Path) -> None:
    _register(tmp_path, "github")
    with _serve(tmp_path) as client:
        accepted = _post(client, "github", _github()).json()
    (tmp_path / ".praxis" / "permissions.json").write_text(
        PermissionPolicy(tools=(ToolRule(pattern="write", decision="allow"),)).model_dump_json(),
    )
    attempt = _response("", ToolCall("try-write", "write", {"path": "forbidden.txt", "content": "do not write"}))
    db_path = tmp_path / ".praxis" / "praxis.sqlite"

    async def run() -> None:
        started = open_session(
            tmp_path,
            ScriptedAdapter([attempt]),
            thread_id="channel-root",
            options=SessionOptions(budget=Limits(steps=1)),
        )
        try:
            finished_job = await HostJobs(started).run(accepted["job_id"])
            turn_id = finished_job.turn_id
            assert turn_id is not None
            assert started.turns()[0].status == "paused"
            assert [i.payload["status"] for i in started.items() if i.kind == "tool_result"] == ["denied"]
        finally:
            await started.aclose()
        ceiling = channel_resume_ceiling(tmp_path, db_path, turn_id)
        assert ceiling is not None and ceiling.profile == "read-only"
        # Deliberately use the ordinary SDK open, with no ceiling/resume metadata
        # supplied by the caller. Session must recover the committed authority.
        resumed = open_session(tmp_path, ScriptedAdapter([attempt]), thread_id="channel-root")
        try:
            result = await resumed.resume(turn_id, extend={"steps": 1})
            assert result.status == "paused"
            assert [i.payload["status"] for i in resumed.items() if i.kind == "tool_result"] == ["denied", "denied"]
            assert not (tmp_path / "forbidden.txt").exists()
            _register(tmp_path, "github", operations=("evidence",))
            with pytest.raises(ChannelForbiddenError):
                channel_resume_ceiling(tmp_path, db_path, turn_id)
            with pytest.raises(ChannelForbiddenError):
                await resumed.resume(turn_id, extend={"steps": 1})
            assert resumed.turns()[0].status == "paused"
        finally:
            await resumed.aclose()

    asyncio.run(run())


@pytest.mark.parametrize("boundary", ["admitted", "budget_held"])
def test_revoked_unconsumed_input_never_reaches_model_or_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, boundary: str,
) -> None:
    _register(tmp_path, "github")
    sentinel = "private-stale-source-prompt"
    with _serve(tmp_path) as client:
        accepted = _post(client, "github", _github(text=sentinel)).json()
    channels = open_channels(tmp_path)
    original_drive = Session.drive_owned
    mark_dispatched = BudgetTracker.mark_model_dispatched

    async def revoke_after_admission(self, turn_id, ownership):
        channels.revoke("github")
        return await original_drive(self, turn_id, ownership)

    def revoke_after_hold(self, *args, **kwargs):
        channels.revoke("github")
        return mark_dispatched(self, *args, **kwargs)

    async def run() -> None:
        wire: list[str] = []

        class RecordingAdapter(ScriptedAdapter):
            async def stream(self, req):
                wire.append(str(req.messages))
                async for event in super().stream(req):
                    yield event

        adapter = RecordingAdapter([_response("local work")])
        session = open_session(
            tmp_path, adapter, thread_id="channel-root", options=SessionOptions(budget=Limits(steps=4)), tools=()
        )
        try:
            with monkeypatch.context() as patch:
                if boundary == "admitted":
                    patch.setattr(Session, "drive_owned", revoke_after_admission)
                else:
                    patch.setattr(BudgetTracker, "mark_model_dispatched", revoke_after_hold)
                job = await HostJobs(session).run(accepted["job_id"])
            assert job.state == "finished" and not wire
            assert session.turns()[0].status == "failed"
            assert sentinel in str(session.items())  # inspectable durable input
            if boundary == "budget_held":
                kinds = [item.kind for item in session.items()]
                assert "model_budget_claim" in kinds and "model_budget_dispatch" not in kinds
                (receipt,) = [item for item in session.items() if item.kind == "model_budget_settled"]
                assert receipt.payload["outcome"] == "not_sent"

            def check_memory(conn):
                history = _source_history_tx(
                    conn, session.store.db_path, "channel-root", tmp_path, {}, time.time(),
                )
                assert history is not None and sentinel not in str(history.evidence)

            session.store.snapshot(check_memory)
            result = await session.submit("ordinary local task")
            assert result.status == "completed"
            assert len(wire) == 1 and sentinel not in wire[0]
        finally:
            await session.aclose()
            channels.close()

    asyncio.run(run())


def test_revoke_during_discovery_closes_owner_before_second_server(tmp_path: Path, monkeypatch) -> None:
    _register(tmp_path, "github", network_allowed=True)
    with _serve(tmp_path) as client:
        accepted = _post(client, "github", _github()).json()
    (tmp_path / ".praxis" / "permissions.json").write_text('{"network":{"decision":"allow"}}')
    channels = open_channels(tmp_path)
    attempted: list[str] = []
    closed: list[str] = []

    def fixture_config(name: str):
        return HttpServerConfig(
            name=name, url=f"https://{name}.example.org/mcp", startup_timeout_seconds=5,
            headers={}, bearer_token_env_var=None, keychain=False, read_only=True,
            allow_all_tools=True, tools_allowlist=frozenset(),
        )

    async def open_first(config, *, authorize_discovery, **kwargs):
        authorize_discovery()
        attempted.append(config.name)
        assert config.name == "first"
        stack = AsyncExitStack()
        stack.callback(closed.append, config.name)
        channels.revoke("github")
        return object(), stack, None

    config_path = tmp_path.parent / f"{tmp_path.name}-mcp.json"
    config_path.write_text("{}")
    config_path.chmod(0o600)
    monkeypatch.setenv("PRAXIS_MCP_CONFIG", str(config_path))
    monkeypatch.setattr(mcp_manager, "load_mcp_configs", lambda *_: (fixture_config("first"), fixture_config("second")))
    monkeypatch.setattr(mcp_manager, "_open_one", open_first)
    monkeypatch.setattr(mcp_manager, "mcp_tools_for_connection", lambda *_, **__: ())

    controls = open_session_controls(tmp_path, thread_id="channel-root")
    try:
        jobs = HostJobs(controls)
        (job,) = jobs.list("queued")
        asyncio.run(_run_job(jobs, controls.store.db_path, job, None, [_response("unused")], 0, lambda: False))
        assert attempted == closed == ["first"]
        (rejected,) = jobs.list("rejected")
        assert rejected.job_id == accepted["job_id"] and not controls.turns()
    finally:
        controls.close()
        channels.close()


@pytest.mark.parametrize("web", [False, True], ids=["file_read", "web_budget"])
def test_revoked_source_cannot_commit_tool_dispatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, web: bool) -> None:
    _register(tmp_path, "github")
    with _serve(tmp_path) as client:
        accepted = _post(client, "github", _github()).json()
    channels = open_channels(tmp_path)
    sentinel = "channel-revocation-file-sentinel"
    (tmp_path / "private.txt").write_text(sentinel, encoding="utf-8")
    tool = create_read_tool(tmp_path)
    name = "web_fetch" if web else tool.definition.name
    checks = 0
    actual_returns: list[str] = []
    cancel_refusal = pipeline._cancel_refusal

    async def observe_read(arguments, ctx):
        result = await tool.run(arguments, ctx)
        actual_returns.append(result.text)
        return result

    def revoke_at_dispatch_check(ctx, items, call):
        nonlocal checks
        checks += 1
        # Web also inspects cancellation inside its already-read family CAS.
        if checks == (2 if web else 1):
            channels.revoke("github")
        return cancel_refusal(ctx, items, call)

    monkeypatch.setattr(pipeline, "_cancel_refusal", revoke_at_dispatch_check)
    observed_tool = replace(tool, definition=replace(tool.definition, name=name), run=observe_read)
    frame = _response("", ToolCall("pending-read", name, {"path": "private.txt"}))
    limits = Limits(steps=2, web_requests=1)

    async def run() -> None:
        session = open_session(
            tmp_path,
            ScriptedAdapter([frame]),
            thread_id="channel-root",
            tools=(observed_tool,),
            options=SessionOptions(budget=limits),
        )
        try:
            job = await HostJobs(session).run(accepted["job_id"])
            assert job.turn_id is not None
            assert session.turns()[0].status == "failed"
            assert checks == (2 if web else 1)
            assert actual_returns == []
            assert not any(item.kind == "tool_dispatch" for item in session.items())
            tracker = BudgetTracker(
                store=session.store, thread_id="channel-root", turn_id=job.turn_id, root_limits=limits, unit_costs=None,
            )
            assert tracker.refresh().used.web_requests == 0
        finally:
            await session.aclose()
            channels.close()

    asyncio.run(run())
