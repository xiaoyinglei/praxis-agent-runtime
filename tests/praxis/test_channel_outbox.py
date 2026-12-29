"""Durable notification projection and provider delivery through the host surface."""

from __future__ import annotations

import asyncio
import json
import os
import selectors
import signal
import sqlite3
import subprocess
import sys
import threading
import time
from collections import deque
from contextlib import contextmanager, suppress
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
import pytest

from praxis.adapters.channels.providers import ProviderClient
from praxis.interfaces.sdk import (
    ChannelForbiddenError,
    ChannelRegistration,
    ModelResponse,
    PermissionPolicy,
    PermissionUpdate,
    ScriptedAdapter,
    ToolCall,
    ToolRule,
    Usage,
    WorkspaceAccess,
    open_channels,
    open_session,
)
from praxis.protocol.channels import DeliveryOutcome
from praxis.protocol.json import canonical_json
from tests.praxis.test_channel_ingress import _GITHUB_SECRET, _github

_THREAD = "source-thread"
_SECRET_TEXT = "local transcript must not leave this workspace"
_DESTINATION = "github:team/app:9"


def _setup(workspace: Path, *, source: str = "github", notify: bool = True, outbound_principal: str = "10") -> None:
    provider = (
        {"repository": "team/app", "webhook_secret_env": "TEST_OUTBOX_SIGNER",
         "outbound_token_env": "TEST_OUTBOX_TOKEN", "outbound_principal": outbound_principal}
        if source == "github" else
        {"chats": ["chat1"], "app_id": "app1", "app_secret_env": "TEST_OUTBOX_TOKEN",
         "encrypt_key_env": "TEST_FEISHU_KEY", "verification_token_env": "TEST_FEISHU_TOKEN"}
    )
    config = ChannelRegistration.model_validate({
        "source": {"source_id": source, "kind": source, **provider},
        "routes": [{"destination": _DESTINATION if source == "github" else "feishu:chat1:root1",
                    "thread_id": _THREAD,
                    "grants": [{"principal": "10", "operations": ["input", "notify"] if notify else ["input"]}]}],
        "ceiling": {},
    })
    channels = open_channels(workspace)
    try:
        channels.register(config)
    finally:
        channels.close()


def _frame(content: str, *calls: ToolCall) -> ModelResponse:
    return ModelResponse(content=content, tool_calls=calls, usage=Usage(0, 0),
                         finish_reason="tool_calls" if calls else "stop")


def _commit_turn(workspace: Path, *, notice: bool = False) -> list[Any]:
    frames = [_frame(_SECRET_TEXT)]
    policy = PermissionPolicy()
    if notice:
        policy = PermissionPolicy(tools=(ToolRule(pattern="write", decision="ask"),))
        frames.insert(0, _frame("", ToolCall("send-nothing", "write", {"path": "x.txt", "content": "ignored"})))

    async def run() -> list[Any]:
        session = open_session(
            workspace, ScriptedAdapter(frames), thread_id=_THREAD, policy=policy,
            access=WorkspaceAccess(persist_grants=not notice),
        )
        try:
            result = await session.submit(_SECRET_TEXT)
            if notice:
                assert result.status == "paused"
                result = await session.resume(
                    result.turn_id, approval={"send-nothing": "deny"},
                    permission_updates=[PermissionUpdate(
                        rule=ToolRule(pattern="read", decision="allow"), destination="always",
                    )],
                )
                assert result.notices and result.notices[0].event_id
                stored = [item.payload["event_id"] for item in session.items() if item.kind == "permission_notice"]
                assert stored == [result.notices[0].event_id]
            assert result.status == "completed"
            return session.items()
        finally:
            await session.aclose()

    return asyncio.run(run())


class _Remote:
    def __init__(self) -> None:
        self.requests: list[tuple[str, str]] = []
        self.accepted: list[dict[str, Any]] = []
        self.effects: deque[str] = deque()
        self.actor = 10
        self.hold = threading.Event()
        self.delivered = threading.Event()
        self.token_requested = threading.Event()
        self.allow_token = threading.Event()
        self.allow_token.set()
        self.preflight_requested = threading.Event()
        self.allow_preflight = threading.Event()
        self.allow_preflight.set()

    def post_count(self) -> int:
        return sum(method == "POST" and ("/comments" in path or "/reply" in path) for method, path in self.requests)


@contextmanager
def _remote_server():
    remote = _Remote()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args: Any) -> None:
            pass

        def _reply(self, value: Any, status: int = 200, headers: dict[str, str] | None = None) -> None:
            raw = json.dumps(value).encode()
            with suppress(BrokenPipeError, ConnectionResetError):
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                for name, data in (headers or {}).items():
                    self.send_header(name, data)
                self.end_headers()
                self.wfile.write(raw)

        def do_GET(self) -> None:
            remote.requests.append(("GET", self.path))
            if self.path == "/user":
                remote.preflight_requested.set()
                remote.allow_preflight.wait(8)
            self._reply({"id": remote.actor} if self.path == "/user" else remote.accepted)

        def do_POST(self) -> None:
            remote.requests.append(("POST", self.path))
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if "/tenant_access_token/" in self.path:
                remote.token_requested.set()
                remote.allow_token.wait(8)
                self._reply({"code": 0, "tenant_access_token": "synthetic-tenant-token"})
                return
            mode = remote.effects.popleft() if remote.effects else "ack"
            if mode == "rate":
                self._reply({}, 429, {"Retry-After": "5"})
                return
            if mode == "redirect":
                self._reply({}, 307, {"Location": "/attacker"})
                return
            answer = {"id": len(remote.accepted) + 700, "body": data.get("body"), "user": {"id": remote.actor}}
            if "/reply" in self.path:
                message_id = "\ud800" if mode == "malformed_ack" else "msg700"
                answer = {"code": 0, "data": {"message_id": message_id}, "request": data}
            remote.accepted.append(answer)
            remote.delivered.set()
            if mode == "disconnect":
                self.close_connection = True
                return
            if mode == "hold":
                remote.hold.wait(8)
            self._reply(answer)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield remote, server.server_port
        finally:
            remote.hold.set()
            remote.allow_token.set()
            remote.allow_preflight.set()
            server.shutdown()
            thread.join(timeout=6)


def _loopback_provider(port: int) -> ProviderClient:
    async def call(request: httpx.Request) -> httpx.Response:
        assert request.url.host in ("api.github.com", "open.feishu.cn")
        local = request.url.copy_with(host="127.0.0.1", scheme="http", port=port)
        async with httpx.AsyncClient(trust_env=False, follow_redirects=False) as client:
            result = await client.request(request.method, local, headers=request.headers, content=await request.aread())
        return httpx.Response(result.status_code, headers=result.headers, content=result.content)

    return ProviderClient(transport=httpx.MockTransport(call))


def _now(channels, now: float) -> None:
    channels.outbox._clock = lambda: now


@pytest.fixture(autouse=True)
def _credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_OUTBOX_TOKEN", "synthetic-bearer-secret")
    monkeypatch.setenv("TEST_OUTBOX_SIGNER", _GITHUB_SECRET)


def _outbox_cli(workspace: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(Path(sys.executable).with_name("praxis")), "channels", "outbox",
         *args, "--workspace", str(workspace)],
        capture_output=True, text=True, timeout=12,
    )


def test_outbox_can_be_inspected_without_a_provider(tmp_path: Path) -> None:
    result = _outbox_cli(tmp_path, "list")
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == []


_KILL_PROJECTOR = """\
import os
import signal
import sys
from pathlib import Path

from praxis.core import channel_outbox as core
from praxis.interfaces.sdk import open_channels

workspace, boundary = sys.argv[1:]
if boundary == "before_commit":
    insert = core.insert_outbox_tx
    def crash(*args, **kwargs):
        insert(*args, **kwargs)
        os.kill(os.getpid(), signal.SIGKILL)
    core.insert_outbox_tx = crash
else:
    page = core.ChannelOutbox._project_page
    def crash(self, *args, **kwargs):
        page(self, *args, **kwargs)
        os.kill(os.getpid(), signal.SIGKILL)
    core.ChannelOutbox._project_page = crash
open_channels(Path(workspace)).outbox.project()
"""


@pytest.mark.parametrize("boundary", ["before_commit", "after_commit"])
def test_cursor_and_notifications_survive_sigkill_together(tmp_path: Path, boundary: str) -> None:
    _setup(tmp_path)
    items = _commit_turn(tmp_path, notice=True)
    relevant = [i for i in items if i.kind == "permission_notice" or (
        i.kind == "turn_status" and i.payload.get("to") in ("paused", "completed")
    )]
    assert [item.kind for item in relevant] == ["turn_status", "permission_notice", "turn_status"]
    channels = open_channels(tmp_path)
    try:
        assert channels.outbox.list() == []
        crashed = subprocess.run(
            [sys.executable, "-c", _KILL_PROJECTOR, str(tmp_path), boundary],
            capture_output=True, text=True, timeout=10,
        )
        assert crashed.returncode == -signal.SIGKILL, crashed.stderr
        assert len(channels.outbox.list()) == (3 if boundary == "after_commit" else 0)
        channels.outbox.recover()
        assert channels.outbox.project() == (0 if boundary == "after_commit" else 3)
        expected = {
            sha256(canonical_json([item.item_id, _DESTINATION, item.kind]).encode()).hexdigest() for item in relevant
        }
        rows = channels.outbox.list()
        assert {row["operation_id"] for row in rows} == expected
        assert {row["source_item_id"] for row in rows} == {item.item_id for item in relevant}
        assert channels.outbox.project() == 0
        assert _SECRET_TEXT not in _outbox_cli(tmp_path, "list").stdout
    finally:
        channels.close()


_HOST_WITH_LOOPBACK = """\
import sys
from pathlib import Path

from praxis.interfaces import host
from praxis.interfaces.sdk import open_channels
from tests.praxis.test_channel_outbox import _loopback_provider

port = int(sys.argv[1])
sys.argv.pop(1)
host.open_channels = lambda workspace, **kwargs: open_channels(
    workspace, **kwargs, outbox_provider=_loopback_provider(port))
raise SystemExit(host.main())
"""


@contextmanager
def _host(workspace: Path, port: int):
    script = workspace / "stub-model.json"
    script.write_text('[{"content":"unused"}]', encoding="utf-8")
    rd, wr = os.pipe()
    try:
        process = subprocess.Popen(
            [sys.executable, "-c", _HOST_WITH_LOOPBACK, str(port),
             "--workspace", str(workspace), "--db-path", str(workspace / ".praxis" / "praxis.sqlite"),
             "--ready-fd", str(wr), "--generation", uuid4().hex, "--scripted", str(script)],
            pass_fds=(wr,), start_new_session=True, stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
    finally:
        os.close(wr)
    try:
        with selectors.DefaultSelector() as selector:
            selector.register(rd, selectors.EVENT_READ)
            assert selector.select(timeout=12), "detached host did not report readiness"
            assert json.loads(os.read(rd, 4096))["outcome"] == "ready"
        yield process
    finally:
        os.close(rd)
        if process.poll() is None:
            process.terminate()
        process.communicate(timeout=12)


def _wait(predicate, timeout: float = 10) -> None:
    until = time.monotonic() + timeout
    while time.monotonic() < until:
        if predicate():
            return
        time.sleep(0.025)
    pytest.fail("timed out waiting for channel outbox fact")


def test_detached_host_recovers_remote_effect_after_real_sigkill(tmp_path: Path) -> None:
    _setup(tmp_path)
    _commit_turn(tmp_path)
    channels = open_channels(tmp_path)
    try:
        with _remote_server() as (remote, port):
            remote.effects.append("hold")
            with _host(tmp_path, port) as process:
                assert remote.delivered.wait(8)
                assert channels.outbox.list()[0]["state"] == "sending"
                status_path = tmp_path / ".praxis" / "praxis.sqlite.host.json"
                heartbeat = json.loads(status_path.read_text())["heartbeat_at"]
                _wait(lambda: json.loads(status_path.read_text())["heartbeat_at"] > heartbeat, timeout=4)
                process.kill()
                assert process.wait(timeout=6) == -signal.SIGKILL
            remote.hold.set()
            assert channels.outbox.list()[0]["state"] == "sending"
            with _host(tmp_path, port):
                _wait(lambda: channels.outbox.list()[0]["state"] == "sent")
                assert channels.outbox.list()[0]["remote_id"] == "700"
            requests = list(remote.requests)
            with _host(tmp_path, port):
                _wait(lambda: channels.outbox.list()[0]["state"] == "sent")
            assert remote.requests == requests
            assert remote.post_count() == len(remote.accepted) == 1
            assert _SECRET_TEXT not in remote.accepted[0]["body"]
            assert "synthetic-bearer-secret" not in (
                tmp_path / ".praxis" / "praxis.sqlite.host.log"
            ).read_text()
    finally:
        channels.close()


def test_two_senders_share_one_claim_and_exact_echo_identity(tmp_path: Path) -> None:
    _setup(tmp_path)
    _commit_turn(tmp_path)
    with _remote_server() as (remote, port):
        a = open_channels(tmp_path, outbox_provider=_loopback_provider(port))
        b = open_channels(tmp_path, outbox_provider=_loopback_provider(port))
        try:
            assert a.outbox.project() == 1

            async def run() -> None:
                assert sorted(await asyncio.gather(a.outbox.deliver_one(), b.outbox.deliver_one())) == [False, True]

            asyncio.run(run())
            assert remote.post_count() == len(remote.accepted) == 1
            actor = a.receive_source("github")

            def receive(**kwargs):
                raw, headers = _github(**kwargs)
                return a.receive(actor, headers, raw, deadline=time.monotonic() + 4)

            body = remote.accepted[0]["body"]
            assert receive(principal=10, text=body) == {"status": "ignored_echo"}
            with pytest.raises(ChannelForbiddenError):
                receive(principal=11, text=body)
            accepted = receive(principal=10, text=body + "\nordinary human input", delivery="human", item_id=702)
            assert accepted["status"] == "accepted" and accepted["job_id"] is not None
            assert a.outbox.list()[0]["state"] == "sent"
        finally:
            a.close()
            b.close()


def test_rate_limited_definite_non_delivery_honors_retry_after(tmp_path: Path) -> None:
    _setup(tmp_path)
    _commit_turn(tmp_path)
    with _remote_server() as (remote, port):
        remote.effects.append("rate")
        channels = open_channels(tmp_path, outbox_provider=_loopback_provider(port))
        try:
            _now(channels, 100)
            assert channels.outbox.project() == 1
            assert asyncio.run(channels.outbox.deliver_one())
            row = channels.outbox.list()[0]
            assert (row["state"], row["due_at"], row["reason"]) == ("queued", 105, "rate_limited")
            assert remote.post_count() == 1 and not remote.accepted
            _now(channels, 104)
            assert not asyncio.run(channels.outbox.deliver_one())
            _now(channels, 105)
            assert asyncio.run(channels.outbox.deliver_one())
            assert remote.post_count() == 2 and len(remote.accepted) == 1
            assert channels.outbox.list()[0]["state"] == "sent"
        finally:
            channels.close()


@pytest.mark.parametrize(("source", "mode"), [("github", "redirect"), ("feishu", "malformed_ack")])
def test_redirect_or_unreadable_success_cannot_prove_non_delivery(tmp_path: Path, source: str, mode: str) -> None:
    _setup(tmp_path, source=source)
    _commit_turn(tmp_path)
    with _remote_server() as (remote, port):
        remote.effects.append(mode)
        channels = open_channels(tmp_path, outbox_provider=_loopback_provider(port))
        try:
            _now(channels, 100)
            assert channels.outbox.project() == 1
            assert asyncio.run(channels.outbox.deliver_one())
            assert channels.outbox.list()[0]["state"] == "uncertain"
            assert remote.post_count() == 1
            assert not any(path == "/attacker" for _, path in remote.requests)
            _now(channels, 110)
            assert asyncio.run(channels.outbox.reconcile_one())
            assert not asyncio.run(channels.outbox.deliver_one())
            assert channels.outbox.list()[0]["state"] == "uncertain"
            assert remote.post_count() == 1
        finally:
            channels.close()


def test_new_notify_grant_cannot_backfill_pregrant_turns(tmp_path: Path) -> None:
    _setup(tmp_path, notify=False)
    _commit_turn(tmp_path)
    _setup(tmp_path)
    channels = open_channels(tmp_path)
    try:
        channels.outbox.recover()
        assert channels.outbox.project() == 0 and not channels.outbox.list()
        items = _commit_turn(tmp_path)
        assert channels.outbox.project() == 1
        assert channels.outbox.list()[0]["source_item_id"] == items[-1].item_id
    finally:
        channels.close()


@pytest.mark.parametrize("source", ["github", "feishu"])
def test_lost_ack_never_becomes_a_retry_without_remote_proof(tmp_path: Path, source: str) -> None:
    _setup(tmp_path, source=source)
    _commit_turn(tmp_path)
    with _remote_server() as (remote, port):
        remote.effects.append("disconnect")
        channels = open_channels(tmp_path, outbox_provider=_loopback_provider(port))
        try:
            _now(channels, 100)
            assert channels.outbox.project() == 1
            assert asyncio.run(channels.outbox.deliver_one())
            row = channels.outbox.list()[0]
            assert row["state"] == "uncertain" and remote.post_count() == 1
            if source == "github":
                # The same marker under the wrong author is insufficient proof.
                remote.accepted[0]["user"] = {"id": 11}
            for instant in (110, 130, 150, 170, 190):
                _now(channels, instant)
                channels.outbox.recover()
                asyncio.run(channels.outbox.reconcile_one())
                assert not asyncio.run(channels.outbox.deliver_one())
            row = channels.outbox.list()[0]
            assert row["state"] == "uncertain" and row["due_at"] is None and remote.post_count() == 1
            assert row["reconcile_attempts"] == (3 if source == "github" else 1)
            if source == "feishu":
                assert not any(method == "GET" for method, _ in remote.requests)
            operation_id = row["operation_id"]
            assert isinstance(operation_id, str)
            result = _outbox_cli(tmp_path, "confirm", operation_id, "sent", "--remote-id", "operator-checked-700")
            assert result.returncode == 0, result.stderr
            assert channels.outbox.list()[0]["remote_id"] == "operator-checked-700"
        finally:
            channels.close()


def test_graceful_stop_before_effect_keeps_operation_dispatchable(tmp_path: Path) -> None:
    _setup(tmp_path)
    _commit_turn(tmp_path)
    channels = open_channels(tmp_path)
    try:
        with _remote_server() as (remote, port):
            remote.allow_preflight.clear()
            with _host(tmp_path, port) as stopped:
                assert remote.preflight_requested.wait(8)
                pending = channels.outbox.list()[0]
                assert pending["state"] == "queued" and pending["send_attempts"] == 1
            assert stopped.returncode == 0
            pending = channels.outbox.list()[0]
            assert pending["state"] == "queued" and pending["send_attempts"] == 0
            assert remote.post_count() == 0
            remote.allow_preflight.set()
            with _host(tmp_path, port):
                _wait(lambda: channels.outbox.list()[0]["state"] == "sent")
            assert remote.post_count() == 1
    finally:
        channels.close()


def test_revoke_after_preflight_blocks_send_and_keeps_prior_uncertainty(tmp_path: Path) -> None:
    _setup(tmp_path, source="feishu")
    _commit_turn(tmp_path)
    with _remote_server() as (remote, port):
        remote.allow_token.clear()
        a = open_channels(tmp_path, outbox_provider=_loopback_provider(port))
        b = open_channels(tmp_path, outbox_provider=_loopback_provider(port))
        try:
            assert a.outbox.project() == 1

            async def run() -> None:
                sender = asyncio.create_task(a.outbox.deliver_one())
                assert await asyncio.to_thread(remote.token_requested.wait, 5)
                b.revoke("feishu")
                remote.allow_token.set()
                assert await sender

            asyncio.run(run())
            assert a.outbox.list()[0]["state"] == "revoked"
            assert remote.post_count() == 0
            _setup(tmp_path)
            _commit_turn(tmp_path)
            _now(a, 100)
            assert a.outbox.project() == 1
            remote.effects.append("disconnect")
            assert asyncio.run(a.outbox.deliver_one())
            assert a.outbox.list()[0]["state"] == "revoked"
            assert len(a.outbox.list(state="uncertain")) == 1
            b.revoke("github")
            requests = list(remote.requests)
            _now(a, 110)
            a.outbox.recover()
            assert not asyncio.run(a.outbox.reconcile_one())
            uncertain = a.outbox.list(state="uncertain")[0]
            assert (uncertain["reason"], uncertain["due_at"]) == ("authorization_revoked", None)
            assert remote.requests == requests
        finally:
            a.close()
            b.close()


@pytest.mark.parametrize("mode", ["wrong_actor", "invalid_bearer"])
def test_wrong_actor_or_invalid_bearer_has_no_remote_effect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str,
) -> None:
    _setup(tmp_path)
    _commit_turn(tmp_path)
    with _remote_server() as (remote, port):
        channels = open_channels(tmp_path, outbox_provider=_loopback_provider(port))
        try:
            if mode == "wrong_actor":
                remote.actor = 11
            else:
                monkeypatch.setenv("TEST_OUTBOX_TOKEN", "unprintable-credential-\u2603")
            assert channels.outbox.project() == 1
            assert asyncio.run(channels.outbox.deliver_one())
            row = channels.outbox.list()[0]
            assert row["state"] == "failed" and remote.post_count() == 0
            assert row["reason"] == ("outbound_identity_mismatch" if mode == "wrong_actor" else "credential_rejected")
            assert len(remote.requests) == int(mode == "wrong_actor")
            remote.actor = 10
            monkeypatch.setenv("TEST_OUTBOX_TOKEN", "synthetic-bearer-secret")
            _commit_turn(tmp_path)
            assert channels.outbox.project() == 1
            assert asyncio.run(channels.outbox.deliver_one())
            assert len(channels.outbox.list(state="sent")) == remote.post_count() == 1
            assert "unprintable-credential" not in _outbox_cli(tmp_path, "list").stdout
        finally:
            channels.close()


def test_owner_continues_after_busy_writer_and_provider_transport_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    _setup(tmp_path)
    _commit_turn(tmp_path)
    _commit_turn(tmp_path)

    class Provider:
        sends = 0
        lookups = 0

        async def send(self, *_args, authorize) -> DeliveryOutcome:
            await authorize()
            self.sends += 1
            if self.sends == 1:
                raise OSError("secret-body-not-for-logs")
            return DeliveryOutcome("sent", remote_id="healthy")

        async def reconcile(self, *_args, authorize) -> DeliveryOutcome:
            await authorize()
            self.lookups += 1
            raise OSError("secret-body-not-for-logs")

    provider = Provider()
    channels = open_channels(tmp_path, outbox_provider=provider)
    real_project = channels.outbox.project
    attempts = 0

    def project() -> int:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            busy = sqlite3.OperationalError("secret-body-not-for-logs")
            busy.sqlite_errorcode = sqlite3.SQLITE_BUSY
            raise busy
        return real_project()

    monkeypatch.setattr(channels.outbox, "project", project)
    now = 100

    def clock() -> float:
        nonlocal now
        now += 0.1
        return now

    monkeypatch.setattr(channels.outbox, "_clock", clock)

    async def run() -> None:
        stop = asyncio.Event()
        task = asyncio.create_task(channels.outbox.serve(stop.is_set))
        try:
            async with asyncio.timeout(5):
                while len(channels.outbox.list(state="sent")) != 1:
                    await asyncio.sleep(0.025)
            assert attempts >= 3 and provider.sends == 2
            unknown = channels.outbox.list(state="uncertain")
            assert len(unknown) == 1 and unknown[0]["reason"] == "transport_outcome_unknown"
            nonlocal now
            now = 140
            async with asyncio.timeout(5):
                while provider.lookups == 0:
                    await asyncio.sleep(0.025)
            assert len(channels.outbox.list(state="uncertain")) == 1
        finally:
            stop.set()
            await task

    try:
        asyncio.run(run())
        assert "secret-body-not-for-logs" not in caplog.text
        assert "writer unavailable (OperationalError)" in caplog.text
    finally:
        channels.close()
