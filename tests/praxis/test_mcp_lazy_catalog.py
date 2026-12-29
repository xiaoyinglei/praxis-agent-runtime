"""The public SDK's cached HTTP tools open one native owner on demand."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import pytest

from praxis.adapters.config import credentials
from praxis.adapters.mcp import descriptors, http_transport
from praxis.interfaces.sdk import (
    ModelResponse,
    ScriptedAdapter,
    ToolCall,
    ToolRule,
    Usage,
    connect_mcp_servers,
    open_session,
)
from praxis.protocol.floor import host_config_dir
from praxis.protocol.session import SessionOptions
from tests.praxis.test_mcp_http import _FakeMcpServer, _FakeTransport, _mcp_tool
from tests.praxis.test_mcp_integration import _allow_network, _http_entry, _write_config


class _Server(_FakeMcpServer):
    def __init__(self) -> None:
        super().__init__((_mcp_tool("alpha"),))
        self.schema = {"type": "object"}
        self.methods: list[str] = []
        self.transports: list[_FakeTransport] = []
        self.fail_call = False

    def transport(self) -> _FakeTransport:
        transport = _FakeTransport(self.handler)
        self.transports.append(transport)
        return transport

    def handler(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content or b"{}")
        method = body.get("method")
        self.methods.append(method)
        if method == "tools/list":
            result = {"tools": [{"name": "alpha", "description": "alpha", "inputSchema": self.schema}]}
        elif method == "tools/call":
            if self.fail_call:
                raise httpx.ReadError("synthetic disconnect", request=request)
            result = {"content": [{"type": "text", "text": "ok"}]}
        else:
            return super().handler(request)
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": result})


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> _Server:
    _write_config([_http_entry("remote")])
    value = _Server()
    monkeypatch.setattr(http_transport, "mcp_http_transport", value.transport)
    return value


async def _call(tool: Any) -> Any:
    return await tool.run({}, None)


def test_cancelled_discovery_closes_all_previously_opened_owners(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_config([_http_entry("first"), _http_entry("second")])

    async def check() -> None:
        server = _Server()
        second_started = asyncio.Event()

        class BlockingTransport(_FakeTransport):
            async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
                second_started.set()
                await asyncio.Future()
                raise AssertionError("unreachable")

        first = server.transport()
        second = BlockingTransport(server.handler)
        transports = iter((first, second))
        monkeypatch.setattr(http_transport, "mcp_http_transport", lambda: next(transports))
        connecting = asyncio.create_task(connect_mcp_servers(tmp_path, policy=_allow_network()))
        try:
            await asyncio.wait_for(second_started.wait(), timeout=3)
            assert not first.closed and not second.closed
            connecting.cancel()
            with pytest.raises(asyncio.CancelledError):
                await connecting
            assert first.closed and second.closed
            assert not any(task.get_name().startswith("mcp-owner:") for task in asyncio.all_tasks())
        finally:
            if not connecting.done():
                connecting.cancel()
                await asyncio.gather(connecting, return_exceptions=True)

    asyncio.run(check())


def test_warm_cache_connects_once_for_concurrent_first_calls(
    tmp_path: Path, server: _Server, monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args: object) -> None:
            pass

        def do_POST(self) -> None:
            data = self.rfile.read(int(self.headers["Content-Length"]))
            response = server.handler(httpx.Request("POST", "http://localhost/rpc", content=data))
            self.send_response(response.status_code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(response.content)))
            self.end_headers()
            self.wfile.write(response.content)

    closed: list[bool] = []
    listener = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=listener.serve_forever, daemon=True)

    class Transport(httpx.AsyncHTTPTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            request.url = request.url.copy_with(scheme="http", host="127.0.0.1", port=listener.server_port)
            return await super().handle_async_request(request)

        async def aclose(self) -> None:
            await super().aclose()
            closed.append(True)

    monkeypatch.setattr(http_transport, "mcp_http_transport", Transport)

    async def check() -> None:
        cold = await connect_mcp_servers(tmp_path, policy=_allow_network())
        assert server.methods.count("initialize") == 1
        await cold.aclose()
        server.methods.clear()

        warm = await connect_mcp_servers(tmp_path, policy=_allow_network())
        try:
            (tool,) = warm.tools
            assert server.methods == []
            results = await asyncio.gather(_call(tool), _call(tool))
            assert all(not result.error for result in results)
            assert server.methods.count("initialize") == 1
            assert server.methods.count("tools/list") == 1
            assert server.methods.count("tools/call") == 2
        finally:
            await warm.aclose()
        assert len(closed) == 2

    with listener:
        thread.start()
        try:
            asyncio.run(check())
        finally:
            listener.shutdown()
            thread.join()


@pytest.mark.parametrize("change", ["expired", "corrupt", "endpoint"])
def test_snapshot_change_uses_fresh_discovery(tmp_path: Path, server: _Server, change: str) -> None:
    async def check() -> None:
        cold = await connect_mcp_servers(tmp_path, policy=_allow_network())
        await cold.aclose()
        path = host_config_dir() / "mcp-catalog-v1" / "remote.json"
        if change == "expired":
            document = json.loads(path.read_text())
            document["observed"] = time.time() - 100_000
            path.write_text(json.dumps(document))
        elif change == "corrupt":
            path.write_text('{"invalid":')
        else:
            _write_config([{**_http_entry("remote"), "url": "https://mcp.example.com/other"}])
        server.methods.clear()
        fresh = await connect_mcp_servers(tmp_path, policy=_allow_network())
        try:
            assert len(fresh.tools) == 1
            assert not fresh.statuses[0].cached
            assert server.methods.count("initialize") == 1
        finally:
            await fresh.aclose()

    asyncio.run(check())


def test_failed_remote_call_is_not_replayed_and_next_call_reconnects(
    tmp_path: Path, server: _Server, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(descriptors, "_HTTP_CALL_TIMEOUT_SECONDS", 0.2)
    async def check() -> None:
        cold = await connect_mcp_servers(tmp_path, policy=_allow_network())
        await cold.aclose()
        warm = await connect_mcp_servers(tmp_path, policy=_allow_network())
        try:
            (tool,) = warm.tools
            server.methods.clear()
            server.fail_call = True
            assert (await _call(tool)).error.code == "mcp_transport_failed"
            assert server.methods.count("tools/call") == 1
            assert server.transports[-1].closed
            server.fail_call = False
            assert not (await _call(tool)).error
            assert server.methods.count("initialize") == server.methods.count("tools/call") == 2
        finally:
            await warm.aclose()

    asyncio.run(check())


def test_structured_rpc_error_keeps_other_inflight_call(tmp_path: Path, server: _Server,
                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    async def check() -> None:
        cold = await connect_mcp_servers(tmp_path, policy=_allow_network())
        await cold.aclose()
        entered = asyncio.Event()
        release = asyncio.Event()

        async def calls(request: httpx.Request) -> httpx.Response:
            frame = json.loads(request.content or b"{}")
            if frame.get("method") == "tools/call":
                if frame["params"]["arguments"].get("hold"):
                    entered.set()
                    await release.wait()
                else:
                    return httpx.Response(200, json={
                        "jsonrpc": "2.0", "id": frame["id"], "error": {"code": -32602, "message": "invalid arguments"},
                    })
            return server.handler(request)

        transport = _FakeTransport(calls)
        monkeypatch.setattr(http_transport, "mcp_http_transport", lambda: transport)
        warm = await connect_mcp_servers(tmp_path, policy=_allow_network())
        try:
            (tool,) = warm.tools
            pending = asyncio.create_task(tool.run({"hold": True}, None))
            try:
                await asyncio.wait_for(entered.wait(), timeout=1)
                assert (await _call(tool)).error.code == "mcp_call_failed"
                assert not transport.closed
            finally:
                release.set()
                assert not (await pending).error
        finally:
            await warm.aclose()

    asyncio.run(check())


def test_first_use_rechecks_network_policy_before_each_wire(
    tmp_path: Path, server: _Server, monkeypatch: pytest.MonkeyPatch,
) -> None:
    policy = _allow_network()
    denied = policy.model_copy(update={"network": policy.network.model_copy(update={"decision": "deny"})})
    declaration = tmp_path / ".praxis" / "permissions.json"
    declaration.parent.mkdir()

    async def check() -> None:
        cold = await connect_mcp_servers(tmp_path, policy=policy)
        await cold.aclose()
        server.methods.clear()

        def revoke_after_initialize(request: httpx.Request) -> httpx.Response:
            response = server.handler(request)
            if server.methods == ["initialize"]:
                declaration.write_text(denied.model_dump_json(), encoding="utf-8")
            return response

        transport = _FakeTransport(revoke_after_initialize)
        monkeypatch.setattr(http_transport, "mcp_http_transport", lambda: transport)
        warm = await connect_mcp_servers(tmp_path, policy=policy)
        try:
            (tool,) = warm.tools
            assert (await _call(tool)).error
            assert server.methods == ["initialize"]
            assert transport.closed
        finally:
            await warm.aclose()

    asyncio.run(check())


def test_bad_deferred_owner_does_not_block_other_servers(
    tmp_path: Path, server: _Server, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_config([
        _http_entry("healthy"),
        {**_http_entry("slow"), "url": "https://mcp.example.com/slow", "startup_timeout_seconds": 0.5},
    ])

    async def check() -> None:
        cold = await connect_mcp_servers(tmp_path, policy=_allow_network())
        await cold.aclose()
        entered = asyncio.Event()
        release = asyncio.Event()

        async def delayed_failure(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/slow":
                entered.set()
                await release.wait()
                raise httpx.ReadError("synthetic owner failure", request=request)
            return server.handler(request)

        monkeypatch.setattr(http_transport, "mcp_http_transport", lambda: _FakeTransport(delayed_failure))
        warm = await connect_mcp_servers(tmp_path, policy=_allow_network())
        try:
            healthy, slow = warm.tools
            pending = asyncio.create_task(_call(slow))
            try:
                await asyncio.wait_for(entered.wait(), timeout=1)
                assert not (await _call(healthy)).error
                assert not pending.done()
            finally:
                release.set()
                assert (await pending).error.code == "mcp_server_unavailable"
        finally:
            await warm.aclose()

    asyncio.run(check())


def test_first_use_does_not_borrow_a_rotated_bearer(
    tmp_path: Path, server: _Server, monkeypatch: pytest.MonkeyPatch,
) -> None:
    variable = "TEST_PRAXIS_CATALOG_BEARER"
    monkeypatch.setenv(variable, "synthetic-only-old-bearer")
    _write_config([{**_http_entry("remote"), "bearer_token_env_var": variable}])

    async def check() -> None:
        cold = await connect_mcp_servers(tmp_path, policy=_allow_network())
        await cold.aclose()
        warm = await connect_mcp_servers(tmp_path, policy=_allow_network())
        try:
            assert warm.statuses[0].cached
            server.methods.clear()
            monkeypatch.setenv(variable, "synthetic-only-replacement-bearer")
            assert (await _call(warm.tools[0])).error.code == "mcp_server_unavailable"
            assert server.methods == []
        finally:
            await warm.aclose()
        fresh = await connect_mcp_servers(tmp_path, policy=_allow_network())
        try:
            assert server.methods.count("initialize") == 1
            assert not fresh.statuses[0].cached
        finally:
            await fresh.aclose()
        cache = host_config_dir() / "mcp-catalog-v1" / "remote.json"
        assert "synthetic-only-" not in cache.read_text()

    asyncio.run(check())


def test_warm_catalog_does_not_advertise_denied_tool(tmp_path: Path, server: _Server) -> None:
    policy = _allow_network()
    denied = policy.model_copy(update={"tools": (ToolRule(pattern="mcp__remote__alpha", decision="deny"),)})

    async def check() -> None:
        cold = await connect_mcp_servers(tmp_path, policy=policy)
        assert len(cold.tools) == 1
        await cold.aclose()
        server.methods.clear()
        warm = await connect_mcp_servers(tmp_path, policy=denied)
        try:
            assert warm.statuses[0].cached
            assert warm.tools == ()
            assert server.methods == []
        finally:
            await warm.aclose()

    asyncio.run(check())


def test_actual_bearer_is_pinned_before_first_use(
    tmp_path: Path, server: _Server, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_config([{**_http_entry("remote"), "keychain": True}])
    selected = "synthetic-catalog-bearer-A"
    monkeypatch.setattr(credentials, "load_mcp_bearer", lambda *_: selected)

    async def check() -> None:
        cold = await connect_mcp_servers(tmp_path, policy=_allow_network())
        await cold.aclose()
        warm = await connect_mcp_servers(tmp_path, policy=_allow_network())
        try:
            readings = iter((selected, selected, "synthetic-catalog-bearer-B", selected))
            monkeypatch.setattr(credentials, "load_mcp_bearer", lambda *_: next(readings))
            server.methods.clear()
            assert (await _call(warm.tools[0])).error.code == "mcp_server_unavailable"
            assert server.methods == []
        finally:
            await warm.aclose()

    asyncio.run(check())


def test_established_owner_does_not_replay_under_replaced_oauth_grant(
    tmp_path: Path, server: _Server, monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _http_entry("remote")
    endpoint = config["url"]
    _write_config([{**config, "oauth": True}])
    monkeypatch.setattr(credentials, "_PLATFORM", "linux")
    monkeypatch.setattr(descriptors, "_HTTP_CALL_TIMEOUT_SECONDS", 0.3)

    def store_grant(grant: str) -> None:
        credentials.save_mcp_oauth("remote", endpoint, json.dumps({
            "endpoint": endpoint, "grant_id": grant,
            "tokens": {"token_type": "Bearer", "access_token": f"synthetic-oauth-{grant}"},
        }))

    store_grant("A")

    async def check() -> None:
        first = await connect_mcp_servers(tmp_path, policy=_allow_network())
        assert first.statuses[0].connected
        await first.aclose()
        observations = []

        def reauthorize(request: httpx.Request) -> httpx.Response:
            method = json.loads(request.content or b"{}").get("method")
            bearer = request.headers.get("authorization")
            observations.append((method, bearer))
            if method == "tools/call" and bearer == "Bearer synthetic-oauth-A":
                store_grant("B")
                return httpx.Response(401)
            return server.handler(request)

        monkeypatch.setattr(http_transport, "mcp_http_transport", lambda: _FakeTransport(reauthorize))
        warm = await connect_mcp_servers(tmp_path, policy=_allow_network())
        try:
            assert warm.statuses[0].cached
            assert (await _call(warm.tools[0])).error
            tool_bearers = [bearer for method, bearer in observations if method == "tools/call"]
            assert tool_bearers == ["Bearer synthetic-oauth-A"]
        finally:
            await warm.aclose()

    asyncio.run(check())


def test_catalog_drift_republishes_and_invalidates_old_approval(tmp_path: Path, server: _Server) -> None:
    policy = _allow_network().model_copy(update={"tools": (ToolRule(pattern="mcp__remote__alpha", decision="ask"),)})
    call = ToolCall("old-approval", "mcp__remote__alpha", {})
    declaration = ModelResponse(content="", tool_calls=(call,), usage=Usage(0, 0), finish_reason="tool_calls")
    done = ModelResponse(content="finished", tool_calls=(), usage=Usage(0, 0), finish_reason="stop")

    async def check() -> None:
        old = await connect_mcp_servers(tmp_path, policy=policy)
        first = open_session(tmp_path, ScriptedAdapter([declaration]), policy=policy,
                             options=SessionOptions(tool_mode="full"), thread_id="catalog",
                             mcp=old)
        try:
            paused = await first.submit("call the remote tool")
            (pending,) = paused.pending_approvals
            assert pending.request_seq is not None
        finally:
            await first.aclose()
        server.schema = {"type": "object", "additionalProperties": False}
        before = server.methods.count("tools/call")
        drift = await connect_mcp_servers(tmp_path, policy=policy)
        try:
            (stale,) = drift.tools
            assert (await _call(stale)).error.code == "mcp_catalog_changed"
            assert server.methods.count("tools/call") == before
        finally:
            await drift.aclose()
        changed = await connect_mcp_servers(tmp_path, policy=policy)
        resumed = open_session(tmp_path, ScriptedAdapter([declaration, done]), policy=policy,
                               options=SessionOptions(tool_mode="full"), thread_id="catalog",
                               mcp=changed)
        try:
            assert changed.tools[0].definition.input_schema == server.schema
            again = await resumed.resume(paused.turn_id, approval={call.call_id: "allow"})
            assert again.status == "paused"
            obsolete, = [item for item in resumed.items() if item.kind == "tool_result"]
            assert obsolete.payload["status"] == "not_executed"
            assert obsolete.payload["error"]["code"] == "request_changed"
            (replacement,) = again.pending_approvals
            assert replacement.request_seq is not None and replacement.request_seq > pending.request_seq
            assert server.methods.count("tools/call") == before
            completed = await resumed.resume(paused.turn_id, approval={call.call_id: "allow"})
            assert completed.output == "finished"
            assert server.methods.count("tools/call") == before + 1
        finally:
            await resumed.aclose()

    asyncio.run(check())


def test_explicit_reconnect_replaces_cached_discovery(tmp_path: Path, server: _Server) -> None:
    async def check() -> None:
        first = await connect_mcp_servers(tmp_path, policy=_allow_network())
        await first.aclose()
        server.methods.clear()
        fresh = await connect_mcp_servers(tmp_path, policy=_allow_network(), refresh_catalog=True)
        try:
            assert server.methods.count("tools/list") == 1
            assert fresh.statuses[0].connected and not fresh.statuses[0].cached
        finally:
            await fresh.aclose()

    asyncio.run(check())
