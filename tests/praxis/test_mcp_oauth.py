"""OAuth through explicit MCP login and the regular HTTP connection owner."""

import asyncio
import base64
import hashlib
import json
import socket
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlsplit

import httpx
import pytest
import yaml
from typer.testing import CliRunner

from praxis.adapters.config import credentials
from praxis.adapters.mcp import http_transport, oauth
from praxis.adapters.web import client as web_client
from praxis.interfaces.cli.main import app
from praxis.interfaces.sdk import connect_mcp_servers, load_mcp_configs, login_mcp_oauth
from praxis.protocol.policy import NetworkPolicy, PermissionPolicy

_RESOURCE = "https://mcp.example.com/v1"
_ISSUER = "https://auth.example.com"
_ACCESS = "fake-first-access-token"
_REFRESH = "fake-original-refresh-token"
_NEW_ACCESS = "fake-refreshed-access-token"
_CLIENT_SECRET = "fake-dynamic-client-secret"


def test_host_config_can_enable_oauth(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    path = tmp_path / "mcp.yaml"
    path.write_text(yaml.safe_dump({"servers": [{
        "name": "remote", "transport": "http", "url": "https://mcp.example.com/v1",
        "enabled": True, "allow_all_tools": True, "oauth": True,
        "oauth_allowed_domains": ["auth.example.com"], "oauth_client_id": "praxis-test",
    }]}))
    (config,) = load_mcp_configs(workspace, path)
    assert config.oauth
    assert config.oauth_allowed_domains == ("auth.example.com",)


@pytest.fixture
def host(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    (workspace / ".praxis").mkdir(parents=True)
    private = tmp_path / "host"
    private.mkdir(mode=0o700)
    path = private / "mcp_servers.yaml"
    path.write_text(yaml.safe_dump({"servers": [{
        "name": "remote", "transport": "http", "url": _RESOURCE, "enabled": True,
        "allow_all_tools": True, "oauth": True, "oauth_allowed_domains": ["auth.example.com"],
    }]}))
    policy = PermissionPolicy(network=NetworkPolicy(decision="allow"))
    (workspace / ".praxis" / "permissions.json").write_text(policy.model_dump_json())
    monkeypatch.setenv("PRAXIS_CONFIG_DIR", str(private))
    monkeypatch.setenv("PRAXIS_MCP_CONFIG", str(path))
    monkeypatch.setattr(credentials, "_PLATFORM", "linux")
    return workspace, private


class _OAuthService:
    def __init__(self) -> None:
        self.requests = []
        self.token_forms = []
        self.authorize_query = {}
        self.registration_scope = None
        self.mode = ""
        self.access = _ACCESS
        self.refresh_started = threading.Event()
        self.refresh_release = threading.Event()


@contextmanager
def provider(monkeypatch):
    service = _OAuthService()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def reply(self, status, data=None, headers=()):
            body = b"" if data is None else json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            for key, value in headers:
                self.send_header(key, value)
            self.end_headers()
            if body:
                self.wfile.write(body)

        def resource(self, request):
            if self.headers.get("Authorization") != f"Bearer {service.access}":
                challenge = 'Bearer resource_metadata="https://mcp.example.com/.well-known/oauth-protected-resource/v1"'
                if service.mode == "broad_scope_challenge":
                    challenge += ', scope="read write"'
                self.reply(401, headers=(("WWW-Authenticate", challenge),))
                return
            if request is None:
                self.reply(406 if service.mode == "initialize_only" else 200, {})
                return
            if "id" not in request:
                self.reply(202)
                return
            method = request["method"]
            if method == "initialize":
                payload = (
                    {
                        "protocolVersion": "2025-06-18", "capabilities": {"tools": {}}, "serverInfo": service.access,
                        "client-secret": _CLIENT_SECRET, "refresh-token": _REFRESH,
                    }
                    if service.mode == "bad_initialize" else
                    {
                        "protocolVersion": "2025-06-18",
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "fake", "version": "1"},
                    }
                )
            elif method == "tools/list":
                payload = {"tools": [{
                    "name": "echo", "inputSchema": {"type": "object"}, "annotations": {"readOnlyHint": True},
                }]}
            else:
                self.reply(200, {"jsonrpc": "2.0", "id": request["id"], "error": {
                    "code": -32603, "message": f"{_REFRESH} {_CLIENT_SECRET} " + "x" * 460 + service.access,
                }})
                return
            self.reply(200, {"jsonrpc": "2.0", "id": request["id"], "result": payload})

        def do_GET(self):
            if self.path == "/v1":
                self.resource(None)
            elif self.path.startswith("/.well-known/oauth-protected-resource"):
                issuer = "https://offscope.example.com" if service.mode == "forbidden_issuer" else _ISSUER
                self.reply(200, {"resource": _RESOURCE, "authorization_servers": [issuer]})
            elif self.path.startswith("/.well-known/oauth-authorization-server"):
                if service.mode == "discovery_redirect":
                    self.reply(302, headers=(("Location", "https://offscope.example.com/follow"),))
                    return
                self.reply(200, {
                    "issuer": _ISSUER, "authorization_endpoint": _ISSUER + "/authorize",
                    "token_endpoint": _ISSUER + "/token", "registration_endpoint": _ISSUER + "/register",
                    "code_challenge_methods_supported": ["S256"],
                    **({"resource": _RESOURCE} if service.mode == "issuer_with_resource_extension" else {}),
                })
            else:
                self.reply(404)

        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            if self.path == "/register":
                request = json.loads(body)
                service.registration_scope = request.get("scope")
                self.reply(201, {**request, "client_id": "fake-client", "client_secret": _CLIENT_SECRET})
            elif self.path == "/token":
                form = parse_qs(body.decode())
                service.token_forms.append(form)
                if form.get("grant_type") == ["refresh_token"]:
                    assert form["refresh_token"] == [_REFRESH]
                    service.refresh_started.set()
                    if service.mode == "hold_refresh":
                        assert service.refresh_release.wait(5)
                    if service.mode == "lost_refresh":
                        self.close_connection = True
                        return
                    service.access = _NEW_ACCESS
                    self.reply(200, {"access_token": _NEW_ACCESS, "expires_in": 3600})
                else:
                    assert form["code"] == ["fake-authorization-code"]
                    self.reply(200, {"access_token": _ACCESS, "refresh_token": _REFRESH, "expires_in": 3600})
            elif self.path == "/v1":
                self.resource(json.loads(body))
            else:
                self.reply(404)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        class Loopback(httpx.AsyncBaseTransport):
            def __init__(self) -> None:
                self.inner = httpx.AsyncHTTPTransport()

            async def handle_async_request(self, request):
                assert request.url.host in {"mcp.example.com", "auth.example.com"}
                service.requests.append((request.method, str(request.url), request.headers.get("authorization")))
                local = request.url.copy_with(scheme="http", host="127.0.0.1", port=server.server_port)
                return await self.inner.handle_async_request(httpx.Request(
                    request.method, local, headers=request.headers, content=await request.aread(),
                ))

            async def aclose(self):
                await self.inner.aclose()

        monkeypatch.setattr(oauth, "mcp_http_transport", Loopback)
        monkeypatch.setattr(http_transport, "mcp_http_transport", Loopback)
        try:
            yield service
        finally:
            service.refresh_release.set()
            server.shutdown()
            thread.join(timeout=5)


def _browser(service, target, *, wrong_state=False):
    query = parse_qs(urlsplit(target).query)
    service.authorize_query = query
    callback = query["redirect_uri"][0]
    state = "wrong-state" if wrong_state else query["state"][0]
    params = urlencode({"state": state, "code": "fake-authorization-code"})
    response = httpx.get(f"{callback}?{params}", trust_env=False)
    assert response.status_code == (400 if wrong_state else 200)
    return True


def _callback_closed(service):
    address = urlsplit(service.authorize_query["redirect_uri"][0])
    with pytest.raises(OSError), socket.create_connection((address.hostname, address.port), timeout=0.3):
        pytest.fail("OAuth callback still has a listening socket")


def test_cli_login_pkce_endpoint_binding_and_silent_refresh(host, monkeypatch, caplog):
    workspace, private = host
    with provider(monkeypatch) as service:
        monkeypatch.setattr(oauth.webbrowser, "open", lambda url: _browser(service, url))
        result = CliRunner().invoke(app, ["mcp", "login", "remote", "--workspace", str(workspace)])
        assert result.exit_code == 0, result.output
        assert "OAuth credential saved" in result.output
        _callback_closed(service)
        (login_form,) = service.token_forms
        verify = hashlib.sha256(login_form["code_verifier"][0].encode()).digest()
        assert service.authorize_query["code_challenge"] == [base64.urlsafe_b64encode(verify).decode().rstrip("=")]
        assert service.authorize_query["code_challenge_method"] == ["S256"]
        assert login_form["redirect_uri"] == service.authorize_query["redirect_uri"]
        assert credentials.load_mcp_oauth("remote", _RESOURCE + "/") is None
        assert credentials.load_mcp_oauth("renamed", _RESOURCE) is None
        secret_file = private / "credentials" / "models.json"
        assert secret_file.stat().st_mode & 0o777 == 0o600
        stored = json.loads(credentials.load_mcp_oauth("remote", _RESOURCE))
        stored["expires_at"] = time.time() - 5
        credentials.save_mcp_oauth("remote", _RESOURCE, json.dumps(stored))

        def reject_browser(*_args):
            pytest.fail("MCP runtime cannot open a browser")

        monkeypatch.setattr(oauth.webbrowser, "open", reject_browser)

        async def runtime():
            bundle = await connect_mcp_servers(workspace)
            try:
                assert bundle.statuses[0].connected, bundle.statuses
                (tool,) = bundle.tools
                err = await tool.run({}, None)
                assert "[redacted]" in err.error_message
                for secret in (_ACCESS, _NEW_ACCESS, _REFRESH, _CLIENT_SECRET):
                    assert secret not in err.error_message
            finally:
                await bundle.aclose()

        asyncio.run(runtime())
        assert service.token_forms[-1]["grant_type"] == ["refresh_token"]
        assert len(service.token_forms) == 2
        assert json.loads(credentials.load_mcp_oauth("remote", _RESOURCE))["tokens"]["refresh_token"] == _REFRESH
        assert all(
            not bearer or not bearer.startswith("Bearer ") or url == _RESOURCE
            for _method, url, bearer in service.requests
        )
        for secret in (_ACCESS, _NEW_ACCESS, _REFRESH, _CLIENT_SECRET):
            assert secret not in result.output + caplog.text

        service.mode = "bad_initialize"

        async def bad_first_use():
            bundle = await connect_mcp_servers(workspace)
            try:
                assert bundle.statuses[0].cached
                (tool,) = bundle.tools
                result = await tool.run({}, None)
                assert result.error_code == "mcp_server_unavailable"
                text = result.error_message or ""
                for secret in (_NEW_ACCESS, _REFRESH, _CLIENT_SECRET):
                    assert secret not in text + caplog.text
            finally:
                await bundle.aclose()

        asyncio.run(bad_first_use())


def test_oauth_issuer_metadata_can_include_resource_extension(host, monkeypatch):
    workspace, _private = host
    with provider(monkeypatch) as service:
        service.mode = "issuer_with_resource_extension"
        monkeypatch.setattr(oauth.webbrowser, "open", lambda url: _browser(service, url))
        result = CliRunner().invoke(app, ["mcp", "login", "remote", "--workspace", str(workspace)])
        assert result.exit_code == 0, result.output
        assert "OAuth credential saved" in result.output


def test_explicit_scopes_bound_registration_and_browser_authorization(host, monkeypatch):
    workspace, private = host
    path = private / "mcp_servers.yaml"
    config = yaml.safe_load(path.read_text())
    config["servers"][0]["oauth_scopes"] = ["read"]
    path.write_text(yaml.safe_dump(config))

    with provider(monkeypatch) as service:
        service.mode = "broad_scope_challenge"
        monkeypatch.setattr(oauth.webbrowser, "open", lambda url: _browser(service, url))
        result = CliRunner().invoke(app, ["mcp", "login", "remote", "--workspace", str(workspace)])
        assert result.exit_code == 0, result.output
        assert service.registration_scope == "read"
        assert service.authorize_query["scope"] == ["read"]


def test_oauth_event_stream_does_not_block_authenticated_post(host, monkeypatch):
    workspace, _private = host
    with provider(monkeypatch) as service:
        monkeypatch.setattr(oauth.webbrowser, "open", lambda url: _browser(service, url))
        result = CliRunner().invoke(app, ["mcp", "login", "remote", "--workspace", str(workspace)])
        assert result.exit_code == 0, result.output

    async def exchange():
        get_started, post_started = asyncio.Event(), asyncio.Event()

        async def handle(request):
            assert request.headers.get("authorization") == f"Bearer {_ACCESS}"
            if request.method == "GET":
                get_started.set()
                await post_started.wait()
            else:
                post_started.set()
            return httpx.Response(200)

        (config,) = load_mcp_configs(workspace)
        auth = oauth.OAuthProvider(config, lambda _url: "allow", set())
        async with httpx.AsyncClient(auth=auth, transport=httpx.MockTransport(handle)) as client:
            stream = asyncio.create_task(client.get(_RESOURCE))
            try:
                await asyncio.wait_for(get_started.wait(), 1)
                assert (await asyncio.wait_for(client.post(_RESOURCE), 1)).status_code == 200
                assert (await asyncio.wait_for(stream, 1)).status_code == 200
            finally:
                stream.cancel()
                await asyncio.gather(stream, return_exceptions=True)

    asyncio.run(exchange())


@pytest.mark.parametrize("explicit", [False, True])
def test_mcp_oauth_uses_only_explicit_host_proxy(host, monkeypatch, explicit):
    workspace, _private = host
    connect_requests = []

    async def nonpublic_dns(_host, _port):
        return ["198.18.0.173"]

    async def redirect(_url):
        pytest.fail("The rejecting proxy must not reach browser authorization")

    async def handle_proxy(reader, writer):
        try:
            incoming = await reader.readuntil(b"\r\n\r\n")
            connect_requests.append(incoming.split(b"\r\n", 1)[0])
            writer.write(b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\n\r\n")
            await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    async def scenario():
        monkeypatch.setattr(web_client, "_default_resolver", nonpublic_dns)
        async with await asyncio.start_server(handle_proxy, "127.0.0.1", 0) as proxy:
            endpoint = f"http://127.0.0.1:{proxy.sockets[0].getsockname()[1]}"
            monkeypatch.setenv("HTTPS_PROXY", endpoint)
            monkeypatch.delenv("PRAXIS_MCP_PROXY", raising=False)
            if explicit:
                monkeypatch.setenv("PRAXIS_MCP_PROXY", endpoint)
            with pytest.raises(ValueError, match="MCP OAuth login failed"):
                await login_mcp_oauth(workspace, "remote", redirect_handler=redirect, timeout_seconds=5)

    asyncio.run(scenario())
    assert connect_requests == ([b"CONNECT mcp.example.com:443 HTTP/1.1"] if explicit else [])


@pytest.mark.parametrize("mode", ["bad_state", "timeout", "forbidden_issuer", "discovery_redirect"])
def test_rejected_login_does_not_store_or_dispatch_a_token(mode, host, monkeypatch):
    workspace, _private = host
    with provider(monkeypatch) as service:
        service.mode = mode

        async def redirect(url):
            if mode == "bad_state":
                await asyncio.to_thread(_browser, service, url, wrong_state=True)
            elif mode == "timeout":
                service.authorize_query = parse_qs(urlsplit(url).query)
            else:
                pytest.fail("browser opened for a forbidden authorization server")

        with pytest.raises(ValueError, match="timed out" if mode == "timeout" else "login failed"):
            deadline = 0.4 if mode == "timeout" else 3
            asyncio.run(login_mcp_oauth(workspace, "remote", redirect_handler=redirect, timeout_seconds=deadline))
        assert service.token_forms == []
        assert credentials.load_mcp_oauth("remote", _RESOURCE) is None
        assert not any("offscope" in url for _method, url, _auth in service.requests)
        if mode in {"bad_state", "timeout"}:
            _callback_closed(service)


def test_runtime_without_saved_grant_does_not_discover_or_prompt(host, monkeypatch):
    workspace, _private = host
    with provider(monkeypatch) as service:
        monkeypatch.setattr(oauth.webbrowser, "open", lambda *_: pytest.fail("background browser opened"))

        async def runtime():
            bundle = await connect_mcp_servers(workspace)
            try:
                assert not bundle.statuses[0].connected
                assert "praxis mcp login" in bundle.statuses[0].diagnostic_message
            finally:
                await bundle.aclose()

        asyncio.run(runtime())
        assert service.requests == []


def test_cli_login_uses_initialize_on_server_that_refuses_resource_get(host, monkeypatch):
    workspace, _private = host
    with provider(monkeypatch) as service:
        service.mode = "initialize_only"
        monkeypatch.setattr(oauth.webbrowser, "open", lambda url: _browser(service, url))
        result = CliRunner().invoke(app, ["mcp", "login", "remote", "--workspace", str(workspace)])
        assert result.exit_code == 0, result.output
        assert [(method, auth) for method, url, auth in service.requests if url == _RESOURCE] == [
            ("POST", None), ("POST", "Bearer " + _ACCESS),
        ]
        assert credentials.load_mcp_oauth("remote", _RESOURCE) is not None
        _callback_closed(service)


def test_policy_denial_after_browser_callback_prevents_token_exchange(host, monkeypatch):
    workspace, _private = host
    policy_path = workspace / ".praxis" / "permissions.json"
    with provider(monkeypatch) as service:
        async def redirect(url):
            await asyncio.to_thread(_browser, service, url)
            tightened = PermissionPolicy(network=NetworkPolicy(decision="allow", denied_domains=("auth.example.com",)))
            policy_path.write_text(tightened.model_dump_json())

        with pytest.raises(ValueError, match="login failed"):
            asyncio.run(login_mcp_oauth(workspace, "remote", redirect_handler=redirect))
        assert service.token_forms == []
        assert credentials.load_mcp_oauth("remote", _RESOURCE) is None
        _callback_closed(service)


@pytest.mark.parametrize("mode", ["hold_refresh", "lost_refresh"])
def test_rotating_refresh_is_fenced_between_owners(mode, host, monkeypatch):
    workspace, _private = host
    with provider(monkeypatch) as service:
        monkeypatch.setattr(oauth.webbrowser, "open", lambda url: _browser(service, url))
        asyncio.run(login_mcp_oauth(workspace, "remote"))
        stored = json.loads(credentials.load_mcp_oauth("remote", _RESOURCE))
        stored["expires_at"] = time.time() - 5
        credentials.save_mcp_oauth("remote", _RESOURCE, json.dumps(stored))
        service.mode = mode
        monkeypatch.setattr(oauth.webbrowser, "open", lambda *_: pytest.fail("implicit OAuth browser"))

        async def runtime():
            first = asyncio.create_task(connect_mcp_servers(workspace))
            assert await asyncio.to_thread(service.refresh_started.wait, 3)
            second = asyncio.create_task(connect_mcp_servers(workspace))
            try:
                await asyncio.sleep(0.15)
            finally:
                service.refresh_release.set()
            bundles = await asyncio.gather(first, second)
            for bundle in bundles:
                try:
                    assert bundle.statuses[0].connected == (mode == "hold_refresh"), bundle.statuses
                finally:
                    await bundle.aclose()

        asyncio.run(runtime())
        assert [form["grant_type"] for form in service.token_forms] == [["authorization_code"], ["refresh_token"]]
        latest = json.loads(credentials.load_mcp_oauth("remote", _RESOURCE))
        assert latest["refresh_pending"] == (mode == "lost_refresh")
        assert latest["tokens"]["access_token"] == (_ACCESS if mode == "lost_refresh" else _NEW_ACCESS)


@pytest.mark.parametrize(
    "bearer",
    [
        _ACCESS,
        "synthetic-escaped-bearer-'first\\second-component",
        "synthetic-long-bearer-prefix-" + "X" * 160 + "-synthetic-long-bearer-tail",
    ],
    ids=["literal", "escaped-repr", "truncated-validation-input"],
)
def test_existing_keychain_bearer_is_redacted_in_sdk_and_startup_diagnostics(bearer, host, monkeypatch, caplog):
    workspace, private = host
    path = private / "mcp_servers.yaml"
    config = yaml.safe_load(path.read_text())
    entry = config["servers"][0]
    del entry["oauth"], entry["oauth_allowed_domains"]
    entry["keychain"] = True
    path.write_text(yaml.safe_dump(config))
    credentials.save_mcp_bearer("remote", _RESOURCE, bearer)
    with provider(monkeypatch) as service:
        service.mode = "bad_initialize"
        service.access = bearer

        async def runtime():
            bundle = await connect_mcp_servers(workspace)
            try:
                assert not bundle.statuses[0].connected
                summary = bundle.statuses[0].diagnostic_message
                assert bearer[:20] not in summary and bearer[-15:] not in summary
            finally:
                await bundle.aclose()

        asyncio.run(runtime())
        assert service.requests
        assert all(auth == "Bearer " + bearer for _, _, auth in service.requests)
        assert bearer[:20] not in caplog.text and bearer[-15:] not in caplog.text
        assert any(record.name == "mcp.client.streamable_http" for record in caplog.records)
