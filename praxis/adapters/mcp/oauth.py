"""Endpoint-bound MCP OAuth using the SDK's discovery, PKCE and token exchange."""

from __future__ import annotations

import asyncio
import json
import math
import secrets
import webbrowser
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import aclosing, suppress
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

import httpx
from mcp.client.auth import OAuthClientProvider
from mcp.client.auth.utils import create_client_registration_request
from mcp.client.streamable_http import ACCEPT, JSON, SSE
from mcp.shared.auth import (
    OAuthClientInformationFull,
    OAuthClientMetadata,
    OAuthMetadata,
    OAuthToken,
    ProtectedResourceMetadata,
)
from mcp.shared.auth_utils import check_resource_allowed, resource_url_from_server_url
from mcp.types import LATEST_PROTOCOL_VERSION
from pydantic import AnyUrl, BaseModel, ConfigDict

from praxis.adapters.config import credentials
from praxis.adapters.mcp._errors import sdk_diagnostic_scope
from praxis.adapters.mcp._network import mcp_http_transport
from praxis.adapters.mcp.config import HttpServerConfig, validate_http_mcp_url
from praxis.protocol.policy import PolicyVerdict

_LOGIN_REQUIRED = "MCP OAuth requires login: run praxis mcp login for this server"
_INVALID_RECORD = "Saved MCP OAuth credentials are invalid; log in again"
_DENIED_URL = "MCP OAuth destination is not authorized by the host"
_INVALID_REPLY = "MCP OAuth server returned invalid metadata or credentials"
_MAX_RESPONSE_BYTES = 1_048_576


class _CredentialRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    endpoint: str
    client: OAuthClientInformationFull | None = None
    tokens: OAuthToken | None = None
    expires_at: float | None = None
    metadata: OAuthMetadata | None = None
    resource: ProtectedResourceMetadata | None = None
    issuer: str | None = None
    refresh_pending: bool = False
    grant_id: str | None = None


def oauth_catalog_identity(config: HttpServerConfig) -> str | None:
    saved = credentials.load_mcp_oauth(config.name, config.url)
    if saved is None:
        return None
    record = _CredentialRecord.model_validate_json(saved)
    return _grant_identity(record)


def _grant_identity(record: _CredentialRecord) -> str:
    return record.grant_id or record.issuer or record.endpoint


def _validate_token(token: OAuthToken) -> None:
    for value in (token.access_token, token.refresh_token):
        if value is not None and (not value or any(not 33 <= ord(char) <= 126 for char in value)):
            raise ValueError(_INVALID_REPLY)


class _Storage:
    def __init__(
        self, config: HttpServerConfig, diagnostic_secrets: set[str], *, interactive: bool,
    ) -> None:
        self.config = config
        self.interactive = interactive
        self.secrets = diagnostic_secrets
        self.record = _CredentialRecord(endpoint=config.url)
        self.provider: OAuthProvider

    async def load(self) -> None:
        saved = await asyncio.to_thread(credentials.load_mcp_oauth, self.config.name, self.config.url)
        if saved is None:
            self.record = _CredentialRecord(endpoint=self.config.url)
            return
        try:
            record = _CredentialRecord.model_validate_json(saved)
            if record.endpoint != self.config.url or record.expires_at is not None and not math.isfinite(
                record.expires_at
            ):
                raise ValueError
            if record.tokens is not None:
                _validate_token(record.tokens)
            if self.config.oauth_client_id is not None and record.client is not None and (
                self.config.oauth_client_id != record.client.client_id
            ):
                raise ValueError
            self._remember_secrets(record)
            self.record = record
        except ValueError:
            raise ValueError(_INVALID_RECORD) from None

    def _remember_secrets(self, record: _CredentialRecord) -> None:
        token, client = record.tokens, record.client
        if token is not None:
            self.secrets.add(token.access_token)
            if token.refresh_token:
                self.secrets.add(token.refresh_token)
        if client is not None and client.client_secret:
            self.secrets.add(client.client_secret)

    async def save(self) -> None:
        if self.interactive and self.record.grant_id is None:
            self.record.grant_id = uuid4().hex
        write = asyncio.create_task(asyncio.to_thread(
            credentials.save_mcp_oauth, self.config.name, self.config.url, self.record.model_dump_json(),
        ))
        try:
            await asyncio.shield(write)
        except asyncio.CancelledError:
            # Keep the grant lock until the in-flight Keychain/file write finishes.
            await write
            raise

    async def get_tokens(self) -> OAuthToken | None:
        return self.record.tokens

    async def set_tokens(self, tokens: OAuthToken) -> None:
        _validate_token(tokens)
        previous = self.record.tokens
        if tokens.refresh_token is None and previous is not None:
            tokens.refresh_token = previous.refresh_token
        context = self.provider.context
        self.record.tokens = tokens
        self.record.expires_at = context.token_expiry_time
        self.record.metadata = context.oauth_metadata
        self.record.resource = context.protected_resource_metadata
        self.record.issuer = context.auth_server_url
        self.record.client = context.client_info
        self.record.refresh_pending = False
        self._remember_secrets(self.record)
        if not self.interactive:
            await self.save()

    async def get_client_info(self) -> OAuthClientInformationFull | None:
        return self.record.client

    async def set_client_info(self, client_info: OAuthClientInformationFull) -> None:
        self.record.client = client_info
        self._remember_secrets(self.record)


class OAuthProvider(OAuthClientProvider):
    """Interactive login uses SDK discovery. The normal owner uses only its saved grant."""

    def __init__(
        self,
        config: HttpServerConfig,
        verdict: Callable[[str], PolicyVerdict],
        diagnostic_secrets: set[str],
        *,
        authorize_io: Callable[[], None] | None = None,
        authorize_grant: Callable[[str | None], None] | None = None,
        redirect_uri: str | None = None,
        redirect_handler: Callable[[str], Awaitable[None]] | None = None,
        callback_handler: Callable[[], Awaitable[tuple[str, str | None]]] | None = None,
    ) -> None:
        self.config = config
        self.verdict = verdict
        self.authorize_io = authorize_io
        self.authorize_grant = authorize_grant
        self.interactive = redirect_handler is not None
        self.hosts = frozenset((httpx.URL(config.url).host, *config.oauth_allowed_domains))
        self.records = _Storage(config, diagnostic_secrets, interactive=self.interactive)
        self.configured_scope = " ".join(config.oauth_scopes) or None
        metadata = OAuthClientMetadata(
            redirect_uris=[AnyUrl(redirect_uri)] if redirect_uri is not None else None,
            token_endpoint_auth_method="none",
            client_name="Praxis",
            scope=self.configured_scope,
        )
        super().__init__(
            config.url, metadata, self.records, redirect_handler=redirect_handler, callback_handler=callback_handler,
        )
        self.records.provider = self

    def validate_url(self, url: str, *, browser: bool = False) -> None:
        try:
            parsed = httpx.URL(url)
            base = str(parsed.copy_with(query=None)) if browser else url
            normalized = httpx.URL(validate_http_mcp_url(base))
            if normalized.host not in self.hosts or normalized.port is not None:
                raise ValueError
            if self.verdict(self.config.url) != "allow" or self.verdict(base) != "allow":
                raise ValueError
        except (httpx.InvalidURL, ValueError):
            raise ValueError(_DENIED_URL) from None
        if self.authorize_io is not None:
            self.authorize_io()

    def check_resource(self, resource: ProtectedResourceMetadata) -> None:
        self.validate_url(str(resource.resource))
        if not check_resource_allowed(
            requested_resource=resource_url_from_server_url(self.config.url),
            configured_resource=str(resource.resource),
        ):
            raise ValueError(_INVALID_REPLY)
        for issuer in resource.authorization_servers:
            self.validate_url(str(issuer))

    def check_metadata(self, metadata: OAuthMetadata) -> None:
        expected = self.context.auth_server_url or str(httpx.URL(self.config.url).copy_with(path="/"))
        if str(metadata.issuer).rstrip("/") != expected.rstrip("/"):
            raise ValueError(_INVALID_REPLY)
        for value in (
            metadata.issuer, metadata.authorization_endpoint, metadata.token_endpoint, metadata.registration_endpoint,
        ):
            if value is not None:
                self.validate_url(str(value))
        if "S256" not in (metadata.code_challenge_methods_supported or ()):
            raise ValueError("MCP OAuth issuer must support S256 PKCE")

    async def _initialize(self) -> None:
        if not self.interactive:
            await self.records.load()
        record = self.records.record
        if not self.interactive and record.tokens is None:
            raise ValueError(_LOGIN_REQUIRED)
        if self.authorize_grant is not None:
            self.authorize_grant(_grant_identity(record))
        self.context.auth_server_url = record.issuer
        if record.resource is not None:
            self.check_resource(record.resource)
            if record.issuer not in {str(issuer) for issuer in record.resource.authorization_servers}:
                raise ValueError(_INVALID_RECORD)
        if record.metadata is not None:
            self.check_metadata(record.metadata)
        if record.issuer is not None:
            self.validate_url(record.issuer)
        self.context.oauth_metadata = record.metadata
        self.context.protected_resource_metadata = record.resource
        self.context.token_expiry_time = record.expires_at
        await super()._initialize()
        if self.config.oauth_client_id is not None:
            self.context.client_info = OAuthClientInformationFull(
                **self.context.client_metadata.model_dump(), client_id=self.config.oauth_client_id,
            )

    async def _perform_authorization(self) -> httpx.Request:
        if self.context.auth_server_url is not None and self.context.oauth_metadata is None:
            raise ValueError(_INVALID_REPLY)
        if self.configured_scope is not None:
            self.context.client_metadata.scope = self.configured_scope
        return await super()._perform_authorization()

    async def async_auth_flow(self, request: httpx.Request) -> AsyncGenerator[httpx.Request, httpx.Response]:
        if self.interactive:
            async with aclosing(super().async_auth_flow(request)) as flow:
                try:
                    outgoing = await anext(flow)
                    while True:
                        if (
                            self.configured_scope is not None and outgoing is not request
                            and outgoing.method == "POST" and outgoing.headers.get("content-type") == "application/json"
                        ):
                            # The SDK selects scopes from the challenge before constructing its DCR request.
                            self.context.client_metadata.scope = self.configured_scope
                            outgoing = create_client_registration_request(
                                self.context.oauth_metadata, self.context.client_metadata,
                                self.context.get_authorization_base_url(self.config.url),
                            )
                        response = yield outgoing
                        outgoing = await flow.asend(response)
                except StopAsyncIteration:
                    return
            return

        sent_authorization = None
        async with self.context.lock:
            if not self._initialized:
                await self._initialize()
            if self.context.is_token_valid():
                self._add_auth_header(request)
                sent_authorization = request.headers["Authorization"]
        # A streaming GET can wait on a concurrent MCP POST before replying.
        if sent_authorization is not None:
            response = yield request
            if response.status_code != 401:
                return

        async with self.context.lock, credentials.mcp_oauth_grant_lock(self.config.name, self.config.url):
            # A different owner may have already exchanged the old rotating credential.
            await self._initialize()
            self.context.protocol_version = request.headers.get("MCP-Protocol-Version")
            tokens = self.context.current_tokens
            replacement = self.context.is_token_valid() and tokens is not None and (
                f"Bearer {tokens.access_token}" != sent_authorization
            )
            if not replacement:
                if self.records.record.refresh_pending or not self.context.can_refresh_token():
                    raise ValueError(_LOGIN_REQUIRED)
                refresh = await self._refresh_token()
                self.validate_url(str(refresh.url))
                self.records.record.refresh_pending = True
                await self.records.save()
                refreshed = yield refresh
                if not await self._handle_refresh_response(refreshed):
                    raise ValueError(_LOGIN_REQUIRED)
            self._add_auth_header(request)
        response = yield request
        if response.status_code in {401, 403}:
            raise ValueError(_LOGIN_REQUIRED)


class OAuthTransport(httpx.AsyncBaseTransport):
    """Keep resource bearers and AS requests on their distinct validated destinations."""

    def __init__(self, provider: OAuthProvider, inner: httpx.AsyncBaseTransport) -> None:
        self.provider = provider
        self.inner = inner

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        provider = self.provider
        url = str(request.url)
        provider.validate_url(url)
        if request.headers.get("host", "").casefold() != request.url.netloc.decode("ascii").casefold():
            raise ValueError("MCP OAuth HTTP authority mismatch")
        resource = url == provider.config.url
        if not resource:
            auth = request.headers.get("authorization", "")
            if auth.lower().startswith("bearer ") or request.method not in {"GET", "POST"}:
                raise ValueError(_DENIED_URL)
            if request.method == "POST":
                metadata = provider.context.oauth_metadata
                fallback = provider.context.get_authorization_base_url(provider.config.url)
                token = str(metadata.token_endpoint) if metadata else fallback + "/token"
                register = str(metadata.registration_endpoint) if metadata and metadata.registration_endpoint else (
                    fallback + "/register"
                )
                form = request.headers.get("content-type", "").startswith("application/x-www-form-urlencoded")
                if url != (token if form else register):
                    raise ValueError(_DENIED_URL)
        try:
            response = await self.inner.handle_async_request(request)
        except Exception:
            raise ValueError("MCP OAuth network request failed") from None
        if response.is_redirect:
            await response.aclose()
            raise ValueError("MCP OAuth HTTP redirects are refused")
        if resource:
            return response
        return await self._metadata_reply(request, response)

    async def _metadata_reply(self, request: httpx.Request, response: httpx.Response) -> httpx.Response:
        try:
            if response.status_code not in {200, 201}:
                return httpx.Response(response.status_code, request=request)
            body = bytearray()
            async for chunk in response.aiter_bytes():
                if len(body) + len(chunk) > _MAX_RESPONSE_BYTES:
                    raise ValueError(_INVALID_REPLY)
                body.extend(chunk)
            if request.method == "POST":
                if request.headers.get("content-type", "").startswith("application/x-www-form-urlencoded"):
                    _validate_token(OAuthToken.model_validate_json(body))
                else:
                    client = OAuthClientInformationFull.model_validate_json(body)
                    expected_redirects = self.provider.context.client_metadata.redirect_uris
                    if not client.client_id or client.redirect_uris != expected_redirects:
                        raise ValueError(_INVALID_REPLY)
            else:
                data = json.loads(body)
                if not isinstance(data, dict):
                    raise ValueError(_INVALID_REPLY)
                # Authorization server metadata may carry a resource extension.
                if "authorization_servers" in data:
                    self.provider.check_resource(ProtectedResourceMetadata.model_validate(data))
                if "issuer" in data:
                    self.provider.check_metadata(OAuthMetadata.model_validate(data))
            return httpx.Response(response.status_code, content=bytes(body), request=request)
        except Exception:
            raise ValueError(_INVALID_REPLY) from None
        finally:
            await response.aclose()

    async def aclose(self) -> None:
        await self.inner.aclose()


async def login(
    config: HttpServerConfig,
    verdict: Callable[[str], PolicyVerdict],
    *,
    authorize_io: Callable[[], None],
    redirect_handler: Callable[[str], Awaitable[None]] | None = None,
    timeout_seconds: float = 180.0,
) -> None:
    """Open a one-shot loopback callback for an explicitly requested login."""
    if verdict(config.url) != "allow":
        raise ValueError(_DENIED_URL)
    authorize_io()
    callback: asyncio.Future[tuple[str, str | None]] = asyncio.get_running_loop().create_future()
    callback_path = "/callback"
    expected_state: str | None = None
    active: set[asyncio.StreamWriter] = set()
    closing = False

    async def receive(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        if closing:
            writer.close()
            return
        active.add(writer)
        accepted = False
        try:
            head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 5)
            request_line, *headers = head.decode("ascii").split("\r\n")
            method, target, _ = request_line.split(" ")
            parsed = urlsplit(target)
            hosts = [line.split(":", 1)[1].strip() for line in headers if line.lower().startswith("host:")]
            if (
                method == "GET" and not parsed.scheme and not parsed.netloc and not parsed.fragment
                and parsed.path == callback_path and hosts == [f"127.0.0.1:{port}"]
                and expected_state is not None and not callback.done()
            ):
                fields = parse_qs(parsed.query, keep_blank_values=True, max_num_fields=12)
                states, codes = fields.get("state", []), fields.get("code", [])
                if (
                    len(states) == len(codes) == 1 and codes[0] and "error" not in fields
                    and secrets.compare_digest(states[0].encode(), expected_state.encode())
                ):
                    callback.set_result((codes[0], states[0]))
                    accepted = True
                else:
                    callback.set_exception(ValueError("MCP OAuth callback rejected"))
        except (TimeoutError, OSError, ValueError, asyncio.IncompleteReadError, asyncio.LimitOverrunError):
            pass
        finally:
            try:
                status, body = (
                    ("200 OK", b"Authorization received. You may close this window.") if accepted
                    else ("400 Bad Request", b"Authorization rejected.")
                )
                with suppress(OSError):
                    writer.write(
                        f"HTTP/1.1 {status}\r\nContent-Type: text/plain\r\nCache-Control: no-store\r\n"
                        f"Connection: close\r\nContent-Length: {len(body)}\r\n\r\n".encode() + body,
                    )
                    await writer.drain()
            finally:
                writer.close()
                active.discard(writer)

    server = await asyncio.start_server(receive, "127.0.0.1", config.oauth_callback_port, limit=8192)
    port = server.sockets[0].getsockname()[1]

    async def redirect(url: str) -> None:
        nonlocal expected_state
        try:
            provider.validate_url(url, browser=True)
            (expected_state,) = parse_qs(urlsplit(url).query, max_num_fields=16)["state"]
            if redirect_handler is not None:
                await redirect_handler(url)
            elif not await asyncio.to_thread(webbrowser.open, url):
                raise ValueError
        except Exception:
            raise ValueError("MCP OAuth authorization browser could not be opened") from None

    async def wait_callback() -> tuple[str, str | None]:
        return await callback

    try:
        diagnostic_secrets: set[str] = set(config.headers.values())
        async with asyncio.timeout(timeout_seconds):
            provider = OAuthProvider(
                config, verdict, diagnostic_secrets, authorize_io=authorize_io,
                redirect_uri=f"http://127.0.0.1:{port}{callback_path}",
                redirect_handler=redirect, callback_handler=wait_callback,
            )
            with sdk_diagnostic_scope():
                await _authorize_resource(config, provider)
            async with credentials.mcp_oauth_grant_lock(config.name, config.url):
                provider.validate_url(config.url)
                await provider.records.save()
    except TimeoutError:
        raise ValueError("MCP OAuth login timed out") from None
    except Exception:
        raise ValueError("MCP OAuth login failed; verify the server configuration and authorization") from None
    finally:
        closing = True
        server.close()
        for writer in tuple(active):
            writer.close()
        await server.wait_closed()
        if not callback.done():
            callback.cancel()
        elif not callback.cancelled():
            callback.exception()


async def _authorize_resource(config: HttpServerConfig, provider: OAuthProvider) -> None:
    async with httpx.AsyncClient(
        auth=provider, transport=OAuthTransport(provider, mcp_http_transport()), headers=config.headers,
        trust_env=False, follow_redirects=False, timeout=30.0,
    ) as client:
        async with client.stream(
            "POST", config.url, headers={ACCEPT: f"{JSON}, {SSE}"},
            json={
                "jsonrpc": "2.0", "id": 1, "method": "initialize",
                "params": {
                    "protocolVersion": LATEST_PROTOCOL_VERSION, "capabilities": {},
                    "clientInfo": {"name": "Praxis OAuth login", "version": "1"},
                },
            },
        ) as response:
            status = response.status_code
        if status >= 400 or provider.records.record.tokens is None:
            raise ValueError("MCP OAuth authorization was not accepted")
