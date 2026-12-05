"""Per-command public HTTP proxy used by the macOS Seatbelt backend.

Only connections to this listener are allowed by the child profile. Resolve
approved hosts in the parent, validate every DNS answer, and connect directly to
a checked numeric address. CONNECT requires a matching visible TLS SNI. The
tunnel is opaque after ClientHello, including HTTPS paths and headers.
"""

from __future__ import annotations

import base64
import hmac
import secrets
import select
import socket
import socketserver
import ssl
import threading
import time
from collections.abc import Iterable
from contextlib import suppress
from typing import cast
from urllib.parse import urlsplit

import h11

from praxis.adapters.web.urls import is_public_address
from praxis.protocol.tools import normalize_process_network_domain

_TIMEOUT = 10.0
_CHUNK = 16_384
_MAX_HELLO = 65_536
_LISTENER = "127.0.0.1"
_HOP_HEADERS = frozenset({
    b"connection", b"keep-alive", b"proxy-authenticate", b"proxy-authorization", b"proxy-connection",
    b"te", b"trailer", b"upgrade",
})
_FRAMING_HEADERS = frozenset({b"content-length", b"transfer-encoding"})


class _ProxyError(Exception):
    def __init__(self, status: int, reason: bytes) -> None:
        self.status = status
        self.reason = reason


type _SocketRequest = socket.socket | tuple[bytes, socket.socket]


class _Listener(socketserver.ThreadingTCPServer):
    daemon_threads = True
    request_queue_size = 16

    def __init__(self, proxy: ScopedHttpProxy) -> None:
        self.proxy = proxy
        self._slots = threading.BoundedSemaphore(self.request_queue_size)
        super().__init__((_LISTENER, 0), _RequestHandler)

    def process_request(self, request: _SocketRequest, address: object) -> None:
        if not self._slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, address)
        except BaseException:
            self._slots.release()
            raise

    def process_request_thread(self, request: _SocketRequest, address: object) -> None:
        try:
            super().process_request_thread(request, address)
        finally:
            self._slots.release()


class _RequestHandler(socketserver.BaseRequestHandler):
    def handle(self) -> None:
        proxy = cast(_Listener, self.server).proxy
        proxy.serve(self.request)


class ScopedHttpProxy:
    """One loopback port, one immutable set of authorities, one dispatch lifetime."""

    def __init__(self, domains: tuple[str, ...]) -> None:
        self._domains = frozenset(normalize_process_network_domain(domain) for domain in domains)
        if not self._domains:
            raise ValueError("a subprocess proxy requires at least one network domain")
        password = secrets.token_urlsafe(24)
        self._authentication = b"Basic " + base64.b64encode(f"praxis:{password}".encode())
        self.output_redactions = (password, self._authentication.removeprefix(b"Basic ").decode())
        self._sockets: set[socket.socket] = set()
        self._lock = threading.Lock()
        self._closed = False
        self._server = _Listener(self)
        self.port: int = self._server.server_address[1]
        self.url = f"http://praxis:{password}@{_LISTENER}:{self.port}"
        self._thread = threading.Thread(
            target=self._server.serve_forever, kwargs={"poll_interval": 0.05},
            daemon=True, name="praxis-process-network",
        )
        try:
            self._thread.start()
        except BaseException:
            self._server.server_close()
            raise

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            sockets, self._sockets = self._sockets, set()
        for connection in sockets:
            with suppress(OSError):
                connection.shutdown(socket.SHUT_RDWR)
            connection.close()
        self._server.shutdown()
        self._server.server_close()
        self._thread.join()

    def _track(self, connection: socket.socket) -> None:
        with self._lock:
            if self._closed:
                raise _ProxyError(503, b"Network scope expired")
            self._sockets.add(connection)

    def _release(self, connection: socket.socket) -> None:
        with self._lock:
            self._sockets.discard(connection)
        connection.close()

    def serve(self, wire: socket.socket) -> None:
        protocol = h11.Connection(h11.SERVER, max_incomplete_event_size=32_768)
        try:
            self._track(wire)
            wire.settimeout(_TIMEOUT)
            request = _receive(protocol, wire)
            if not isinstance(request, h11.Request):
                return
            supplied = [value for name, value in request.headers if name == b"proxy-authorization"]
            if len(supplied) != 1 or not hmac.compare_digest(supplied[0], self._authentication):
                raise _ProxyError(407, b"Proxy authentication required")
            self._handle_request(wire, protocol, request)
        except _ProxyError as error:
            _send_error(wire, protocol, error.status, error.reason)
        except (OSError, h11.ProtocolError):
            _send_error(wire, protocol, 502, b"Proxy connection failed")
        finally:
            self._release(wire)

    def _handle_request(self, wire: socket.socket, protocol: h11.Connection, request: h11.Request) -> None:
        connect = request.method == b"CONNECT"
        try:
            target = request.target.decode("ascii")
            parsed = urlsplit(f"//{target}" if connect else target)
            host = normalize_process_network_domain(parsed.hostname or "")
            default_port = 443 if connect else 80
            requested_port = parsed.port
            port = default_port if requested_port is None else requested_port
            headers = dict(request.headers)
            host_header = urlsplit("//" + headers.get(b"host", parsed.netloc.encode()).decode("ascii"))
            header_port = default_port if host_header.port is None else host_header.port
            header_host = normalize_process_network_domain(host_header.hostname or "")
        except ValueError:
            raise _ProxyError(403, b"Destination outside the network scope") from None
        if (
            host not in self._domains or parsed.username is not None or parsed.password is not None
            or parsed.fragment or (connect and (parsed.path or parsed.query or requested_port != 443))
            or (not connect and (parsed.scheme != "http" or port != 80))
            or (header_host, header_port) != (host, port)
            or host_header.username is not None or host_header.password is not None
            or host_header.path or host_header.query or host_header.fragment
        ):
            raise _ProxyError(403, b"Destination outside the network scope")
        if connect:
            if b"transfer-encoding" in headers or headers.get(b"content-length", b"0") != b"0":
                raise _ProxyError(400, b"Unexpected CONNECT body")
            _send(protocol, wire, h11.Response(status_code=200, headers=[]))
            hello = _checked_client_hello(wire, protocol.trailing_data[0], host)
            upstream = self._connect_public(host, port)
            try:
                upstream.sendall(hello)
                _relay(wire, upstream)
            finally:
                self._release(upstream)
        else:
            upstream = self._connect_public(host, port)
            try:
                path = (parsed.path or "/") + (f"?{parsed.query}" if parsed.query else "")
                _forward_http(wire, protocol, upstream, request, host.encode(), path.encode("ascii"))
            finally:
                self._release(upstream)

    def _connect_public(self, host: str, port: int) -> socket.socket:
        # Absolute DNS name avoids expanding a permitted name through search domains.
        addresses = socket.getaddrinfo(
            host + ".", port, family=socket.AF_UNSPEC, type=socket.SOCK_STREAM, proto=socket.IPPROTO_TCP,
        )
        if not addresses or any(not is_public_address(str(address[0])) for _, _, _, _, address in addresses):
            raise _ProxyError(403, b"Destination does not resolve to public addresses")
        deadline = time.monotonic() + _TIMEOUT
        for family, kind, protocol, _, address in addresses:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            upstream = socket.socket(family, kind, protocol)
            try:
                self._track(upstream)
                upstream.settimeout(remaining)
                upstream.connect(address)
                upstream.settimeout(_TIMEOUT)
            except OSError:
                self._release(upstream)
            except BaseException:
                self._release(upstream)
                raise
            else:
                return upstream
        raise _ProxyError(502, b"Proxy connection failed")


def _receive(protocol: h11.Connection, wire: socket.socket) -> h11.Event:
    while True:
        event = protocol.next_event()
        if isinstance(event, h11.Event):
            return event
        if event is h11.PAUSED:
            raise _ProxyError(400, b"Unexpected proxy protocol state")
        protocol.receive_data(wire.recv(_CHUNK))


def _send(protocol: h11.Connection, wire: socket.socket, event: h11.Event) -> None:
    payload = protocol.send(event)
    if payload:
        wire.sendall(payload)


def _send_error(wire: socket.socket, protocol: h11.Connection, status: int, reason: bytes) -> None:
    if protocol.our_state not in (h11.IDLE, h11.SEND_RESPONSE):
        return
    headers = [(b"connection", b"close"), (b"content-length", b"0")]
    if status == 407:
        headers.append((b"proxy-authenticate", b'Basic realm="Praxis"'))
    with suppress(OSError, h11.ProtocolError):
        _send(protocol, wire, h11.Response(status_code=status, reason=reason, headers=headers))
        _send(protocol, wire, h11.EndOfMessage())


def _forward_headers(headers: Iterable[tuple[bytes, bytes]]) -> list[tuple[bytes, bytes]]:
    headers = tuple(headers)
    remove = {
        item.strip().lower() for name, value in headers if name == b"connection" for item in value.split(b",")
    }
    return [
        (name, value) for name, value in headers
        if name in _FRAMING_HEADERS or (name not in _HOP_HEADERS and name not in remove)
    ]


def _forward_http(
    client: socket.socket, protocol: h11.Connection, upstream: socket.socket,
    request: h11.Request, authority: bytes, target: bytes,
) -> None:
    remote = h11.Connection(h11.CLIENT, max_incomplete_event_size=32_768)
    headers = [
        (name, value) for name, value in _forward_headers(request.headers)
        if name not in {b"host", b"expect"}
    ]
    headers += [(b"host", authority), (b"connection", b"close")]
    _send(remote, upstream, h11.Request(method=request.method, target=target, headers=headers))
    if protocol.they_are_waiting_for_100_continue:
        _send(protocol, client, h11.InformationalResponse(status_code=100, headers=[]))
    while True:
        event = _receive(protocol, client)
        if isinstance(event, h11.EndOfMessage):
            _send(remote, upstream, h11.EndOfMessage())
            break
        if not isinstance(event, h11.Data):
            raise _ProxyError(400, b"Incomplete proxy request")
        _send(remote, upstream, event)
    while True:
        event = _receive(remote, upstream)
        if isinstance(event, h11.InformationalResponse):
            if event.status_code == 101:
                raise _ProxyError(502, b"Proxy upgrades are unavailable")
            continue
        if not isinstance(event, h11.Response):
            raise _ProxyError(502, b"Incomplete upstream response")
        headers = _forward_headers(event.headers) + [(b"connection", b"close")]
        _send(protocol, client, h11.Response(status_code=event.status_code, reason=event.reason, headers=headers))
        break
    while True:
        event = _receive(remote, upstream)
        if isinstance(event, h11.EndOfMessage):
            _send(protocol, client, h11.EndOfMessage())
            return
        if not isinstance(event, h11.Data):
            return
        _send(protocol, client, event)


def _checked_client_hello(wire: socket.socket, prefetched: bytes, host: str) -> bytes:
    # OpenSSL parses fragmented ClientHello records. Abort its in-memory handshake
    # after the SNI callback. The actual handshake continues only with the server.
    incoming = ssl.MemoryBIO()
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server_name: str | None = None

    def capture(_socket: ssl.SSLObject | ssl.SSLSocket, name: str | None, _context: object) -> int:
        nonlocal server_name
        server_name = name
        return ssl.ALERT_DESCRIPTION_ACCESS_DENIED

    context.set_servername_callback(capture)
    handshake = context.wrap_bio(incoming, ssl.MemoryBIO(), server_side=True)
    hello = bytearray()
    fragment = prefetched
    deadline = time.monotonic() + _TIMEOUT
    while len(hello) + len(fragment) <= _MAX_HELLO:
        if not fragment:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            wire.settimeout(remaining)
            fragment = wire.recv(_CHUNK)
            if not fragment:
                break
            continue
        hello += fragment
        incoming.write(fragment)
        fragment = b""
        try:
            handshake.do_handshake()
        except ssl.SSLWantReadError:
            continue
        except ssl.SSLError:
            if server_name is not None and server_name.lower().rstrip(".") == host:
                wire.settimeout(_TIMEOUT)
                return bytes(hello)
        break
    raise _ProxyError(403, b"CONNECT requires TLS for the approved host")


def _relay(client: socket.socket, upstream: socket.socket) -> None:
    readers = {client: upstream, upstream: client}
    while readers:
        try:
            ready, _, _ = select.select(list(readers), [], [], _TIMEOUT)
        except ValueError:
            # Dispatch finalization may close the endpoints from another thread.
            return
        if not ready:
            return
        for source in ready:
            destination = readers[source]
            payload = source.recv(_CHUNK)
            if payload:
                destination.sendall(payload)
            else:
                del readers[source]
                with suppress(OSError):
                    destination.shutdown(socket.SHUT_WR)
