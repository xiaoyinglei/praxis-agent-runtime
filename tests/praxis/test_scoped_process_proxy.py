"""Socket-level contract for the process network proxy."""

from __future__ import annotations

import base64
import http.client
import socket
import ssl
import threading
from contextlib import closing
from urllib.parse import urlsplit

import pytest

from praxis.adapters.sandbox import proxy as proxy_adapter
from praxis.adapters.sandbox.proxy import ScopedHttpProxy


def _auth(proxy: ScopedHttpProxy) -> dict[str, str]:
    parsed = urlsplit(proxy.url)
    value = base64.b64encode(f"{parsed.username}:{parsed.password}".encode()).decode()
    return {"Proxy-Authorization": f"Basic {value}"}


def test_refuses_unauthorized_targets_before_dns(monkeypatch: pytest.MonkeyPatch) -> None:
    original = socket.getaddrinfo

    def unexpected_dns(host: str, *args: object, **kwargs: object) -> object:
        if host == "127.0.0.1":
            return original(host, *args, **kwargs)
        pytest.fail("the proxy attempted to resolve a blocked destination")

    monkeypatch.setattr(proxy_adapter.socket, "getaddrinfo", unexpected_dns)
    proxy = ScopedHttpProxy(("package.example",))
    try:
        cases = (
            ("GET", "http://package.example/", {}, 407),
            ("GET", "http://package.example.other/", _auth(proxy), 403),
            ("GET", "http://sub.package.example/", _auth(proxy), 403),
            ("GET", "http://package.example:81/", _auth(proxy), 403),
            ("GET", "http://package.example:0/", _auth(proxy), 403),
            ("GET", "http://package.example/", {**_auth(proxy), "Host": "other.example"}, 403),
            ("CONNECT", "package.example:22", _auth(proxy), 403),
            ("CONNECT", "other.example:443", _auth(proxy), 403),
        )
        for method, target, headers, expected in cases:
            with closing(http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=2)) as client:
                if method == "CONNECT":
                    headers = {**headers, "Host": target}
                client.request(method, target, headers=headers)
                assert client.getresponse().status == expected
    finally:
        proxy.close()


def test_rebinds_neither_private_dns_answers_nor_mixed_answers(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    original = socket.getaddrinfo

    def lookup(host: str, port: int, *args: object, **kwargs: object) -> list[tuple]:
        if host == "127.0.0.1":
            return original(host, port, *args, **kwargs)
        calls.append((host, port))
        return [
            (socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ("1.2.3.4", port)),
            (socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ("127.0.0.1", port)),
        ]

    monkeypatch.setattr(proxy_adapter.socket, "getaddrinfo", lookup)
    proxy = ScopedHttpProxy(("package.example",))
    try:
        with closing(http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=2)) as client:
            client.request("GET", "http://package.example/", headers=_auth(proxy))
            assert client.getresponse().status == 403
        assert calls == [("package.example.", 80)]
    finally:
        proxy.close()


def test_plain_http_forwards_one_request_without_proxy_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    upstream_wire, upstream_origin = socket.socketpair()
    received = []

    def fake_connect(self: ScopedHttpProxy, host: str, port: int) -> socket.socket:
        assert (host, port) == ("package.example", 80)
        return upstream_wire

    def origin() -> None:
        with upstream_origin, upstream_origin.makefile("rb") as reader:
            received.extend(iter(reader.readline, b"\r\n"))
            received.append(reader.read(4))
            upstream_origin.sendall(
                b"HTTP/1.1 302 Found\r\n"
                b"Location: http://other.example/\r\n"
                b"Content-Length: 0\r\nConnection: close\r\n\r\n"
            )

    monkeypatch.setattr(ScopedHttpProxy, "_connect_public", fake_connect)
    server = threading.Thread(target=origin, daemon=True)
    server.start()
    proxy = ScopedHttpProxy(("package.example",))
    try:
        with closing(http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=2)) as client:
            client.request("POST", "http://package.example/upload", body=b"data", headers=_auth(proxy))
            result = client.getresponse()
            assert result.status == 302
            assert result.getheader("Location") == "http://other.example/"
            assert result.read() == b""
        server.join(2)
        assert not server.is_alive()
        wire = b"".join(received).lower()
        assert wire.startswith(b"post /upload http/1.1\r\n")
        assert b"host: package.example" in wire
        assert b"proxy-authorization" not in wire
        assert wire.endswith(b"data")
    finally:
        proxy.close()


@pytest.mark.parametrize("servername, expected", [("package.example", True), ("other.example", False), (None, False)])
def test_connect_uses_visible_matching_tls_servername(
    monkeypatch: pytest.MonkeyPatch, servername: str | None, expected: bool,
) -> None:
    seen = threading.Event()
    upstream_wire, upstream_origin = socket.socketpair()

    def fake_connect(self: ScopedHttpProxy, host: str, port: int) -> socket.socket:
        assert (host, port) == ("package.example", 443)
        seen.set()
        return upstream_wire

    monkeypatch.setattr(ScopedHttpProxy, "_connect_public", fake_connect)
    proxy = ScopedHttpProxy(("package.example",))
    try:
        with upstream_wire, upstream_origin, socket.create_connection(("127.0.0.1", proxy.port), timeout=2) as client:
            credentials = _auth(proxy)["Proxy-Authorization"].encode()
            client.sendall(
                b"CONNECT package.example:443 HTTP/1.1\r\nHost: package.example:443\r\n"
                b"Proxy-Authorization: " + credentials + b"\r\n\r\n"
            )
            response = b""
            while b"\r\n\r\n" not in response:
                chunk = client.recv(4096)
                assert chunk
                response += chunk
            assert response.startswith(b"HTTP/1.1 200")
            context = ssl.create_default_context()
            context.check_hostname = False
            outgoing = ssl.MemoryBIO()
            tls = context.wrap_bio(ssl.MemoryBIO(), outgoing, server_hostname=servername)
            with pytest.raises(ssl.SSLWantReadError):
                tls.do_handshake()
            hello = outgoing.read()
            client.sendall(hello)
            if expected:
                assert seen.wait(1)
                upstream_origin.settimeout(1)
                assert upstream_origin.recv(65536) == hello
            else:
                assert client.recv(1) == b""
                assert not seen.is_set()
    finally:
        proxy.close()
