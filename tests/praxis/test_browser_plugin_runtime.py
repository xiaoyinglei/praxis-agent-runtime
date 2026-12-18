"""Official browser capability at the Session boundary and on real Chrome."""

from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import pytest

from praxis.adapters.browser_plugin.local import LocalBrowser, local_origin
from praxis.interfaces.sdk import ScriptedAdapter, open_session
from praxis.protocol.tools import ToolEffect

_CHROME = Path("/Applications/Google Chrome.app")


@pytest.mark.parametrize("url", [
    "https://example.com", "http://192.168.0.1:3000", "http://localhost.example.com:3000",
    "http://127.0.0.1@192.168.0.1:3000", "file:///tmp/index.html", "http://127.0.0.1:99999/",
])
def test_interactive_development_browser_only_accepts_exact_loopback(url: str) -> None:
    with pytest.raises(ValueError):
        local_origin(url)
    assert local_origin("http://127.0.0.1:3000/hello?q=value") == "http://127.0.0.1:3000"


def test_no_browser_tools_without_explicit_plugin_install(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PRAXIS_CONFIG_DIR", str(tmp_path / "settings"))
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    session = open_session(workspace, ScriptedAdapter([]))
    try:
        assert ToolEffect.EXECUTE_PROCESS not in session.tools["web_fetch"].static_effects
        assert {"browser_open", "browser_inspect", "browser_interact", "browser_share"}.isdisjoint(session.tools)
    finally:
        session.close()


@contextmanager
def _site() -> Iterator[tuple[str, list[str]]]:
    hits: list[str] = []
    forbidden = ThreadingHTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            hits.append(self.path)
            content = b'<h1 id="status">loading</h1><button>Save</button>'
            content += b'<script>document.querySelector("h1").textContent="JavaScript rendered";'
            content += b'document.querySelector("button").onclick=async()=>{'
            content += b'const result=await fetch("/save",{method:"POST",body:"selected"});'
            content += b'document.querySelector("h1").textContent=await result.text();};</script>'
            content += f'<img src="http://127.0.0.1:{forbidden.server_port}/outside">'.encode()
            self._reply(content)

        def do_POST(self) -> None:
            hits.append(self.path)
            assert self.rfile.read(int(self.headers["Content-Length"])) == b"selected"
            self._reply(b"saved exactly once")

        def _reply(self, content: bytes) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def log_message(self, *_args: object) -> None:
            pass

    external_hits = []

    class OutsideHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            external_hits.append(self.path)
            self.send_error(404)

        def log_message(self, *_args: object) -> None:
            pass

    forbidden.RequestHandlerClass = OutsideHandler
    with forbidden, ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        workers = [Thread(target=site.serve_forever, daemon=True) for site in (server, forbidden)]
        for worker in workers:
            worker.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", hits
            assert external_hits == []
        finally:
            for site in (server, forbidden):
                site.shutdown()
            for worker in workers:
                worker.join()


@pytest.mark.skipif(sys.platform != "darwin" or not _CHROME.is_dir(), reason="requires installed macOS Google Chrome")
@pytest.mark.parametrize("exact", [True, False])
def test_system_chrome_executes_javascript_and_local_post_once(exact, monkeypatch) -> None:
    pytest.importorskip("playwright.async_api")

    async def run(url: str) -> None:
        browser = LocalBrowser()
        try:
            await browser.open(url, visible=False)
            initial = await browser.inspect()
            assert "JavaScript rendered" in json.dumps(initial)
            if not exact:
                monkeypatch.setattr("praxis.adapters.browser_plugin.local._TIMEOUT_MS", 1500)
            result = await browser.interact(
                "click", "button", "Save", wait_for="saved exactly once" if exact else "saved",
            )
            assert "saved exactly once" in result["snapshot"]
            assert bool(result.get("wait_timed_out")) is (not exact)
            assert (await browser.screenshot()).startswith(b"\x89PNG\r\n\x1a\n")
        finally:
            await browser.aclose()

    with _site() as (url, hits):
        asyncio.run(run(url))
        assert hits.count("/save") == 1


def test_read_and_interact_have_distinct_recovery_and_target_contracts() -> None:
    from praxis.adapters.browser_plugin.tools import BrowserTools

    instance = BrowserTools(dependencies=lambda: Path("/"), save_screenshot=lambda _: ("fixture", "/tmp/fixture"))
    definitions = {tool.definition.name: tool for tool in instance.tools()}
    assert definitions["browser_open"].idempotent
    assert definitions["browser_inspect"].idempotent
    assert not definitions["browser_interact"].idempotent
    opening = definitions["browser_open"]
    arguments = opening.validate_input({"url": "http://localhost:3000/settings"})
    assert [target.value for target in opening.resolve_use(arguments).targets] == ["http://localhost:3000/settings"]
    with pytest.raises(ValueError):
        opening.validate_input({"url": "http://10.0.0.2:80/"})


def test_browser_revocation_is_rechecked_after_reading_outbound_headers() -> None:
    enabled = True
    browser = LocalBrowser(enabled=lambda: enabled)
    browser.origin = "http://127.0.0.1:3000"
    browser._renew_budget()

    class Request:
        url = "http://127.0.0.1:3000/example"
        method = "GET"
        post_data_buffer = None

        async def all_headers(self) -> dict[str, str]:
            nonlocal enabled
            enabled = False
            return {}

    class Route:
        request = Request()
        reason: str | None = None

        async def abort(self, reason: str) -> None:
            self.reason = reason

    class Network:
        def stream(self, *args: object, **kwargs: object) -> None:
            raise AssertionError("browser egress began after the plugin was disabled")

    browser._network = Network()
    route = Route()
    asyncio.run(browser._route(route))
    assert route.reason == "blockedbyclient"
