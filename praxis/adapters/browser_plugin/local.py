"""An isolated system Chrome session confined to one development origin."""

from __future__ import annotations

import asyncio
import importlib
import sys
import tempfile
from collections import deque
from collections.abc import Callable
from pathlib import Path
from threading import RLock
from types import ModuleType
from typing import Any
from urllib.parse import urlsplit

import httpx
from praxis.adapters.web.browser import restricted_chrome_options

_MAX_RESPONSE_BYTES = 8_000_000
_MAX_PAGE_BYTES = 32_000_000
_MAX_REQUESTS = 128
_TIMEOUT_MS = 8_000
_HOP_BY_HOP = frozenset({
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailer", "transfer-encoding", "upgrade", "content-length",
})
_IMPORT_LOCK = RLock()


class BrowserSessionError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def load_playwright(dependency_path: Path | None = None) -> ModuleType:
    """Load the official plugin's driver without leaving its dependencies on sys.path."""
    with _IMPORT_LOCK:
        if dependency_path is None:
            return importlib.import_module("playwright.async_api")
        existing = sys.modules.get("playwright.async_api")
        if existing is not None and not Path(existing.__file__ or "/").is_relative_to(dependency_path):
            raise ImportError("A different Playwright is already loaded. Reopen Praxis after changing the plugin.")
        location = str(dependency_path)
        sys.path.insert(0, location)
        try:
            return importlib.import_module("playwright.async_api")
        finally:
            sys.path.remove(location)


def local_origin(url: str) -> str:
    """Require a literal HTTP loopback origin. The broker never resolves its host."""
    error = "Open an HTTP development URL such as http://127.0.0.1:3000."
    if not url or any(character.isspace() or ord(character) < 32 or ord(character) == 127 for character in url):
        raise ValueError(error)
    try:
        parsed = urlsplit(url)
        host, port = parsed.hostname, parsed.port or 80
    except ValueError:
        raise ValueError(error) from None
    if (
        parsed.scheme != "http" or host not in {"127.0.0.1", "::1", "localhost"}
        or parsed.username is not None or parsed.password is not None
        or "\\" in url or parsed.port == 0
    ):
        raise ValueError(error)
    authority = f"[{host}]" if host == "::1" else host
    return f"http://{authority}:{port}"


class LocalBrowser:
    """Reuse Chrome for the Session and replace its context when the origin changes."""

    def __init__(
        self, *, api_loader: Callable[[], ModuleType] = load_playwright, enabled: Callable[[], bool] = lambda: True,
    ) -> None:
        self._load_api = api_loader
        self._enabled = enabled
        self._driver: Any = None
        self._browser: Any = None
        self._context: Any = None
        self._page: Any = None
        self._directory: tempfile.TemporaryDirectory[str] | None = None
        self._network: httpx.AsyncClient | None = None
        self._visible = False
        self._write_window = False
        self._remaining_requests = 0
        self._remaining_bytes = 0
        self._console: deque[str] = deque(maxlen=20)
        self.origin: str | None = None

    async def _launch(self, visible: bool) -> None:
        try:
            api = self._load_api()
            self._directory = tempfile.TemporaryDirectory(prefix="praxis-chrome-")
            manager = api.async_playwright()
            pending = asyncio.create_task(manager.start())
            try:
                self._driver = await asyncio.shield(pending)
            except asyncio.CancelledError:
                self._driver = await pending
                raise
            self._browser = await self._driver.chromium.launch(
                channel="chrome",
                headless=not visible,
                timeout=15_000,
                **restricted_chrome_options(self._directory.name),
            )
        except asyncio.CancelledError:
            await self.aclose()
            raise
        except Exception:
            await self.aclose()
            raise BrowserSessionError(
                "browser_unavailable", "Google Chrome could not start. Check `agent plugin status browser`.",
            ) from None
        self._visible = visible

    async def _new_page(self, origin: str) -> None:
        if self._context is not None:
            await self._context.close()
        if self._network is not None:
            await self._network.aclose()
        self.origin = origin
        self._network = httpx.AsyncClient(trust_env=False, follow_redirects=False, timeout=8)
        self._context = await self._browser.new_context(service_workers="block", accept_downloads=False)
        await self._context.route("**/*", self._route)
        await self._context.route_web_socket("**/*", lambda websocket: websocket.close())
        self._page = await self._context.new_page()
        self._page.on("console", lambda message: self._console.append(f"{message.type}: {message.text[:500]}"))
        self._page.on("pageerror", lambda error: self._console.append(str(error)[:500]))

    async def _route(self, route: Any) -> None:
        try:
            origin = local_origin(route.request.url)
        except ValueError:
            await route.abort("blockedbyclient")
            return
        method = route.request.method
        requires_write = method not in {"GET", "HEAD", "OPTIONS"}
        body = route.request.post_data_buffer
        network = self._network
        if (
            network is None or origin != self.origin or not self._enabled()
            or self._remaining_requests <= 0 or self._remaining_bytes <= 0
            or (requires_write and not self._write_window)
            or (body is not None and len(body) > 1_000_000)
        ):
            await route.abort("blockedbyclient")
            return
        self._remaining_requests -= 1
        target = httpx.URL(route.request.url)
        if target.host == "localhost":
            target = target.copy_with(host="127.0.0.1")
        original_host = urlsplit(route.request.url).netloc
        headers = {
            key: value for key, value in (await route.request.all_headers()).items()
            if key.lower() not in _HOP_BY_HOP | {"host", "accept-encoding"}
        }
        # Reading Chrome's request headers yields to the event loop. The
        # originating context or the operator's enable state may have changed.
        if network is not self._network or not self._enabled() or (requires_write and not self._write_window):
            await route.abort("blockedbyclient")
            return
        try:
            async with network.stream(
                method, target, headers={**headers, "host": original_host, "accept-encoding": "identity"},
                content=body,
            ) as response:
                content = bytearray()
                async for chunk in response.aiter_bytes(chunk_size=64 * 1024):
                    self._remaining_bytes -= len(chunk)
                    content.extend(chunk)
                    if self._remaining_bytes < 0 or len(content) > _MAX_RESPONSE_BYTES:
                        await route.abort("blockedbyclient")
                        return
                forwarded = {
                    key: value for key, value in response.headers.items()
                    if key.lower() not in _HOP_BY_HOP | {"content-encoding", "set-cookie"}
                }
                cookies = response.headers.get_list("set-cookie")
                if cookies:
                    forwarded["set-cookie"] = "\n".join(cookies)
                await route.fulfill(status=response.status_code, headers=forwarded, body=bytes(content))
        except httpx.HTTPError:
            await route.abort("failed")

    def _page_or_error(self) -> Any:
        if self._page is None or self._page.is_closed():
            raise BrowserSessionError("browser_page_missing", "Open the development page again before using Chrome.")
        return self._page

    def _renew_budget(self) -> None:
        self._remaining_requests = _MAX_REQUESTS
        self._remaining_bytes = _MAX_PAGE_BYTES

    async def open(self, url: str, *, visible: bool) -> dict[str, object]:
        origin = local_origin(url)
        if self._browser is None or not self._browser.is_connected() or self._visible != visible:
            await self.aclose()
            await self._launch(visible)
        if origin != self.origin or self._page is None or self._page.is_closed():
            await self._new_page(origin)
        self._renew_budget()
        self._console.clear()
        page = self._page_or_error()
        response = await page.goto(url, wait_until="domcontentloaded", timeout=_TIMEOUT_MS)
        return {**await self.inspect(), "http_status": response.status if response is not None else None}

    async def inspect(self) -> dict[str, object]:
        page = self._page_or_error()
        snapshot = await page.locator("body").aria_snapshot(timeout=_TIMEOUT_MS)
        return {
            "url": page.url, "title": (await page.title())[:500],
            "snapshot": snapshot[:24_000], "console": list(self._console),
        }

    async def interact(
        self,
        action: str,
        role: str,
        name: str,
        *,
        value: str | None = None,
        wait_for: str | None = None,
    ) -> dict[str, object]:
        page = self._page_or_error()
        element = page.get_by_role(role, name=name, exact=True)
        self._renew_budget()
        self._write_window = True
        try:
            if action == "click":
                await element.click(timeout=_TIMEOUT_MS)
            elif action == "fill" and value is not None:
                await element.fill(value, timeout=_TIMEOUT_MS)
            elif action == "press" and value is not None:
                await element.press(value, timeout=_TIMEOUT_MS)
            else:
                raise ValueError("Choose click, fill, or press with the required value.")
            if wait_for is not None:
                # The input has already been dispatched. A failed postcondition
                # is distinct from an exception during the click/fill/press.
                try:
                    await page.get_by_text(wait_for, exact=True).wait_for(timeout=_TIMEOUT_MS)
                except self._load_api().TimeoutError:
                    return {**await self.inspect(), "input_dispatched": True, "wait_timed_out": True}
            return await self.inspect()
        finally:
            self._write_window = False

    async def screenshot(self) -> bytes:
        result: bytes = await self._page_or_error().screenshot(type="png", timeout=_TIMEOUT_MS)
        return result

    async def aclose(self) -> None:
        context, browser, driver = self._context, self._browser, self._driver
        network, directory = self._network, self._directory
        self._context = self._browser = self._driver = self._page = self._network = self._directory = None
        self.origin = None
        for resource, method in ((context, "close"), (browser, "close"), (driver, "stop"), (network, "aclose")):
            if resource is not None:
                try:
                    async with asyncio.timeout(3):
                        await getattr(resource, method)()
                except Exception:
                    continue
        if directory is not None:
            directory.cleanup()
