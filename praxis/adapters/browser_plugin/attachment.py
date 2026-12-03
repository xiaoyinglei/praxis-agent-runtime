"""Attach to one existing Chrome tab using the official Playwright Extension.

Chrome owns the approval UI and the list of shared tabs. The Praxis host owns
this fixed Playwright MCP process and exposes only page snapshots and element
input. Its loopback relay belongs to the official extension and is private to
this connection. Nothing from this transport is installed in the general MCP
registry.
"""

from __future__ import annotations

import asyncio
import os
import re
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.types import TextContent
from praxis.adapters.mcp._errors import sdk_diagnostic_scope
from praxis.adapters.mcp.lifecycle import McpConnection, owned_connection
from praxis.protocol.json import JsonValue

_CONSENT_TIMEOUT_SECONDS = 120.0
_ACTION_TIMEOUT_SECONDS = 20.0
_MAX_SNAPSHOT_CHARS = 80_000
_MAX_INPUT_CHARS = 20_000
_MAX_SCREENSHOT_BYTES = 8 * 1024 * 1024
_SCREENSHOT_NAME = "praxis-viewport.png"
_FLAGS = (
    "--extension",
    "--browser",
    "chrome",
    "--no-tab-group",
    "--codegen",
    "none",
    "--image-responses",
    "omit",
    "--ignore-roots",
    "--session-name",
    "Praxis",
    "--snapshot-mode",
    "none",
)
_REF = r"(?:f\d+)?e\d+"
_SELECT_TAB = "In the Playwright Extension, share exactly one already open HTTP or HTTPS tab."
_RESHARE_TAB = "The shared tab changed or closed. Share the intended tab again."


class BrowserAttachmentError(RuntimeError):
    """A bounded browser error that can be shown to the caller."""

    def __init__(self, code: str, message: str, *, outcome_unknown: bool = False) -> None:
        self.code = code
        self.outcome_unknown = outcome_unknown
        super().__init__(message)


@dataclass(frozen=True, slots=True)
class BrowserPage:
    """The currently selected tab, as displayed by the extension."""

    url: str
    title: str


class BrowserAttachment:
    """One live Chrome attachment. A new connection always asks for tab selection."""

    def __init__(self, dependency_path: Path, *, profile: str | None = None) -> None:
        self._dependency_path = dependency_path.resolve()
        if profile is not None and re.fullmatch(r"Default|Profile [0-9]+", profile) is None:
            raise ValueError("Chrome profile must be Default or a Profile N directory name.")
        self._profile = profile
        self._lock = asyncio.Lock()
        self._resources: AsyncExitStack | None = None
        self._connection: McpConnection | None = None
        self._scratch: Path | None = None
        self._origin: tuple[str, str, int] | None = None
        self._refs: set[str] = set()

    async def connect(self) -> BrowserPage:
        """Wait for the user to select and approve one existing tab in Chrome."""
        async with self._lock:
            if self._connection is not None:
                return await self._check_current_tab(self._connection)
            async with AsyncExitStack() as resources:
                connection, scratch = await resources.enter_async_context(self._open_connection())
                try:
                    raw = await self._call(connection, "browser_tabs", {"action": "list"}, consent=True)
                    page = _selected_page(raw)
                except ValueError:
                    raise BrowserAttachmentError("browser_shared_tab_required", _SELECT_TAB) from None
                self._origin = _origin(page.url)
                self._connection = connection
                self._scratch = scratch
                self._resources = resources.pop_all()
                return page

    async def snapshot(self) -> str:
        """Read a bounded accessibility snapshot of the shared tab."""
        async with self._lock:
            connection = self._require_connection()
            await self._check_current_tab(connection)
            text = await self._call(connection, "browser_snapshot", {})
            await self._check_current_tab(connection)
            visible = text[:_MAX_SNAPSHOT_CHARS]
            self._refs = set(re.findall(rf"\[ref=({_REF})\]", visible))
            if len(text) > _MAX_SNAPSHOT_CHARS:
                return f"{visible}\n[Snapshot truncated.]"
            return visible

    async def click(self, target: str) -> str:
        """Click a visible element reference from the previous snapshot."""
        await self._input("browser_click", target, {})
        return f"Clicked {target}."

    async def screenshot(self) -> bytes:
        """Capture the visible viewport as a bounded PNG in the bridge's scratch directory."""
        async with self._lock:
            connection = self._require_connection()
            await self._check_current_tab(connection)
            assert self._scratch is not None
            path = self._scratch / _SCREENSHOT_NAME
            try:
                path.unlink(missing_ok=True)
                await self._call(
                    connection,
                    "browser_take_screenshot",
                    {"filename": _SCREENSHOT_NAME, "type": "png", "scale": "css", "fullPage": False},
                )
                await self._check_current_tab(connection)
                with path.open("rb") as image:
                    png = image.read(_MAX_SCREENSHOT_BYTES + 1)
            except OSError:
                raise BrowserAttachmentError(
                    "browser_screenshot_failed",
                    "The Playwright Extension did not produce a screenshot.",
                ) from None
            finally:
                path.unlink(missing_ok=True)
            if len(png) > _MAX_SCREENSHOT_BYTES:
                raise BrowserAttachmentError("browser_screenshot_too_large", "The screenshot exceeds 8 MiB.")
            if not png.startswith(b"\x89PNG\r\n\x1a\n"):
                raise BrowserAttachmentError("browser_screenshot_failed", "The screenshot is not a PNG image.")
            return png

    async def type_text(self, target: str, text: str) -> str:
        """Fill a snapshot reference without pressing Enter."""
        if len(text) > _MAX_INPUT_CHARS:
            raise BrowserAttachmentError("browser_input_too_large", "Text exceeds 20,000 characters.")
        await self._input("browser_type", target, {"text": text, "submit": False})
        return f"Filled {target}."

    async def aclose(self) -> None:
        """Release this connection and let Chrome keep the user's tab open."""
        async with self._lock:
            await self._disconnect()

    async def _input(self, tool: str, target: str, arguments: dict[str, JsonValue]) -> None:
        async with self._lock:
            connection = self._require_connection()
            if target not in self._refs:
                raise BrowserAttachmentError(
                    "browser_invalid_reference",
                    "Use a visible element snapshot reference from the last snapshot.",
                )
            await self._check_current_tab(connection)
            await self._call(connection, tool, {"target": target, **arguments}, mutation=True)
            try:
                await self._check_current_tab(connection)
            except BrowserAttachmentError as error:
                raise BrowserAttachmentError(
                    error.code,
                    f"The browser received the input. {error}",
                    outcome_unknown=True,
                ) from None

    def _require_connection(self) -> McpConnection:
        if self._connection is None:
            raise BrowserAttachmentError("browser_attachment_required", _SELECT_TAB)
        return self._connection

    async def _check_current_tab(self, connection: McpConnection) -> BrowserPage:
        try:
            page = _selected_page(await self._call(connection, "browser_tabs", {"action": "list"}))
            if _origin(page.url) == self._origin:
                return page
        except (ValueError, BrowserAttachmentError):
            pass
        await self._disconnect()
        raise BrowserAttachmentError("browser_shared_tab_changed", _RESHARE_TAB)

    async def _disconnect(self) -> None:
        resources, self._resources = self._resources, None
        self._connection = None
        self._scratch = None
        self._origin = None
        self._refs.clear()
        if resources is not None:
            await resources.aclose()

    @asynccontextmanager
    async def _open_connection(self) -> AsyncIterator[tuple[McpConnection, Path]]:
        root = self._dependency_path
        node = root / "playwright" / "driver" / "node"
        entrypoint = root / "node_modules" / "@playwright" / "mcp" / "cli.js"
        if not node.is_file() or not os.access(node, os.X_OK) or not entrypoint.is_file():
            raise BrowserAttachmentError(
                "browser_attachment_unavailable",
                "The Browser plugin is missing its Playwright attachment runtime.",
            )
        args = [str(entrypoint), *_FLAGS]
        if self._profile is not None:
            args.extend(("--profile-dir-name", self._profile))

        async def start(resources: AsyncExitStack) -> McpConnection:
            errlog = resources.enter_context(open(os.devnull, "w", encoding="utf-8"))
            # Python MCP inherits six conventional keys. Override all of them. Chrome's
            # home directory remains available to upstream's profile discovery.
            params = StdioServerParameters(
                command=str(node),
                args=args,
                cwd=scratch,
                env={
                    "HOME": str(Path.home()),
                    "PATH": "/usr/bin:/bin",
                    "TMPDIR": scratch,
                    "LOGNAME": "",
                    "USER": "",
                    "SHELL": "/bin/sh",
                    "TERM": "dumb",
                },
            )
            read, write = await resources.enter_async_context(stdio_client(params, errlog=errlog))
            session = await resources.enter_async_context(ClientSession(read, write))
            await session.initialize()
            return McpConnection("praxis-browser-attachment", session, ())

        async with AsyncExitStack() as resources:
            # The extension relay uses Unix sockets internally. macOS's default
            # per-user temp path can exceed the socket address limit.
            scratch = resources.enter_context(TemporaryDirectory(prefix="praxis-browser-", dir="/tmp"))
            try:
                with sdk_diagnostic_scope():
                    connection = await resources.enter_async_context(
                        owned_connection(
                            "praxis-browser-attachment",
                            start,
                            startup_timeout_seconds=15.0,
                            close_timeout_seconds=5.0,
                        )
                    )
            except Exception:
                raise BrowserAttachmentError(
                    "browser_attachment_unavailable",
                    "Could not start the Browser plugin attachment runtime.",
                ) from None
            yield connection, Path(scratch)

    @staticmethod
    async def _call(
        connection: McpConnection,
        tool: str,
        arguments: dict[str, JsonValue],
        *,
        consent: bool = False,
        mutation: bool = False,
    ) -> str:
        timeout = _CONSENT_TIMEOUT_SECONDS if consent else _ACTION_TIMEOUT_SECONDS
        try:
            async with asyncio.timeout(timeout):
                with sdk_diagnostic_scope():
                    result = await connection.call_tool(tool, arguments)
        except TimeoutError:
            code = "browser_attachment_consent_timeout" if consent else "browser_attachment_timeout"
            message = _SELECT_TAB if consent else "The Playwright Extension did not respond in time."
            raise BrowserAttachmentError(code, message, outcome_unknown=mutation) from None
        except Exception:
            raise BrowserAttachmentError(
                "browser_attachment_disconnected",
                "The Playwright Extension connection was interrupted.",
                outcome_unknown=mutation,
            ) from None
        text = "\n".join(item.text for item in result.content if isinstance(item, TextContent))
        if result.isError:
            if consent and "Playwright Extension not found" in text:
                raise BrowserAttachmentError(
                    "browser_extension_missing",
                    "Install the official Playwright Extension in the Chrome profile.",
                )
            if consent:
                raise BrowserAttachmentError("browser_attachment_not_granted", _SELECT_TAB)
            raise BrowserAttachmentError(
                "browser_attachment_action_failed",
                "The Playwright Extension could not complete the browser command.",
                outcome_unknown=mutation,
            )
        return text


def _selected_page(text: str) -> BrowserPage:
    # The pinned upstream tabs tool renders one line per tab under its Result header.
    prefix = "### Result\n- 0: (current) ["
    if not text.startswith(prefix) or not text.endswith(")") or len(text.splitlines()) != 2:
        raise ValueError("expected one selected tab")
    title, sep, url = text[len(prefix) : -1].rpartition("](")
    if not sep:
        raise ValueError("expected tab title and URL")
    _origin(url)
    return BrowserPage(url=url, title=title)


def _origin(url: str) -> tuple[str, str, int]:
    parsed = urlsplit(url)
    if parsed.scheme not in {"http", "https"} or parsed.hostname is None or parsed.username is not None:
        raise ValueError("expected an HTTP(S) tab")
    port = parsed.port
    if port is None:
        port = 443 if parsed.scheme == "https" else 80
    return parsed.scheme, parsed.hostname, port
