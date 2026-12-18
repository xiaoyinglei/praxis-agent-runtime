"""Model tools for official browser plugin sessions."""

from __future__ import annotations

import asyncio
import importlib
import json
from collections.abc import Awaitable, Callable, Mapping
from contextlib import suppress
from pathlib import Path
from types import ModuleType
from typing import Any, cast
from uuid import uuid4

from praxis.adapters.browser_plugin.local import BrowserSessionError, LocalBrowser, load_playwright, local_origin
from praxis.protocol.json import JsonValue
from praxis.protocol.sandbox import ToolExecContext
from praxis.protocol.tools import (
    CancellationMode,
    InterruptBehavior,
    ResolvedUse,
    ResultStatus,
    Tool,
    ToolContentBlock,
    ToolDefinition,
    ToolEffect,
    ToolResult,
    ToolTarget,
    ToolValidationError,
    json_schema_input,
)

_NETWORK = frozenset({ToolEffect.NETWORK})
_Action = Callable[[Mapping[str, JsonValue]], Awaitable[dict[str, JsonValue]]]
_SaveScreenshot = Callable[[bytes], tuple[str, str]]


def _schema(properties: Mapping[str, JsonValue], required: tuple[str, ...] = ()) -> dict[str, JsonValue]:
    return {"type": "object", "properties": properties, "required": required, "additionalProperties": False}


def _string(max_length: int) -> dict[str, JsonValue]:
    return {"type": "string", "minLength": 1, "maxLength": max_length}


class BrowserTools:
    """Own one local Chrome context or one explicitly shared Chrome tab."""

    def __init__(
        self, *, dependencies: Callable[[], Path | None], save_screenshot: _SaveScreenshot,
        authorize: Callable[[str], None] | None = None,
        admit_shared_tab: Callable[[str], None] | None = None,
    ) -> None:
        self._dependencies = dependencies
        self._save_screenshot = save_screenshot
        self._authorize = authorize
        self._admit_shared_tab = admit_shared_tab
        self._local = LocalBrowser(api_loader=self._load_api, enabled=lambda: dependencies() is not None)
        self._attachment: Any = None
        self._target: str | None = None
        self._page_binding = ""
        self._monitor: asyncio.Task[None] | None = None
        self._lock = asyncio.Lock()

    def _load_api(self) -> ModuleType:
        return load_playwright(self._dependency_path())

    def _dependency_path(self) -> Path:
        dependency_path = self._dependencies()
        if dependency_path is None:
            raise BrowserSessionError(
                "browser_plugin_disabled", "Enable the browser plugin with `agent plugin enable browser`.",
            )
        return dependency_path

    async def _watch_enabled(self) -> None:
        while self._dependencies() is not None:
            await asyncio.sleep(0.5)
        async with self._lock:
            await self._close_page()

    async def _close_page(self) -> None:
        self._target = None
        self._page_binding = ""
        attachment, self._attachment = self._attachment, None
        try:
            if attachment is not None:
                await attachment.aclose()
        finally:
            await self._local.aclose()

    async def aclose(self) -> None:
        monitor, self._monitor = self._monitor, None
        if monitor is not None:
            monitor.cancel()
            with suppress(asyncio.CancelledError):
                await monitor
        async with self._lock:
            await self._close_page()

    def tools(self) -> tuple[Tool, ...]:
        return (
            self._tool(
                "browser_open",
                "Open an HTTP localhost or loopback development page in system Chrome. "
                "Use web_fetch with render=true to read a public JavaScript page.",
                _schema({"url": _string(2_048), "visible": {"type": "boolean"}}, ("url",)),
                self._open,
                idempotent=True,
            ),
            self._tool(
                "browser_inspect", "Read the active browser page, controls, and recent console messages.",
                _schema({}), self._inspect, idempotent=True,
            ),
            self._tool(
                "browser_interact",
                "Click, fill, or press a key on the active page. For a local page use the exact accessibility "
                "role and name from browser_inspect. For a shared tab use its exact returned ref. "
                "Only set wait_for for known exact text on a local page. Omit it for unknown results and read "
                "the returned page snapshot.",
                _schema({
                    "action": {"enum": ("click", "fill", "press")},
                    "role": _string(40), "name": _string(500), "ref": _string(60),
                    "value": _string(4_000), "wait_for": _string(500),
                }, ("action",)),
                self._interact,
                idempotent=False,
            ),
            self._tool(
                "browser_screenshot", "Save a screenshot of the active browser page as a local artifact.",
                _schema({}), self._screenshot, idempotent=True,
            ),
            self._tool(
                "browser_share",
                "Ask the user to select an existing Chrome tab using the official Playwright Extension. "
                "Use this only when the user asks to work in one of their existing Chrome tabs.",
                _schema({}), self._share, idempotent=False, timeout=145,
            ),
        )

    def _tool(
        self, name: str, description: str, schema: Mapping[str, JsonValue],
        action: _Action, *, idempotent: bool, timeout: float = 40,
    ) -> Tool:
        validate_schema = json_schema_input(schema)

        def validate(arguments: Mapping[str, JsonValue]) -> Mapping[str, JsonValue]:
            result = validate_schema(arguments)
            if name == "browser_open":
                try:
                    local_origin(cast("str", result["url"]))
                except ValueError as exc:
                    raise ToolValidationError(path="$.url", message=str(exc)) from None
            return result

        def use(arguments: Mapping[str, JsonValue]) -> ResolvedUse:
            target = cast("str", arguments["url"]) if name == "browser_open" else self._target
            if name == "browser_share":
                return ResolvedUse(_NETWORK, ())
            if target is None:
                return ResolvedUse(frozenset(), ())
            targets: tuple[ToolTarget, ...] = (ToolTarget("url", target),)
            if name != "browser_open":
                targets = (*targets, ToolTarget("browser_page", self._page_binding))
            return ResolvedUse(_NETWORK, targets)

        async def run(arguments: Mapping[str, JsonValue], _ctx: ToolExecContext) -> ToolResult:
            async with self._lock:
                try:
                    self._dependency_path()
                    if self._monitor is None or self._monitor.done():
                        self._monitor = asyncio.create_task(self._watch_enabled())
                    target = next((t.value for t in use(arguments).targets if t.kind == "url"), None)
                    if target is not None and self._authorize is not None:
                        self._authorize(target)
                    data = await action(arguments)
                except BrowserSessionError as exc:
                    return _error(name, exc.code, str(exc))
                except ValueError as exc:
                    return _error(name, "invalid_browser_request", str(exc))
                except Exception as exc:
                    code = getattr(exc, "code", None)
                    if isinstance(code, str):
                        return _error(name, code, str(exc), uncertain=getattr(exc, "outcome_unknown", False) is True)
                    uncertain = name == "browser_interact"
                    return _error(
                        name, "browser_outcome_unknown" if uncertain else "browser_failed",
                        "Chrome did not confirm the action. Inspect the current page before retrying."
                        if uncertain else "Chrome did not return the requested page evidence.",
                        uncertain=uncertain,
                    )
                content = (ToolContentBlock(type="text", data={"text": json.dumps(data, ensure_ascii=False)}),)
                if data.get("wait_timed_out") is True:
                    return ToolResult(
                        "pending", name, content, status=ResultStatus.ERROR, is_error=True,
                        error_code="browser_wait_timeout", metadata=data,
                        error_message="Input dispatched. Exact text wait timed out. Check snapshot before retrying.",
                    )
                return ToolResult("pending", name, content, metadata=data)

        return Tool(
            discovery_group="browser", search_hint="live pages inspect interact screenshot 浏览器 交互 截图",
            active=lambda: bool(self._page_binding),
            definition=ToolDefinition(name, description, schema), validate_input=validate, run=run,
            static_effects=_NETWORK, resolve_use=use, idempotent=idempotent, concurrency_safe=False,
            cancellation_mode=CancellationMode.REMOTE_BEST_EFFORT, interrupt_behavior=InterruptBehavior.CANCEL,
            timeout_seconds=timeout, max_model_output_bytes=32_000, approval_binding="browser-plugin-v1",
        )

    async def _open(self, arguments: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
        if self._attachment is not None:
            await self._close_page()
        self._target = None
        self._page_binding = ""
        url = cast("str", arguments["url"])
        result = await self._local.open(url, visible=arguments.get("visible") is True)
        self._target = url
        self._page_binding = uuid4().hex
        return cast("dict[str, JsonValue]", result)

    def _require_page(self) -> None:
        if self._target is None:
            raise BrowserSessionError("browser_page_missing", "Open or share a page before making this browser call.")

    async def _inspect(self, _arguments: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
        self._require_page()
        if self._attachment is not None:
            return {"url": self._target, "snapshot": await self._attachment.snapshot()}
        return cast("dict[str, JsonValue]", await self._local.inspect())

    async def _interact(self, arguments: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
        self._require_page()
        action = cast("str", arguments["action"])
        value = cast("str | None", arguments.get("value"))
        if self._attachment is not None:
            ref = cast("str | None", arguments.get("ref"))
            if ref is None or action == "press":
                raise ValueError("On a shared tab supply a snapshot ref and use click or fill.")
            if action == "fill" and value is None:
                raise ValueError("Fill requires a value.")
            result = (
                await self._attachment.click(ref)
                if action == "click" else await self._attachment.type_text(ref, value)
            )
            return {"url": self._target, "snapshot": result}
        role, name = cast("str | None", arguments.get("role")), cast("str | None", arguments.get("name"))
        if role is None or name is None:
            raise ValueError("Supply the role and name of a control from the local page.")
        result = await self._local.interact(
            action, role, name, value=value, wait_for=cast("str | None", arguments.get("wait_for")),
        )
        return cast("dict[str, JsonValue]", result)

    async def _screenshot(self, _arguments: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
        self._require_page()
        data = (
            await self._attachment.screenshot()
            if self._attachment is not None else await self._local.screenshot()
        )
        if len(data) > 6_000_000:
            raise BrowserSessionError("browser_screenshot_too_large", "The screenshot exceeds the 6 MB limit.")
        digest, location = self._save_screenshot(data)
        return {"url": self._target, "image": location, "artifact_digest": digest, "mime_type": "image/png"}

    async def _share(self, _arguments: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
        await self._close_page()
        attachment_module = importlib.import_module("praxis.adapters.browser_plugin.attachment")
        attachment = attachment_module.BrowserAttachment(self._dependency_path())
        try:
            page = await attachment.connect()
            if self._admit_shared_tab is not None:
                self._admit_shared_tab(page.url)
        except BaseException:
            await attachment.aclose()
            raise
        self._attachment = attachment
        self._target = page.url
        self._page_binding = uuid4().hex
        return {"url": page.url, "title": page.title, "shared": True}


def _error(name: str, code: str, message: str, *, uncertain: bool = False) -> ToolResult:
    return ToolResult(
        tool_call_id="pending", tool_name=name,
        status=ResultStatus.OUTCOME_UNKNOWN if uncertain else ResultStatus.ERROR,
        is_error=True, error_code=code, error_message=message[:500],
    )
