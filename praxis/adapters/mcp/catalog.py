"""MCP ``tools/list`` 完整目录:分页、资源上限与全或无发布(T16 交接;T17)。

逐条移植旧 ``agent_runtime/runtime/mcp.py:522-549`` 的 ``_list_all_tools``
(审查点名的正确设计):

- **cursor 续取**:首页无参,后续页用 ``PaginatedRequestParams(cursor=...)``;
  ``nextCursor`` 为 None 才是终点。
- **全或无**:任何一页越界/畸形都直接抛 ``ValueError``,绝不把第一页的
  半成品目录交给调用方(部分目录会让多页 server 的工具静默消失)。
- **资源上限**(逐字):``_MAX_CATALOG_TOOLS=4096``、
  ``_MAX_CATALOG_PAGES=256``、``_MAX_CATALOG_BYTES=4 MiB``。字节口径是
  ``tool.model_dump_json()`` 的 UTF-8 长度(旧实现同源)。
- **重复工具名拒绝**:跨页同名即错(同名工具会让 canonical 名碰撞)。
- **重复/空 cursor 拒绝**:``nextCursor`` 指向已请求过的 cursor 或空串,
  说明 server 在打转;立即拒绝而不是无限循环。

本模块只做目录读取,不建连接、不做策略判定(T19 的 manager 负责逐 server
捕获异常并转 ``mcp_server_unavailable``)。
"""

from __future__ import annotations

import json
import os
import stat
import tempfile
import time
from collections.abc import Callable, Collection
from contextlib import suppress
from pathlib import Path

from mcp.client.session import ClientSession
from mcp.types import ListToolsResult, PaginatedRequestParams
from mcp.types import Tool as McpTool

from praxis.adapters.mcp.config import catalog_snapshot_path

_MAX_CATALOG_TOOLS = 4096
_MAX_CATALOG_PAGES = 256
_MAX_CATALOG_BYTES = 4 * 1024 * 1024
_CACHE_TTL_SECONDS = 300


def _private_directory(path: Path) -> None:
    metadata = path.stat(follow_symlinks=False)
    if not stat.S_ISDIR(metadata.st_mode) or metadata.st_uid != os.getuid() or metadata.st_mode & 0o077:
        raise ValueError("MCP catalog directory must be private and user-owned")


def _read_snapshot(path: Path) -> dict[str, object]:
    _private_directory(path.parent)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        metadata = os.fstat(stream.fileno())
        if (
            not stat.S_ISREG(metadata.st_mode) or metadata.st_uid != os.getuid()
            or metadata.st_mode & 0o077 or metadata.st_nlink != 1
        ):
            raise ValueError("MCP catalog must be a private file")
        raw = stream.read(_MAX_CATALOG_BYTES + 1)
    if len(raw) > _MAX_CATALOG_BYTES:
        raise ValueError("MCP catalog exceeds the size limit")
    document = json.loads(raw)
    if not isinstance(document, dict):
        raise ValueError("invalid MCP catalog")
    return document


def read_catalog_snapshot(name: str, identity: str) -> tuple[McpTool, ...] | None:
    try:
        document = _read_snapshot(catalog_snapshot_path(name))
        observed = document.get("observed")
        tools = document.get("tools")
        if (
            document.get("identity") != identity or type(observed) not in (float, int)
            or not isinstance(observed, (float, int)) or not 0 <= time.time() - observed < _CACHE_TTL_SECONDS
            or not isinstance(tools, list) or len(tools) > _MAX_CATALOG_TOOLS
        ):
            return None
        return tuple(McpTool.model_validate(tool) for tool in tools)
    except (OSError, ValueError, OverflowError, RecursionError):
        return None


def write_catalog_snapshot(
    name: str, identity: str, observed: float, tools: tuple[McpTool, ...], secrets: Collection[str],
) -> None:
    path = catalog_snapshot_path(name)
    data = []
    for tool in tools:
        schema = tool.model_dump(mode="json", include={"name", "description", "inputSchema", "annotations"})
        if annotations := schema.get("annotations"):
            schema["annotations"] = {
                key: annotations[key] for key in ("readOnlyHint", "destructiveHint", "idempotentHint")
                if key in annotations
            }
        data.append(schema)
    document = json.dumps(
        {"identity": identity, "observed": observed, "tools": data},
        ensure_ascii=False, separators=(",", ":"), allow_nan=False,
    )
    if any(secret and json.dumps(secret, ensure_ascii=False)[1:-1] in document for secret in secrets):
        return
    wire = document.encode()
    if len(wire) > _MAX_CATALOG_BYTES:
        return
    pending: Path | None = None
    try:
        path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        _private_directory(path.parent)
        with suppress(OSError, ValueError, RecursionError):
            previous = _read_snapshot(path).get("observed")
            if isinstance(previous, (float, int)) and observed < previous <= time.time():
                return
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            pending = Path(stream.name)
            stream.write(wire)
        os.replace(pending, path)
    except (OSError, ValueError):
        pass
    finally:
        if pending is not None:
            with suppress(OSError):
                pending.unlink(missing_ok=True)


async def list_all_tools(
    session: ClientSession, *, authorize_discovery: Callable[[], None] | None = None,
) -> tuple[McpTool, ...]:
    """取回**完整且受上限约束**的工具目录;失败绝不返回部分页。

    Raises:
        ValueError: 重复工具名、重复/空 cursor、工具数/字节数/页数越界。
    """
    tools: list[McpTool] = []
    names: set[str] = set()
    cursors: set[str] = set()
    cursor: str | None = None
    size = 0
    for _ in range(_MAX_CATALOG_PAGES):
        if authorize_discovery is not None:
            authorize_discovery()
        page: ListToolsResult = (
            await session.list_tools()
            if cursor is None
            else await session.list_tools(params=PaginatedRequestParams(cursor=cursor))
        )
        for tool in page.tools:
            if tool.name in names:
                raise ValueError("MCP tools/list returned a duplicate tool name")
            names.add(tool.name)
            size += len(tool.model_dump_json().encode("utf-8"))
            if len(names) > _MAX_CATALOG_TOOLS or size > _MAX_CATALOG_BYTES:
                raise ValueError("MCP tools/list exceeded the catalog resource limit")
            tools.append(tool)
        cursor = page.nextCursor
        if cursor is None:
            return tuple(tools)
        if not cursor or cursor in cursors:
            raise ValueError("MCP tools/list returned a repeated or empty cursor")
        cursors.add(cursor)
    raise ValueError("MCP tools/list exceeded the catalog page limit")


__all__ = [
    "_MAX_CATALOG_BYTES",
    "_MAX_CATALOG_PAGES",
    "_MAX_CATALOG_TOOLS",
    "list_all_tools",
]
