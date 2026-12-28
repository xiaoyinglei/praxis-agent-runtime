"""Build the MCP tool catalog and own its connections.

Filter each configured server before discovery. Stdio runs inside its
compiled sandbox. Approved HTTP servers can reuse a local catalog and
connect on first use. A connection failure is local to its server.
The execution pipeline still authorizes each individual call.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from collections.abc import Awaitable, Callable, Mapping
from contextlib import AsyncExitStack
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Literal, cast

from praxis.adapters.mcp._errors import bounded_message, diagnostic_message
from praxis.adapters.mcp._errors import redact_secrets as _redact
from praxis.adapters.mcp.catalog import read_catalog_snapshot, write_catalog_snapshot
from praxis.adapters.mcp.config import (
    HttpServerConfig,
    McpServerConfig,
    StdioServerConfig,
    config_sha256,
    load_mcp_configs,
    resolve_mcp_config_path,
)
from praxis.adapters.mcp.descriptors import mcp_failure_result, mcp_tools_for_connection, mcp_tools_for_snapshot
from praxis.adapters.mcp.http_transport import http_catalog_identity, owned_http_connection
from praxis.adapters.mcp.lifecycle import McpConnection, owned_stdio_connection
from praxis.adapters.mcp.names import (
    canonical_tool_name,
    global_wildcard,
    server_wildcard,
)
from praxis.adapters.sandbox.base import probe_backend
from praxis.adapters.sandbox.compile import finalize_sandbox
from praxis.protocol.json import JsonValue
from praxis.protocol.permission import PermissionContext
from praxis.protocol.policy import (
    PermissionPolicy,
    PolicyVerdict,
    ResolvedPolicy,
    network_decision,
    resolve_policy,
    tool_decision,
)
from praxis.protocol.sandbox import EnvBuilder, SandboxSpec, ToolExecContext
from praxis.protocol.tools import ResolvedUse, Tool, ToolEffect, ToolReturn, ToolTarget

logger = logging.getLogger(__name__)

type SandboxCompiler = Callable[[PermissionContext, ResolvedUse, Path], SandboxSpec]

_SKIPPED = "mcp_server_skipped"
_UNAVAILABLE = "mcp_server_unavailable"
_CLOSE_TIMEOUT_SECONDS = 5.0
# 环境/header 展开值进入诊断前的兜底 redact 门槛:短值(如 "C.UTF-8")
# 出现在异常文本里属于正常噪声,重写它只会让诊断更难读。


@dataclass(frozen=True, slots=True)
class McpServerStatus:
    """一个 server 的 connect 结果(成功/策略跳过/不可用三类之一)。"""

    server_name: str
    transport: Literal["stdio", "http"]
    connected: bool
    tool_count: int = 0
    diagnostic_code: str | None = None
    diagnostic_message: str | None = None
    cached: bool = False


class _DeferredHttp:
    """One on-demand owner for a trusted catalog, with no replay after a tool error."""

    def __init__(
        self,
        open_tools: Callable[[], Awaitable[tuple[dict[str, Tool], AsyncExitStack]]],
        authorize: Callable[[], None],
        initial: tuple[dict[str, Tool], AsyncExitStack] | None = None,
    ) -> None:
        self._open_tools = open_tools
        self._authorize = authorize
        self._lock = asyncio.Lock()
        self._active = initial
        self._opening: asyncio.Task[tuple[dict[str, Tool], AsyncExitStack] | None] | None = None
        self._closed = False

    async def _open(self) -> tuple[dict[str, Tool], AsyncExitStack] | None:
        try:
            self._active = await self._open_tools()
        except Exception:
            return None
        finally:
            self._opening = None
        return self._active

    async def run(
        self,
        name: str,
        binding: str,
        arguments: Mapping[str, JsonValue],
        ctx: ToolExecContext,
    ) -> ToolReturn:
        try:
            self._authorize()
        except ValueError:
            return mcp_failure_result(name, "mcp_config_changed", "config changed; reconnect")
        try:
            async with self._lock:
                if self._closed:
                    raise ValueError("closed")
                if self._active is None:
                    if self._opening is None:
                        self._opening = asyncio.create_task(self._open())
                    opening = self._opening
                else:
                    opening = None
                active = self._active
            if opening is not None:
                active = await asyncio.shield(opening)
            if active is None:
                raise ValueError("unavailable")
        except Exception:
            return mcp_failure_result(name, "mcp_server_unavailable", "MCP connection could not be opened")
        tools, stack = active
        tool = tools.get(name)
        if tool is None or tool.approval_binding != binding:
            return mcp_failure_result(name, "mcp_catalog_changed", "MCP catalog changed; reopen the session")
        result = await cast(Awaitable[ToolReturn], tool.run(arguments, ctx))
        if result.error and result.error.code == "mcp_transport_failed":
            async with self._lock:
                if self._active is not None and self._active[1] is stack:
                    self._active = None
                    await stack.aclose()
        return result

    async def aclose(self) -> None:
        async with self._lock:
            self._closed = True
            if self._opening is not None:
                self._opening.cancel()
                await asyncio.gather(self._opening, return_exceptions=True)
            if self._active is not None:
                active, self._active = self._active, None
                await active[1].aclose()


class McpBundle:
    """A snapshot of projected tools, per-server status and owned resources.

    Concurrent close calls share one shielded teardown. A cancelled waiter can
    retry without closing a running connection twice.
    """

    def __init__(
        self,
        tools: tuple[Tool, ...],
        statuses: tuple[McpServerStatus, ...],
        *,
        _stacks: tuple[AsyncExitStack, ...] = (),
        _specs: tuple[SandboxSpec, ...] = (),
        _workspace: Path | None = None,
    ) -> None:
        self.tools = tools
        self.statuses = statuses
        self._stacks = _stacks
        self._specs = _specs
        self._workspace = _workspace
        self._closed = False
        self._closing: asyncio.Task[None] | None = None

    async def aclose(self) -> None:
        """关闭全部连接与沙箱产物;**重复/并发调用安全**。

        stdout/进程组回收由 owner task 的 ``owned_connection`` 完成;这里只
        按逆序关栈,并在栈关闭后逐个 ``finalize_sandbox``。单个栈清理失败只
        记类型名日志(不展开原始异常文本——它可能含配置展开值),不让一个坏
        server 阻止其余收尾。
        """
        if self._closed:
            return
        if self._closing is None:
            self._closing = asyncio.ensure_future(self._teardown())
        # shield:调用方被取消时 teardown 继续;并发调用者 await 同一个任务。
        await asyncio.shield(self._closing)

    async def _teardown(self) -> None:
        try:
            for stack in reversed(self._stacks):
                try:
                    await stack.aclose()
                except Exception as error:  # noqa: BLE001 — 一个 server 不得阻塞其余
                    # Exception text may contain expanded credentials.
                    logger.warning("MCP connection teardown failed: %s", type(error).__name__)
            workspace = self._workspace if self._workspace is not None else Path.cwd()
            for spec in self._specs:
                try:
                    finalize_sandbox(spec, workspace)
                except Exception as error:  # noqa: BLE001 — finalize 自身不抛
                    logger.warning("MCP sandbox cleanup failed: %s", type(error).__name__)
            self._closed = True
        finally:
            # 任务被取消时 _closed 仍未置位;清空让后续 aclose 重试。
            self._closing = None


async def connect_mcp_servers(
    workspace: Path,
    *,
    policy: PermissionPolicy | None = None,
    sandbox_compiler: SandboxCompiler,
    env_builder: EnvBuilder,
    network_verdict_at_connect: Callable[[str], PolicyVerdict] | None = None,
    close_timeout_seconds: float = _CLOSE_TIMEOUT_SECONDS,
    ceilings: tuple[PermissionPolicy, ...] = (),
    authorize_discovery: Callable[[], None] | None = None,
    use_http_catalog: bool = False,
    refresh_catalog: bool = False,
) -> McpBundle:
    """Collect tool definitions from the trusted workspace configuration.

    A missing default configuration yields an empty bundle. Invalid configuration
    raises ValueError before any connection. Each HTTP endpoint needs a network
    grant under the declared policy and every ceiling. Reusing an HTTP catalog
    defers connection until the first call. Before dispatch, the live tool
    must match the approval binding recorded in the snapshot.
    The caller supplies the sandbox compiler, child environment and authority
    checks and owns the returned bundle.
    """
    root = workspace.expanduser().resolve()
    snapshot = policy if policy is not None else PermissionPolicy()
    config_path = resolve_mcp_config_path(root)
    if config_path is None:
        return McpBundle((), ())
    discovery_revision = config_sha256(config_path)
    configs = load_mcp_configs(root, config_path)
    resolved = resolve_policy(snapshot, root)
    limits = tuple(resolve_policy(ceiling, root) for ceiling in ceilings)
    permissions = PermissionContext(
        workspace=str(root),
        policy=snapshot,
        mode=snapshot.approval,
        sandbox=probe_backend(),
        ceilings=ceilings,
    )

    def verdict_for(url: str) -> PolicyVerdict:
        base = network_verdict_at_connect(url) if network_verdict_at_connect else network_decision(resolved, url)
        decisions = (base, *(network_decision(limit, url) for limit in limits))
        if "deny" in decisions:
            return "deny"
        return "ask" if "ask" in decisions else "allow"

    def sha_provider() -> str:
        """Re-read the configuration digest to detect changes after discovery."""
        return config_sha256(config_path)

    def authorize_http() -> None:
        if authorize_discovery is not None:
            authorize_discovery()
        if resolve_mcp_config_path(root) != config_path or sha_provider() != discovery_revision:
            raise ValueError("MCP configuration changed; reconnect to continue")

    def visible_http_tools(candidates: tuple[Tool, ...]) -> tuple[Tool, ...]:
        return tuple(
            tool for tool in candidates
            if all(tool_decision(layer, tool.definition.name) != "deny" for layer in (resolved, *limits))
        )

    async def open_catalog(config: HttpServerConfig, opener: Callable[
        ..., Awaitable[tuple[McpConnection, AsyncExitStack, SandboxSpec | None]],
    ]) -> tuple[tuple[Tool, ...], AsyncExitStack, str]:
        observed = time.time()
        identity = await asyncio.to_thread(http_catalog_identity, config, discovery_revision)
        connection, stack, _ = await opener(catalog_binding=(discovery_revision, identity))
        try:
            authorize_http()
            if await asyncio.to_thread(http_catalog_identity, config, discovery_revision) != identity:
                raise ValueError("MCP credentials changed during discovery")
            server_tools = mcp_tools_for_connection(
                connection, config, config_sha_provider=sha_provider, catalog_identity=identity,
            )
            await asyncio.to_thread(
                write_catalog_snapshot, config.name, identity,
                observed, connection.tools, connection.diagnostic_secrets,
            )
        except BaseException:
            await _close_local(stack, None, root)
            raise
        return visible_http_tools(server_tools), stack, identity

    async def open_cached(
        config: HttpServerConfig,
        identity: str,
        opener: Callable[..., Awaitable[tuple[McpConnection, AsyncExitStack, SandboxSpec | None]]],
    ) -> tuple[dict[str, Tool], AsyncExitStack]:
        if await asyncio.to_thread(http_catalog_identity, config, discovery_revision) != identity:
            raise ValueError("MCP credentials changed; reopen the session")
        discovered, stack, _ = await open_catalog(config, opener)
        return {tool.definition.name: tool for tool in discovered}, stack

    tools: list[Tool] = []
    statuses: list[McpServerStatus] = []
    stacks: list[AsyncExitStack] = []
    specs: list[SandboxSpec] = []

    def check_authority() -> None:
        if authorize_discovery is not None:
            authorize_discovery()

    try:
        for config in configs:
            check_authority()
            transport: Literal["stdio", "http"] = (
                "http" if isinstance(config, HttpServerConfig) else "stdio"
            )
            skip_reason = next(
                (reason for layer in (resolved, *limits) if (reason := _skip_reason(config, layer)) is not None),
                None,
            )
            if skip_reason is not None:
                statuses.append(
                    McpServerStatus(
                        server_name=config.name,
                        transport=transport,
                        connected=False,
                        diagnostic_code=_SKIPPED,
                        diagnostic_message=skip_reason,
                    )
                )
                continue
            stack: AsyncExitStack | None = None
            spec: SandboxSpec | None = None
            secrets = set(_config_secrets(config))
            authorize_connection = authorize_http if isinstance(config, HttpServerConfig) and (
                config.oauth or use_http_catalog
            ) else authorize_discovery
            try:
                opener = partial(
                    _open_one,
                    config,
                    root=root,
                    permissions=permissions,
                    sandbox_compiler=sandbox_compiler,
                    env_builder=env_builder,
                    network_verdict_at_connect=verdict_for,
                    close_timeout_seconds=close_timeout_seconds,
                    authorize_discovery=authorize_connection,
                    diagnostic_secrets=secrets,
                )
                if isinstance(config, HttpServerConfig) and use_http_catalog:
                    authorize_http()
                    identity = await asyncio.to_thread(http_catalog_identity, config, discovery_revision)
                    catalog = None if refresh_catalog else await asyncio.to_thread(
                        read_catalog_snapshot, config.name, identity,
                    )
                    if catalog is not None and verdict_for(config.url) == "allow":
                        lazy = _DeferredHttp(partial(open_cached, config, identity, opener), authorize_http)
                        try:
                            cached = mcp_tools_for_snapshot(
                                catalog, config, config_sha_provider=sha_provider, run_cached=lazy.run,
                                catalog_identity=identity,
                            )
                        except ValueError:
                            pass
                        else:
                            cached = visible_http_tools(cached)
                            stack = AsyncExitStack()
                            stack.push_async_callback(lazy.aclose)
                            stacks.append(stack)
                            check_authority()
                            tools.extend(cached)
                            statuses.append(McpServerStatus(config.name, "http", False, len(cached), cached=True))
                            continue
                    discovered, owner_stack, identity = await open_catalog(config, opener)
                    lazy = _DeferredHttp(
                        partial(open_cached, config, identity, opener), authorize_http,
                        initial=({tool.definition.name: tool for tool in discovered}, owner_stack),
                    )
                    stack = AsyncExitStack()
                    stack.push_async_callback(lazy.aclose)
                    server_tools = tuple(
                        replace(tool, run=partial(lazy.run, tool.definition.name, tool.approval_binding or ""))
                        for tool in discovered
                    )
                else:
                    connection, stack, spec = await opener()
                    server_tools = mcp_tools_for_connection(connection, config, config_sha_provider=sha_provider)
            except Exception as error:  # noqa: BLE001 — 逐 server 隔离
                if stack is not None:
                    await _close_local(stack, spec, root)
                check_authority()
                def redact(text: str, _secrets: set[str] = secrets) -> str:
                    return _redact(text, _secrets)

                message = diagnostic_message(
                    error,
                    fallback="MCP server unavailable",
                    redact=redact,
                )
                statuses.append(
                    McpServerStatus(
                        server_name=config.name,
                        transport=transport,
                        connected=False,
                        diagnostic_code=_UNAVAILABLE,
                        diagnostic_message=message,
                    )
                )
                logger.warning("MCP server %s unavailable: %s", config.name, message)
                continue
            stacks.append(stack)
            if spec is not None:
                specs.append(spec)
            check_authority()
            tools.extend(server_tools)
            statuses.append(
                McpServerStatus(
                    server_name=config.name,
                    transport=transport,
                    connected=True,
                    tool_count=len(server_tools),
                )
            )
    except BaseException:
        # No caller owns the completed stacks until discovery returns its bundle.
        await McpBundle((), (), _stacks=tuple(stacks), _specs=tuple(specs), _workspace=root).aclose()
        raise

    return McpBundle(
        tuple(tools),
        tuple(statuses),
        _stacks=tuple(stacks),
        _specs=tuple(specs),
        _workspace=root,
    )


def _skip_reason(config: McpServerConfig, resolved: ResolvedPolicy) -> str | None:
    """Explain why policy excludes this server before any connection."""
    bounded_name = bounded_message(config.name, fallback="?")
    wildcard_denied = tool_decision(resolved, server_wildcard(config.name))
    if wildcard_denied == "deny":
        wildcard = bounded_message(server_wildcard(config.name), fallback=global_wildcard())
        return bounded_message(
            f"MCP server {bounded_name!r} is denied by the permission policy "
            f"({wildcard}); remove the deny rule to enable it",
            fallback="MCP server skipped: denied by the permission policy",
        )
    if not config.allow_all_tools:
        decisions = [
            tool_decision(resolved, canonical_tool_name(config.name, tool))
            for tool in config.tools_allowlist
        ]
        if decisions and all(decision == "deny" for decision in decisions):
            return bounded_message(
                f"every allowlisted tool of MCP server {bounded_name!r} is denied by the "
                "permission policy; grant at least one "
                f"{server_wildcard(config.name)} rule to enable it",
                fallback="MCP server skipped: all allowlisted tools are denied",
            )
    if isinstance(config, HttpServerConfig):
        verdict = network_decision(resolved, config.url)
        if verdict != "allow":
            return bounded_message(
                f"MCP server {bounded_name!r} requires network allow for its endpoint at "
                f"connect time (got {verdict}); add a NetworkRule with decision allow for "
                "the endpoint host, then reconnect (Q4 discovery preauthorization)",
                fallback="MCP server skipped: endpoint network is not preauthorized",
            )
    return None


async def _open_one(
    config: McpServerConfig,
    *,
    root: Path,
    permissions: PermissionContext,
    sandbox_compiler: SandboxCompiler,
    env_builder: EnvBuilder,
    network_verdict_at_connect: Callable[[str], PolicyVerdict],
    close_timeout_seconds: float,
    authorize_discovery: Callable[[], None] | None = None,
    diagnostic_secrets: set[str] | None = None,
    catalog_binding: tuple[str, str] | None = None,
) -> tuple[McpConnection, AsyncExitStack, SandboxSpec | None]:
    """连接一个 server;成功时栈/spec 的所有权交给调用方(失败由调用方清理)。"""
    stack = AsyncExitStack()
    spec: SandboxSpec | None = None
    try:
        if isinstance(config, StdioServerConfig):
            spec = sandbox_compiler(permissions, _sandbox_use(config, root), root)
            effective = replace(config, cwd=config.cwd or str(root))
            connection = await stack.enter_async_context(
                owned_stdio_connection(
                    effective,
                    workspace=root,
                    sandbox_spec=spec,
                    env_builder=env_builder,
                    close_timeout_seconds=close_timeout_seconds,
                    authorize_discovery=authorize_discovery,
                )
            )
        else:
            connection = await stack.enter_async_context(
                owned_http_connection(
                    config,
                    workspace=root,
                    network_verdict_at_connect=network_verdict_at_connect,
                    close_timeout_seconds=close_timeout_seconds,
                    authorize_discovery=authorize_discovery,
                    diagnostic_secrets=diagnostic_secrets,
                    catalog_binding=catalog_binding,
                )
            )
    except BaseException:
        # 失败只关自己的栈(含已编译的 spec);调用方收到的异常不带泄漏资源。
        await _close_local(stack, spec, root)
        raise
    return connection, stack, spec


def _sandbox_use(config: StdioServerConfig, root: Path) -> ResolvedUse:
    """Bind process and read permissions to the actual command and working directory."""
    return ResolvedUse(
        effects=frozenset({ToolEffect.EXECUTE_PROCESS, ToolEffect.READ_WORKSPACE}),
        targets=(
            ToolTarget(kind="path", value=config.command),
            ToolTarget(kind="path", value=config.cwd or str(root)),
        ),
    )


async def _close_local(
    stack: AsyncExitStack, spec: SandboxSpec | None, workspace: Path
) -> None:
    """单个 server 的局部收尾(失败隔离:绝不抛给其余 server)。"""
    try:
        await stack.aclose()
    except Exception as error:  # noqa: BLE001 — 失败栈的清理同样容忍
        # Exception text may contain expanded credentials.
        logger.warning("MCP failed-server teardown failed: %s", type(error).__name__)
    if spec is not None:
        try:
            finalize_sandbox(spec, workspace)
        except Exception as error:  # noqa: BLE001 — finalize 自身不抛
            logger.warning("MCP failed-server sandbox cleanup failed: %s", type(error).__name__)


def _config_secrets(config: McpServerConfig) -> tuple[str, ...]:
    """配置里**已展开**的值(env/header/bearer env 值),仅用于诊断 redact。"""
    if isinstance(config, StdioServerConfig):
        values = list(config.env.values())
    else:
        values = list(config.headers.values())
        if config.bearer_token_env_var is not None:
            bearer = os.environ.get(config.bearer_token_env_var)
            if bearer:
                values.append(bearer)
    return tuple(value for value in values if isinstance(value, str) and value)


__all__ = ["McpBundle", "McpServerStatus", "connect_mcp_servers"]
