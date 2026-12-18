"""MCP descriptor → praxis ``Tool`` 暴露(legacy ``:116-169`` 映射;T17)。

**每工具一张 descriptor**(旧 ``MCPToolDescriptor`` 去掉 ``approval_profile`` /
``execution_revision`` / ``connection_revision``):名字、描述、输入 schema、
三个 hint、HTTP endpoint,以及 **schema 指纹**。

**effects / targets 映射**(controller 钉死的值):

- ``static_effects``:HTTP server 的工具 ``{NETWORK}``,stdio server 的工具
  **空集**——server 进程已在 T16 沙箱内,调用只是 client RPC;两条路径都再
  叠加 ``DESTRUCTIVE``(``destructiveHint`` 为真时)。
- ``targets``:恒有 ``ToolTarget("mcp_tool", canonical_name)``;HTTP 工具再加
  ``ToolTarget("url", config.url)``,让 ``decide`` 用**当次** live policy 对
  endpoint 做 network 裁决(Q3 的完整闭环)。
- ``idempotent = idempotentHint``(默认 False);``concurrency_safe =
  not destructiveHint``;``timeout_seconds=30.0``;``max_model_output_bytes=
  1_000_000``;``cancellation_mode=REMOTE_BEST_EFFORT``;
  ``interrupt_behavior=CANCEL``(legacy 姿态);``source=ToolSource.MCP``。

**调用期守卫 = 唯一一处**(Q3/R-T17-2):

1. 配置字节 sha256 漂移:factory 构造时经 ``config_sha_provider`` 捕获基线,
   ``run`` 每次重读;不一致 ⇒ ``mcp_config_changed``
   ("config changed; reconnect")。这是**重连问题**,不是权限问题。

**目录新鲜度不由工具层复查**(R-T17-2):factory 产出的 Tool 元组**就是**
连接时目录快照,未转换的工具根本不在工具表里、也不可能被调用;即便在
``run`` 里再对照一份由同一批 descriptor 构造的 ``catalog_names``,那也只是
同义反复(审查确认的结构冗余),原 ``mcp_tool_unknown`` 码与其直构测试已
删除。目录/配置变化统一由"构造即快照 + 重连语义"承接(T19),策略变化由
``decide`` + 审批 ``args_digest``/``policy_revision`` 承接——这正是 Q3
要求消灭"三层自带守卫"的终态。

brief 原有的 (b) "live schema 指纹漂移 ⇒ ``mcp_tool_changed``" 在
**R-T17-1 收敛下不实现**:praxis 没有 live schema 通道(不重列就看不见
server 的新 schema),跨 server 的 schema 变化只能由重连承接(config sha +
T19 重启语义);"schema 变化后旧批准仍有效"的风险由 decide + 审批绑定的
``args_digest``/``policy_revision`` 在**管道层**兜住。descriptor 仍计算
``schema_fingerprint``(canonical JSON 的 sha256),供 T19 重连/审计消费,
但 ``run`` 不读它——这里不新增第二条决策路径。

**allowlist / read_only**:缺失的 allowlist 工具在**构造期**抛 ``ValueError``
(启动错误,legacy ``runtime/mcp.py:242-246``);HTTP ``read_only=True`` 的
server 只暴露 ``readOnlyHint and not destructiveHint`` 的工具
(legacy ``:257-262``)。
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import cast

import httpx
from mcp.shared.exceptions import McpError
from mcp.types import CONNECTION_CLOSED
from mcp.types import Tool as McpTool

from praxis.adapters.mcp._errors import bounded_exception_message, bounded_message, redact_secrets
from praxis.adapters.mcp.config import HttpServerConfig, McpServerConfig
from praxis.adapters.mcp.lifecycle import McpConnection
from praxis.adapters.mcp.names import canonical_tool_name
from praxis.adapters.mcp.output import normalize_mcp_output
from praxis.protocol.json import JsonValue, canonical_json, freeze_json, thaw_json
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
    ToolSource,
    ToolTarget,
    json_schema_input,
)

_TOOL_TIMEOUT_SECONDS = 30.0
_HTTP_CALL_TIMEOUT_SECONDS = 25.0
_MAX_MODEL_OUTPUT_BYTES = 1_000_000
_CONFIG_CHANGED_MESSAGE = "config changed; reconnect"
_DEFAULT_DESCRIPTION = "Configured MCP tool."
_PENDING_TOOL_CALL_ID = "pending"
type McpRunner = Callable[[Mapping[str, JsonValue], ToolExecContext], Awaitable[ToolResult]]


@dataclass(frozen=True, slots=True)
class McpToolDescriptor:
    """一个已发现 MCP 工具的自包含描述(不携带策略/修订字段)。"""

    server_name: str
    tool_name: str
    description: str
    input_schema: Mapping[str, JsonValue]
    read_only_hint: bool = False
    destructive_hint: bool = False
    idempotent_hint: bool = False
    endpoint_url: str | None = None
    canonical_name: str = field(init=False)
    schema_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        for name in ("server_name", "tool_name", "description"):
            if not isinstance(getattr(self, name), str):
                raise TypeError(f"MCP tool {name} must be a string")
        for name in ("read_only_hint", "destructive_hint", "idempotent_hint"):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"MCP tool {name} must be a bool")
        schema = freeze_json(self.input_schema, path="input_schema")
        if not isinstance(schema, Mapping):
            raise TypeError("MCP tool input_schema must be a mapping")
        object.__setattr__(self, "input_schema", schema)
        object.__setattr__(
            self,
            "canonical_name",
            canonical_tool_name(self.server_name, self.tool_name),
        )
        object.__setattr__(self, "schema_fingerprint", _schema_fingerprint(schema))


def mcp_tools_for_connection(
    connection: McpConnection,
    config: McpServerConfig,
    *,
    config_sha_provider: Callable[[], str],
    catalog_identity: str | None = None,
) -> tuple[Tool, ...]:
    """把一条已就绪连接的工具目录投影为 praxis ``Tool`` 元组。

    Parameters:
        connection: T16/T18 产出的已就绪连接;``tools`` 是**完整**目录
            (T17 的 ``catalog.list_all_tools`` 已分页取全)。
        config: 该 server 的已校验配置(allowlist/read_only/transport 判定)。
        config_sha_provider: 当前配置字节 sha256 的提供者(每次 ``run`` 重读)。
            factory 调用即捕获基线,之后的漂移由 ``run`` 拒绝。

    Raises:
        ValueError: allowlist 点名的工具不在目录中,或 canonical 名重复
            (启动错误;legacy 同文案/同边界)。
    """
    return _tools_for_catalog(
        connection.tools, config, config_sha_provider,
        lambda descriptor: lambda args, ctx: _call_connection(connection, descriptor, args), catalog_identity,
    )


def mcp_tools_for_snapshot(
    catalog: tuple[McpTool, ...],
    config: HttpServerConfig,
    *,
    config_sha_provider: Callable[[], str],
    run_cached: Callable[[str, str, Mapping[str, JsonValue], ToolExecContext], Awaitable[ToolResult]],
    catalog_identity: str,
) -> tuple[Tool, ...]:
    def runner(descriptor: McpToolDescriptor) -> McpRunner:
        binding = _descriptor_binding(descriptor, catalog_identity)

        async def run(args: Mapping[str, JsonValue], ctx: ToolExecContext) -> ToolResult:
            return await run_cached(descriptor.canonical_name, binding, args, ctx)

        return run

    return _tools_for_catalog(catalog, config, config_sha_provider, runner, catalog_identity)


def _tools_for_catalog(
    catalog: tuple[McpTool, ...],
    config: McpServerConfig,
    config_sha_provider: Callable[[], str],
    runner: Callable[[McpToolDescriptor], McpRunner],
    catalog_identity: str | None,
) -> tuple[Tool, ...]:
    config_sha_at_connect = config_sha_provider()
    missing = config.tools_allowlist - {item.name for item in catalog}
    if missing:
        raise ValueError(
            f"MCP server {config.name!r} is missing allowlisted tools: "
            + ", ".join(sorted(missing))
        )

    endpoint_url = config.url if isinstance(config, HttpServerConfig) else None
    descriptors: list[McpToolDescriptor] = []
    names: set[str] = set()
    for item in catalog:
        if not config.allow_all_tools and item.name not in config.tools_allowlist:
            continue
        annotations = item.annotations
        read_only = bool(getattr(annotations, "readOnlyHint", False)) and not bool(
            getattr(annotations, "destructiveHint", False)
        )
        if isinstance(config, HttpServerConfig) and config.read_only and not read_only:
            continue
        descriptor = _descriptor_for(item, config, endpoint_url=endpoint_url)
        if descriptor.canonical_name in names:
            raise ValueError(f"duplicate canonical MCP tool name: {descriptor.canonical_name}")
        names.add(descriptor.canonical_name)
        descriptors.append(descriptor)

    return tuple(
        _build_tool(
            descriptor,
            runner=runner(descriptor),
            config_sha_provider=config_sha_provider,
            config_sha_at_connect=config_sha_at_connect,
            catalog_identity=catalog_identity,
        )
        for descriptor in descriptors
    )


def _descriptor_binding(descriptor: McpToolDescriptor, catalog_identity: str | None) -> str:
    return hashlib.sha256(canonical_json([
        descriptor.server_name, descriptor.tool_name, descriptor.canonical_name,
        descriptor.endpoint_url, descriptor.description, descriptor.schema_fingerprint,
        descriptor.read_only_hint, descriptor.destructive_hint, descriptor.idempotent_hint, catalog_identity,
    ]).encode()).hexdigest()


def _descriptor_for(
    item: McpTool,
    config: McpServerConfig,
    *,
    endpoint_url: str | None,
) -> McpToolDescriptor:
    annotations = item.annotations
    description = item.description or _DEFAULT_DESCRIPTION
    return McpToolDescriptor(
        server_name=config.name,
        tool_name=item.name,
        description=description.strip()
        or f"Call {item.name} on the configured MCP server {config.name}.",
        input_schema=cast("Mapping[str, JsonValue]", item.inputSchema),
        read_only_hint=bool(getattr(annotations, "readOnlyHint", False)),
        destructive_hint=bool(getattr(annotations, "destructiveHint", False)),
        idempotent_hint=bool(getattr(annotations, "idempotentHint", False)),
        endpoint_url=endpoint_url,
    )


def _build_tool(
    descriptor: McpToolDescriptor,
    *,
    runner: McpRunner,
    config_sha_provider: Callable[[], str],
    config_sha_at_connect: str,
    catalog_identity: str | None,
) -> Tool:
    effects: set[ToolEffect] = set()
    if descriptor.endpoint_url is not None:
        effects.add(ToolEffect.NETWORK)
    if descriptor.destructive_hint:
        effects.add(ToolEffect.DESTRUCTIVE)
    static_effects = frozenset(effects)

    targets: tuple[ToolTarget, ...] = (
        ToolTarget(kind="mcp_tool", value=descriptor.canonical_name),
    )
    if descriptor.endpoint_url is not None:
        targets = (
            *targets,
            ToolTarget(kind="url", value=descriptor.endpoint_url),
        )

    def resolve_use(_arguments: Mapping[str, JsonValue]) -> ResolvedUse:
        # 目录成员校验已按 R-T17-2 删除:工具表本身就是连接时目录快照,未转换的
        # 工具不可能进入 execute;继续对照同批 descriptor 只会是同义反复。
        return ResolvedUse(effects=static_effects, targets=targets)

    async def run(
        arguments: Mapping[str, JsonValue],
        _exec_ctx: ToolExecContext,
    ) -> ToolResult:
        # Q3 唯一调用期守卫:配置字节漂移(目录新鲜度由构造即快照 + 重连承担)。
        drift = _config_drift_result(
            descriptor,
            config_sha_provider=config_sha_provider,
            config_sha_at_connect=config_sha_at_connect,
        )
        if drift is not None:
            return drift
        return await runner(arguments, _exec_ctx)

    return Tool(
        definition=ToolDefinition(
            name=descriptor.canonical_name,
            description=descriptor.description,
            input_schema=descriptor.input_schema,
        ),
        validate_input=json_schema_input(descriptor.input_schema),
        run=run,
        static_effects=static_effects,
        resolve_use=resolve_use,
        idempotent=descriptor.idempotent_hint,
        concurrency_safe=not descriptor.destructive_hint,
        cancellation_mode=CancellationMode.REMOTE_BEST_EFFORT,
        interrupt_behavior=InterruptBehavior.CANCEL,
        timeout_seconds=_TOOL_TIMEOUT_SECONDS,
        max_model_output_bytes=_MAX_MODEL_OUTPUT_BYTES,
        # Q3:MCP never ships permission callbacks; the single decide owns policy.
        check_permission=None,
        source=ToolSource.MCP,
        discovery_group=f"mcp.{descriptor.server_name}",
        approval_binding=_descriptor_binding(descriptor, catalog_identity or config_sha_at_connect),
    )


async def _call_connection(
    connection: McpConnection, descriptor: McpToolDescriptor, arguments: Mapping[str, JsonValue],
) -> ToolResult:
    try:
        deadline = _HTTP_CALL_TIMEOUT_SECONDS if descriptor.endpoint_url else None
        async with asyncio.timeout(deadline):
            raw = await connection.call_tool(descriptor.tool_name, dict(arguments))
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        disconnected = (
            isinstance(exc, (TimeoutError, ConnectionError, httpx.TransportError))
            or isinstance(exc, McpError) and exc.error.code in (CONNECTION_CLOSED, httpx.codes.REQUEST_TIMEOUT)
        )
        code = "mcp_transport_failed" if descriptor.endpoint_url and disconnected else "mcp_call_failed"
        return _guard_result(descriptor, code, bounded_exception_message(
            exc, fallback="MCP tool call failed",
            redact=lambda message: redact_secrets(message, connection.diagnostic_secrets),
        ))
    try:
        return normalize_mcp_output(raw, server_name=descriptor.server_name, tool_name=descriptor.tool_name)
    except Exception as exc:
        return _guard_result(descriptor, "mcp_call_failed", f"invalid MCP tool output ({type(exc).__name__})")


def _config_drift_result(
    descriptor: McpToolDescriptor,
    *,
    config_sha_provider: Callable[[], str],
    config_sha_at_connect: str,
) -> ToolResult | None:
    try:
        current = config_sha_provider()
    except Exception:  # noqa: BLE001 — 读失败同样 fail-closed 到重连
        return _guard_result(descriptor, "mcp_config_changed", _CONFIG_CHANGED_MESSAGE)
    if current != config_sha_at_connect:
        return _guard_result(descriptor, "mcp_config_changed", _CONFIG_CHANGED_MESSAGE)
    return None


def _guard_result(descriptor: McpToolDescriptor, code: str, message: str) -> ToolResult:
    return mcp_failure_result(
        descriptor.canonical_name, code, message,
        metadata={"mcp_server": descriptor.server_name, "mcp_tool": descriptor.tool_name},
    )


def mcp_failure_result(
    tool_name: str, error_code: str, message: str, *, metadata: Mapping[str, JsonValue] | None = None,
) -> ToolResult:
    bounded = bounded_message(message, fallback="MCP tool call failed")
    return ToolResult(
        tool_call_id=_PENDING_TOOL_CALL_ID,
        tool_name=tool_name,
        content=(
            ToolContentBlock(type="text", data={"text": f"{error_code}: {bounded}"}),
        ),
        status=ResultStatus.ERROR,
        is_error=True,
        error_code=error_code,
        error_message=bounded,
        metadata=metadata or {},
    )


def _schema_fingerprint(schema: Mapping[str, JsonValue]) -> str:
    """canonical JSON(键序无关)的 sha256;descriptor 计算,run 不重查。"""
    payload = json.dumps(thaw_json(schema), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


__all__ = ["McpToolDescriptor", "mcp_tools_for_connection"]
