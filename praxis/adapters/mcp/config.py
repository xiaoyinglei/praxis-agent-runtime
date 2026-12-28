"""Trusted host configuration for MCP discovery and connection.

An explicit path or host environment override must exist. Otherwise read the
host default, which may be absent. The configuration and its parent must be
owned by this user, protected from other writers and outside the workspace.

Preview and connection share server identity checks. Only the full loader
resolves environment references, validates target URLs and constructs command
or HTTP settings. Never include expanded credentials in repr or diagnostics.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import stat
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import httpx
import yaml

from praxis.adapters.mcp.names import normalize_mcp_name
from praxis.adapters.web.urls import PublicWebError, validate_public_url
from praxis.protocol.floor import host_config_dir
from praxis.protocol.tool_preview import McpServerPreview

_ENV_VAR = "PRAXIS_MCP_CONFIG"
_LEGACY_ENV_VAR = "AGENT_MCP_CONFIG"
_DEFAULT_FILENAME = "mcp_servers.yaml"
# Names and URLs appear in bounded status messages.
_MAX_NAME_CHARS = 256
_MAX_URL_CHARS = 4096
_ENV_REFERENCE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

_PATH_ERROR = "MCP configuration must name an absolute file outside the workspace"
_HYGIENE_ERROR = (
    "MCP configuration must be owned by the current user and not group/world writable"
)
_READ_ERROR = "MCP configuration could not be read"
_YAML_ERROR = "MCP configuration must be valid YAML"
_SHAPE_ERROR = "MCP config must be a mapping"
_SERVERS_ERROR = "MCP config servers must be a list"
_ENTRY_ERROR = "MCP server entries must be mappings"
_OAUTH_KEYS = frozenset({"oauth", "oauth_allowed_domains", "oauth_client_id", "oauth_scopes", "oauth_callback_port"})
_OAUTH_ERROR = "MCP OAuth settings require an enabled OAuth configuration on an HTTP server"
_URL_ERROR = "remote MCP requires a public HTTPS URL without credentials, query, or fragment"
_HEADERS_ERROR = "MCP HTTP headers must map strings to strings"
_CREDENTIAL_ERROR = "choose one MCP credential source"
_TOKEN_ENV_ERROR = "bearer_token_env_var must name an environment variable"


@dataclass(frozen=True, slots=True)
class StdioServerConfig:
    """Validated command and environment for a sandboxed stdio server."""

    name: str
    command: str
    args: tuple[str, ...]
    # 展开后的值可能含秘密:不得被 repr 带出(加载期值只进内存)。
    env: Mapping[str, str] = field(repr=False)
    cwd: str | None
    tools_allowlist: frozenset[str]
    allow_all_tools: bool
    startup_timeout_seconds: float
    # Entries parsed from YAML always pass their explicit state (default disabled).
    enabled: bool = True


@dataclass(frozen=True, slots=True)
class HttpServerConfig:
    """Validated HTTP MCP host configuration."""

    name: str
    url: str
    # 展开后的值可能含秘密:不得被 repr 带出(加载期值只进内存)。
    headers: Mapping[str, str] = field(repr=False)
    bearer_token_env_var: str | None
    keychain: bool
    read_only: bool
    tools_allowlist: frozenset[str]
    allow_all_tools: bool
    startup_timeout_seconds: float
    # Entries parsed from YAML always pass their explicit state (default disabled).
    enabled: bool = True
    oauth: bool = False
    oauth_allowed_domains: tuple[str, ...] = ()
    oauth_client_id: str | None = None
    oauth_scopes: tuple[str, ...] = ()
    oauth_callback_port: int = 0


type McpServerConfig = StdioServerConfig | HttpServerConfig


@dataclass(frozen=True, slots=True)
class McpConfigTrustDecision:
    """对确切配置字节的授权结果(启动前后漂移对比的基线)。"""

    config_path: Path
    source: Literal["user", "external"]
    config_sha256: str


def config_sha256(path: Path) -> str:
    """配置字节的 sha256(调用期漂移比较的唯一实现)。

    读失败收敛为有界 ``ValueError``(权限/IO 错误不裸泄为原异常)。
    """
    try:
        data = Path(path).read_bytes()
    except OSError:
        raise ValueError(_READ_ERROR) from None
    return hashlib.sha256(data).hexdigest()


def decide_mcp_config_trust(
    config_path: Path,
    *,
    workspace: Path,
) -> McpConfigTrustDecision:
    """Verify path, ownership and permissions before trusting the file contents."""
    root = _normalize_workspace(workspace)
    expanded = Path(config_path).expanduser()
    if not expanded.is_absolute():
        raise ValueError(_PATH_ERROR)
    try:
        source = expanded.resolve(strict=True)
    except FileNotFoundError:
        raise ValueError(
            f"MCP configuration does not exist: {_bounded_path(expanded)}"
        ) from None
    except (OSError, RuntimeError):
        raise ValueError(_PATH_ERROR) from None
    if source.is_relative_to(root):
        raise ValueError(_PATH_ERROR)
    _check_hygiene(source)
    host_root = host_config_dir().expanduser().resolve()
    kind: Literal["user", "external"] = (
        "user" if source.is_relative_to(host_root) else "external"
    )
    return McpConfigTrustDecision(
        config_path=source,
        source=kind,
        config_sha256=config_sha256(source),
    )


def resolve_mcp_config_path(
    workspace: Path,
    path: Path | None = None,
) -> Path | None:
    """按来源序返回已通过信任门的配置路径;隐式默认缺失返回 ``None``。

    显式 ``path``/``PRAXIS_MCP_CONFIG`` 指向不存在的文件 ⇒ ``ValueError``;
    ``host_config_dir()/mcp_servers.yaml`` 不存在 ⇒ ``None``。
    """
    root = _normalize_workspace(workspace)
    candidate = _select_candidate(path)
    if candidate is None:
        return None
    return decide_mcp_config_trust(candidate, workspace=root).config_path


def mcp_config_write_path() -> Path:
    """CLI ``mcp add/remove`` 的写入目标(与来源序同一选择,但不要求文件已存在)。

    优先读取 ``PRAXIS_MCP_CONFIG`` 或旧版 ``AGENT_MCP_CONFIG``,否则使用宿主默认文件;
    相对路径是用法错误(与读取侧 ``_PATH_ERROR`` 同一文案)。信任门/卫生在**下次
    加载**时照常执行——写入口不为 CLI 开旁路。
    """
    configured = _configured_mcp_path()
    candidate = (
        Path(configured).expanduser() if configured else host_config_dir() / _DEFAULT_FILENAME
    )
    if not candidate.is_absolute():
        raise ValueError(_PATH_ERROR)
    return candidate


def catalog_snapshot_path(server_name: str) -> Path:
    """Keep MCP descriptor snapshots in the private host configuration tree."""
    return host_config_dir() / "mcp-catalog-v1" / (normalize_mcp_name(server_name) + ".json")


def load_mcp_configs(
    workspace: Path,
    path: Path | None = None,
    *,
    include_disabled: bool = False,
) -> tuple[McpServerConfig, ...]:
    """Resolve server settings for execution, optionally including disabled entries.

    By default disabled entries are skipped before validating their fields.
    Administration commands may request full validation of every entry.
    """
    root = _normalize_workspace(workspace)
    source = resolve_mcp_config_path(root, path)
    if source is None:
        return ()
    return _parse_servers(_read_payload(source), root, include_disabled)


def _normalize_workspace(workspace: Path) -> Path:
    try:
        return Path(workspace).expanduser().resolve()
    except (OSError, RuntimeError):
        raise ValueError("workspace must be an absolute directory") from None


def _configured_mcp_path() -> str:
    return os.environ.get(_ENV_VAR, "").strip() or os.environ.get(_LEGACY_ENV_VAR, "").strip()


def _select_candidate(path: Path | None) -> Path | None:
    if path is not None:
        return _prepare_candidate(Path(path), explicit=True)
    configured = _configured_mcp_path()
    if configured:
        return _prepare_candidate(Path(configured), explicit=True)
    return _prepare_candidate(host_config_dir() / _DEFAULT_FILENAME, explicit=False)


def _prepare_candidate(candidate: Path, *, explicit: bool) -> Path | None:
    expanded = candidate.expanduser()
    if not expanded.is_absolute():
        raise ValueError(_PATH_ERROR)
    if not expanded.is_file():
        if explicit:
            raise ValueError(
                f"MCP configuration does not exist: {_bounded_path(expanded)}"
            )
        return None
    return expanded


def _check_hygiene(source: Path) -> None:
    """文件与其父目录都必须是当前用户所有且非 group/world 可写。"""
    try:
        metadata = source.stat()
        parent = source.parent.stat()
    except OSError:
        raise ValueError(_HYGIENE_ERROR) from None
    if (
        not stat.S_ISREG(metadata.st_mode)
        or metadata.st_uid != os.getuid()
        or metadata.st_mode & 0o022
        or not stat.S_ISDIR(parent.st_mode)
        or parent.st_uid != os.getuid()
        or parent.st_mode & 0o022
    ):
        raise ValueError(_HYGIENE_ERROR)


def _read_payload(source: Path) -> object:
    try:
        text = source.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        raise ValueError(_READ_ERROR) from None
    try:
        payload = yaml.safe_load(text)
    except yaml.YAMLError:
        # 固定文案:YAML 解析错误会带出文件片段,可能包含展开前的敏感值。
        raise ValueError(_YAML_ERROR) from None
    # 旧 ``yaml.safe_load(...) or {}``:falsy 但非 None 的 payload(``[]``/``""``)
    # 也归一到 ``{}``,由同一 "servers must be a list" 文案拒绝。
    return payload or {}


def _server_entries(
    payload: object, *, include_disabled: bool,
) -> Iterator[tuple[Mapping[object, object], str, str, bool]]:
    """Validate identities before reading any server's credential-bearing fields."""
    if not isinstance(payload, Mapping):
        raise ValueError(_SHAPE_ERROR)
    raw_servers = payload.get("servers", ())
    if not isinstance(raw_servers, list):
        raise ValueError(_SERVERS_ERROR)
    names: dict[str, str] = {}
    for raw in raw_servers:
        if not isinstance(raw, Mapping):
            raise ValueError(_ENTRY_ERROR)
        enabled = _boolean(raw, "enabled", default=False)
        if not enabled and not include_disabled:
            continue
        name = _required_text(raw, "name")
        if len(name) > _MAX_NAME_CHARS:
            raise ValueError(f"MCP server name exceeds {_MAX_NAME_CHARS} characters; shorten it")
        if not name.isprintable():
            raise ValueError("invalid MCP server name")
        normalized = normalize_mcp_name(name)
        if not normalized:
            raise ValueError(f"MCP server name must normalize to a non-empty value: {_bounded(name)}")
        # The credential store and tool prefix both use the normalized name.
        previous = names.get(normalized)
        if previous == name:
            raise ValueError(f"duplicate MCP server: {_bounded(name)}")
        if previous is not None:
            raise ValueError(
                "MCP server names collide after normalization: "
                f"{_bounded(previous)!r} and {_bounded(name)!r} both normalize to "
                f"{_bounded(normalized)!r}"
            )
        names[normalized] = name
        transport = raw.get("transport", "stdio")
        if not isinstance(transport, str) or transport not in {"stdio", "http"}:
            raise ValueError(f"unsupported MCP transport for {_bounded(name)}")
        yield raw, name, transport, enabled


def preview_mcp_servers(workspace: Path) -> tuple[McpServerPreview, ...]:
    """Read only names and state from trusted configuration. Never resolve credentials."""
    path = resolve_mcp_config_path(workspace)
    if path is None:
        return ()
    return tuple(
        McpServerPreview(name, transport, "not_probed" if enabled else "disabled")
        for _, name, transport, enabled in _server_entries(_read_payload(path), include_disabled=True)
    )


def _parse_servers(payload: object, workspace: Path, include_disabled: bool) -> tuple[McpServerConfig, ...]:
    configs: list[McpServerConfig] = []
    for raw, name, transport, enabled in _server_entries(payload, include_disabled=include_disabled):
        allowlist = frozenset(
            _string_sequence(raw.get("tools_allowlist", ()), field="tools_allowlist")
        )
        allow_all = _boolean(raw, "allow_all_tools", default=False)
        if not allowlist and not allow_all:
            raise ValueError(
                f"MCP server {_bounded(name)!r} requires tools_allowlist or allow_all_tools"
            )
        timeout = _timeout(raw)
        if transport == "http":
            configs.append(
                _http_config(
                    raw,
                    name=name,
                    enabled=enabled,
                    allowlist=allowlist,
                    allow_all=allow_all,
                    timeout=timeout,
                )
            )
            continue
        configs.append(
            _stdio_config(
                raw,
                name=name,
                enabled=enabled,
                allowlist=allowlist,
                allow_all=allow_all,
                timeout=timeout,
                workspace=workspace,
            )
        )
    return tuple(configs)


def _oauth_keys(raw: Mapping[object, object]) -> set[str]:
    return {str(key) for key in raw if str(key).casefold().startswith("oauth")}


def _stdio_config(
    raw: Mapping[object, object],
    *,
    name: str,
    enabled: bool,
    allowlist: frozenset[str],
    allow_all: bool,
    timeout: float,
    workspace: Path,
) -> StdioServerConfig:
    if _oauth_keys(raw):
        raise ValueError(_OAUTH_ERROR)
    return StdioServerConfig(
        name=name,
        command=_required_text(raw, "command"),
        args=_string_sequence(raw.get("args", ()), field="args"),
        env=_environment(raw.get("env", {}), server_name=name),
        cwd=_cwd(raw.get("cwd"), workspace=workspace, server_name=name),
        tools_allowlist=allowlist,
        allow_all_tools=allow_all,
        startup_timeout_seconds=timeout,
        enabled=enabled,
    )


def _http_config(
    raw: Mapping[object, object],
    *,
    name: str,
    enabled: bool,
    allowlist: frozenset[str],
    allow_all: bool,
    timeout: float,
) -> HttpServerConfig:
    url = validate_http_mcp_url(_required_text(raw, "url"))
    headers = _headers(raw.get("headers", {}), server_name=name)
    token_env = raw.get("bearer_token_env_var")
    if token_env is not None and (
        not isinstance(token_env, str) or not _ENV_NAME.fullmatch(token_env)
    ):
        raise ValueError(_TOKEN_ENV_ERROR)
    keychain = _boolean(raw, "keychain", default=False)
    oauth = _boolean(raw, "oauth", default=False)
    keys = _oauth_keys(raw)
    if keys - _OAUTH_KEYS or not oauth and keys - {"oauth"}:
        raise ValueError(_OAUTH_ERROR)
    if sum((token_env is not None, keychain, oauth)) > 1 or oauth and any(
        key.casefold() == "authorization" for key in headers
    ):
        raise ValueError(_CREDENTIAL_ERROR)
    domains = _string_sequence(raw.get("oauth_allowed_domains", ()), field="oauth_allowed_domains")
    client = raw.get("oauth_client_id")
    if client is not None and (
        not isinstance(client, str) or not client.strip() or len(client) > 4096
        or any(ord(char) < 32 for char in client)
    ):
        raise ValueError("invalid MCP OAuth client ID")
    scopes = _string_sequence(raw.get("oauth_scopes", ()), field="oauth_scopes")
    if any(not scope or len(scope) > 256 or any(not 33 <= ord(char) <= 126 for char in scope) for scope in scopes):
        raise ValueError("invalid MCP OAuth scope")
    callback_port = raw.get("oauth_callback_port", 0)
    if type(callback_port) is not int or not 0 <= callback_port <= 65535:
        raise ValueError("MCP OAuth callback port must be from 0 to 65535")
    return HttpServerConfig(
        name=name,
        url=url,
        headers=headers,
        bearer_token_env_var=token_env,
        keychain=keychain,
        read_only=_boolean(raw, "read_only", default=True),
        tools_allowlist=allowlist,
        allow_all_tools=allow_all,
        startup_timeout_seconds=timeout,
        enabled=enabled,
        oauth=oauth,
        oauth_allowed_domains=validate_oauth_domains(domains),
        oauth_client_id=client,
        oauth_scopes=scopes,
        oauth_callback_port=callback_port,
    )


def validate_oauth_domains(values: tuple[str, ...]) -> tuple[str, ...]:
    """Accept exact public hostnames configured by the operator."""
    for domain in values:
        try:
            url = httpx.URL(validate_http_mcp_url("https://" + domain))
            if url.host != domain or url.path != "/" or url.port is not None:
                raise ValueError
        except (ValueError, httpx.InvalidURL):
            raise ValueError("MCP OAuth domains must be exact public HTTPS hostnames") from None
    return tuple(dict.fromkeys(values))


def validate_http_mcp_url(value: str) -> str:
    """旧 ``validate_http_mcp_url`` 的等价物:仅 https、无凭证/query/fragment。

    修复轮 #4:URL 长度先于一切解析检查(≤4096),错误文案不再回显 URL。

    端口限制在 ``validate_public_url`` 内部(``{None,80,443}``),与旧实现
    所调的同一函数一致;存储形态直接取 ``str(httpx.URL(...))``(旧实现同源):
    host 小写/IDNA、IPv6 保留方括号、非 ASCII path 百分号编码、省略 443。
    """
    if len(value) > _MAX_URL_CHARS:
        raise ValueError(f"MCP HTTP URL exceeds {_MAX_URL_CHARS} characters; shorten it")
    try:
        raw = httpx.URL(value)
        if raw.fragment or raw.query:
            raise ValueError
        _host, _port, _target = validate_public_url(value)
        if raw.scheme != "https":
            raise ValueError
        return str(raw)
    except (PublicWebError, ValueError, httpx.InvalidURL):
        raise ValueError(_URL_ERROR) from None


def _cwd(value: object, *, workspace: Path, server_name: str) -> str | None:
    """R-PF-4:stdio cwd 必须在 workspace 之内(相对路径按 workspace 解析)。"""
    if value is None:
        return None
    cwd = Path(str(value)).expanduser()
    if not cwd.is_absolute():
        cwd = workspace / cwd
    try:
        resolved = cwd.resolve()
    except (OSError, RuntimeError):
        raise ValueError(_cwd_error(server_name)) from None
    if not resolved.is_relative_to(workspace):
        raise ValueError(_cwd_error(server_name))
    return str(resolved)


def _cwd_error(server_name: str) -> str:
    return f"MCP server {_bounded(server_name)!r} cwd must be inside the workspace"


def _timeout(raw: Mapping[object, object]) -> float:
    value = raw.get("startup_timeout_seconds", 20.0)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("startup_timeout_seconds must be numeric")
    timeout = float(value)
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("startup_timeout_seconds must be positive")
    return timeout


def _required_text(raw: Mapping[object, object], field: str) -> str:
    value = raw.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"MCP server {field} must be a non-empty string")
    return value.strip()


def _boolean(
    raw: Mapping[object, object],
    field: str,
    *,
    default: bool,
) -> bool:
    value = raw.get(field, default)
    if type(value) is not bool:
        raise ValueError(f"MCP server {field} must be a boolean")
    return value


def _string_sequence(value: object, *, field: str) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"MCP server {field} must be a list")
    result = tuple(str(item).strip() for item in value)
    if any(not item for item in result):
        raise ValueError(f"MCP server {field} contains an empty value")
    return result


def _environment(value: object, *, server_name: str) -> Mapping[str, str]:
    if not isinstance(value, Mapping):
        raise ValueError(
            f"MCP server {_bounded(server_name)!r} env must be a mapping"
        )
    return {
        str(key): _expand_env(str(raw_value), server_name=server_name)
        for key, raw_value in value.items()
    }


def _headers(value: object, *, server_name: str) -> Mapping[str, str]:
    if not isinstance(value, Mapping) or any(
        not isinstance(key, str) or not isinstance(raw_value, str)
        for key, raw_value in value.items()
    ):
        raise ValueError(_HEADERS_ERROR)
    return {
        key: _expand_env(raw_value, server_name=server_name)
        for key, raw_value in value.items()
    }


def _expand_env(text: str, *, server_name: str) -> str:
    """加载期展开 ``${VAR}``;缺失只点名变量,绝不回显任何值。"""

    def replace(match: re.Match[str]) -> str:
        env_name = match.group(1)
        if env_name not in os.environ:
            raise ValueError(
                f"MCP server {_bounded(server_name)!r} requires environment variable {env_name}"
            )
        return os.environ[env_name]

    return _ENV_REFERENCE.sub(replace, text)


def _bounded(value: object, limit: int = 64) -> str:
    text = value if isinstance(value, str) else type(value).__name__
    text = " ".join(text.split())
    return text if len(text) <= limit else f"{text[: limit - 1]}…"


def _bounded_path(path: Path, limit: int = 256) -> str:
    text = " ".join(str(path).split())
    return text if len(text) <= limit else f"{text[: limit - 1]}…"


__all__ = [
    "HttpServerConfig",
    "McpConfigTrustDecision",
    "McpServerConfig",
    "StdioServerConfig",
    "config_sha256",
    "decide_mcp_config_trust",
    "load_mcp_configs",
    "mcp_config_write_path",
    "resolve_mcp_config_path",
]
