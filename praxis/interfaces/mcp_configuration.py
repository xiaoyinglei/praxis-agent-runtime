"""Shared operator changes to the trusted MCP configuration."""

from __future__ import annotations

import fcntl
import os
import re
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import yaml

from praxis.interfaces.sdk import (
    mcp_config_write_path,
    normalize_mcp_name,
    resolve_mcp_config_path,
    validate_http_mcp_url,
)

_ENV_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_ENV_REFERENCE = re.compile(r"\$\{[A-Za-z_][A-Za-z0-9_]*\}")


class McpUsageError(ValueError):
    """Invalid operator arguments for an MCP configuration change."""


def read_payload(path: Path) -> dict[str, Any]:
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError):
        raise ValueError("MCP configuration could not be read") from None
    except yaml.YAMLError:
        raise ValueError("MCP configuration must be valid YAML") from None
    if payload is None:
        return {"servers": []}
    if not isinstance(payload, dict):
        raise ValueError("MCP config must be a mapping")
    if not isinstance(payload.setdefault("servers", []), list):
        raise ValueError("MCP config servers must be a list")
    return payload


def entries(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    servers = payload.get("servers", [])
    if any(not isinstance(server, dict) for server in servers):
        raise ValueError("MCP server entries must be mappings")
    return list(servers)


def configured_servers(workspace: Path) -> list[dict[str, Any]]:
    path = resolve_mcp_config_path(workspace)
    return entries(read_payload(path)) if path is not None else []


def find(servers: Sequence[dict[str, Any]], name: str) -> dict[str, Any]:
    for server in servers:
        if server.get("name") == name:
            return server
    raise ValueError(f"MCP server {name!r} is not configured")


@contextmanager
def _edit(path: Path) -> Iterator[dict[str, Any]]:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    lock = path.with_name(f".{path.name}.lock")
    fd = os.open(lock, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "rb") as guard:
        fcntl.flock(guard.fileno(), fcntl.LOCK_EX)
        payload = read_payload(path) if path.exists() else {"servers": []}
        yield payload
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            try:
                yaml.safe_dump(payload, handle, sort_keys=False)
                handle.flush()
                os.replace(temporary, path)
            finally:
                temporary.unlink(missing_ok=True)


def write_server(workspace: Path, entry: Mapping[str, Any]) -> Path:
    path = mcp_config_write_path()
    if path.exists() or path.is_symlink():
        path = resolve_mcp_config_path(workspace) or path
    if path.resolve().is_relative_to(workspace.resolve()):
        raise ValueError("write MCP configuration outside the project workspace")
    name = str(entry["name"])
    normalized = normalize_mcp_name(name)
    if not normalized:
        raise McpUsageError("MCP server name must normalize to a non-empty value")
    with _edit(path) as payload:
        for existing in entries(payload):
            raw = existing.get("name")
            if raw == name:
                raise McpUsageError(f"MCP server {name!r} already exists; run agent mcp remove first")
            if isinstance(raw, str) and normalize_mcp_name(raw) == normalized:
                raise McpUsageError(f"MCP server name {name!r} collides with {raw!r} after normalization")
        payload["servers"].append(dict(entry))
    return path


def change_server(workspace: Path, name: str, *, enabled: bool | None) -> None:
    path = resolve_mcp_config_path(workspace)
    if path is None:
        raise ValueError(f"MCP server {name!r} is not configured")
    with _edit(path) as payload:
        servers = entries(payload)
        server = find(servers, name)
        if enabled is None:
            payload["servers"] = [value for value in servers if value is not server]
        else:
            server["enabled"] = enabled


def _tool_fields(tool: Sequence[str], allow_all: bool) -> dict[str, Any]:
    if allow_all and tool:
        raise McpUsageError("use --tool or --allow-all")
    if allow_all:
        return {"allow_all_tools": True}
    if tool and all(name.strip() for name in tool):
        return {"tools_allowlist": list(tool)}
    raise McpUsageError("pass --tool NAME (repeatable) or --allow-all")


def _parse_env(items: Sequence[str]) -> dict[str, str]:
    env: dict[str, str] = {}
    for item in items:
        key, separator, value = item.partition("=")
        if not _ENV_KEY.fullmatch(key):
            raise McpUsageError("--env expects KEY or KEY=${VAR}")
        if key in env:
            raise McpUsageError(f"duplicate --env for {key!r}")
        reference = value.strip() if separator else f"${{{key}}}"
        if not _ENV_REFERENCE.fullmatch(reference):
            raise McpUsageError(
                f"--env {key}=<value> would write a literal secret into the YAML; use --env {key}=${{VAR}}"
            )
        env[key] = reference
    return env


def stdio_entry(
    name: str, *, command: str, args: Sequence[str], env: Sequence[str], tool: Sequence[str],
    allow_all: bool, cwd: str | None, disabled: bool,
) -> dict[str, Any]:
    if not command.strip():
        raise McpUsageError("--command must be a non-empty executable path")
    entry = {
        "name": name, "enabled": not disabled, "transport": "stdio",
        "command": command.strip(), "args": list(args), **_tool_fields(tool, allow_all),
    }
    if references := _parse_env(env):
        entry["env"] = references
    if cwd is not None:
        entry["cwd"] = cwd
    return entry


def http_entry(
    name: str, *, url: str, bearer_env: str | None, keychain: bool, oauth: bool,
    tool: Sequence[str], allow_all: bool, read_write: bool, disabled: bool,
) -> dict[str, Any]:
    if sum((bearer_env is not None, keychain, oauth)) != 1:
        raise McpUsageError("choose exactly one credential source: --bearer-env NAME, --keychain or --oauth")
    if bearer_env is not None and not _ENV_KEY.fullmatch(bearer_env):
        raise McpUsageError("--bearer-env expects an environment variable name, never a value")
    try:
        url = validate_http_mcp_url(url)
    except ValueError as exc:
        raise McpUsageError(str(exc)) from None
    entry = {
        "name": name, "enabled": not disabled, "transport": "http", "url": url,
        "read_only": not read_write, **_tool_fields(tool, allow_all),
    }
    if bearer_env is not None:
        entry["bearer_token_env_var"] = bearer_env
    if keychain:
        entry["keychain"] = True
    if oauth:
        entry["oauth"] = True
    return entry
