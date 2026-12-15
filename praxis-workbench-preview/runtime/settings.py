"""Settings requests for the desktop transport. Configuration lives in Praxis."""

from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
import time
from contextlib import aclosing, closing
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlsplit

from praxis.adapters.browser_plugin.install import browser_asset_name
from praxis.adapters.config.credentials import resolve_web_search_credential, save_web_search_credential
from praxis.adapters.config.skill_sources import change_skill_source, skill_sources
from praxis.adapters.web.client import PublicHttpClient, web_proxy_configuration
from praxis.adapters.web.limits import load_web_limits
from praxis.adapters.web.search import (
    SEARCH_ENDPOINTS,
    WEB_SEARCH_PROVIDER_ENV,
    SearchProviderConfig,
    WebSearchError,
    legacy_web_search_provider,
    load_web_search_config,
    read_legacy_web_search_credential,
    run_web_search,
    save_web_search_config,
)
from praxis.core.locks import WorkspaceWriteLock
from praxis.interfaces import mcp_configuration as mcp
from praxis.interfaces.capabilities import Capabilities
from praxis.interfaces.sdk import (
    ConnectionEntry,
    ModelConfigStore,
    ModelEntry,
    ModelSpec,
    browser_plugin_store,
    connect_mcp_servers,
    load_skill_catalog,
    login_mcp_oauth,
    model_adapter_for,
    probe_model,
    resolve_declared_policy,
    resolve_mcp_config_path,
    resolve_model_credential,
    save_mcp_bearer,
    save_model_credential,
    validate_model_spec,
)
from praxis.protocol.floor import host_config_dir
from praxis.protocol.policy import PermissionPolicy, ToolRule, resolve_policy, tool_decision
from praxis.store.log import Store
from praxis.tools.builtins.paths import atomic_write_text, read_file_snapshot, workspace_parent_descriptor


def task_permissions(root, request):
    path = root / ".praxis" / "permissions.json"
    if request["op"] == "task-permissions-save":
        profile, network, search = (request.get(key) for key in ("profile", "network", "search"))
        if (
            profile not in ("workspace", "read-only", "trusted-local")
            or type(network) is not bool or type(search) is not bool
        ):
            raise ValueError("请选择有效的访问选项。")
        with WorkspaceWriteLock(root) as lease:
            if not lease.try_acquire():
                raise ValueError("工作区正在写入，请等当前操作结束后再保存。")
            with workspace_parent_descriptor(root, path, lease.fd, create=True) as parent:
                before = read_file_snapshot(parent, path.name)
                policy = resolve_declared_policy(root, None)
                if policy.revision != request.get("revision"):
                    raise ValueError("工作区配置已变化，请重新打开设置。")
                if profile == "trusted-local" and policy.profile != profile:
                    raise ValueError("请选择工作区读写或只读。")
                tools = tuple(rule for rule in policy.tools if (rule.pattern, rule.decision) != ("web_search", "deny"))
                original = policy.network.decision
                decision = ("ask" if original == "deny" else original) if network else "deny"
                policy = PermissionPolicy(
                    profile=profile, approval=policy.approval, filesystem=policy.filesystem,
                    network=policy.network.model_copy(update={"decision": decision}),
                    tools=tools if search else (*tools, ToolRule(pattern="web_search", decision="deny")),
                )
                atomic_write_text(path, policy.model_dump_json(indent=2), dir_fd=parent, before=before)
    else:
        policy = resolve_declared_policy(root, None)
    return {
        "revision": policy.revision,
        "profile": policy.profile,
        "network": policy.network.decision != "deny",
        "search": tool_decision(resolve_policy(policy, root), "web_search") != "deny",
    }


def model_speed_choices(spec):
    return ("default", "priority") if spec and urlsplit(spec.base_url or "").hostname == "api.openai.com" else ()


def workspace_usage(root):
    """Summarize recorded model receipts for the workspace without loading transcripts."""
    days = 30
    totals = dict(days=days, input_tokens=0, output_tokens=0, recorded_calls=0, estimated_calls=0, unreported_calls=0)
    database = root / ".praxis" / "praxis.sqlite"
    if database.parent.is_symlink() or database.is_symlink():
        raise ValueError("工作区的用量数据库路径包含符号链接。")
    if not database.is_file():
        return totals

    def summarize(conn):
        for row in conn.execute(
            """
            SELECT CASE WHEN json_type(items.payload, '$.usage') = 'object'
                   THEN json_extract(items.payload, '$.usage') END FROM items
            JOIN turns ON turns.turn_id = items.turn_id
            WHERE items.created_at >= ?
              AND COALESCE(json_extract(turns.binding, '$.model'), '') != 'scripted'
              AND (items.kind IN ('model_response', 'summary') OR (
                items.kind = 'approval_review' AND json_extract(items.payload, '$.phase') = 'finished'
                AND (json_extract(items.payload, '$.model') IS NOT NULL
                     OR json_extract(items.payload, '$.usage') IS NOT NULL)
              ))
            """,
            (time.time() - days * 86400,),
        ):
            usage = json.loads(row[0]) if isinstance(row[0], str) else None
            counts = [usage.get(key) for key in ("input_tokens", "output_tokens")] if isinstance(usage, dict) else []
            if len(counts) != 2 or any(type(count) is not int or not 0 <= count <= 2**53 - 1 for count in counts):
                totals["unreported_calls"] += 1
                continue
            totals["input_tokens"] += counts[0]
            totals["output_tokens"] += counts[1]
            totals["recorded_calls"] += 1
            totals["estimated_calls"] += usage.get("source") == "estimated"
        return totals

    with closing(Store(database, read_only=True)) as store:
        return store.snapshot(summarize)

SEARCH_KEY_NAMES = {
    "deepseek": "DEEPSEEK_SEARCH_KEY",
    "brave": "BRAVE_SEARCH_KEY",
    "tavily": "TAVILY_API_KEY",
}
SEARCH_TEST_QUERY = "IANA example.com reserved domains"


def search_provider_override():
    provider = os.environ.get(WEB_SEARCH_PROVIDER_ENV) or None
    if provider is not None and provider not in SEARCH_ENDPOINTS:
        raise ValueError(f"{WEB_SEARCH_PROVIDER_ENV} 必须指定 deepseek、brave 或 tavily。")
    return provider


def search_status():
    override = search_provider_override()
    try:
        file_config = load_web_search_config(environ={})
    except ValueError:
        file_config = None
        legacy = legacy_web_search_provider()
        if legacy is None and override is None:
            raise ValueError("搜索配置无效。请检查本机 Praxis 设置目录里的 web.json。") from None
        config = None if legacy else load_web_search_config(environ={WEB_SEARCH_PROVIDER_ENV: override})
    else:
        config, legacy = file_config, None
    configured_provider = file_config.provider if file_config else None
    provider = override or configured_provider or legacy or "deepseek"
    name = config.api_key_env if config else SEARCH_KEY_NAMES[provider]
    if config:
        credential = resolve_web_search_credential(name, SEARCH_ENDPOINTS[provider])
    else:
        credential = None
    proxy, _ = web_proxy_configuration(None, os.environ)
    return {
        "provider": provider, "api_key_env": name, "configured": config is not None,
        "has_credential": bool(credential), "legacy": legacy, "uses_proxy": proxy is not None,
        "provider_source": WEB_SEARCH_PROVIDER_ENV if override else "web.json" if config else None,
        "configured_provider": configured_provider,
    }


async def search_setting(bridge, req):
    op = req["op"]
    if op == "search-status":
        return await asyncio.to_thread(search_status)
    provider = req.get("provider")
    if provider not in SEARCH_ENDPOINTS:
        raise ValueError("请选择搜索供应商。")
    if op != "search-check":
        override = search_provider_override()
        if override is not None and override != provider:
            raise ValueError(f"{WEB_SEARCH_PROVIDER_ENV} 将供应商指定为 {override}。请选择该供应商后保存。")
    name = req.get("api_key_env", "").strip() or SEARCH_KEY_NAMES[provider]
    config = SearchProviderConfig(provider, name)
    destination = SEARCH_ENDPOINTS[provider]
    key = req.get("credential", "").strip()
    if key:
        bridge.secrets.add(key)
    if op == "search-import":
        key = await asyncio.to_thread(read_legacy_web_search_credential, provider)
        if key:
            bridge.secrets.add(key)
        existing = await asyncio.to_thread(resolve_web_search_credential, name, destination)
        if existing and existing != key:
            raise ValueError("同一供应商已有另一份凭据。请使用表单中明确选择的密钥保存。")
    elif not key:
        key = await asyncio.to_thread(resolve_web_search_credential, name, destination)
    if not key:
        raise ValueError("请输入搜索供应商的 API 密钥，或填写已经设置的凭据变量名。")

    if op != "search-check":
        if req.get("credential") or op == "search-import":
            await asyncio.to_thread(save_web_search_credential, name, destination, key)
        await asyncio.to_thread(save_web_search_config, config)
        return await asyncio.to_thread(search_status)

    def authorize(target):
        if target != destination:
            raise ValueError("搜索测试只能访问所选供应商。")

    try:
        limits = await asyncio.to_thread(load_web_limits)
        async with aclosing(PublicHttpClient(authorize=authorize, limits=limits)) as client:
            results = await asyncio.wait_for(run_web_search(client, config, key, SEARCH_TEST_QUERY, 2), timeout=20)
    except TimeoutError:
        return {"ok": False, "detail": "搜索供应商响应超时。请检查互联网或系统代理。"}
    except WebSearchError as exc:
        detail = {
            "nonpublic_address": "DNS 返回了非公网地址。请检查 macOS 系统代理是否已开启，再重开 Praxis。",
            "connect_failed": "无法连接搜索供应商。请检查系统代理或互联网连接。",
            "unauthorized": "供应商拒绝了密钥。请检查搜索 API 密钥和账户权限。",
            "rate_limited": "供应商限制了请求频率。请稍后重试或检查账户额度。",
        }.get(exc.code.rsplit(":", 1)[-1], "搜索供应商返回错误。")
        return {"ok": False, "detail": detail}
    return {"ok": True, "count": len(results)}


def project_path(value):
    path = Path(value)
    if not path.is_absolute():
        raise ValueError("请选择项目文件夹。")
    root = path.resolve(strict=True)
    if not root.is_dir() or root in {Path.home().resolve(), Path(root.anchor)}:
        raise ValueError("请选择项目文件夹。")
    try:
        resolve_mcp_config_path(root)
    except ValueError as exc:
        if "outside the workspace" in str(exc):
            raise ValueError("MCP 配置必须放在工作区外。请选择更具体的项目文件夹。") from None
        raise
    return root


def endpoint(value):
    url = value.strip().rstrip("/")
    parsed = urlsplit(url)
    loopback = parsed.hostname in {"localhost", "127.0.0.1", "::1"}
    if (
        not parsed.hostname
        or parsed.scheme not in {"http", "https"}
        or (parsed.scheme == "http" and not loopback)
        or parsed.username is not None
        or parsed.query
        or parsed.fragment
        or any(c.isspace() for c in url)
    ):
        raise ValueError("请输入 HTTPS API 地址。本地模型可使用 HTTP 回环地址。")
    return url


def model_entry(req, catalog):
    remote = req["model"].strip()
    alias = req.get("alias", "").strip() or remote
    url = endpoint(req["base_url"])
    provider = req["provider"]
    if provider not in {"ollama", "openai-compatible"}:
        raise ValueError("请选择支持的模型供应商。")
    if (
        not re.fullmatch(r"[\w.:-]+(?:/[\w.:-]+)*", alias, re.ASCII)
        or len(alias) > 128
        or not remote
        or len(remote) > 256
    ):
        raise ValueError("请输入有效的模型名和本地别名。")
    env_name = None
    if provider == "openai-compatible":
        env_name = (
            req.get("api_key_env", "").strip() or "PRAXIS_MODEL_" + sha256(url.encode()).hexdigest()[:16].upper()
        )
    existing = catalog.get(alias)
    known = existing.entry if existing else None
    if known and (known.spec.provider, known.spec.base_url, known.spec.wire_model_id) == (provider, url, remote):
        base = known.spec
        env_name = req.get("api_key_env", "").strip() or base.api_key_env
    else:
        base = ModelSpec(alias, context_window_tokens=32_768)
    connection = ConnectionEntry(f"desktop-{alias}", provider, url, env_name)
    spec = replace(
        base,
        model_id=alias,
        remote_model_id=remote,
        provider=provider,
        base_url=url,
        api_key_env=env_name,
        context_window_tokens=req.get("context_tokens") or base.context_window_tokens,
        max_output_tokens=req.get("output_tokens") or base.max_output_tokens,
    )
    validate_model_spec(spec, "validation-only" if env_name else None)
    return ModelEntry(spec, connection, 0)


def save_connection(entry, *, key, default):
    with closing(ModelConfigStore()) as store:
        current = store.get(entry.spec.model_id)
        if current:
            previous = current.spec
            if (previous.provider, previous.base_url, previous.wire_model_id, previous.api_key_env) != (
                entry.spec.provider,
                entry.spec.base_url,
                entry.spec.wire_model_id,
                entry.spec.api_key_env,
            ):
                raise ValueError("该别名已有连接。请使用新的本地别名，以便历史轮次仍能恢复。")
            entry = replace(entry, connection=current.connection)
        if key and entry.spec.api_key_env:
            save_model_credential(entry.spec.api_key_env, entry.connection.base_url, key)
        if not current and store.get_connection(entry.connection.name) != entry.connection:
            store.upsert_connection(entry.connection, expected_revision=store.revision)
        store.upsert_model(entry, expected_revision=store.revision)
        if default:
            store.set_default_model(entry.spec.model_id, expected_revision=store.revision)


async def check_connection(bridge, spec, key):
    if key:
        bridge.secrets.add(key)
    outcome = await probe_model(model_adapter_for(spec, key))
    return {"ok": outcome.ok, "detail": bridge.redact(outcome.detail or ""), "steps": outcome.steps}


async def model_setting(bridge, req, root):
    op = req["op"]
    if op in {"model-default", "model-check-existing", "model-task-save"}:
        model_id = req["model"]
        choice, active_key = await asyncio.to_thread(bridge.select_model, root, model_id)
        with closing(bridge.model_config(choice)) as selected:
            source = selected.get(model_id)
        if op == "model-check-existing":
            return await check_connection(bridge, source.spec, active_key)
        if op == "model-task-save":
            spec = source.spec
            context = req.get("context_tokens")
            compact = req.get("compact_tokens")
            speed = req.get("speed")
            if type(context) is not int or not spec.max_output_tokens < context <= 2_147_483_647:
                raise ValueError(f"上下文窗口必须大于输出上限 {spec.max_output_tokens}。")
            if compact is not None and (
                type(compact) is not int or not 0 <= compact <= context - spec.max_output_tokens
            ):
                raise ValueError("压缩上限需要给模型预留输出空间。")
            options = dict(spec.provider_options)
            if speed is not None:
                if speed not in model_speed_choices(spec):
                    raise ValueError("当前模型连接不支持此速度选项。")
                options["service_tier"] = speed
            source = replace(source, spec=replace(
                spec, context_window_tokens=context, auto_compact_token_limit=compact, provider_options=options,
            ))
        key = None
        if source.spec.api_key_env and not await asyncio.to_thread(
            resolve_model_credential,
            source.spec.api_key_env,
            source.connection.base_url,
        ):
            key = active_key
        if key:
            bridge.secrets.add(key)
        await asyncio.to_thread(save_connection, source, key=key, default=True)
        return {"id": model_id}
    catalog, _ = await asyncio.to_thread(bridge.model_catalog, root)
    entry = model_entry(req, catalog)
    key = req.get("credential", "").strip()
    if entry.spec.api_key_env and not key:
        key = await asyncio.to_thread(resolve_model_credential, entry.spec.api_key_env, entry.connection.base_url)
    if entry.spec.api_key_env and not key:
        raise ValueError("请输入此连接的 API 密钥，或填写已有凭据的环境变量名。")
    if op == "model-check":
        return await check_connection(bridge, entry.spec, key)
    if key:
        bridge.secrets.add(key)
    await asyncio.to_thread(
        save_connection, entry, key=req.get("credential", "").strip(), default=req.get("default") is True
    )
    return {"id": entry.spec.model_id}


def browser_setting(op):
    store = browser_plugin_store()
    if op == "plugin-install":
        archive = Path(__file__).parent / "companion" / browser_asset_name()
        store.install(archive if archive.is_file() else None)
    elif op == "plugin-enable":
        store.enable()
    elif op == "plugin-disable":
        store.disable()
    status = store.status()
    return {"installed": status.installed, "enabled": status.enabled, "version": status.version}


def model_dotenv_directory():
    if not (host_config_dir() / "config.sqlite").is_file():
        return None
    with closing(ModelConfigStore()) as store:
        return store.model_dotenv_directory()


def model_dotenv_setting(req, root):
    op = req["op"]
    if op != "model-dotenv-status":
        directory = None
        if op == "model-dotenv-select":
            directory = Path(req["path"])
            if not directory.is_absolute():
                raise ValueError("请选择包含 .env 的本机目录。")
            directory = directory.resolve(strict=True)
            file = directory / ".env"
            if file.is_symlink() or not file.is_file():
                raise ValueError("所选目录里需要有一个普通的 .env 文件。")
        with closing(ModelConfigStore()) as store:
            store.set_model_dotenv_directory(directory)
    selected = model_dotenv_directory()
    workspace = root / ".env" if root is not None else None
    return {
        "selected_path": str(selected / ".env") if selected else None,
        "workspace_path": str(workspace) if workspace else None,
        "workspace_file_exists": bool(workspace and workspace.is_file() and not workspace.is_symlink()),
    }


def skills(root):
    catalog = load_skill_catalog(root)
    available = {value.name: value for value in reversed(catalog.skills)}
    return [
        {
            "name": value.name,
            "description": value.description,
            "source": value.source.value,
            "when_to_use": value.when_to_use,
            "path": str(value.skill_file),
            "enabled": not value.disable_model_invocation,
        }
        for value in sorted(available.values(), key=lambda value: value.name)
    ]


def skill_setting(req, root):
    op = req["op"]
    if op in {"skill-source-add", "skill-source-remove"}:
        change_skill_source(Path(req["path"]), add=op == "skill-source-add")
    sources = skill_sources()
    suggestions = []
    for folder in (Path.home() / ".agents/skills", Path.home() / ".codex/skills"):
        if folder.is_dir() and folder.resolve() not in sources:
            suggestions.append(str(folder))
    return {
        "sources": [{"path": str(path), "available": path.is_dir()} for path in sources],
        "suggestions": suggestions,
        "skills": skills(root) if root is not None else [],
    }


def add_mcp(root, req):
    name = req["name"].strip()
    common = dict(tool=req.get("tools", ()), allow_all=req.get("allow_all") is True, disabled=False)
    if req["transport"] == "stdio":
        command = req["command"].strip()
        if not Path(command).is_absolute():
            raise ValueError("请输入本机 MCP 可执行文件的绝对路径。")
        entry = mcp.stdio_entry(
            name,
            command=command,
            args=req.get("args", ()),
            env=req.get("env", ()),
            cwd=req.get("cwd") or None,
            **common,
        )
    elif req["transport"] == "http":
        auth = req["auth"]
        token = req.get("bearer", "").strip()
        if auth == "keychain" and not token:
            raise ValueError("请输入 MCP 令牌。")
        entry = mcp.http_entry(
            name,
            url=req["url"],
            bearer_env=req.get("bearer_env") if auth == "env" else None,
            keychain=auth == "keychain",
            oauth=auth == "oauth",
            read_write=req.get("read_write") is True,
            **common,
        )
    else:
        raise ValueError("不支持此 MCP 传输方式。")
    mcp.write_server(root, entry)
    if entry.get("keychain") and token:
        try:
            save_mcp_bearer(name, entry["url"], token)
        except (OSError, ValueError, subprocess.SubprocessError):
            mcp.change_server(root, name, enabled=False)
            raise ValueError("令牌保存失败，服务器已停用。可用「保存令牌」重试。") from None


async def open_oauth_url(url):
    child = await asyncio.create_subprocess_exec(
        "/usr/bin/open",
        url,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if await child.wait():
        raise ValueError("无法打开浏览器。")


async def mcp_setting(bridge, req, root):
    op = req["op"]
    name = req.get("name")
    async with bridge.mcp_lock:
        if op == "mcp-add":
            if isinstance(token := req.get("bearer"), str) and token.strip():
                bridge.secrets.add(token.strip())
            await asyncio.to_thread(add_mcp, root, req)
        elif op in {"mcp-enable", "mcp-disable", "mcp-remove"}:
            enabled = None if op == "mcp-remove" else op == "mcp-enable"
            await asyncio.to_thread(mcp.change_server, root, name, enabled=enabled)
        elif op == "mcp-token":
            entry = mcp.find(mcp.configured_servers(root), name)
            if not entry.get("keychain"):
                raise ValueError("此服务器没有使用钥匙串认证。")
            token = req["bearer"].strip()
            if not token:
                raise ValueError("请输入 MCP 令牌。")
            bridge.secrets.add(token)
            await asyncio.to_thread(save_mcp_bearer, name, entry["url"], token)
        if op == "mcp-login":
            await login_mcp_oauth(root, name, redirect_handler=open_oauth_url)
        if op in {"mcp-reconnect", "mcp-login"}:
            bundle = await connect_mcp_servers(root, policy=resolve_declared_policy(root, None))
            try:
                bridge.mcp_statuses[root] = bundle.statuses
            finally:
                await bundle.aclose()
        elif op != "mcp-list":
            bridge.mcp_statuses.pop(root, None)
        with bridge.controls(root, "workbench-index") as session:
            rows = Capabilities(session, background=False, bundle=None, policy=None).mcp_rows(
                bridge.mcp_statuses.get(root, ()),
            )
        entries = {entry["name"]: entry for entry in mcp.configured_servers(root)}
        return [{**asdict(row), "keychain": bool(entries[row.name].get("keychain"))} for row in rows]
