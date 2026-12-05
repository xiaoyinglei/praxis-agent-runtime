"""The configuration and runtime state shared by chat commands and the terminal panel."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from praxis.interfaces import mcp_configuration as mcp
from praxis.interfaces.sdk import (
    McpBundle,
    McpServerStatus,
    PermissionPolicy,
    Session,
    browser_plugin_store,
    connect_mcp_servers,
    create_invoke_skill_tool,
    load_skill_catalog,
    login_mcp_oauth,
    resolve_declared_policy,
)

type Category = Literal["mcp", "skill", "plugin"]


@dataclass(frozen=True, slots=True)
class Capability:
    name: str
    state: str
    detail: str
    enabled: bool
    oauth: bool = False


class Capabilities:
    def __init__(
        self, session: Session, *, background: bool, bundle: McpBundle | None, policy: PermissionPolicy | None,
    ) -> None:
        self.session = session
        self.background = background
        self.bundle = bundle
        self.policy = policy

    def rows(self, category: Category) -> tuple[Capability, ...]:
        if category == "mcp":
            return self.mcp_rows(self.bundle.statuses if self.bundle is not None else ())
        if category == "skill":
            catalog = load_skill_catalog(self.session.workspace) if self.background else self.session.skills
            available = {skill.name: skill for skill in reversed(catalog.skills)}
            return tuple(
                Capability(
                    skill.name, "禁用调用" if skill.disable_model_invocation else "可用",
                    f"{skill.description}\n{skill.skill_file}", not skill.disable_model_invocation,
                )
                for skill in sorted(available.values(), key=lambda value: value.name)
            )
        status = browser_plugin_store().status()
        state = ("已启用" if status.enabled else "已禁用") if status.installed else "未安装"
        if status.version:
            state = f"{state} · {status.version}"
        detail = "使用系统 Chrome 读取网页、操作本地开发页面，或连接用户选中的标签页。"
        if status.enabled:
            detail += "\n" + (
                "后台宿主会在任务装配时加载。" if self.background else
                "工具已加载到当前会话。" if "browser_open" in self.session.tools else
                "配置已启用。按 R 将工具加载到当前会话。"
            )
        return (Capability("browser", state, detail, status.enabled),)

    def mcp_rows(self, observations: Sequence[McpServerStatus]) -> tuple[Capability, ...]:
        statuses = {item.server_name: item for item in observations}
        rows = []
        for entry in mcp.configured_servers(self.session.workspace):
            name = str(entry.get("name", "?"))
            transport = str(entry.get("transport", "stdio"))
            enabled = entry.get("enabled") is True
            oauth = transport == "http" and entry.get("oauth") is True
            status = statuses.get(name)
            tool_names = entry.get("tools_allowlist")
            tools = "*" if entry.get("allow_all_tools") is True else (
                ", ".join(str(value) for value in tool_names) if isinstance(tool_names, list) else "—"
            )
            detail = f"{transport} · 工具范围 {tools}" + (" · OAuth" if oauth else "")
            if not enabled:
                state = "已禁用"
            elif self.background:
                state = "后台任务加载"
            elif status is None:
                state = "待连接"
            elif status.cached:
                state = f"按需连接 · {status.tool_count} 个工具"
            elif status.connected:
                state = f"已连接 · {status.tool_count} 个工具"
            else:
                state = f"未连接 · {status.diagnostic_code or 'unavailable'}"
                if status.diagnostic_message:
                    detail += f"\n{status.diagnostic_message}"
            rows.append(Capability(name, state, detail, enabled, oauth))
        return tuple(rows)

    async def reload_mcp(self) -> None:
        if self.background:
            return
        root = self.session.workspace
        policy = resolve_declared_policy(root, self.policy)
        new = await connect_mcp_servers(root, policy=policy)
        old = self.bundle
        try:
            self.session.replace_capability_tools(
                old.tools if old is not None else (), new.tools, owner=new,
            )
        except BaseException:
            await new.aclose()
            raise
        self.bundle = new
        if old is not None:
            await self.session.retire_capability_owner(old)

    async def mcp_login(self, name: str) -> None:
        await login_mcp_oauth(self.session.workspace, name, policy=self.policy)
        await self.reload_mcp()

    async def reload_skills(self) -> None:
        if self.background:
            return
        catalog = await asyncio.to_thread(load_skill_catalog, self.session.workspace)
        current = self.session.tools.get("invoke_skill")
        if current is None:
            raise ValueError("invoke_skill is unavailable in this Session")
        self.session.replace_capability_tools((current,), (create_invoke_skill_tool(catalog),), skills=catalog)

    async def plugin(self, action: str, archive: Path | None = None) -> None:
        store = browser_plugin_store()
        if action == "install":
            await asyncio.to_thread(store.install, archive)
        elif action == "enable":
            await asyncio.to_thread(store.enable)
        elif action == "disable":
            await asyncio.to_thread(store.disable)
        if not self.background:
            await self.session.refresh_browser_tools()
