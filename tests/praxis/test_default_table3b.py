"""Task 20:默认工具表 14 builtin + web 装配 + 渲染探针 + 宿主隔离。

标准根会话默认 14+5=19,显式关闭子代理保留基础 14 件。
阶段4 T13/T16 开关矩阵:``enable_memory=True`` 后 14+1=15(read_memory);
两开关正交叠加 14+5+1=20。文档面:docs/praxis-tool-table.md(T16 收口)。

钉住四件事:
1. 基础表恰好 14 个 builtin(集合),MCP 动态工具不进入(只经 extra_tools);
2. full 模式直接发布 Web 工具，auto 模式提供发现入口(不触网),
   证明默认装配把 web 工具真的交给了模型;
3. renderer 探针是 monkeypatch 接缝:False ⇒ 纯文本面(无 EXECUTE_PROCESS),
   True ⇒ render-capable(T14 形状);
4. ``tools=`` 整体替换时不构造 web client(capability coupling,廉价路径),
   以及宿主 ``PRAXIS_WEB_SEARCH_PROVIDER`` 不会漏进默认配置读取。
"""

from __future__ import annotations

import asyncio
import importlib
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

import praxis.composition as composition
from praxis.adapters.models.scripted import ScriptedAdapter
from praxis.adapters.web.client import PublicHttpClient, PublicWebError
from praxis.interfaces.sdk import (
    TurnStatus,
    load_web_search_config,
    open_session,
)
from praxis.protocol.models import ModelResponse, Usage
from praxis.protocol.permission import PermissionUpdate
from praxis.protocol.policy import NetworkRule
from praxis.protocol.session import SessionOptions
from praxis.protocol.tools import ToolEffect
from praxis.tools.builtins.filesystem import create_read_tool

_EXPECTED_BUILTINS = {
    "read",
    "write",
    "bash",
    "manage_command",
    "list_files",
    "search_text",
    "inspect_data_file",
    "apply_patch",
    "update_plan",
    "read_artifact",
    "web_fetch",
    "web_search",
    "invoke_skill",
    "materialize_skill_asset",
}


def _resp(content: str) -> ModelResponse:
    return ModelResponse(
        content=content,
        tool_calls=(),
        usage=Usage(input_tokens=1, output_tokens=1),
        finish_reason="stop",
    )


def test_base_table_has_exactly_fourteen_builtins(workspace: Path) -> None:
    session = open_session(workspace, ScriptedAdapter([]), enable_subagents=False)
    try:
        names = set(session._tools)  # noqa: SLF001 — 装配契约:集合可断言
        assert names == _EXPECTED_BUILTINS
        assert len(names) == 14
        assert not any(name.startswith("mcp__") for name in names)
    finally:
        session.close()


def test_child_rebuild_builtin_name_set_matches_default_table(workspace: Path) -> None:
    """R-T8-1 drift 钉:子工具重构 builtin 名集必须与实际默认表逐字一致——
    未来新增 builtin 漏改该集合 ⇒ 子静默保留父根绑实例(R-T8-1 复现)。"""
    session = open_session(workspace, ScriptedAdapter([]), enable_subagents=False)
    try:
        names = set(session._tools)  # noqa: SLF001 — 装配契约:集合可断言
        assert composition._BUILTIN_TOOL_NAMES == names  # noqa: SLF001 — drift 钉
    finally:
        session.close()


_AGENT_FIVE = {
    "spawn_subagent",
    "wait_subagent",
    "send_to_subagent",
    "cancel_subagent",
    "integrate_child_workspace",
}


def test_default_session_publishes_agent_tools_and_instructions(workspace: Path) -> None:
    adapter = ScriptedAdapter([_resp("done")])
    session = open_session(workspace, adapter)
    try:
        names = set(session._tools)  # noqa: SLF001 — 装配契约:集合可断言
        assert names == _EXPECTED_BUILTINS | _AGENT_FIVE
        assert len(names) == 19
        result = asyncio.run(session.submit("hello"))
        assert result.status is TurnStatus.COMPLETED
        assert adapter.last_request is not None
        wire_names = {tool.name for tool in adapter.last_request.tools}
        assert _AGENT_FIVE <= wire_names
        assert "spawn_subagent" in adapter.last_request.messages[0].content
    finally:
        session.close()


def test_enable_memory_adds_read_memory_to_default_table(workspace: Path) -> None:
    """T13/T16 口径:enable_memory=True 后 14+1=15(read_memory 表尾追加)。"""
    session = open_session(
        workspace, ScriptedAdapter([]), options=SessionOptions(enable_memory=True), enable_subagents=False
    )
    try:
        names = set(session._tools)  # noqa: SLF001 — 装配契约:集合可断言
        assert names == _EXPECTED_BUILTINS | {"read_memory"}
        assert len(names) == 15
    finally:
        session.close()


def test_both_switches_compose_without_collisions(workspace: Path) -> None:
    """T16 开关矩阵收口:两开关正交可叠加,14+5+1=20,无重名冲突。"""
    session = open_session(
        workspace, ScriptedAdapter([]), enable_subagents=True, options=SessionOptions(enable_memory=True)
    )
    try:
        names = set(session._tools)  # noqa: SLF001 — 装配契约:集合可断言
        assert names == _EXPECTED_BUILTINS | _AGENT_FIVE | {"read_memory"}
        assert len(names) == 20
    finally:
        session.close()


@pytest.mark.parametrize("mode", ["auto", "full"])
def test_scripted_turn_offers_web_tools_without_network(workspace: Path, mode: str) -> None:
    """模型无需连接网络即可直接使用或按需发现网页工具。"""
    adapter = ScriptedAdapter([_resp("done")])
    session = open_session(workspace, adapter, options=SessionOptions(tool_mode=mode))
    try:
        result = asyncio.run(session.submit("hello"))
        assert result.status is TurnStatus.COMPLETED
        assert adapter.last_request is not None
        wire_names = {tool.name for tool in adapter.last_request.tools}
        if mode == "full":
            assert {"web_fetch", "web_search", "inspect_data_file"} <= wire_names
            assert "discover_tools" not in wire_names
        else:
            assert "discover_tools" in wire_names
            assert wire_names.isdisjoint({"web_fetch", "web_search", "inspect_data_file"})
        assert _AGENT_FIVE <= wire_names
        assert {"invoke_skill", "materialize_skill_asset"} <= wire_names
        assert not any(name.startswith("mcp__") for name in wire_names)
    finally:
        session.close()


def test_uninstalled_plugin_keeps_text_only_surface(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        composition, "browser_plugin_store", lambda: SimpleNamespace(enabled_dependency_path=lambda: None)
    )
    session = open_session(workspace, ScriptedAdapter([]))
    try:
        tool = session._tools["web_fetch"]  # noqa: SLF001 — 装配契约
        assert ToolEffect.EXECUTE_PROCESS not in tool.static_effects
    finally:
        session.close()


def test_enabled_plugin_registers_browser_tools_and_rendering(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        composition, "browser_plugin_store", lambda: SimpleNamespace(enabled_dependency_path=lambda: workspace)
    )
    session = open_session(workspace, ScriptedAdapter([]))
    try:
        tool = session._tools["web_fetch"]  # noqa: SLF001 — 装配契约
        assert ToolEffect.EXECUTE_PROCESS in tool.static_effects
        assert "browser_open" in session.tools
    finally:
        session.close()


def test_full_replacement_skips_web_client_construction(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``tools=`` 整体替换 ⇒ 默认装配路径不执行(不读 web limits/web.json)。"""

    def explode() -> None:
        raise AssertionError("web limits must not load when tools are replaced")

    monkeypatch.setattr(composition, "load_web_limits", explode)
    session = open_session(
        workspace, ScriptedAdapter([]), tools=(create_read_tool(workspace),)
    )
    try:
        assert set(session._tools) == {"read"}  # noqa: SLF001 — 装配契约
    finally:
        session.close()


def test_host_search_provider_env_does_not_leak_into_default_config(
    workspace: Path,
) -> None:
    """隔离 fixture 剥掉宿主 env;默认配置读取只看到 per-test 空配置目录。"""
    assert os.environ.get("PRAXIS_WEB_SEARCH_PROVIDER") is None
    assert load_web_search_config() is None


def test_wired_default_authorize_reads_live_session_policy(workspace: Path) -> None:
    """默认表**实际装配**的 authorize 必须是 live 视图,不是打开时快照(S8)。

    Reach path(整分支审查可复核):``session._integrations`` 里的
    ``PublicHttpClient``(T20 把 web client 作为 integration 注入)→
    ``client._authorize``(即 ``make_web_authorizer`` 产出的同一闭包)。
    默认策略 ask ⇒ 先 denied;``update_permission`` 授域后**同一实例**立即
    allow。若未来在 ``_default_tools`` 把 provider 改成策略快照,本测试失败。
    """
    session = open_session(workspace, ScriptedAdapter([]))
    try:
        client = next(
            item
            for item in session._integrations  # noqa: SLF001 — 装配契约:client 收尾面
            if isinstance(item, PublicHttpClient)
        )
        authorize = client._authorize  # noqa: SLF001 — 唯一授权闭包的接线点
        url = "https://live.example/path"
        with pytest.raises(PublicWebError) as denied:
            authorize(url)
        assert denied.value.code == "denied"
        assert denied.value.verdict == "ask"  # 默认 ask,而非 fail-closed deny

        session.update_permission(
            PermissionUpdate(
                rule=NetworkRule(domain="live.example", decision="allow"),
                destination="session",
            )
        )
        assert authorize(url) is None
    finally:
        session.close()


def test_base_session_does_not_import_browser_driver(
    workspace: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A base installation never probes or imports the Playwright driver."""
    monkeypatch.setenv("PRAXIS_CONFIG_DIR", str(workspace.parent / "no-browser-plugin"))
    real_import = importlib.import_module

    def reject_browser_import(name: str) -> object:
        if name.startswith(("playwright", "praxis.adapters.web.browser", "praxis.adapters.browser_plugin.tools")):
            raise AssertionError(f"browser import during base setup: {name}")
        return real_import(name)

    monkeypatch.setattr(importlib, "import_module", reject_browser_import)
    session = open_session(workspace, ScriptedAdapter([]))
    try:
        assert len(session.tools) == 19
        assert ToolEffect.EXECUTE_PROCESS not in session.tools["web_fetch"].static_effects
    finally:
        session.close()


@pytest.mark.parametrize(("tool", "argument", "constraint", "value"), [
    ("read", "offset", "minimum", 0),
    ("write", "path", "minLength", 1),
    ("list_files", "max_entries", "minimum", 1),
    ("search_text", "pattern", "maxLength", 2000),
    ("apply_patch", "patch", "maxLength", 30000),
    ("manage_command", "session_id", "maxLength", 100),
])
def test_published_limits_match_validation(workspace: Path, tool, argument, constraint, value):
    adapter = ScriptedAdapter([_resp("done")])
    session = open_session(workspace, adapter)
    try:
        asyncio.run(session.submit("inspect"))
        offered = {item.name: item for item in adapter.last_request.tools}
        assert offered[tool].input_schema["properties"][argument][constraint] == value
    finally:
        session.close()
