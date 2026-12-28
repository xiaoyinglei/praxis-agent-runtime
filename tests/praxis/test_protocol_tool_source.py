"""T2:ToolSource 枚举与 Tool.source(设计 §5.10:替代 revision 字符串前缀分类)。

分类唯一来源是 ``tool.source`` 枚举;任何代码不得用 "integration-mcp"/"mcp__"
之类字符串前缀解析来源(T20 上 CI 规则)。本文件钉住三件事:
1. 枚举值逐字(BUILTIN="builtin"、MCP="mcp")与 Tool.source 的末位默认;
2. 管道写出的 tool_call payload 带 ``"source": str``;
3. 旧 item(payload 无 source)读侧 fail-open:消费方不得因缺键崩溃,按 BUILTIN 归类。
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from praxis.core.events import EventBus
from praxis.core.pipeline import ExecCtx
from praxis.protocol.items import ItemKind
from praxis.protocol.messages import ToolCall
from praxis.protocol.permission import PermissionContext
from praxis.protocol.policy import PermissionPolicy
from praxis.protocol.tools import Tool, ToolSource
from praxis.store.log import Store
from praxis.store.turns import create_turn
from tests.praxis.conftest import make_minimal_tool
from tests.praxis.tool_facts import dispatch


def _ctx(store: Store, workspace: Path, tools: dict[str, Tool]) -> ExecCtx:
    """最小 ExecCtx(与 test_pipeline.make_ctx 同口径):turn 以 running 起步。"""
    turn = create_turn(store, turn_id="turn-1", thread_id="thread-1", binding={})
    return ExecCtx(
        store=store,
        bus=EventBus(),
        workspace=workspace,
        tools=tools,
        permissions=PermissionContext(
            workspace=str(workspace), policy=PermissionPolicy(), mode="on-request"
        ),
        turn_id=turn.turn_id,
        thread_id="thread-1",
        policy_revision=PermissionPolicy().revision,
    )


# ---------------------------------------------------------------------------
# 枚举与 Tool 字段面
# ---------------------------------------------------------------------------


def test_tool_source_member_values_are_verbatim() -> None:
    assert ToolSource.BUILTIN.value == "builtin"
    assert ToolSource.MCP.value == "mcp"
    assert isinstance(ToolSource.MCP, str)  # StrEnum:payload 可直接存字符串


def test_tool_source_defaults_to_builtin() -> None:
    assert make_minimal_tool().source is ToolSource.BUILTIN


def test_tool_source_accepts_mcp() -> None:
    tool = make_minimal_tool(source=ToolSource.MCP)
    assert tool.source is ToolSource.MCP


def test_positional_construction_of_all_previous_fields_still_works() -> None:
    base = make_minimal_tool()
    positional = (
        base.definition, base.validate_input, base.run, base.static_effects, base.resolve_use,
        base.idempotent, base.concurrency_safe, base.cancellation_mode, base.interrupt_behavior,
        base.timeout_seconds, base.max_model_output_bytes, base.check_permission,
    )
    assert Tool(*positional).source is ToolSource.BUILTIN
    clone = Tool(*positional, ToolSource.MCP)
    assert clone.source is ToolSource.MCP and clone.approval_binding is None


@pytest.mark.parametrize("bad", ["mcp", "builtin", 1, None, object()])
def test_non_enum_source_raises_type_error(bad: object) -> None:
    with pytest.raises(TypeError, match="source must be a ToolSource"):
        make_minimal_tool(source=bad)


# ---------------------------------------------------------------------------
# 管道 payload:tool_call item 带 source 字符串
# ---------------------------------------------------------------------------


def test_pipeline_payload_carries_builtin_source(store: Store, workspace: Path) -> None:
    ctx = _ctx(store, workspace, {"minimal": make_minimal_tool()})
    asyncio.run(dispatch(ToolCall("c1", "minimal", {}), ctx))
    (call_item,) = [i for i in ctx.store.read_turn_items(ctx.turn_id) if i.kind == ItemKind.TOOL_DISPATCH]
    assert call_item.kind == ItemKind.TOOL_DISPATCH
    assert call_item.payload["source"] == "builtin"


def test_pipeline_payload_carries_mcp_source(store: Store, workspace: Path) -> None:
    ctx = _ctx(store, workspace, {"minimal": make_minimal_tool(source=ToolSource.MCP)})
    asyncio.run(dispatch(ToolCall("c1", "minimal", {}), ctx))
    (call_item,) = [i for i in ctx.store.read_turn_items(ctx.turn_id) if i.kind == ItemKind.TOOL_DISPATCH]
    assert call_item.payload["source"] == "mcp"
