"""Task 13 阶段验收:多工具 turn 端到端跑通(设计 §5.4/§5.12;硬规则 4)。

不是模拟:ScriptedAdapter 只是确定性的模型替身,循环是真实的
``run_turn``,工具是真实 builtins,文件落真实文件系统——
write 建文件 → bash ``cat`` 验证 → 两个 search_text 共享执行 → read 读回 → 模型收尾。

断言三件事:文件系统真实变化、items 全序列无缺无重、终态 COMPLETED。
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from praxis.adapters.models.scripted import ScriptedAdapter
from praxis.adapters.sandbox.base import probe_backend
from praxis.adapters.sandbox.compile import compile_sandbox, finalize_sandbox
from praxis.core.events import EventBus
from praxis.core.statemachine import TurnStatus
from praxis.core.turn import TurnDeps, TurnState, run_turn
from praxis.protocol.items import ItemKind
from praxis.protocol.models import ModelResponse, ModelToolCall, Usage
from praxis.protocol.permission import PermissionContext
from praxis.protocol.policy import NetworkPolicy, PermissionPolicy
from praxis.protocol.tools import Tool
from praxis.store.log import ItemEntry, Store
from praxis.store.turns import create_turn, get_turn
from praxis.tools.builtins.command import create_bash_tool
from praxis.tools.builtins.filesystem import create_read_tool, create_write_tool
from praxis.tools.builtins.search import create_search_text_tool

THREAD_ID = "accept-multitool"
TURN_ID = "accept-turn"
NOTE = "note.txt"
CONTENT = "praxis phase1 acceptance\n"

# Task 7:真实 bash 需要真实沙箱后端;无后端平台 fail-closed deny,验收跳过。
pytestmark = pytest.mark.skipif(not probe_backend().available, reason="no sandbox backend")


def _resp(content: str, calls: tuple[tuple[str, str, dict[str, Any]], ...] = ()) -> ModelResponse:
    return ModelResponse(
        content=content,
        tool_calls=tuple(ModelToolCall(call_id=c, name=n, arguments=a) for c, n, a in calls),
        usage=Usage(input_tokens=3, output_tokens=5),
        finish_reason="tool_calls" if calls else "stop",
    )


def test_multitool_turn_end_to_end(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "reference.txt").write_text("independent evidence\n", encoding="utf-8")
    store = Store(workspace / "store.db")
    try:
        bus = EventBus()
        store.ensure_thread(THREAD_ID)
        create_turn(store, turn_id=TURN_ID, thread_id=THREAD_ID, binding={})
        store.append_items(
            THREAD_ID,
            TURN_ID,
            [ItemEntry(kind=ItemKind.USER_MESSAGE, payload={"text": "建一个笔记文件并验证其内容"})],
        )
        tools: dict[str, Tool] = {
            "write": create_write_tool(workspace),
            "bash": create_bash_tool(workspace),
            "read": create_read_tool(workspace),
            "search_text": create_search_text_tool(workspace),
        }
        adapter = ScriptedAdapter(
            [
                _resp("", (("c1", "write", {"path": NOTE, "content": CONTENT}),)),
                _resp("", (("c2", "bash", {"command": f"cat {NOTE}"}),)),
                _resp("", (
                    ("s1", "search_text", {"path": NOTE, "pattern": "acceptance"}),
                    ("s2", "search_text", {"path": "reference.txt", "pattern": "evidence"}),
                    ("c3", "read", {"path": NOTE}),
                )),
                _resp("文件已写入并验证:内容即 praxis phase1 acceptance"),
            ]
        )
        deps = TurnDeps(
            store=store,
            bus=bus,
            adapter=adapter,
            tools=tools,
            permissions=PermissionContext(
                workspace=str(workspace),
                # Task 4 迁移:真实 decide 下 bash 需 network allow(默认 ask 会第 2 步暂停)。
                policy=PermissionPolicy(network=NetworkPolicy(decision="allow")),
                mode="on-request",
                # Task 7:真实 probe + compiler/finalizer 注入(darwin seatbelt)。
                sandbox=probe_backend(),
            ),
            workspace=workspace,
            system_prompt="你是验收 agent:按 write → bash → read 的顺序完成任务。",
            compile_sandbox=compile_sandbox,
            finalize_sandbox=finalize_sandbox,
        )

        result = asyncio.run(run_turn(deps, TurnState(TURN_ID, THREAD_ID)))

        # ── 终态 ──
        assert result.status is TurnStatus.COMPLETED
        assert result.reason == "model_finished"
        assert "praxis phase1 acceptance" in result.output
        assert result.pending_approvals == () and result.unknown_calls == ()
        turn = get_turn(store, TURN_ID)
        assert turn is not None and turn.status == "completed"

        # ── 文件系统真实变化 ──
        assert (workspace / NOTE).read_text() == CONTENT

        items = store.read_items(THREAD_ID)
        calls = {i.payload["call_id"]: i for i in items if i.kind == ItemKind.TOOL_CALL}
        assert tuple(calls) == ("c1", "c2", "s1", "s2", "c3")
        assert sum(i.kind == ItemKind.TOOL_RESULT for i in items) == len(calls)
        assert sum(i.kind == ItemKind.MODEL_RESPONSE for i in items) == 4

        # ── 工具结果是真实执行产物:bash cat 输出了文件内容,read 原样读回 ──
        results_by_call = {i.payload["call_id"]: i for i in items if i.kind == ItemKind.TOOL_RESULT}
        assert results_by_call["c1"].seq < calls["c2"].seq
        assert results_by_call["c2"].seq < calls["s1"].seq
        assert calls["s2"].seq < min(results_by_call["s1"].seq, results_by_call["s2"].seq)
        bash_text: str = results_by_call["c2"].payload["content"][0]["data"]["text"]  # type: ignore[index]
        read_text: str = results_by_call["c3"].payload["content"][0]["data"]["text"]  # type: ignore[index]
        assert CONTENT in bash_text
        assert read_text == CONTENT
        assert f"{NOTE}:1: {CONTENT.strip()}" in results_by_call["s1"].payload["content"][0]["data"]["text"]
        assert "reference.txt:1: independent evidence" in results_by_call["s2"].payload["content"][0]["data"]["text"]
    finally:
        store.close()


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-v"]))
