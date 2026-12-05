"""Operator-selected capabilities through the default chat dispatch."""

from __future__ import annotations

import asyncio
from pathlib import Path

from praxis.interfaces.chat import Chat
from praxis.interfaces.sdk import ItemKind, ModelResponse, ScriptedAdapter, TurnResult, Usage, open_session


def test_selected_skill_is_a_durable_tool_call_before_the_first_model_response(workspace: Path) -> None:
    path = workspace / ".agents" / "skills" / "shape" / "SKILL.md"

    async def run() -> None:
        adapter = ScriptedAdapter([ModelResponse("done", (), Usage(1, 1), "stop")])
        session = open_session(workspace, adapter)
        try:
            chat = Chat(session)
            path.parent.mkdir(parents=True)
            path.write_text("---\nname: shape\ndescription: Shape text\n---\n\nApply the HEDGEHOG format.\n")
            assert "shape" in await chat.dispatch("/skill reload")
            result = await chat.dispatch("/skill use shape Format the answer")
            assert isinstance(result, TurnResult) and result.output == "done"
            items = session.items()
            request = next(item for item in items if item.kind == ItemKind.OPERATOR_REQUEST)
            receipt = next(item for item in items if item.kind == ItemKind.TOOL_RESULT)
            response = next(item for item in items if item.kind == ItemKind.MODEL_RESPONSE)
            assert request.seq < receipt.seq < response.seq
            assert receipt.payload["tool_name"] == "invoke_skill"
            assert receipt.payload["status"] == "ok"
            assert "HEDGEHOG" in str(receipt.payload)
            assert adapter.last_request is not None
            assert any(
                message.role == "tool" and "HEDGEHOG" in message.content
                for message in adapter.last_request.messages
            )
            assert (await chat.dispatch("/skill use missing TASK")).startswith("error:")
        finally:
            await session.aclose()

    asyncio.run(run())
