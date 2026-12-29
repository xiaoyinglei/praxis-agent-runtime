"""Operator-selected capabilities through the default chat dispatch."""

from __future__ import annotations

import asyncio
import subprocess
import sys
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
            assert receipt.payload["name"] == "invoke_skill"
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


def test_optimized_python_keeps_the_selected_skill_and_its_version(workspace: Path) -> None:
    skill = workspace / ".agents/skills/inspect/SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text("---\nname: inspect\ndescription: Read notes\n---\n\nAnswer briefly.")
    script = workspace / "responses.json"
    script.write_text('[{"content":"done"}]')
    program = """
import asyncio
import sys
from pathlib import Path
from praxis import open_session

async def run():
    async with open_session(sys.argv[1], scripted=Path(sys.argv[2])) as session:
        draft = session.save_draft("inspect the plan", skill="inspect")
        result = await session.submit_draft(draft.revision)
        declaration, = (i for i in session.items() if i.kind == "operator_request")
        receipt, = (i for i in session.items() if i.kind == "tool_result")
        print(result.status, receipt.payload["status"], *declaration.payload["request"]["tool_versions"])

asyncio.run(run())
"""
    run = subprocess.run(
        [sys.executable, "-O", "-c", program, str(workspace), str(script)],
        capture_output=True, text=True, timeout=20,
    )
    assert run.returncode == 0, run.stderr
    assert run.stdout.strip() == "completed ok invoke_skill"
