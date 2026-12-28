"""A crashed controller cannot repeat the Python program or its file operation."""

import asyncio
import json
import subprocess
import sys

import pytest

from praxis import ToolCall, open_controls, open_reader, open_session

_CRASH = """
import asyncio
import os
import sys
from pathlib import Path

from praxis import SessionOptions, open_session
from praxis.tools.builtins import data, program

root = Path(sys.argv[1])
if sys.argv[2] == "reading":
    def interrupted_read(*args):
        os._exit(81)
    data._inspect_data_file = interrupted_read
else:
    run = program._run
    async def interrupted_program(arguments, ctx):
        reply = await run(arguments, ctx)
        assert reply.output == "12\\n", reply
        os._exit(82)
    program._run = interrupted_program

async def submit():
    async with open_session(root, scripted=root / "start.json", options=SessionOptions(enable_program=True)) as session:
        await session.submit("Count the records.")

asyncio.run(submit())
"""


@pytest.mark.parametrize("phase", ["reading", "returning"])
def test_program_crash_reconciles_child_first_and_never_replays(tmp_path, monkeypatch, phase):
    monkeypatch.setenv("HOME", str(tmp_path.parent))
    (tmp_path / "report.csv").write_text("label,count\nprivate-value,12\n")
    code = """report = await inspect_data_file(path="report.csv")
print(report["tables"][0]["rows"][1][1])
"""
    call = ToolCall("outer", "code_execution", {"code": code})
    (tmp_path / "start.json").write_text(json.dumps([{"content": "", "tool_calls": [call.to_dict()]}]))
    child = subprocess.run(
        [sys.executable, "-c", _CRASH, str(tmp_path), phase],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert child.returncode == (81 if phase == "reading" else 82), child.stderr
    with open_controls(tmp_path) as controls:
        (turn,) = controls.turns()
        parent, nested = [i for i in controls.items() if i.kind == "tool_dispatch"]
        (request,) = [i for i in controls.items() if i.kind == "program_request"]
        assert request.payload["parent_dispatch_id"] == parent.item_id
        assert nested.payload["declaration_seq"] == request.seq

    (tmp_path / "report.csv").write_text("label,count\nreplacement,999\n")
    finish = tmp_path / "finish.json"
    finish.write_text(json.dumps([{"content": "done"}]))

    async def recover():
        async with open_session(tmp_path, resume_turn_id=turn.turn_id, scripted=finish) as session:
            paused = await session.resume(turn.turn_id, confirm=True)
            assert paused.status == "paused" and paused.reason == "outcome_unknown"
            inner, outer = [i for i in session.items() if i.kind == "tool_result"]
            assert inner.payload["dispatch_id"] == nested.item_id
            assert outer.payload["dispatch_id"] == parent.item_id
            assert inner.seq < outer.seq
            assert outer.payload["status"] == "outcome_unknown" and "output" not in outer.payload
            unresolved = {"outer": "failed"}
            if phase == "reading":
                assert inner.payload["status"] == "outcome_unknown"
                unresolved[inner.payload["call_id"]] = "failed"
            else:
                assert inner.payload["status"] == "ok" and inner.seq < outer.seq
                assert inner.payload["output"]["tables"][0]["rows"][1][1] == "12"
            assert set(paused.unknown_calls) == set(unresolved)
            done = await session.resume(turn.turn_id, reconcile=unresolved)
            assert done.status == "completed" and done.output == "done"
            assert [i.item_id for i in session.items() if i.kind == "tool_dispatch"] == [parent.item_id, nested.item_id]
            public = [m["content"][0] for m in session.messages() if m["role"] == "tool"]
            assert [r["call_id"] for r in public] == ["outer"]
            assert "private-value" not in str(session.messages())
            assert "replacement" not in str(session.items())

    asyncio.run(recover())
    with open_reader(tmp_path) as reader:
        assert reader.verify().ok
