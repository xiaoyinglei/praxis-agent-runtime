"""Exercise model-facing observations, not only the execution journal."""

import asyncio

import pytest

from praxis.adapters.models.base import to_openai_messages
from praxis.adapters.models.ollama import to_ollama_messages
from praxis.core.context import elide_old_tool_outputs, to_messages
from praxis.interfaces.sdk import ScriptedAdapter, open_session
from praxis.protocol.items import Item, ItemKind
from praxis.protocol.models import ModelResponse, ModelToolCall, Usage
from praxis.protocol.sandbox import ToolExecContext
from praxis.tools.builtins.command import create_bash_tool


def receipt(name, metadata, text="", **fields):
    return Item("item", "thread", "turn", 1, ItemKind.TOOL_RESULT, {
        "call_id": "receipt", "tool_name": name, "status": "ok", "metadata": metadata,
        "content": ({"type": "text", "data": {"text": text}},), **fields,
    }, 0)


@pytest.mark.parametrize("code", [0, 7, -15])
def test_process_outcome_survives_both_wire_formats(code):
    item = receipt("bash", {"exit_code": code, "state": "completed", "timed_out": False, "pid": 348,
                            "file_preimage": {"path": "sensitive"}}, "warning")
    messages = to_messages([item])
    for request in (to_openai_messages(messages), to_ollama_messages(messages)):
        body = request[0]["content"]
        assert f"exit_code={code}" in body and "state=completed" in body
        assert body.endswith("warning")
        assert "pid" not in body and "sensitive" not in body
    assert messages[0].tool_call_id == "receipt"


def test_silent_error_and_elided_command_keep_diagnostics():
    item = receipt("bash", {"exit_code": 7, "stderr": "internal only"},
                   status="error", error_code="command_failed", error_message="inspection failed")
    body = to_messages([item])[0].content
    assert "command_failed" in body and "inspection failed" in body and "exit_code=7" in body
    assert "internal only" not in body
    item = receipt("bash", {"exit_code": 1, "timed_out": True}, "x" * 10000, status="timeout")
    body = to_messages(elide_old_tool_outputs([item], keep_last=0, min_bytes=5))[0].content
    assert body.count("exit_code=1") == 1 and "timed_out=true" in body and "elided" in body


@pytest.mark.parametrize(("name", "meta", "expected"), [
    ("read", {"next_offset": 25}, "next_offset=25"),
    ("read_artifact", {"next_offset": 32}, "next_offset=32"),
    ("manage_command", {"status": "running", "next_offset": 12}, "running"),
    ("web_search", {"result_count": 10}, "result_count=10"),
    ("search_text", {"total_matches": 3, "skipped_denied": 2}, "skipped_denied=2"),
    ("web_fetch", {"truncated": True, "end_line": 5, "line_count": 10}, "next_start_line=6"),
    ("web_fetch", {"truncated": False, "source_truncated": True, "end_line": 5}, "source_truncated=true"),
])
def test_page_facts_are_visible(name, meta, expected):
    body = to_messages([receipt(name, meta, "body", truncated=True)])[0].content
    assert expected in body and "truncated=true" in body and body.endswith("body")
    if meta.get("source_truncated"):
        assert "next_start_line" not in body


def test_default_request_history_includes_live_environment_and_read_cursor(tmp_path):
    (tmp_path / "data").write_text("first\nsecond\n")
    adapter = ScriptedAdapter([
        ModelResponse("", (ModelToolCall("one", "read", {"path": "data", "max_lines": 1}),),
                      Usage(1, 1), "tool_calls"),
        ModelResponse("ok", (), Usage(1, 1), "stop"),
    ])
    session = open_session(tmp_path, adapter)
    try:
        asyncio.run(session.submit("inspect"))
        messages = adapter.last_request.messages
        assert "next_start_line=2" in messages[-1].content
        assert "first" in messages[-1].content and "second" not in messages[-1].content
        assert "run_python" not in {tool.name for tool in adapter.last_request.tools}
        system = messages[0].content
        assert "run_python" not in system
        for part in ("Platform", "Approval mode", "Sandbox", "Network", "/bin/bash", "Verify", "progress update"):
            assert part in system
        assert session.permissions.mode in system
    finally:
        session.close()


def test_shell_does_not_source_login_files(tmp_path):
    tool = create_bash_tool(tmp_path)
    r = asyncio.run(tool.run({"command": "shopt -q login_shell"}, ToolExecContext()))
    assert r.metadata["exit_code"] == 1
    assert r.text == ""


def test_replaced_tool_set_does_not_advertise_unavailable_capabilities(tmp_path):
    adapter = ScriptedAdapter([ModelResponse("41", (), Usage(1, 1), "stop")])
    session = open_session(tmp_path, adapter, tools=())
    try:
        asyncio.run(session.submit("18 + 23"))
        system = adapter.last_request.messages[0].content
        assert "Verify" in system
        for absent in ("/bin/bash", "run_python", "manage_command", "discover_tools", "update_plan"):
            assert absent not in system
    finally:
        session.close()


@pytest.mark.parametrize("selected", [False, True])
def test_read_scope_uses_session_grants_and_published_tools(tmp_path, selected):
    from praxis.tools.builtins.filesystem import create_read_tool

    project = tmp_path / "project"
    project.mkdir()
    other = tmp_path / "other dir"
    other.mkdir()
    roots = (str(other),) if selected else ()
    adapter = ScriptedAdapter([ModelResponse("done", (), Usage(1, 1), "stop")])
    session = open_session(project, adapter, tools=(create_read_tool(project, external_read_dirs=roots),),
                           external_read_dirs=roots)
    try:
        asyncio.run(session.submit("inspect"))
        system = adapter.last_request.messages[0].content
        assert "read" in system and "list_files" not in system and "inspect_data_file" not in system
        assert ("workspace only" in system) is not selected
        assert (str(other) in system) is selected
    finally:
        session.close()
