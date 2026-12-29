"""Exercise model-facing observations, not only the execution journal."""

import asyncio
import json

import pytest

from praxis.adapters.models.base import to_openai_messages
from praxis.adapters.models.ollama import to_ollama_messages
from praxis.core.context import elide_old_tool_outputs, to_messages
from praxis.interfaces.sdk import ScriptedAdapter, WorkspaceAccess, open_session
from praxis.protocol.messages import ToolCall
from praxis.protocol.models import ModelResponse, Usage
from praxis.protocol.sandbox import ToolExecContext
from praxis.tools.builtins.command import create_bash_tool
from tests.praxis.tool_facts import window


@pytest.mark.parametrize("code", [0, 7, -15])
def test_process_outcome_survives_both_wire_formats(code):
    output = {"exit_code": code, "state": "completed", "timed_out": False, "text": "warning"}
    items = window("bash", output, evidence={"pid": 348, "file_preimage": {"path": "sensitive"}})
    messages = to_messages(items)
    for request in (to_openai_messages(messages), to_ollama_messages(messages)):
        assert json.loads(request[-1]["content"]) == {"output": output}
    assert messages[-1].result.call_id == "receipt"


def test_silent_error_and_elided_command_keep_diagnostics():
    error = {"code": "command_failed", "message": "inspection failed"}
    items = window("bash", {"exit_code": 7}, evidence={"stderr": "internal only"}, status="error", error=error)
    body = to_messages(items)[-1].content
    assert json.loads(body) == {"output": {"exit_code": 7}, "error": error}
    items = window("bash", {"text": "x" * 10000, "exit_code": 1, "timed_out": True}, status="timeout")
    result = to_messages(elide_old_tool_outputs(items, keep_last=0, min_bytes=5))[-1].result
    assert result.output.count("exit_code=1") == 1 and "timed_out=true" in result.output
    assert "elided" in result.output and result.error.code == "timeout"


@pytest.mark.parametrize(
    ("name", "fields"),
    [
        ("read", {"next_offset": 25}),
        ("read_artifact", {"next_offset": 32}),
        ("manage_command", {"status": "running", "next_offset": 12}),
        ("web_search", {"result_count": 10}),
        ("search_text", {"total_matches": 3, "skipped_denied": 2}),
        ("web_fetch", {"truncated": True, "end_line": 5, "line_count": 10, "next_start_line": 6}),
        ("web_fetch", {"truncated": False, "source_truncated": True, "end_line": 5}),
    ],
)
def test_page_facts_are_visible(name, fields):
    output = {"text": "body", "truncated": True, **fields}
    result = to_messages(window(name, output, evidence={"private": "hidden"}))[-1]
    assert json.loads(result.content) == {"output": output}
    assert result.result.output == output


def test_default_request_history_includes_live_environment_and_read_cursor(tmp_path):
    (tmp_path / "data").write_text("first\nsecond\n")
    adapter = ScriptedAdapter(
        [
            ModelResponse("", (ToolCall("one", "read", {"path": "data", "max_lines": 1}),), Usage(1, 1), "tool_calls"),
            ModelResponse("ok", (), Usage(1, 1), "stop"),
        ]
    )
    session = open_session(tmp_path, adapter)
    try:
        asyncio.run(session.submit("inspect"))
        messages = adapter.last_request.messages
        assert messages[-1].result.output["next_start_line"] == 2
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
    assert r.evidence["exit_code"] == 1
    assert r.output["text"] == ""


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
    session = open_session(
        project, adapter, tools=(create_read_tool(project, external_read_dirs=roots),), access=WorkspaceAccess(roots),
    )
    try:
        asyncio.run(session.submit("inspect"))
        system = adapter.last_request.messages[0].content
        assert "read" in system and "list_files" not in system and "inspect_data_file" not in system
        assert ("workspace only" in system) is not selected
        assert (str(other) in system) is selected
    finally:
        session.close()
