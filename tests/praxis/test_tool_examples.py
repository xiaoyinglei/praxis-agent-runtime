"""The exact JSON examples sent to a provider must run under the documented constraints."""

import asyncio
import json
from contextlib import closing
from dataclasses import replace

import pytest

from praxis.adapters.models.base import to_openai_tools
from praxis.core.tool_discovery import tool_revision
from praxis.interfaces import sdk
from praxis.protocol.sandbox import ToolExecContext
from praxis.protocol.tools import ToolValidationError
from praxis.tools.builtins.data import create_inspect_data_file_tool
from praxis.tools.builtins.filesystem import create_read_tool
from praxis.tools.builtins.patch import create_apply_patch_tool
from tests.praxis.test_tool_discovery import RESP_DONE, Capture, find
from tests.praxis.test_tools_data_patch import make_workbook


def examples(tool):
    function = to_openai_tools([tool.definition])[0]["function"]
    assert set(function) == {"name", "description", "parameters"}
    _, marker, rows = function["description"].partition("\nExample inputs:\n")
    assert marker
    decoded = tuple(json.loads(line) for line in rows.splitlines())
    assert decoded == tool.definition.input_examples
    for args in decoded:
        tool.resolve_use(tool.validate_input(args))
    return decoded


def run(tool, args):
    return asyncio.run(tool.run(tool.validate_input(args), ToolExecContext()))


def test_read_examples_have_real_cursors_and_disjoint_modes(tmp_path):
    tool = create_read_tool(tmp_path)
    lines, byte_page = examples(tool)
    assert lines["path"] == byte_page["path"]
    (tmp_path / lines["path"]).write_text("0123456789\n" * 1000)
    by_line = run(tool, lines)
    by_byte = run(tool, byte_page)
    assert by_line.output["next_start_line"] == lines["start_line"] + lines["max_lines"]
    assert by_byte.output["next_offset"] == byte_page["offset"] + byte_page["max_bytes"]
    with pytest.raises(ToolValidationError):
        tool.validate_input({**lines, **byte_page})


def test_spreadsheet_examples_select_by_name_and_position_and_advance_without_overlap(tmp_path):
    tool = create_inspect_data_file_tool(tmp_path)
    pdf, named, pages = examples(tool)
    assert pdf == {"path": "reports/1.pdf", "max_pages": 1}
    rows = [[f"row-{i}"] for i in range(40)]
    make_workbook(tmp_path / named["path"], {named["sheet_name"]: rows, "Other": [["other"]]})
    first = run(tool, named)
    page = run(tool, pages)
    assert first.output["tables"][0]["name"] == named["sheet_name"]
    assert page.output["tables"][0]["name"] == "Other"
    assert first.output["tables"][0]["truncated_cells"] == ((11, 1),)
    next_page = run(tool, {**named, "start_row": 11})
    assert next_page.output["tables"][0]["rows"][0] == ("row-10",)
    with pytest.raises(ToolValidationError):
        tool.validate_input({**named, **pages})


def test_patch_example_recovers_from_partial_success_without_replaying_completed_file(tmp_path):
    tool = create_apply_patch_tool(tmp_path)
    multiple, retry = examples(tool)
    (tmp_path / "settings.txt").write_text("mode=local\n")
    first = run(tool, multiple)
    assert first.error.code == "patch_failed"
    assert first.evidence["applied_files"] == (str(tmp_path / "notes.txt"),)
    assert first.output["applied_files"] == (str(tmp_path / "notes.txt"),)
    assert first.output["failed_file"] == str(tmp_path / "settings.txt")
    assert "settings.txt" in first.error.message
    notes = tmp_path / "notes.txt"
    identity = notes.stat().st_ino
    assert run(tool, retry).status == "ok"
    assert notes.read_text() == "ready\n" and notes.stat().st_ino == identity
    assert (tmp_path / "settings.txt").read_text() == "mode=test\n"


def test_examples_follow_definition_publication_and_revision(tmp_path):
    model = Capture(find("inspect_data_file"), RESP_DONE)
    with closing(sdk.open_session(tmp_path, model)) as session:
        asyncio.run(session.submit("look up a tool"))
        tool = session.tools["inspect_data_file"]
        first, second = (json.loads(request.serialized_json) for request in model.sent)
        assert "sales.xlsx" not in str(first)
        assert "sales.xlsx" in str(second)
        assert "input_examples" not in str(second)
        assert "sales.xlsx" not in tool.definition.description
        changed = replace(tool, definition=replace(tool.definition, input_examples=()))
        assert tool_revision(tool) != tool_revision(changed)


def test_example_contents_are_isolated_from_caller_mutation(tmp_path):
    example = {"path": "safe.txt", "start_line": 1}
    definition = replace(create_read_tool(tmp_path).definition, input_examples=(example,))
    example["path"] = "different.txt"
    assert definition.input_examples[0]["path"] == "safe.txt"
    with pytest.raises(TypeError):
        definition.input_examples[0]["path"] = "different.txt"
