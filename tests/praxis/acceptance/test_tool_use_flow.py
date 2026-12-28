"""Compare public CLI requests at a local HTTP endpoint with the SDK's reopened journal."""

from contextlib import closing
from pathlib import Path

import pytest

from praxis.interfaces.sdk import ItemKind, TurnStatus, open_session_controls
from tests.praxis.acceptance.test_background_host import HostCLI
from tests.praxis.acceptance.test_phase6_compaction_flow import (
    _MODEL,
    _assert_no_orphan_tool_result,
    _call,
    _provider,
    _register,
    _wire_messages,
)


@pytest.mark.parametrize("scenario", ["auto", "full", "small-window"])
def test_cli_publishes_and_executes_the_same_definitions_after_sizing(tmp_path: Path, scenario: str) -> None:
    cli = HostCLI(tmp_path)
    (cli.workspace / "inventory.csv").write_text("sku,count\nitem-3,57126\n")
    actions = [_call("shared-id", "inspect_data_file", path="inventory.csv", max_rows=2.0)]
    if scenario == "auto":
        actions.insert(0, _call("shared-id", "discover_tools", query="查询CSV文件", limit=1.0))
    elif scenario == "small-window":
        actions = [_call("shared-id", "read", path="inventory.csv")]

    with _provider(actions, summary="unused", answer="finished") as (url, requests):
        if scenario == "small-window":
            # Use the actual temporary-model defaults, including the output reservation.
            cli.env.update(PRAXIS_MODEL_ID="local", PRAXIS_BASE_URL=url, PRAXIS_API_KEY="fixture")
            options = []
        else:
            _register(cli, url)
            options = ["--model", _MODEL, "--tool-mode", scenario]
        cli.run("run", "Inspect the inventory.", "--thread", "audit", "--max-steps", "3", *options)

    with closing(open_session_controls(cli.workspace, thread_id="audit", read_only=True)) as session:
        (turn,) = session.turns()
        assert session.result(turn.turn_id).status is TurnStatus.COMPLETED
        items = session.items()
    responses = [item for item in items if item.kind == ItemKind.MODEL_RESPONSE]
    calls = [item for item in items if item.kind == ItemKind.TOOL_DISPATCH]
    results = [item for item in items if item.kind == ItemKind.TOOL_RESULT]
    assert len(requests) == len(responses) == len(actions) + 1
    assert len(calls) == len(results) == len(actions)
    for response, request in zip(responses, requests, strict=True):
        basis = response.payload["request"]
        # The journal canonicalizes object keys. Check order separately on the wire.
        assert sorted(basis["tool_versions"]) == sorted(tool["function"]["name"] for tool in request["tools"])
        _assert_no_orphan_tool_result(request)
        if scenario == "small-window":
            assert response.payload["context"]["compact_tools"] is True
            assert request["max_tokens"] == 4096
            assert response.payload["context"]["input_estimate"] + request["max_tokens"] <= 8192
    for response, call, result in zip(responses[:-1], calls, results, strict=True):
        assert result.payload["status"] == "ok"
        assert result.payload["dispatch_id"] == call.item_id
        assert result.payload["declaration_seq"] == call.payload["declaration_seq"] == response.seq
        assert call.payload["name"] in response.payload["request"]["tool_versions"]

    first = responses[0].payload["request"]
    if scenario == "auto":
        second = responses[1].payload["request"]
        prefix = requests[0]["tools"]
        assert requests[1]["tools"][: len(prefix)] == prefix
        assert "discover_tools" in first["tool_versions"]
        assert set(second["tool_versions"]) - set(first["tool_versions"]) == {"inspect_data_file"}
        assert (
            responses[1].payload["context"]["deferred_count"] == responses[0].payload["context"]["deferred_count"] - 1
        )
    elif scenario == "full":
        assert "discover_tools" not in first["tool_versions"]
        assert "inspect_data_file" in first["tool_versions"] and responses[0].payload["context"]["deferred_count"] == 0
    assert "57126" in _wire_messages(requests[-1])
    assert "57126" in str(results[-1].payload["output"])
