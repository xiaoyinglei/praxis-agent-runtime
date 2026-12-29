"""A narrow context can change initial exposure, never authority or output reserve."""

import asyncio
from contextlib import closing
from dataclasses import replace

import pytest

from praxis.interfaces import sdk
from praxis.protocol.session import SessionOptions
from tests.praxis.test_tool_discovery import RESP_DONE, Capture, _tool_resp, find, names


def _narrow(adapter):
    return replace(
        sdk.bind_model(adapter),
        context_window_tokens=100_000,
        measure_tokens=lambda request: 100_001 if "spawn_subagent" in names(request) else 500,
    )


def test_measure_before_deferring_and_publish_only_on_next_request(tmp_path):
    (tmp_path / "target.txt").write_text("example")
    early = find("select:list_files")
    early["tool_calls"] += _tool_resp("too-soon", "list_files", {})["tool_calls"]
    model = Capture(early, _tool_resp("ready", "list_files", {}), RESP_DONE)
    with closing(sdk.open_session(tmp_path, _narrow(model))) as session:
        result = asyncio.run(session.submit("find the file"))
        assert result.status == "completed"
        initial, after, final = model.sent
        assert {
            "read",
            "write",
            "apply_patch",
            "bash",
            "manage_command",
            "update_plan",
            "read_artifact",
            "discover_tools",
        } <= names(initial)
        assert not {"list_files", "spawn_subagent"} & names(initial)
        assert "Team lead mode" not in initial.messages[0].content
        description = next(t.description for t in initial.tools if t.name == "discover_tools")
        assert "files" in description and "agents" in description
        assert names(after) - names(initial) == {"list_files"}
        assert "target.txt" in str(final.messages)
        assert initial.max_output_tokens == after.max_output_tokens == final.max_output_tokens
        before, blocked, executed = [i.payload for i in session.items() if i.kind == "tool_result"]
        assert before["status"] == executed["status"] == "ok"
        assert blocked["error"]["code"] == "tool_not_loaded"
        assert blocked["status"] == "not_executed" and "dispatch_id" not in blocked
        assert [i.payload["call_id"] for i in session.items() if i.kind == "tool_dispatch"] == ["lookup", "ready"]
        for message, frame in zip((i for i in session.items() if i.kind == "model_response"), model.sent, strict=True):
            basis = message.payload["request"]
            assert message.payload["context"]["compact_tools"] is True
            assert set(basis["tool_versions"]) == names(frame)
            assert message.payload["context"]["input_estimate"] == 500


def test_compact_discovery_approval_keeps_its_catalog_on_reopen(tmp_path):
    policy = sdk.PermissionPolicy(tools=(sdk.ToolRule(pattern="discover_tools", decision="ask"),))
    model = Capture(find("select:wait_subagent"))
    with closing(sdk.open_session(tmp_path, _narrow(model), policy=policy)) as session:
        paused = asyncio.run(session.submit("check on an earlier worker"))
        assert paused.status == "paused"
    restarted = Capture(RESP_DONE)
    with closing(
        sdk.open_session(tmp_path, _narrow(restarted), policy=policy, resume_turn_id=paused.turn_id)
    ) as session:
        result = asyncio.run(session.resume(paused.turn_id, approval={"lookup": "allow"}))
        assert result.status == "completed"
        (receipt,) = [i.payload for i in session.items() if i.kind == "tool_result"]
        assert receipt["status"] == "ok"
        assert "wait_subagent" in names(restarted.sent[0])


@pytest.mark.parametrize("mode,denied", [("full", False), ("auto", True)])
def test_full_mode_or_denied_discovery_cannot_be_silently_reduced(tmp_path, mode, denied):
    policy = sdk.PermissionPolicy(tools=(sdk.ToolRule(pattern="discover_tools", decision="deny"),) if denied else ())
    model = Capture(RESP_DONE)
    with closing(
        sdk.open_session(tmp_path, _narrow(model), policy=policy, options=SessionOptions(tool_mode=mode))
    ) as session:
        result = asyncio.run(session.submit("test"))
        assert result.status == "interrupted" and result.reason == "context_window_exceeded"
        assert not model.sent


def test_compact_mode_rechecks_visibility_for_each_group(tmp_path):
    policy = sdk.PermissionPolicy(tools=(sdk.ToolRule(pattern="list_files", decision="deny"),))
    model = Capture(find("select:list_files,search_text"), RESP_DONE)
    with closing(sdk.open_session(tmp_path, _narrow(model), policy=policy)) as session:
        assert asyncio.run(session.submit("lookup")).status == "completed"
        assert not any("list_files" in names(frame) for frame in model.sent)
        assert {"search_text"} == names(model.sent[-1]) - names(model.sent[0])


def test_large_window_publishes_controllers_even_if_the_summary_threshold_is_low(tmp_path):
    model = Capture(RESP_DONE)
    client = replace(
        sdk.bind_model(model),
        compact_limit_tokens=100,
        context_window_tokens=100_000,
        measure_tokens=lambda request: 200,
    )
    with closing(sdk.open_session(tmp_path, client)) as session:
        assert asyncio.run(session.submit("quick check")).status == "completed"
        assert {"spawn_subagent", "wait_subagent", "search_text", "list_files"} <= names(model.sent[0])
        basis = next(i.payload["request"] for i in session.items() if i.kind == "model_response")
        assert not basis.get("compact_tools")
