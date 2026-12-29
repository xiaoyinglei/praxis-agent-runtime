"""Tool exposure, discovery, and the model-facing history must agree across steps."""

import asyncio
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from praxis.core.compaction import maybe_compact
from praxis.core.context_window import ContextWindow
from praxis.core.tool_discovery import Discoveries, step_tools
from praxis.interfaces import sdk
from praxis.protocol.session import SessionOptions
from praxis.protocol.tools import ToolSource
from praxis.store.artifacts import ArtifactStore
from praxis.tools.builtins.filesystem import create_read_tool
from tests.praxis.test_compaction import _measure, _summary_adapter
from tests.praxis.test_request_basis import RESP_DONE, Capture, _tool_resp


def extra(root, name, group="mcp.sample"):
    base = create_read_tool(root)
    return replace(base, source=ToolSource.MCP, discovery_group=group,
                   definition=replace(base.definition, name=name))


def find(query, **kwargs):
    return _tool_resp("lookup", "discover_tools", {"query": query, **kwargs})


def names(req):
    return {tool.name for tool in req.tools}


def test_dynamic_catalog_tracks_add_replace_remove_and_does_not_leak_across_turns(tmp_path):
    a, b = extra(tmp_path, "alpha"), extra(tmp_path, "beta")
    model = Capture(RESP_DONE, find("alpha"), RESP_DONE, find("beta"), RESP_DONE, RESP_DONE)
    session = sdk.open_session(tmp_path, model, tools=())
    try:
        asyncio.run(session.submit("empty"))
        session.replace_capability_tools([], [a])
        asyncio.run(session.submit("first"))
        session.replace_capability_tools([a], [b])
        asyncio.run(session.submit("second"))
        session.replace_capability_tools([b], [])
        asyncio.run(session.submit("gone"))
        assert list(map(names, model.sent)) == [
            set(), {"discover_tools"}, {"discover_tools", "alpha"},
            {"discover_tools"}, {"discover_tools", "beta"}, set(),
        ]
    finally:
        session.close()


@pytest.mark.parametrize(("query", "expected"), [
    ("web", {"web_fetch", "web_search"}),
    ("select:web_search,web_fetch,web_search", {"web_fetch", "web_search"}),
    ("检查电子表格", {"inspect_data_file"}),
    ("+search +public", {"web_search"}),
    ("no-such-xyzzy", set()),
])
def test_only_selected_schemas_published_on_next_request(tmp_path, query, expected):
    model = Capture(find(query), RESP_DONE)
    session = sdk.open_session(tmp_path, model)
    try:
        asyncio.run(session.submit("lookup"))
        first, second = model.sent
        assert names(second) - names(first) == expected
        assert len(names(second)) == len(second.tools)
        receipt = next(i for i in session.items() if i.kind == "tool_result")
        assert set(receipt.payload["evidence"]["tool_versions"]) == expected
        assert "input_schema" not in str(receipt.payload["output"])
        assert receipt.payload["status"] == "ok"
        assert set(receipt.payload["output"]) == expected
    finally:
        session.close()


def test_paging_and_denied_service_are_filtered_before_search(tmp_path):
    tools = [extra(tmp_path, f"t{n}") for n in range(8)] + [extra(tmp_path, "secret", "mcp.private")]
    model = Capture(find("*", limit=3, offset=3), find("secret"), RESP_DONE)
    session = sdk.open_session(tmp_path, model, tools=tools, policy=sdk.PermissionPolicy(
        tools=(sdk.ToolRule(pattern="secret", decision="deny"),)))
    try:
        asyncio.run(session.submit("page"))
        assert "mcp.private" not in model.sent[0].tools[0].description
        assert names(model.sent[1]) == {"discover_tools", "t3", "t4", "t5"}
        first, second = [i.payload for i in session.items() if i.kind == "tool_result"]
        assert first["output"] == ("t3", "t4", "t5")
        assert second["output"] == () and second["status"] == "ok"
    finally:
        session.close()


def test_discovery_disabled_keeps_allowed_tools_reachable(tmp_path):
    model = Capture(RESP_DONE)
    session = sdk.open_session(tmp_path, model, policy=sdk.PermissionPolicy(tools=(
        sdk.ToolRule(pattern="discover_tools", decision="deny"),
        sdk.ToolRule(pattern="web_fetch", decision="deny"),
    )))
    try:
        asyncio.run(session.submit("question"))
        view = names(model.sent[0])
        assert "web_search" in view and {"discover_tools", "web_fetch"}.isdisjoint(view)
    finally:
        session.close()


def test_same_batch_does_not_authorize_unpublished_call_or_forged_result(tmp_path):
    batch = find("alpha")
    batch["tool_calls"].extend(_tool_resp("early", "alpha", {"path": "file"})["tool_calls"])
    model = Capture(batch, RESP_DONE)
    session = sdk.open_session(tmp_path, model, extra_tools=[extra(tmp_path, "alpha")])
    try:
        turn = asyncio.run(session.submit("test"))
        items = session.store.read_turn_items(turn.turn_id)
        assert [i.payload["name"] for i in items if i.kind == "tool_dispatch"] == ["discover_tools"]
        receipts = [i for i in items if i.kind == "tool_result"]
        assert receipts[-1].payload["error"]["code"] == "tool_not_loaded"
        assert receipts[-1].payload["status"] == "not_executed" and "dispatch_id" not in receipts[-1].payload
        assert "alpha" in names(model.sent[1])
        assert not Discoveries(turn.turn_id, receipts).loaded
        assert not Discoveries("another", items).loaded
        for patch in ({"dispatch_id": "forged"}, {"error": {"code": "forged", "message": "bad"}}, {"status": "denied"}):
            invalid = [replace(i, payload={**i.payload, **patch}) if i is receipts[0] else i for i in items]
            assert not Discoveries(turn.turn_id, invalid).loaded
        changed = extra(tmp_path, "alpha")
        changed = replace(changed, approval_binding="changed service")
        step = step_tools({"alpha": changed}, session.permissions, "auto", Discoveries(turn.turn_id, items))
        assert "alpha" not in {t.definition.name for t in step.candidate_tools}
    finally:
        session.close()


def test_discovery_survives_zero_tail_compaction_and_reopen(tmp_path):
    adapter = Capture(find("web"))
    session = sdk.open_session(
        tmp_path, adapter, options=SessionOptions(budget=sdk.Limits(steps=1)), thread_id="restore"
    )
    try:
        result = asyncio.run(session.submit("check"))
        assert result.reason == "budget_exhausted"
        turn = result.turn_id

        def window():
            return session.store.snapshot(lambda conn: ContextWindow("restore").advance(conn, turn))[0]

        outcome = asyncio.run(maybe_compact(
            store=session.store, adapter=_summary_adapter("short summary"), thread_id="restore",
            turn_id=turn, items=window(), limit_tokens=1, keep_tail_items=0,
            artifacts=ArtifactStore(tmp_path / "archive"), measure_tokens=_measure,
        ))
        assert outcome and outcome.compacted
        assert not any(i.kind == "tool_result" for i in window())
    finally:
        session.close()
    resumed = Capture(RESP_DONE, RESP_DONE)
    session = sdk.open_session(tmp_path, resumed, resume_turn_id=turn)
    try:
        done = asyncio.run(session.resume(turn, extend={"steps": 1}))
        assert done.status == "completed"
        assert {"web_search", "web_fetch"} <= names(resumed.sent[0])
        asyncio.run(session.submit("new turn"))
        assert {"web_search", "web_fetch"}.isdisjoint(names(resumed.sent[1]))
    finally:
        session.close()


def test_active_group_stays_direct_and_reserved_name_is_not_replaceable(tmp_path):
    base = extra(tmp_path, "live")
    model = Capture(RESP_DONE)
    session = sdk.open_session(tmp_path, model, extra_tools=[replace(base, active=lambda: True)])
    try:
        asyncio.run(session.submit("page"))
        assert "live" in names(model.sent[0])
        with pytest.raises(ValueError):
            session.replace_capability_tools([], [extra(tmp_path, "discover_tools")])
    finally:
        session.close()


def test_browser_catalog_import_does_not_preload_a_conflicting_driver():
    subprocess.run([sys.executable, "-B", "-c",
                    "import sys, praxis.adapters.browser_plugin.tools; "
                    "assert 'playwright.async_api' not in sys.modules"], check=True, cwd=Path(__file__).parents[2])



def test_measured_request_excludes_cold_tools_and_blocks_reuse_until_reloaded(tmp_path):
    model = Capture(find("alpha"), find("beta"), _tool_resp("retry", "alpha", {"path": "x"}), RESP_DONE)
    client = replace(
        sdk.bind_model(model), compact_limit_tokens=50,
        measure_tokens=lambda req: 100 if {"alpha", "beta"} <= names(req) else 40,
    )
    session = sdk.open_session(tmp_path, client, extra_tools=[extra(tmp_path, "alpha"), extra(tmp_path, "beta")])
    try:
        asyncio.run(session.submit("discover"))
        assert "alpha" in names(model.sent[1])
        assert "beta" in names(model.sent[2]) and "alpha" not in names(model.sent[2])
        responses = [i.payload for i in session.items() if i.kind == "model_response"]
        assert len(responses) == 4
        for req, response in zip(model.sent, responses, strict=True):
            assert set(response["request"]["tool_versions"]) == names(req)
        assert responses[2]["request"]["omitted"] == ({"name": "alpha", "reason": "context_limit"},)
        last = [i.payload for i in session.items() if i.kind == "tool_result"][-1]
        assert last["error"]["code"] == "tool_not_loaded"
        assert last["status"] == "not_executed" and "dispatch_id" not in last
    finally:
        session.close()


def test_oversized_selection_explains_actual_capacity_without_truncating_schema(tmp_path):
    model = Capture(find("huge"), RESP_DONE)
    client = replace(
        sdk.bind_model(model), context_window_tokens=100_000,
        measure_tokens=lambda req: 200_000 if "huge" in names(req) else 100,
    )
    session = sdk.open_session(tmp_path, client, extra_tools=[extra(tmp_path, "huge")])
    try:
        assert asyncio.run(session.submit("load")).status == "completed"
        assert "huge" not in names(model.sent[1])
        assert "exceed the available context" in model.sent[1].messages[0].content
        assert "discover_tools" in names(model.sent[1])
    finally:
        session.close()


def test_reopen_discovery_approval_rejects_changed_catalog(tmp_path):
    policy = sdk.PermissionPolicy(tools=(sdk.ToolRule(pattern="discover_tools", decision="ask"),))
    model = Capture(find("alpha"))
    session = sdk.open_session(tmp_path, model, policy=policy, extra_tools=[extra(tmp_path, "alpha")])
    try:
        turn = asyncio.run(session.submit("ask"))
        assert turn.status == "paused"
    finally:
        session.close()
    follow = Capture(RESP_DONE)
    session = sdk.open_session(tmp_path, follow, policy=policy, resume_turn_id=turn.turn_id,
                               extra_tools=[extra(tmp_path, "beta")])
    try:
        asyncio.run(session.resume(turn.turn_id, approval={"lookup": "allow"}))
        receipt, = [i.payload for i in session.items() if i.kind == "tool_result"]
        assert receipt["error"]["code"] == "request_changed"
        assert "alpha" not in names(follow.sent[0])
    finally:
        session.close()
