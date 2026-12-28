"""Exercise model projections against the same durable receipts before and after a policy change."""

import asyncio
from contextlib import closing
from dataclasses import replace

import pytest

from praxis.core.context import to_messages
from praxis.interfaces import sdk
from praxis.protocol.items import Item, ItemKind
from praxis.tools.builtins.filesystem import create_read_tool
from tests.praxis.test_request_basis import RESP_DONE, Capture, _tool_resp
from tests.praxis.test_skills_context import _catalog, _manifest
from tests.praxis.test_web_fetch import fetch, make_tool, page, run_tool
from tests.praxis.tool_facts import window


@pytest.mark.parametrize("denied", [True, False])
def test_large_receipt_instruction_depends_on_actual_publication(tmp_path, denied):
    (tmp_path / "example").write_text("a" * 8000)
    base = create_read_tool(tmp_path)
    small = replace(base, definition=replace(base.definition, name="small"), max_model_output_bytes=512)
    policy = sdk.PermissionPolicy(
        tools=(sdk.ToolRule(pattern="read_artifact", decision="deny"),) if denied else (),
    )
    model = Capture(_tool_resp("first", "small", {"path": "example"}), RESP_DONE)
    with closing(sdk.open_session(tmp_path, model, extra_tools=[small], policy=policy)) as session:
        asyncio.run(session.submit("read example"))
        (persisted,) = [item for item in session.items() if item.kind == ItemKind.TOOL_RESULT]
        digest = persisted.payload["evidence"]["artifact_digest"]
        raw = persisted.payload["output"]
        assert f"artifact://{digest}" in raw
        assert "read_artifact" not in raw
        request = model.sent[-1]
        (body,) = [message.content for message in request.messages if message.role == "tool"]
        assert ("read_artifact" in body) == (not denied)
        assert ("read_artifact" in {tool.name for tool in request.tools}) == (not denied)
        assert digest in body
        assert ("unavailable" in body) == denied


def test_reader_guidance_depends_on_availability_and_preserves_receipt():
    digest = "b" * 64
    items = window("big", "real output", evidence={"artifact_digest": digest, "artifact_bytes": 7000})
    summary = Item(
        "sum",
        "thread",
        "turn",
        4,
        ItemKind.SUMMARY,
        {
            "text": "remaining work",
            "dialogue_seqs": (1,),
            "evidence_artifact": f"artifact://{digest}",
            "receipt_notes": {"1": "prior observation"},
        },
        0,
    )
    body = "\n".join(m.content for m in to_messages([*items, summary], can_read_artifacts=False))
    assert "read_artifact" not in body
    assert "real output" in body and "remaining work" in body and "prior observation" in body
    assert items[-1].payload["output"] == "real output"
    assert any("read_artifact" in m.content for m in to_messages([*items, summary], can_read_artifacts=True))


def test_skill_navigation_only_advertises_published_invocation(tmp_path):
    catalog = _catalog(_manifest("unavailable", "hidden capability"))
    policy = sdk.PermissionPolicy(tools=(sdk.ToolRule(pattern="invoke_skill", decision="deny"),))
    model = Capture(RESP_DONE)
    with closing(sdk.open_session(tmp_path, model, skills_catalog=catalog, policy=policy)) as session:
        asyncio.run(session.submit("test"))
        request = model.sent[0]
        assert "invoke_skill" not in {t.name for t in request.tools}
        assert "hidden capability" not in str(request.messages)


def test_redirect_projection_keeps_public_location_without_query_or_fragment():
    target = "https://example.com/final?key=PRIVATE#sensitive"
    tool, _ = make_tool(
        [
            page(b"", status="302 Found", extra_headers=(("Location", target),)),
            page(b"<p>hello</p>"),
        ]
    )
    result = run_tool(tool, {})
    output = result.public("c").output
    assert output["final_url"] == "https://example.com/final" and output["content_type"] and output["total_bytes"] == 12
    assert "PRIVATE" not in str(output) and "sensitive" not in str(output) and "hello" in output["text"]
    assert "PRIVATE" in result.evidence["final_url"]


def test_web_extraction_cap_does_not_offer_a_nonexistent_page():
    result, _ = fetch(b"a" * 202000, content_type="text/plain", arguments={"start_line": 391})
    assert result.output["source_truncated"] and not result.output["has_more_lines"]
    assert "next_start_line" not in result.output
    tool, _ = make_tool([])
    assert "next_start_line" in tool.definition.description


def test_incomplete_render_and_remaining_lines_are_independent():
    from praxis.adapters.web.tools import _success_result

    r = _success_result(
        "body",
        {"load_timeouts": ["host-only detail"], "truncated": True, "end_line": 3, "line_count": 8},
        truncated=True,
    )
    result = to_messages(window("web_fetch", r.output, evidence=r.evidence))[-1]
    assert result.result.output["has_more_lines"] and result.result.output["next_start_line"] == 4
    assert result.result.output["render_incomplete"] and "host-only detail" not in result.content


@pytest.mark.parametrize("tool,key", [("bash", "state"), ("manage_command", "status")])
def test_command_state_is_distinct_from_tool_status(tool, key):
    output = {key: "cancelled", "exit_code": 2}
    message = to_messages(window(tool, output))[-1]
    assert message.result.output == output and message.result.error is None


def test_explicit_empty_registry_omits_skill_navigation(tmp_path):
    catalog = _catalog(_manifest("missing", "hidden capability"))
    model = Capture(RESP_DONE)
    with closing(sdk.open_session(tmp_path, model, skills_catalog=catalog, tools=())) as session:
        asyncio.run(session.submit("test"))
        assert not model.sent[0].tools
        assert "hidden capability" not in str(model.sent[0].messages)


@pytest.mark.parametrize("orphan", [True, False])
def test_result_across_snapshots_matches_full_replay(tmp_path, orphan):
    from praxis.core.working_state import WorkingState

    model = Capture(_tool_resp("first", "read", {"path": "missing.txt"}), RESP_DONE)
    with closing(sdk.open_session(tmp_path, model)) as session:
        turn = asyncio.run(session.submit("read missing"))
        items = list(session.items())
    index = next(i for i, item in enumerate(items) if item.kind == ItemKind.TOOL_RESULT)
    receipt = items[index]
    if orphan:
        items[index] = replace(receipt, payload={k: v for k, v in receipt.payload.items() if k != "declaration_seq"})
    incremental = WorkingState(turn.turn_id, items[:index])
    incremental.observe(items)
    replayed = WorkingState(turn.turn_id, items)
    assert bool(replayed.failures) is not orphan
    assert incremental.failures == replayed.failures
    assert incremental.receipts == replayed.receipts


def test_state_pairs_each_batch_only_once(tmp_path, monkeypatch):
    from praxis.core.working_state import WorkingState
    from praxis.protocol import call_history as history

    model = Capture(_tool_resp("first", "discover_tools", {"query": "web"}), RESP_DONE)
    with closing(sdk.open_session(tmp_path, model)) as session:
        turn = asyncio.run(session.submit("find"))
        items = list(session.items())
    seen = []
    original = history.declared_tool_calls

    def count(item):
        seen.append(item.seq)
        return original(item)

    monkeypatch.setattr(history, "declared_tool_calls", count)
    state = WorkingState(turn.turn_id, items)
    state.observe(items)
    assert "web_fetch" in state.discoveries.loaded
    assert len(seen) == len(set(seen))
