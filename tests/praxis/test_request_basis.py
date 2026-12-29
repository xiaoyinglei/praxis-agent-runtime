"""The active request, its declarations and the eventual dispatch share one basis."""

import asyncio
from dataclasses import replace
from pathlib import Path

import pytest

from praxis.core.locks import WorkspaceWriteLock
from praxis.interfaces import sdk
from praxis.protocol.session import SessionOptions
from praxis.protocol.tools import ToolSource
from praxis.tools.builtins.filesystem import create_read_tool, create_write_tool
from tests.praxis.acceptance.test_kill9_command_inflight import _tool_resp
from tests.praxis.acceptance.test_kill9_resume import RESP_DONE, _response


class Capture(sdk.ScriptedAdapter):
    def __init__(self, *frames):
        super().__init__([_response(frame) for frame in frames])
        self.sent = []

    async def stream(self, req):
        self.sent.append(req)
        async for event in super().stream(req):
            yield event


@pytest.mark.parametrize(("options", "role"), [
    ({}, "proactive"),
    ({"mode": "never"}, "review_only"),
    ({"subagent_limits": {"max_total": 0}}, "full"),
    ({"enable_subagents": False}, None),
    ({"policy": sdk.PermissionPolicy(tools=(sdk.ToolRule(pattern="spawn_subagent", decision="deny"),))}, None),
])
def test_collaboration_follows_published_capabilities(tmp_path: Path, options: dict, role: str | None) -> None:
    adapter = Capture(RESP_DONE)
    session = sdk.open_session(tmp_path, adapter, **options)
    try:
        assert asyncio.run(session.submit("A development request")).status == "completed"
        response, = [i for i in session.items() if i.kind == "model_response"]
        basis = response.payload["context"]
        assert basis.get("collaboration", {}).get("role") == role
        system = adapter.sent[0].messages[0].content
        assert ("Proactive delegation" in system) == (role in ("proactive", "review_only"))
        assert ("workspace_mode=write" in system) == (role == "proactive")
        assert ("<work_allocation>" in system) == (role == "proactive")
        assert [m.content for m in adapter.sent[0].messages if m.role == "user"] == ["A development request"]
        assert not any(i.kind == "child_allocation" for i in session.items())
    finally:
        session.close()


@pytest.mark.parametrize("explain", [False, True])
def test_planning_context_retires_on_explanation_or_actual_change(tmp_path: Path, explain: bool) -> None:
    adapter = Capture(
        _tool_resp("plan", "update_plan", {
            "plan": [{"step": "Implement", "status": "in_progress"}],
            **({"explanation": "The change is local and small."} if explain else {}),
        }),
        _tool_resp("edit", "write", {"path": "new", "content": "change"}),
        RESP_DONE,
    )
    session = sdk.open_session(tmp_path, adapter)
    try:
        assert asyncio.run(session.submit("Implement")).status == "completed"
        assert ["<work_allocation>" in r.messages[0].content for r in adapter.sent] == [True, not explain, False]
        assert (tmp_path / "new").read_text() == "change"
        assert not any(i.kind == "child_allocation" for i in session.items())
    finally:
        session.close()


@pytest.mark.parametrize("change", ["steering", "instructions"])
def test_basis_is_checked_again_after_waiting_for_the_writer(tmp_path: Path, monkeypatch, change: str) -> None:
    adapter = Capture(_tool_resp("old", "write", {"path": "file", "content": "stale"}), RESP_DONE)
    session = sdk.open_session(tmp_path, adapter)
    acquire = WorkspaceWriteLock.try_acquire

    def update_during_wait(lock):
        monkeypatch.setattr(WorkspaceWriteLock, "try_acquire", acquire)
        if change == "steering":
            session.steer("Wait for my review")
        else:
            (tmp_path / "AGENTS.md").write_text("Wait for my review")
        return False

    monkeypatch.setattr(WorkspaceWriteLock, "try_acquire", update_during_wait)
    try:
        assert asyncio.run(session.submit("edit")).status == "completed"
        assert not (tmp_path / "file").exists()
        assert "Wait for my review" in str(adapter.sent[-1].messages)
        assert not any(item.kind == "tool_dispatch" for item in session.items())
        result, = [item for item in session.items() if item.kind == "tool_result"]
        assert result.payload["status"] == "not_executed"
    finally:
        session.close()


def test_instructions_are_scoped_and_do_not_authorize_the_first_unseen_write(tmp_path: Path) -> None:
    (tmp_path / "AGENTS.md").write_text("Root requirement")
    sub = tmp_path / "lib"
    sub.mkdir()
    (sub / "AGENTS.md").write_text("Only interfaces")
    outside = tmp_path.parent / (tmp_path.name + "-private.txt")
    outside.write_text("Never import this")
    (tmp_path / "alias").mkdir()
    (tmp_path / "alias/AGENTS.md").symlink_to(outside)
    adapter = Capture(
        _tool_resp("old", "write", {"path": "lib/old", "content": "bad"}),
        _tool_resp("fresh", "write", {"path": "lib/fresh", "content": "ok"}),
        _tool_resp("other", "write", {"path": "alias/ok", "content": "ok"}), RESP_DONE,
    )
    session = sdk.open_session(tmp_path, adapter)
    try:
        assert asyncio.run(session.submit("edit")).status == "completed"
        assert "Root requirement" in str(adapter.sent[0].messages)
        assert "Only interfaces" not in str(adapter.sent[0].messages)
        assert "Only interfaces" in str(adapter.sent[1].messages)
        assert "Never import this" not in str(adapter.sent)
        assert not (sub / "old").exists() and (sub / "fresh").read_text() == "ok"
        first = next(i for i in session.items() if i.kind == "tool_result")
        assert first.payload["status"] == "not_executed"
        assert not any(i.kind == "tool_dispatch" and i.payload["call_id"] == "old" for i in session.items())
    finally:
        session.close()


@pytest.mark.parametrize("change", ["instructions", "schema"])
def test_stale_declaration_after_approval_is_not_dispatched(tmp_path: Path, change: str) -> None:
    target = tmp_path / "goal"
    target.write_text("secret")
    instructions = tmp_path / "AGENTS.md"
    instructions.write_text("first")
    policy = sdk.PermissionPolicy(tools=(sdk.ToolRule(pattern="write", decision="ask"),))
    tool = create_write_tool(tmp_path)
    adapter = Capture(_tool_resp("edit", "write", {"path": "new", "content": "answer"}))
    session = sdk.open_session(tmp_path, adapter, thread_id="root", policy=policy,
                               tools=[create_read_tool(tmp_path), tool])
    try:
        paused = asyncio.run(session.submit("inspect"))
        assert paused.pending_approvals
    finally:
        session.close()
    if change == "instructions":
        instructions.write_text("revised")
    else:
        tool = replace(tool, definition=replace(tool.definition, description="different interface"))
    resumed = sdk.open_session(tmp_path, Capture(RESP_DONE), thread_id="root", policy=policy,
                               tools=[create_read_tool(tmp_path), tool])
    try:
        done = asyncio.run(resumed.resume(paused.turn_id, approval={"edit": "allow"}))
        assert done.status == "completed"
        assert not any(i.kind == "tool_dispatch" for i in resumed.items())
        receipt, = [i for i in resumed.items() if i.kind == "tool_result"]
        assert receipt.payload["status"] == "not_executed"
        assert receipt.payload["error"]["code"] == "request_changed"
    finally:
        resumed.close()


def test_deferred_extension_must_be_discovered_before_dispatch(tmp_path: Path) -> None:
    (tmp_path / "goal").write_text("data")
    base = create_read_tool(tmp_path)
    tool = replace(base, source=ToolSource.MCP, definition=replace(base.definition, name="extra_reader"))
    adapter = Capture(
        _tool_resp("premature", "extra_reader", {"path": "goal"}),
        _tool_resp("discover", "discover_tools", {"query": "extra_reader"}),
        _tool_resp("allowed", "extra_reader", {"path": "goal"}), RESP_DONE,
    )
    session = sdk.open_session(
        tmp_path, adapter, extra_tools=[tool], options=SessionOptions(tool_mode="auto"),
        policy=sdk.PermissionPolicy(tools=(sdk.ToolRule(pattern="extra_reader", decision="allow"),)),
    )
    try:
        assert asyncio.run(session.submit("inspect")).status == "completed"
        assert "extra_reader" not in {t.name for t in adapter.sent[0].tools}
        assert "extra_reader" in {t.name for t in adapter.sent[2].tools}
        assert [i.payload["call_id"] for i in session.items() if i.kind == "tool_dispatch"] == ["discover", "allowed"]
    finally:
        session.close()


def test_deferred_session_reopens_with_a_newly_available_extension(tmp_path: Path) -> None:
    session = sdk.open_session(
        tmp_path, Capture(), options=SessionOptions(budget=sdk.Limits(steps=0), tool_mode="auto")
    )
    try:
        pending = asyncio.run(session.submit("inspect"))
        assert pending.reason == "budget_exhausted"
        assert "discover_tools" not in session.tools
    finally:
        session.close()

    base = create_read_tool(tmp_path)
    extra = replace(base, source=ToolSource.MCP, definition=replace(base.definition, name="extra_reader"))
    adapter = Capture(RESP_DONE)
    resumed = sdk.open_session(tmp_path, adapter, extra_tools=[extra], resume_turn_id=pending.turn_id)
    try:
        assert asyncio.run(resumed.resume(pending.turn_id, extend={"steps": 1})).status == "completed"
        names = {tool.name for tool in adapter.sent[0].tools}
        assert "discover_tools" in names and "extra_reader" not in names
    finally:
        resumed.close()


def test_active_directory_instructions_can_replace_a_full_previous_scope(tmp_path: Path) -> None:
    for directory in ("a", "b"):
        folder = tmp_path / directory
        folder.mkdir()
        (folder / "AGENTS.md").write_text("x" * 25_000 + f" follow {directory}")
    adapter = Capture(
        _tool_resp("discover-a", "read", {"path": "a/AGENTS.md"}),
        _tool_resp("discover-b", "write", {"path": "b/goal", "content": "stale"}),
        _tool_resp("apply", "write", {"path": "b/goal", "content": "fresh"}),
        RESP_DONE,
    )
    session = sdk.open_session(tmp_path, adapter)
    try:
        assert asyncio.run(session.submit("inspect a and edit b")).status == "completed"
        assert "follow a" in adapter.sent[1].messages[0].content
        assert "follow b" in adapter.sent[2].messages[0].content
        assert (tmp_path / "b/goal").read_text() == "fresh"
    finally:
        session.close()
