"""Storage paging and approval bindings used by both interactive interfaces."""

from __future__ import annotations

import asyncio
import json
import os
import threading
from pathlib import Path

import pytest

from praxis.interfaces.chat import Chat
from praxis.interfaces.sdk import (
    CompletionPolicy,
    HostJobs,
    ItemKind,
    Limits,
    ModelResponse,
    PermissionPolicy,
    ScriptedAdapter,
    ToolCall,
    ToolRule,
    TurnResult,
    TurnStatus,
    Usage,
    open_session,
    open_session_controls,
)
from praxis.interfaces.tui.app import render_operator_output
from praxis.protocol.session import SessionOptions


def test_paged_sdk_reads_keep_the_opening_and_terminal_order(workspace: Path) -> None:
    responses = [ModelResponse(f"answer {n}", (), Usage(1, 1), "stop") for n in range(4)]

    async def run() -> None:
        session = open_session(workspace, ScriptedAdapter(responses), thread_id="paging")
        try:
            turns = [await session.submit(f"prompt {n}") for n in range(4)]
            recent = session.recent_items(limit=3)
            past = session.recent_items(limit=2, before_seq=recent[0].seq)
            assert len(past) == 2
            assert past[-1].seq < recent[0].seq
            assert session.items(after_seq=recent[0].seq, limit=1) == [recent[1]]
            turn = turns[0].turn_id
            opening, final = session.turn_history(turn, before_seq=recent[-1].seq + 1, limit=1)
            assert opening.kind == ItemKind.USER_MESSAGE and opening.payload["text"] == "prompt 0"
            assert final.kind == ItemKind.TURN_STATUS and final.payload["to"] == "completed"
            other = open_session(workspace, ScriptedAdapter([]), thread_id="foreign")
            try:
                with pytest.raises(ValueError, match="different thread"):
                    other.turn_history(turn, before_seq=recent[-1].seq + 1, limit=1)
            finally:
                await other.aclose()
        finally:
            await session.aclose()

    asyncio.run(run())


def test_operator_output_brings_the_exact_preview_id_before_long_metadata() -> None:
    preview_id = "a" * 64
    output = render_operator_output(json.dumps({"notes": "b" * 3000, "preview_id": preview_id}))
    assert output.splitlines()[0] == f"Preview ID {preview_id}"
    assert len(output.splitlines()) > 3
    assert render_operator_output("plain text stays visible") == "plain text stays visible"


def test_chat_only_records_the_selected_approval_epoch(workspace: Path) -> None:
    call = ToolCall("write-1", "write", {"path": "note.txt", "content": "approved"})
    responses = [ModelResponse("", (call,), Usage(1, 1), "tool_calls"), ModelResponse("done", (), Usage(1, 1), "stop")]
    policy = PermissionPolicy(tools=(ToolRule(pattern="write", decision="ask"),))

    async def run() -> None:
        session = open_session(workspace, ScriptedAdapter(responses), policy=policy, thread_id="approvals")
        try:
            chat = Chat(session)
            result = await chat.dispatch("Write the note.")
            assert isinstance(result, TurnResult) and result.status is TurnStatus.PAUSED
            request, = result.pending_approvals
            bad = await chat.respond_to_approval(result.turn_id, request.request_seq + 1, "allow")
            assert isinstance(bad, str) and "stale approval request" in bad
            assert not any(item.kind == ItemKind.APPROVAL_DECISION for item in session.items())
            assert not (workspace / "note.txt").exists()
            accepted = await chat.respond_to_approval(result.turn_id, request.request_seq, "allow")
            assert isinstance(accepted, TurnResult) and accepted.status is TurnStatus.COMPLETED
            decisions = [item for item in session.items() if item.kind == ItemKind.APPROVAL_DECISION]
            used = [item for item in session.items() if item.kind == ItemKind.APPROVAL_CONSUMED]
            assert [item.payload["request_seq"] for item in decisions] == [request.request_seq]
            assert [item.payload["request_seq"] for item in used] == [request.request_seq]
            assert (workspace / "note.txt").read_text(encoding="utf-8") == "approved"
        finally:
            await session.aclose()

    asyncio.run(run())


def test_a_new_pause_reusing_the_call_id_requires_its_own_decision(workspace: Path) -> None:
    first = ToolCall("same-id", "write", {"path": "first.txt", "content": "first"})
    second = ToolCall("same-id", "write", {"path": "second.txt", "content": "second"})
    responses = [
        ModelResponse("", (first,), Usage(1, 1), "tool_calls"),
        ModelResponse("", (second,), Usage(1, 1), "tool_calls"),
        ModelResponse("done", (), Usage(1, 1), "stop"),
    ]
    policy = PermissionPolicy(tools=(ToolRule(pattern="write", decision="ask"),))

    async def run() -> None:
        adapter = ScriptedAdapter(responses)
        session = open_session(workspace, adapter, policy=policy, thread_id="reused-call")
        peer = open_session(workspace, adapter, policy=policy, thread_id=session.thread_id)
        try:
            original = await session.submit("Write two files.")
            original_request, = original.pending_approvals
            later = await peer.resume(original.turn_id, approval={first.call_id: "deny"})
            later_request, = later.pending_approvals
            assert later_request.call_id == original_request.call_id
            assert later_request.request_seq != original_request.request_seq

            chat = Chat(session)
            stale = await chat.respond_to_approval(original.turn_id, original_request.request_seq, "allow")
            assert isinstance(stale, str) and "stale approval request" in stale
            assert not (workspace / "second.txt").exists()

            peer.record_approval(later.turn_id, later_request.request_seq, "allow")
            resumed = await chat.dispatch(f"/resume {later.turn_id}")
            assert isinstance(resumed, TurnResult) and resumed.status is TurnStatus.COMPLETED
            assert (workspace / "second.txt").read_text(encoding="utf-8") == "second"
            assert not (workspace / "first.txt").exists()
        finally:
            await peer.aclose()
            await session.aclose()

    asyncio.run(run())


def test_chat_reopens_a_turn_using_its_persisted_delivery_tools(workspace: Path) -> None:
    async def run() -> None:
        original = open_session(
            workspace,
            ScriptedAdapter([]),
            thread_id="delivery",
            options=SessionOptions(budget=Limits(steps=0), completion_policy=CompletionPolicy()),
        )
        try:
            paused = await original.submit("Prepare the delivery.")
            assert paused.status is TurnStatus.PAUSED and paused.reason == "budget_exhausted"
        finally:
            await original.aclose()
        adapter = ScriptedAdapter([ModelResponse("done", (), Usage(1, 1), "stop")])
        ordinary = open_session(workspace, adapter, thread_id="delivery")
        try:
            assert "verify_changes" not in ordinary.tools
            blocked = await Chat(ordinary).dispatch(f"/resume {paused.turn_id} --extend-steps 1")
            assert isinstance(blocked, str) and "restore its runtime" in blocked
            assert adapter.last_request is None

            def reopen(turn_id: str):
                return open_session(workspace, adapter, resume_turn_id=turn_id)

            result = await Chat(ordinary, open_resume=reopen).dispatch(f"/resume {paused.turn_id} --extend-steps 1")
            assert isinstance(result, TurnResult) and result.status is TurnStatus.COMPLETED
            assert adapter.last_request is not None
            assert "verify_changes" in {definition.name for definition in adapter.last_request.tools}
        finally:
            await ordinary.aclose()

    asyncio.run(run())


@pytest.mark.parametrize("require_integration", [False, True])
def test_chat_preserves_explicit_subagent_opt_out_on_resume(workspace: Path, require_integration: bool) -> None:
    async def run() -> None:
        thread_id = "older-delivery"
        original = open_session(
            workspace,
            ScriptedAdapter([]),
            thread_id=thread_id,
            options=SessionOptions(budget=Limits(steps=0), completion_policy=CompletionPolicy()),
            enable_subagents=False,
        )
        try:
            paused = await original.submit("Prepare the delivery.")
            assert paused.status is TurnStatus.PAUSED
        finally:
            await original.aclose()
        adapter = ScriptedAdapter([ModelResponse("done", (), Usage(1, 1), "stop")])
        current = open_session(
            workspace, adapter, thread_id=thread_id,
            options=SessionOptions(completion_policy=CompletionPolicy(integrate_write_children=require_integration)),
        )
        try:
            assert "integrate_child_workspace" in current.tools
            chat = Chat(current, open_resume=lambda turn_id: open_session(workspace, adapter, resume_turn_id=turn_id))
            result = await chat.dispatch(f"/resume {paused.turn_id} --extend-steps 1")
            assert isinstance(result, TurnResult) and result.status is TurnStatus.COMPLETED
            assert adapter.last_request is not None
            assert "integrate_child_workspace" not in {definition.name for definition in adapter.last_request.tools}
        finally:
            await current.aclose()

    asyncio.run(run())


def test_check_command_refuses_a_fifo_without_blocking_the_chat(workspace: Path) -> None:
    pipe = workspace / "waiting-config"
    os.mkfifo(pipe)

    async def run() -> None:
        session = open_session(workspace, ScriptedAdapter([]))
        try:
            chat = Chat(session)
            result = await asyncio.wait_for(chat.dispatch(f"/checks '{pipe}' --wait"), timeout=3)
            assert isinstance(result, str) and "channel config must be a regular file" in result
            assert await chat.dispatch("/status") == "no turns yet"
        finally:
            await session.aclose()

    asyncio.run(run())


def test_ctrl_c_during_host_enqueue_stops_the_observer_only(
    workspace: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = HostJobs.enqueue_start

    async def run() -> None:
        loop = asyncio.get_running_loop()
        queued = asyncio.Event()
        release = threading.Event()

        def enqueue(jobs: HostJobs, key: str, text: str):
            job = original(jobs, key, text)
            loop.call_soon_threadsafe(queued.set)
            if not release.wait(5):
                raise TimeoutError("test did not release the host acknowledgement")
            return job

        monkeypatch.setattr(HostJobs, "enqueue_start", enqueue)
        session = open_session_controls(workspace, thread_id="detached")
        chat = Chat(session, background=True)
        operation = asyncio.create_task(chat.dispatch("Continue in the host."))
        try:
            await asyncio.wait_for(queued.wait(), timeout=5)
            assert chat.interrupt()
            release.set()
            result = await asyncio.wait_for(operation, timeout=3)
            assert result == "Stopped watching host job 1."
            job, = HostJobs(session).list("queued")
            assert job.turn_id is None and not session.items()
        finally:
            release.set()
            await asyncio.gather(operation, return_exceptions=True)
            await session.aclose()

    asyncio.run(run())
