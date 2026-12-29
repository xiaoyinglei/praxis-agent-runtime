"""Cross-connection controls, approval identity and execution ownership."""

from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import AsyncIterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from threading import Barrier
from typing import Literal
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from praxis import composition
from praxis.interfaces import sdk
from praxis.interfaces.cli.main import app
from praxis.protocol.hooks import HookOutcome, HookSetup, HookSpec
from praxis.protocol.items import ItemKind
from praxis.protocol.json import JsonValue
from praxis.protocol.messages import ToolCall
from praxis.protocol.models import ModelEvent, ModelResponse, Usage, WireRequest
from praxis.protocol.policy import PathRule, ToolRule
from praxis.store.log import ItemEntry


def _response(text: str, path: str | None = None) -> ModelResponse:
    calls = (ToolCall("same", "write", {"path": path, "content": text}),) if path else ()
    return ModelResponse(
        content=text, tool_calls=calls, usage=Usage(input_tokens=1, output_tokens=1),
        finish_reason="tool_calls" if calls else "stop",
    )


def _policy(verdict: Literal["allow", "ask", "deny"] = "ask") -> sdk.PermissionPolicy:
    return sdk.PermissionPolicy(tools=(ToolRule(pattern="write", decision=verdict),))


def test_approval_control_reads_current_request_without_loading_turn_history(workspace: Path) -> None:
    adapter = sdk.ScriptedAdapter([_response("A", "a.txt")])
    with closing(sdk.open_session(workspace, adapter, policy=_policy())) as session:
        paused = asyncio.run(session.submit("start"))
        request_seq = paused.pending_approvals[0].request_seq
        session.store.append_items(session.thread_id, paused.turn_id, [
            ItemEntry(ItemKind.USER_MESSAGE, {"text": "unrelated history" * 1000}) for _ in range(64)
        ])
        statements: list[str] = []
        session.store.transact(lambda conn: conn.set_trace_callback(statements.append))
        try:
            decision_seq = session.record_approval(paused.turn_id, request_seq, "allow")
            assert session.record_approval(paused.turn_id, request_seq, "allow") == decision_seq
            ready, = session.ready_approvals()
        finally:
            session.store.transact(lambda conn: conn.set_trace_callback(None))
        assert ready.request_seq == request_seq
        assert all(f"FROM items WHERE turn_id = '{paused.turn_id}' ORDER BY seq" not in sql for sql in statements)


def test_approval_first_writer_wins_and_reopen_consumes_once(workspace: Path) -> None:
    session = sdk.open_session(workspace, sdk.ScriptedAdapter([_response("write A", "a.txt")]), policy=_policy())
    paused = asyncio.run(session.submit("start"))
    thread_id = session.thread_id
    session.close()
    req = paused.pending_approvals[0].request_seq
    barrier = Barrier(2)

    def approve(verdict: str) -> str:
        control = sdk.open_session_controls(workspace, thread_id=thread_id, policy=_policy())
        try:
            barrier.wait(timeout=5)
            try:
                control.record_approval(paused.turn_id, req, verdict)
            except ValueError as exc:
                assert "conflict" in str(exc)
                return "conflict"
            return verdict
        finally:
            control.close()

    with ThreadPoolExecutor(2) as executor:
        outcomes = list(executor.map(approve, ["allow", "deny"]))
    (winner,) = set(outcomes) - {"conflict"}
    control = sdk.open_session_controls(workspace, thread_id=thread_id, policy=_policy())
    try:
        control.record_approval(paused.turn_id, req, winner)
        assert not (workspace / "a.txt").exists()
        assert control.result(paused.turn_id).pending_approvals == ()
        (ready,) = control.ready_approvals()
        assert (ready.turn_id, ready.request_seq) == (paused.turn_id, req)
        decisions = [
            item for item in control.read_items_after(thread_id, req) if item.kind == ItemKind.APPROVAL_DECISION
        ]
        assert [item.payload["decision"] for item in decisions] == [winner]
    finally:
        control.close()

    session = sdk.open_session(
        workspace, sdk.ScriptedAdapter([_response("done")]), thread_id=thread_id, policy=_policy()
    )
    try:
        with session.claim_execution(paused.turn_id) as ownership:
            result = asyncio.run(session.resume_owned(
                paused.turn_id, ownership, approval_request_seq=req, approval_pause_seq=ready.pause_seq,
            ))
        assert result.status is sdk.TurnStatus.COMPLETED
        assert (workspace / "a.txt").exists() == (winner == "allow")
        assert session.ready_approvals() == ()
        assert len([item for item in session.items() if item.kind == "approval_consumed"]) == 1
        session.record_approval(paused.turn_id, req, winner)
    finally:
        session.close()


@pytest.mark.parametrize("current_verdict", ["ask", "deny"])
def test_old_decision_is_consumed_but_never_authorizes_io(workspace: Path, current_verdict: str) -> None:
    session = sdk.open_session(workspace, sdk.ScriptedAdapter([_response("A", "a.txt")]), policy=_policy())
    paused = asyncio.run(session.submit("start"))
    thread_id = session.thread_id
    req = paused.pending_approvals[0].request_seq
    session.record_approval(paused.turn_id, req, "allow")
    session.close()

    policy = _policy(current_verdict).model_copy(update={"filesystem": (PathRule(path="extra", access="read"),)})
    new = sdk.open_session(workspace, sdk.ScriptedAdapter([_response("done")]), thread_id=thread_id, policy=policy)
    try:
        (work,) = new.ready_approvals()
        with new.claim_execution(paused.turn_id) as ownership:
            result = asyncio.run(new.resume_owned(
                paused.turn_id, ownership, approval_request_seq=req, approval_pause_seq=work.pause_seq,
            ))
        assert not (workspace / "a.txt").exists()
        assert new.ready_approvals() == ()
        (marker,) = [item for item in new.items() if item.kind == "approval_consumed"]
        assert marker.payload["outcome"] == "stale_revision"
        if current_verdict == "ask":
            assert result.status is sdk.TurnStatus.PAUSED
            assert result.pending_approvals[0].request_seq > req
            extended = asyncio.run(new.resume(paused.turn_id, extend={"tokens": 100}))
            assert extended.status is sdk.TurnStatus.PAUSED
            assert extended.pending_approvals == result.pending_approvals
            assert not any(item.kind == ItemKind.TOOL_RESULT for item in new.items())
            assert not (workspace / "a.txt").exists()
            denied = asyncio.run(new.resume(paused.turn_id, approval={"same": "deny"}))
            assert denied.status is sdk.TurnStatus.COMPLETED
            assert not (workspace / "a.txt").exists()
        else:
            assert result.status is sdk.TurnStatus.COMPLETED
            (tool_result,) = [item for item in new.items() if item.kind == ItemKind.TOOL_RESULT]
            assert tool_result.payload["status"] == "denied"
    finally:
        new.close()


def test_approval_binds_current_window_and_control_cannot_execute(workspace: Path) -> None:
    session = sdk.open_session(
        workspace, sdk.ScriptedAdapter([_response("A", "a.txt"), _response("B", "b.txt"), _response("done")]),
        policy=_policy(),
    )
    control = sdk.open_session_controls(workspace, thread_id=session.thread_id, policy=_policy())
    try:
        a = asyncio.run(session.submit("start"))
        a_seq = a.pending_approvals[0].request_seq
        with pytest.raises(ValueError, match="control"):
            asyncio.run(control.submit("never dispatch"))
        with pytest.raises(ValueError, match="control"):
            asyncio.run(control.resume(a.turn_id, approval={"same": "allow"}))
        b = asyncio.run(session.resume(a.turn_id, approval={"same": "allow"}))
        b_seq = b.pending_approvals[0].request_seq
        assert b_seq > a_seq
        with pytest.raises(ValueError, match="conflict|stale"):
            control.record_approval(b.turn_id, a_seq, "deny")
        assert control.ready_approvals() == ()
        assert not (workspace / "b.txt").exists()
        assert control.result(b.turn_id).pending_approvals[0].request_seq == b_seq
    finally:
        control.close()
        session.close()


@pytest.mark.parametrize(("before_commit", "changed_policy"), [(True, False), (False, False), (False, True)])
def test_worker_exit_on_either_side_of_consume_commit(
    workspace: Path, before_commit: bool, changed_policy: bool,
) -> None:
    """Crash before commit leaves ready work. After commit a new driver needs confirmation."""
    import subprocess
    import sys

    original = sdk.open_session(
        workspace, sdk.ScriptedAdapter([_response("A", "a.txt")]), policy=_policy(),
    )
    paused = asyncio.run(original.submit("start"))
    thread_id = original.thread_id
    seq = paused.pending_approvals[0].request_seq
    original.close()
    (workspace / ".praxis" / "permissions.json").write_text(_policy().model_dump_json(), encoding="utf-8")
    worker = """
import asyncio
import os
import sys
from pathlib import Path
from praxis.core import statemachine
from praxis.interfaces.sdk import ScriptedAdapter, Session, open_session, open_session_controls

path, thread, turn, request, phase = sys.argv[1:]
if phase == 'before':
    controls = open_session_controls(Path(path), thread_id=thread)
    controls.record_approval(turn, int(request), 'allow')
    controls.close()

session = open_session(Path(path), ScriptedAdapter([]), thread_id=thread)
(work,) = session.ready_approvals()

def crash(*args, **kwargs):
    os._exit(88)

if phase == 'before':
    statemachine.write_status_tx = crash
else:
    Session._classify_and_prepare = crash
with session.claim_execution(turn) as ownership:
    asyncio.run(session.resume_owned(
        turn, ownership, approval_request_seq=work.request_seq, approval_pause_seq=work.pause_seq,
    ))
"""
    if not before_commit:
        control = sdk.open_session_controls(workspace, thread_id=thread_id)
        try:
            control.record_approval(paused.turn_id, seq, "allow")
        finally:
            control.close()
    process = subprocess.run(
        [sys.executable, "-c", worker, str(workspace), thread_id, paused.turn_id, str(seq),
         "before" if before_commit else "after"],
        check=False, capture_output=True, text=True, timeout=15,
    )
    assert process.returncode == 88, process.stderr

    observation = sdk.open_session_controls(workspace, thread_id=thread_id, read_only=True)
    try:
        assert bool(observation.ready_approvals()) == before_commit
        assert observation.status(paused.turn_id).status == ("paused" if before_commit else "running")
        assert not (workspace / "a.txt").exists()
        assert sum(item.kind == ItemKind.APPROVAL_CONSUMED for item in observation.items()) == int(not before_commit)
    finally:
        observation.close()

    if changed_policy:
        (workspace / ".praxis" / "permissions.json").write_text(
            _policy("allow").model_dump_json(), encoding="utf-8",
        )
    reboot = sdk.open_session(workspace, sdk.ScriptedAdapter([_response("done")]), thread_id=thread_id)
    try:
        if before_commit:
            (work,) = reboot.ready_approvals()
            with reboot.claim_execution(paused.turn_id) as ownership:
                completed = asyncio.run(reboot.resume_owned(
                    paused.turn_id, ownership, approval_request_seq=seq, approval_pause_seq=work.pause_seq,
                ))
        else:
            assert reboot.status(paused.turn_id).status == "interrupted"
            with pytest.raises(sdk.ResumeNotConfirmed):
                asyncio.run(reboot.resume(paused.turn_id))
            completed = asyncio.run(reboot.resume(paused.turn_id, confirm=True))
        assert completed.status is sdk.TurnStatus.COMPLETED
        if before_commit:
            assert (workspace / "a.txt").is_file()
        else:
            # A consumed approval is not a dispatch. Even a newly permissive policy
            # cannot reissue the interrupted declaration.
            assert not (workspace / "a.txt").exists()
            assert not any(item.kind == ItemKind.TOOL_DISPATCH for item in reboot.items())
            (receipt,) = [item for item in reboot.items() if item.kind == ItemKind.TOOL_RESULT]
            assert receipt.payload["status"] == "not_executed"
            assert "dispatch_id" not in receipt.payload
        assert reboot.ready_approvals() == ()
        assert sum(item.kind == ItemKind.APPROVAL_CONSUMED for item in reboot.items()) == 1
    finally:
        reboot.close()


def test_fresh_control_rejects_stale_revision_and_unrelated_thread(workspace: Path) -> None:
    start = sdk.open_session(workspace, sdk.ScriptedAdapter([_response("A", "a.txt")]), policy=_policy())
    try:
        paused = asyncio.run(start.submit("start"))
        req = paused.pending_approvals[0].request_seq
        cursor = start.items()[-1].seq
        policy_path = workspace / ".praxis" / "permissions.json"
        policy_path.write_text(_policy().model_dump_json(), encoding="utf-8")
        other = sdk.open_session_controls(workspace, thread_id="different")
        control = sdk.open_session_controls(workspace, thread_id=start.thread_id)
        try:
            with pytest.raises(ValueError, match="different thread"):
                other.record_approval(paused.turn_id, req, "allow")
            policy_path.write_text(_policy("deny").model_dump_json(), encoding="utf-8")
            with pytest.raises(ValueError, match="stale.*revision"):
                control.record_approval(paused.turn_id, req, "allow")
            assert start.items(after_seq=cursor) == []
        finally:
            control.close()
            other.close()
    finally:
        start.close()


def test_approval_loads_declared_policy_outside_sqlite_writer_lock(
    workspace: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    policy = _policy()
    session = sdk.open_session(workspace, sdk.ScriptedAdapter([_response("A", "a.txt")]), policy=policy)
    control = sdk.open_session_controls(workspace, thread_id=session.thread_id, policy=policy)
    load_policy = composition.resolve_declared_policy
    policy_reads = []

    def read_policy(root: Path, explicit: sdk.PermissionPolicy | None = None) -> sdk.PermissionPolicy:
        with closing(sqlite3.connect(session.store.db_path, isolation_level=None, timeout=0.0)) as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("ROLLBACK")
        policy_reads.append(root)
        return load_policy(root, explicit)

    try:
        paused = asyncio.run(session.submit("start"))
        monkeypatch.setattr(composition, "resolve_declared_policy", read_policy)
        request = paused.pending_approvals[0]
        assert request.request_seq is not None
        control.record_approval(paused.turn_id, request.request_seq, "deny")
        assert policy_reads == [workspace]
    finally:
        control.close()
        session.close()


def test_cli_exact_steer_approval_and_cursor_use_sdk_facts(workspace: Path) -> None:
    policy = _policy()
    session = sdk.open_session(workspace, sdk.ScriptedAdapter([_response("A", "a.txt")]), policy=policy)
    (workspace / ".praxis" / "permissions.json").write_text(policy.model_dump_json(), encoding="utf-8")
    try:
        pause = asyncio.run(session.submit("start"))
        req = pause.pending_approvals[0].request_seq
        cursor = session.items()[-1].seq
        common = ["--workspace", str(workspace), "--thread", session.thread_id]
        runner = CliRunner()
        wrong = runner.invoke(app, ["steer", "old", "--expected-turn-id", "old-turn", *common])
        assert wrong.exit_code == 3, wrong.output
        assert not session.items(after_seq=cursor)

        steer = runner.invoke(app, ["steer", "more context", "--expected-turn-id", pause.turn_id, *common])
        assert steer.exit_code == 0, steer.output
        (item,) = session.read_items_after(session.thread_id, cursor)
        assert (item.kind, item.turn_id) == (ItemKind.STEERING, pause.turn_id)

        approve = runner.invoke(app, ["approve", pause.turn_id, str(req), "deny", *common])
        assert approve.exit_code == 0, approve.output
        status = runner.invoke(app, ["status", "--after-seq", str(item.seq), *common])
        assert status.exit_code == 0, status.output
        assert "approval_decision" in status.output
        assert "more context" not in status.output
        assert session.ready_approvals()[0].request_seq == req
    finally:
        session.close()


@pytest.mark.parametrize("before_record", [False, True])
def test_live_session_rechecks_declared_policy_for_approval(workspace: Path, before_record: bool) -> None:
    policy_path = workspace / ".praxis" / "permissions.json"
    policy_path.parent.mkdir()
    policy_path.write_text(_policy().model_dump_json(), encoding="utf-8")
    session = sdk.open_session(workspace, sdk.ScriptedAdapter([_response("A", "a.txt"), _response("done")]))
    try:
        paused = asyncio.run(session.submit("start"))
        request_seq = paused.pending_approvals[0].request_seq
        assert request_seq is not None
        if before_record:
            policy_path.write_text(_policy("deny").model_dump_json(), encoding="utf-8")
            with pytest.raises(ValueError, match="stale.*revision"):
                session.record_approval(paused.turn_id, request_seq, "allow")
            assert session.ready_approvals() == ()
            return

        control = sdk.open_session_controls(workspace, thread_id=session.thread_id)
        try:
            control.record_approval(paused.turn_id, request_seq, "allow")
        finally:
            control.close()
        policy_path.write_text(_policy("deny").model_dump_json(), encoding="utf-8")
        (work,) = session.ready_approvals()
        with session.claim_execution(paused.turn_id) as ownership:
            asyncio.run(session.resume_owned(
                paused.turn_id, ownership, approval_request_seq=work.request_seq, approval_pause_seq=work.pause_seq,
            ))
        assert not (workspace / "a.txt").exists()
        (consumed,) = [item for item in session.items() if item.kind == ItemKind.APPROVAL_CONSUMED]
        assert consumed.payload["outcome"] == "stale_revision"
    finally:
        session.close()


def test_exact_steering_survives_own_compaction_and_does_not_enter_next_turn(workspace: Path) -> None:
    from praxis.adapters.models.tokenization import measure_request

    marker = "EXACT-TURN-INSTRUCTION"

    class Adapter(sdk.ScriptedAdapter):
        sent_steering = False

        async def stream(self, request: WireRequest) -> AsyncIterator[ModelEvent]:
            if not self.sent_steering:
                self.sent_steering = True
                session.steer(marker, expected_turn_id=session.turns()[-1].turn_id)
                for index in range(12):
                    session.steer(f"thread-wide note {index}")
            async for event in super().stream(request):
                yield event

        async def complete(self, request: WireRequest) -> ModelResponse:
            found = any(marker in (message.content or "") for message in request.messages)
            return _response(marker if found else "history summary")

    # The superseded write has enough real content for a shorter replacement.
    adapter = Adapter([
        _response("stale " * 500, "a.txt"), _response("A", "a.txt"), _response("first"), _response("second"),
    ])
    model = sdk.bind_model(adapter)
    session = sdk.open_session(workspace, model, policy=_policy())
    try:
        paused = asyncio.run(session.submit("first turn"))
        assert paused.status is sdk.TurnStatus.PAUSED
        stale, = [item for item in session.items() if item.kind == ItemKind.TOOL_RESULT]
        assert stale.payload["status"] == "not_executed"
        assert paused.pending_approvals[0].request_seq > stale.seq
        limited = replace(
            model, compact_limit_tokens=1, context_window_tokens=32_768,
            measure_tokens=lambda request: measure_request(request).count,
        )
        with patch.object(session, "_model", limited):
            completed = asyncio.run(session.resume(paused.turn_id, approval={"same": "deny"}))
        assert completed.status is sdk.TurnStatus.COMPLETED
        assert any(item.kind == ItemKind.SUMMARY for item in session.items())
        boundary, = [i.payload for i in session.items() if i.kind == ItemKind.COMPACTION_BOUNDARY]
        assert boundary["input_tokens_after"] < boundary["input_tokens_before"]
        assert adapter.last_request is not None
        assert [message.content for message in adapter.last_request.messages].count(marker) == 1

        assert all(f"thread-wide note {n}" in [m.content for m in adapter.last_request.messages] for n in range(12))
        second = asyncio.run(session.submit("second turn"))
        assert second.status is sdk.TurnStatus.COMPLETED
        assert adapter.last_request is not None
        assert all(marker not in (message.content or "") for message in adapter.last_request.messages)
    finally:
        session.close()


def test_stale_approval_does_not_start_a_new_pre_tool_hook(workspace: Path) -> None:
    session = sdk.open_session(workspace, sdk.ScriptedAdapter([_response("A", "a.txt")]), policy=_policy())
    paused = asyncio.run(session.submit("start"))
    request_seq = paused.pending_approvals[0].request_seq
    session.record_approval(paused.turn_id, request_seq, "allow")
    thread_id = session.thread_id
    session.close()
    hook_marker = workspace / "hook-ran"

    async def spawn(_spec: HookSpec, _request: Mapping[str, JsonValue]) -> HookOutcome:
        hook_marker.touch()
        return HookOutcome("allowed")

    changed = _policy().model_copy(update={"filesystem": (PathRule(path="extra", access="read"),)})
    hook = HookSpec(
        "new-pre-hook", "1", "PreToolUse", ("/usr/bin/true",), str(workspace), tool_names=frozenset({"write"}),
    )
    reopened = sdk.open_session(
        workspace, sdk.ScriptedAdapter([]), policy=changed, thread_id=thread_id, hooks=HookSetup((hook,), spawn),
    )
    try:
        (work,) = reopened.ready_approvals()
        with reopened.claim_execution(paused.turn_id) as ownership:
            result = asyncio.run(reopened.resume_owned(
                paused.turn_id, ownership, approval_request_seq=work.request_seq, approval_pause_seq=work.pause_seq,
            ))
        assert result.status is sdk.TurnStatus.PAUSED
        assert not hook_marker.exists()
        assert not (workspace / "a.txt").exists()
    finally:
        reopened.close()
