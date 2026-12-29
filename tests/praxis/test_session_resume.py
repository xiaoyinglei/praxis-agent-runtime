"""Task 14:Session/组合根/SDK——人工确认续跑协议(设计 §4.1/§5.8/§5.12)。

全栈集成:ScriptedAdapter + 真实内置工具 + 真实 Store。"崩溃的进程"用第二个
Store 实例 + recovery.sweep 构造(running 且锁空闲 → interrupted);SDK 公开面
(open_session/ConversationBusy/ResumeNotConfirmed/adapters)是本文件唯一的装配
与异常入口——Session 构造只发生在 composition(CI 规则 7)。
仓库无 pytest-asyncio:与 test_turn.py 同风格,asyncio.run 包装。
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest

from praxis.core import permission
from praxis.core.events import EventBus
from praxis.core.locks import thread_execution_lock
from praxis.core.recovery import sweep
from praxis.core.statemachine import TurnStatus
from praxis.core.tool_discovery import tool_revision
from praxis.interfaces.sdk import (
    ConversationBusy,
    Limits,
    ResumeNotConfirmed,
    ScriptedAdapter,
    open_session,
)
from praxis.protocol.items import ItemKind
from praxis.protocol.messages import ToolCall
from praxis.protocol.models import ModelResponse, Usage
from praxis.protocol.permission import Decision
from praxis.protocol.policy import PathRule, PermissionPolicy, ToolRule
from praxis.protocol.session import SessionOptions
from praxis.protocol.tools import args_digest
from praxis.store.log import ItemEntry, Store
from praxis.store.turns import create_turn, list_turns

_EMPTY_USAGE = {"input_tokens": 1, "output_tokens": 1}
_OUTCOME_UNKNOWN_TEXT = "[outcome unknown: process died during execution]"


# ---------------------------------------------------------------------------
# 脚手架
# ---------------------------------------------------------------------------


def _resp(content: str, calls: tuple[tuple[str, str, dict[str, Any]], ...] = ()) -> ModelResponse:
    return ModelResponse(
        content=content,
        tool_calls=tuple(ToolCall(call_id=c, name=n, input=a) for c, n, a in calls),
        usage=Usage(input_tokens=3, output_tokens=5),
        finish_reason="tool_calls" if calls else "stop",
    )


def _model_response_entry(content: str, calls: tuple[tuple[str, str, dict[str, Any]], ...] = ()) -> ItemEntry:
    return ItemEntry(
        kind=ItemKind.MODEL_RESPONSE,
        payload={
            "content": content,
            "tool_calls": tuple({"type": "tool_call", "call_id": c, "name": n, "input": a} for c, n, a in calls),
            "usage": _EMPTY_USAGE,
            "finish_reason": "tool_calls" if calls else "stop",
        },
    )


def _tool_call_entry(call_id: str, name: str, args: dict[str, Any]) -> ItemEntry:
    return ItemEntry(
        kind=ItemKind.TOOL_DISPATCH,
        payload={
            "call_id": call_id,
            "name": name,
            "input": args,
            "effects": (),
            "targets": (),
            "input_hash": args_digest(args),
            "idempotent": name != "bash",
        },
    )


@pytest.fixture
def open_ws(workspace: Path) -> Iterator[Callable[..., Any]]:
    """build_session 快捷入口;测试结束统一 close(写者线程不泄漏)。"""
    made: list[Any] = []

    def _open(adapter: Any, **kwargs: Any) -> Any:
        session = open_session(workspace, adapter, **kwargs)
        made.append(session)
        return session

    yield _open
    for session in reversed(made):
        session.close()


def _with_other_store(workspace: Path, fn: Callable[[Store], Any]) -> Any:
    """"另一进程"视角:独立的 Store 读写同一 sqlite 文件(WAL,提交即可见)。"""
    other = Store(workspace / ".praxis" / "praxis.sqlite")
    try:
        return fn(other)
    finally:
        other.close()


def _dead_turn(workspace: Path, session: Any, entries: Sequence[ItemEntry]) -> str:
    """构造崩溃遗留 turn:running + 已落 item → sweep 标 interrupted。"""

    def _make(other: Store) -> str:
        thread_id = session.thread_id
        turn_id = f"dead-{uuid4().hex}"
        create_turn(other, turn_id=turn_id, thread_id=thread_id, binding={})
        declaration = 0
        approvals: dict[str, int] = {}
        dispatched: dict[str, str] = {}
        for entry in entries:
            payload = dict(entry.payload)
            cid = payload.get("call_id")
            if entry.kind == ItemKind.MODEL_RESPONSE:
                names = {call["name"] for call in payload["tool_calls"]}
                payload["request"] = {
                    "through_seq": len(other.read_items(thread_id)),
                    "tool_versions": {name: tool_revision(session.tools[name]) for name in names},
                    "instruction_versions": {},
                }
            else:
                payload["declaration_seq"] = declaration
                if entry.kind == ItemKind.TOOL_DISPATCH:
                    payload["permission"] = {"decision": "allow", "reason": "test", "policy_version": "0" * 64}
                elif entry.kind == ItemKind.TOOL_RESULT:
                    payload["dispatch_id"] = dispatched[cid]
                    if payload["status"] == "ok":
                        payload["output"] = "confirmed"
                    else:
                        payload["error"] = {"code": payload["status"], "message": _OUTCOME_UNKNOWN_TEXT}
                elif entry.kind == ItemKind.APPROVAL_DECISION:
                    payload["request_seq"] = approvals[cid]
                    payload["source"] = "user"
                elif entry.kind == ItemKind.APPROVAL_REQUEST:
                    payload["permission"] = {"decision": "ask", "reason": "test", "policy_version": "0" * 64}
            (item,) = other.append_items(thread_id, turn_id, [ItemEntry(entry.kind, payload)])
            if entry.kind == ItemKind.MODEL_RESPONSE:
                declaration = item.seq
            elif entry.kind == ItemKind.TOOL_DISPATCH:
                dispatched[cid] = item.item_id
            elif entry.kind == ItemKind.APPROVAL_REQUEST:
                approvals[cid] = item.seq
        assert turn_id in sweep(other, EventBus(), workspace)
        return turn_id

    return _with_other_store(workspace, _make)


# ---------------------------------------------------------------------------
# brief 草图 1/7:submit 正常路径 + result 从 items 重建 + subscription 烟测
# ---------------------------------------------------------------------------


def test_submit_completes_and_result_reconstructs(workspace: Path, open_ws: Callable[..., Any]) -> None:
    adapter = ScriptedAdapter([_resp("hi there")])
    session = open_ws(adapter)
    sub = session.subscribe()

    result = asyncio.run(session.submit("hello"))

    assert result.status is TurnStatus.COMPLETED
    assert result.output == "hi there"
    assert result.reason == "model_finished"
    assert result.pending_approvals == ()
    assert result.unknown_calls == ()

    turn = session.status(result.turn_id)
    assert turn.status == "completed" and turn.thread_id == session.thread_id
    # T15(Q8):默认 root limits 折入 web 维默认(32/64);adapter spec id 进 binding。
    assert turn.binding == {
        "tool_protocol": 2,
        "model": "scripted",
        "enable_subagents": True,
        "subagent_limits": {"max_concurrent": 4, "max_depth": 2, "max_total": 16},
        "tool_mode": "auto",
        "execution_workspace": str(workspace.resolve()),
        "workspace_identity": {"device": workspace.stat().st_dev, "inode": workspace.stat().st_ino},
        "budget": {"web_requests": 32, "browser_requests": 64},
    }

    rebuilt = session.result(result.turn_id)
    assert rebuilt.status is result.status
    assert rebuilt.output == result.output
    assert rebuilt.reason == result.reason

    # user_message 归因到本 turn(先于 create_turn 落笔,同 turn_id 标记)
    def _read(other: Store) -> list[str]:
        return [i.kind for i in other.read_turn_items(result.turn_id)]

    kinds = _with_other_store(workspace, _read)
    assert kinds[0] == ItemKind.USER_MESSAGE

    events: list[Any] = []
    while True:
        try:
            events.append(sub.queue.get_nowait())
        except asyncio.QueueEmpty:
            break
    assert any(type(e).__name__ == "ModelResponseReceived" for e in events)
    assert any(type(e).__name__ == "TurnStatusChanged" for e in events)


def test_submit_busy_raises_conversation_busy(workspace: Path, open_ws: Callable[..., Any]) -> None:
    """另一执行者持锁时 submit → ConversationBusy，日志与 turns 均无写入。"""
    session = open_ws(ScriptedAdapter([_resp("never reached")]))
    with thread_execution_lock(workspace, session.thread_id):
        with pytest.raises(ConversationBusy):
            asyncio.run(session.submit("hi"))

    def _check(other: Store) -> None:
        assert list_turns(other, thread_id=session.thread_id) == []
        assert other.read_items(session.thread_id) == []

    _with_other_store(workspace, _check)


# ---------------------------------------------------------------------------
# brief 草图 2:INTERRUPTED 人工确认守卫
# ---------------------------------------------------------------------------


def test_resume_interrupted_requires_confirm(workspace: Path, open_ws: Callable[..., Any]) -> None:
    session = open_ws(ScriptedAdapter([_resp("done after confirm")]))
    turn_id = _dead_turn(workspace, session, [])

    with pytest.raises(ResumeNotConfirmed):
        asyncio.run(session.resume(turn_id))
    assert session.status(turn_id).status == "interrupted"  # 守卫失败不改状态

    result = asyncio.run(session.resume(turn_id, confirm=True))
    assert result.status is TurnStatus.COMPLETED and result.output == "done after confirm"


# ---------------------------------------------------------------------------
def test_resume_unstarted_call_requires_new_request_under_current_policy(
    workspace: Path, open_ws: Callable[..., Any]
) -> None:
    policy = PermissionPolicy(tools=(ToolRule(pattern="write", decision="ask"),))
    call = ("c1", "write", {"path": "after.txt", "content": "resumed"})
    session = open_ws(ScriptedAdapter([_resp("", (call,)), _resp("recovered")]), policy=policy)
    turn_id = _dead_turn(workspace, session, [_model_response_entry("", (call,))])

    waiting = asyncio.run(session.resume(turn_id, confirm=True))
    assert waiting.status is TurnStatus.PAUSED
    assert [request.call_id for request in waiting.pending_approvals] == ["c1"]
    assert not (workspace / "after.txt").exists()
    (skipped,) = [i for i in session.items() if i.kind == ItemKind.TOOL_RESULT]
    assert skipped.payload["status"] == "not_executed" and "dispatch_id" not in skipped.payload

    done = asyncio.run(session.resume(turn_id, approval={"c1": "allow"}))
    assert done.status is TurnStatus.COMPLETED and done.output == "recovered"
    assert (workspace / "after.txt").read_text() == "resumed"
    assert [i.payload["status"] for i in session.items() if i.kind == ItemKind.TOOL_RESULT] == ["not_executed", "ok"]


def test_resume_non_idempotent_unknown_pauses_then_reconcile(
    workspace: Path, open_ws: Callable[..., Any]
) -> None:
    session = open_ws(ScriptedAdapter([_resp("reconciled and done")]))
    call = ("c1", "bash", {"command": "touch marker.txt"})
    turn_id = _dead_turn(workspace, session, [_model_response_entry("running bash", (call,)), _tool_call_entry(*call)])

    paused = asyncio.run(session.resume(turn_id, confirm=True))
    assert paused.status is TurnStatus.PAUSED
    assert paused.reason == "outcome_unknown"
    assert paused.unknown_calls == ("c1",)
    assert session.status(turn_id).status == "paused"
    assert not (workspace / "marker.txt").exists()

    def _first_result(other: Store) -> Any:
        return [i for i in other.read_turn_items(turn_id) if i.kind == ItemKind.TOOL_RESULT][0].payload

    unknown_payload = _with_other_store(workspace, _first_result)
    assert unknown_payload["status"] == "outcome_unknown"
    assert unknown_payload["error"]["message"] == _OUTCOME_UNKNOWN_TEXT

    done = asyncio.run(session.resume(turn_id, reconcile={"c1": "failed"}))
    assert done.status is TurnStatus.COMPLETED and done.output == "reconciled and done"

    def _check(other: Store) -> tuple[list[Any], Any]:
        items = other.read_turn_items(turn_id)
        results = [i.payload for i in items if i.kind == ItemKind.TOOL_RESULT]
        turn = list_turns(other, status="completed")
        return results, turn

    results, completed_turns = _with_other_store(workspace, _check)
    assert len(results) == 2  # outcome_unknown 留在日志(审计),reconcile 是第二条
    assert results[1]["status"] == "error"
    assert results[1]["error"]["message"] == "reconciled by user: failed"  # type: ignore[index]
    assert results[1]["evidence"] == {"reconciled": True}
    assert any(t.turn_id == turn_id for t in completed_turns)
    assert not (workspace / "marker.txt").exists()  # reconcile 绝不重跑 bash
    rebuilt = session.result(turn_id)
    assert rebuilt.unknown_calls == ()  # 最新结果已非 outcome_unknown


def test_resume_reconcile_with_ok_outcome(workspace: Path, open_ws: Callable[..., Any]) -> None:
    """reconcile ok → tool_result status=ok;投影只有 ok(R10)由 test_context 钉死。"""
    session = open_ws(ScriptedAdapter([_resp("ok path done")]))
    call = ("c9", "bash", {"command": "true"})
    turn_id = _dead_turn(workspace, session, [_model_response_entry("running bash", (call,)), _tool_call_entry(*call)])
    asyncio.run(session.resume(turn_id, confirm=True))  # → PAUSED/outcome_unknown
    done = asyncio.run(session.resume(turn_id, reconcile={"c9": "ok"}))
    assert done.status is TurnStatus.COMPLETED

    def _check(other: Store) -> list[Any]:
        return [i.payload for i in other.read_turn_items(turn_id) if i.kind == ItemKind.TOOL_RESULT]

    results = _with_other_store(workspace, _check)
    assert results[-1]["status"] == "ok"
    assert results[-1]["evidence"] == {"reconciled": True}
    assert "error" not in results[-1] and "output" in results[-1]


@pytest.mark.parametrize("preexisting_unknown", [False, True])
def test_reconcile_reused_call_id_preserves_other_window(
    workspace: Path, open_ws: Callable[..., Any], preexisting_unknown: bool,
) -> None:
    from praxis.core.context import pair_tool_results

    session = open_ws(ScriptedAdapter([_resp("reconciled")]))
    early = ("same", "bash", {"command": "true"})
    late = ("same", "read", {"path": "a.txt"})
    entries = [_model_response_entry("first", (early,)), _tool_call_entry(*early)]
    if preexisting_unknown:
        entries.append(
            ItemEntry(
                ItemKind.TOOL_RESULT,
                {
                    "call_id": "same",
                    "name": "bash",
                    "status": "outcome_unknown",
                },
            )
        )
    entries.extend(
        [
            _model_response_entry("later", (late,)),
            _tool_call_entry(*late),
            ItemEntry(ItemKind.TOOL_RESULT, {"call_id": "same", "name": "read", "status": "ok"}),
        ]
    )
    turn_id = _dead_turn(workspace, session, entries)
    if preexisting_unknown:
        assert session.result(turn_id).unknown_calls == ("same",)
        done = asyncio.run(session.resume(turn_id, confirm=True, reconcile={"same": "failed"}))
    else:
        paused = asyncio.run(session.resume(turn_id, confirm=True))
        assert paused.status is TurnStatus.PAUSED and paused.unknown_calls == ("same",)
        done = asyncio.run(session.resume(turn_id, reconcile={"same": "failed"}))
    assert done.status is TurnStatus.COMPLETED
    items = session.store.read_turn_items(turn_id)
    paired = pair_tool_results(items)
    results = [items[position] for _, position in paired.values()]
    assert {(item.payload["name"], item.payload["status"]) for item in results} == {
        ("bash", "error"),
        ("read", "ok"),
    }
    reconciled = next(item for item in results if item.payload["name"] == "bash")
    first = next(item for item in items if item.kind == ItemKind.MODEL_RESPONSE)
    assert reconciled.payload["declaration_seq"] == first.seq


def test_reconcile_rejects_two_unknown_windows_with_same_id(
    workspace: Path, open_ws: Callable[..., Any],
) -> None:
    session = open_ws(ScriptedAdapter([]))
    call = ("same", "bash", {"command": "true"})
    turn_id = _dead_turn(
        workspace,
        session,
        [
            _model_response_entry("first", (call,)),
            _tool_call_entry(*call),
            _model_response_entry("later", (call,)),
            _tool_call_entry(*call),
        ],
    )
    paused = asyncio.run(session.resume(turn_id, confirm=True))
    assert paused.status is TurnStatus.PAUSED
    before = session.store.read_turn_items(turn_id)
    with pytest.raises(ValueError, match="ambiguous"):
        asyncio.run(session.resume(turn_id, reconcile={"same": "ok"}))
    assert session.store.read_turn_items(turn_id) == before


def test_resolution_tokens_disambiguate_windows_and_reject_stale_batch(workspace: Path, open_ws) -> None:
    session = open_ws(ScriptedAdapter([_resp("resolved")]))
    call = ("same", "bash", {"command": "true"})
    turn_id = _dead_turn(
        workspace,
        session,
        [
            _model_response_entry("first", (call,)),
            _tool_call_entry(*call),
            _model_response_entry("later", (call,)),
            _tool_call_entry(*call),
        ],
    )
    paused = asyncio.run(session.resume(turn_id, confirm=True))
    first, second = paused.pending_resolutions
    assert first.resolution_id != second.resolution_id
    assert session.result(turn_id).pending_resolutions == paused.pending_resolutions
    before = session.items()
    with pytest.raises(ValueError, match="stale"):
        asyncio.run(session.resume(turn_id, resolutions={first.resolution_id: "confirm_ok", "bad": "confirm_failed"}))
    assert session.items() == before
    partial = asyncio.run(session.resume(turn_id, resolutions={first.resolution_id: "confirm_ok"}))
    assert partial.status == "paused"
    remaining, = partial.pending_resolutions
    assert remaining.window_seq == second.window_seq and remaining.resolution_id != second.resolution_id
    with pytest.raises(ValueError, match="stale"):
        asyncio.run(session.resume(turn_id, resolutions={second.resolution_id: "confirm_failed"}))
    final = asyncio.run(session.resume(turn_id, resolutions={remaining.resolution_id: "confirm_failed"}))
    assert (final.status, final.output) == ("completed", "resolved")


def test_resume_approved_started_non_idempotent_marks_unknown_not_replay(
    workspace: Path, open_ws: Callable[..., Any]
) -> None:
    """R12 安全不变式回归:approve→dispatch→crash 后 started+非幂等仍走 outcome_unknown。

    审批决策(decision item + matching digest 在场)不得成为未知副作用的自动重放
    通道:确认续跑必须暂停等对账,reconcile 后才收尾,期间 bash 绝不重新执行。
    """
    session = open_ws(ScriptedAdapter([_resp("reconciled after crash")]))
    args = {"command": "touch replay_marker.txt"}
    call = ("c1", "bash", args)
    digest = args_digest(args)
    turn_id = _dead_turn(
        workspace,
        session,
        [
            _model_response_entry("running bash", (call,)),
            ItemEntry(
                kind=ItemKind.APPROVAL_REQUEST,
                payload={
                    "call_id": "c1",
                    "name": "bash",
                    "input": args,
                    "effects": ("execute_process",),
                    "targets": (),
                    "input_hash": digest,
                    "policy_revision": "0" * 64,
                },
            ),
            ItemEntry(
                kind=ItemKind.APPROVAL_DECISION,
                payload={"call_id": "c1", "decision": "allow", "input_hash": digest, "destination": "once"},
            ),
            _tool_call_entry(*call),  # 崩溃点在 dispatch 之后:tool_call 已落库、无 result
        ],
    )

    paused = asyncio.run(session.resume(turn_id, confirm=True))
    assert paused.status is TurnStatus.PAUSED
    assert paused.reason == "outcome_unknown"
    assert paused.unknown_calls == ("c1",)
    assert not (workspace / "replay_marker.txt").exists()  # 确认续跑绝不重跑 bash

    def _counts(other: Store) -> tuple[int, list[Any]]:
        items = other.read_turn_items(turn_id)
        calls = sum(1 for i in items if i.kind == ItemKind.TOOL_DISPATCH)
        results = [i.payload for i in items if i.kind == ItemKind.TOOL_RESULT]
        return calls, results

    call_count, results = _with_other_store(workspace, _counts)
    assert call_count == 1  # 重放没有经管道二次 dispatch
    assert results[-1]["status"] == "outcome_unknown"
    assert results[-1]["name"] == "bash"

    done = asyncio.run(session.resume(turn_id, reconcile={"c1": "ok"}))
    assert done.status is TurnStatus.COMPLETED and done.output == "reconciled after crash"
    assert not (workspace / "replay_marker.txt").exists()  # reconcile 同样不执行
    assert session.result(turn_id).unknown_calls == ()


# ---------------------------------------------------------------------------
# brief 草图 5:幂等 started → 自动重跑
# ---------------------------------------------------------------------------


def test_resume_does_not_replay_unconfirmed_idempotent_dispatch(workspace: Path, open_ws: Callable[..., Any]) -> None:
    (workspace / "note.txt").write_text("contents here", encoding="utf-8")
    session = open_ws(ScriptedAdapter([_resp("read done")]))
    call = ("c1", "read", {"path": "note.txt"})
    turn_id = _dead_turn(workspace, session, [_model_response_entry("reading", (call,)), _tool_call_entry(*call)])

    paused = asyncio.run(session.resume(turn_id, confirm=True))
    assert paused.status == TurnStatus.PAUSED and paused.unknown_calls == ("c1",)
    assert session.adapter.last_request is None
    done = asyncio.run(session.resume(turn_id, reconcile={"c1": "failed"}))
    assert done.status == TurnStatus.COMPLETED and done.output == "read done"
    items = session.store.read_turn_items(turn_id)
    (sent,) = [i for i in items if i.kind == ItemKind.TOOL_DISPATCH]
    original, resolution = [i for i in items if i.kind == ItemKind.TOOL_RESULT]
    assert original.payload["status"] == "outcome_unknown"
    assert resolution.payload["status"] == "error"
    assert resolution.payload["resolves_seq"] == original.seq
    assert original.payload["dispatch_id"] == resolution.payload["dispatch_id"] == sent.item_id
    assert "contents here" not in str(session.adapter.last_request)


def test_steer_needs_no_lock(workspace: Path, open_ws: Callable[..., Any]) -> None:
    session = open_ws(ScriptedAdapter([_resp("unused")]))
    with thread_execution_lock(workspace, session.thread_id):
        session.steer("mid-flight note")  # 另一执行者持锁,steer 依然成功

    def _check(other: Store) -> list[Any]:
        return [i for i in other.read_items(session.thread_id) if i.kind == ItemKind.STEERING]

    steering = _with_other_store(workspace, _check)
    assert len(steering) == 1
    assert steering[0].payload == {"text": "mid-flight note"}
    assert steering[0].turn_id is None


# ---------------------------------------------------------------------------
# 审批暂停的续跑(Task 13 交接:resume 先转 RUNNING,再带 resume_calls 重入)
# ---------------------------------------------------------------------------


def test_resume_approval_allow_executes_once_then_completes(
    workspace: Path, open_ws: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(permission, "decide", lambda *a: Decision.ask("test"))
    args = {"path": "f.txt", "content": "approved content"}
    session = open_ws(ScriptedAdapter([_resp("", (("c1", "write", args),)), _resp("all done")]))

    paused = asyncio.run(session.submit("write it"))
    assert paused.status is TurnStatus.PAUSED and paused.reason == "approval_required"
    assert len(paused.pending_approvals) == 1
    assert paused.pending_approvals[0].call_id == "c1"
    assert not (workspace / "f.txt").exists()  # ask 不得执行

    with pytest.raises(ValueError, match="approval or reconcile"):
        asyncio.run(session.resume(paused.turn_id))

    done = asyncio.run(session.resume(paused.turn_id, approval={"c1": "allow"}))
    assert done.status is TurnStatus.COMPLETED and done.output == "all done"
    assert (workspace / "f.txt").read_text(encoding="utf-8") == "approved content"

    def _check(other: Store) -> tuple[Any, int, int]:
        items = other.read_turn_items(paused.turn_id)
        decisions = [i.payload for i in items if i.kind == ItemKind.APPROVAL_DECISION]
        calls = sum(1 for i in items if i.kind == ItemKind.TOOL_DISPATCH)
        results = sum(1 for i in items if i.kind == ItemKind.TOOL_RESULT)
        return decisions, calls, results

    decisions, call_count, result_count = _with_other_store(workspace, _check)
    assert len(decisions) == 1
    assert decisions[0]["decision"] == "allow"
    assert decisions[0]["input_hash"] == args_digest(args)  # 摘要绑定进 decision item
    assert decisions[0]["destination"] == "once"
    # R5(b):批准时刻的 policy revision 落 decision item(默认策略的 revision)
    assert decisions[0]["policy_revision"] == PermissionPolicy().revision
    assert call_count == 1 and result_count == 1  # 批准重放恰好一次
    assert session.result(paused.turn_id).pending_approvals == ()


def test_budget_extension_preserves_pending_approval(
    workspace: Path, open_ws: Callable[..., Any], monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(permission, "decide", lambda *a: Decision.ask("test"))
    args = {"path": "f.txt", "content": "requires consent"}
    session = open_ws(ScriptedAdapter([_resp("", (("c1", "write", args),)), _resp("all done")]))

    paused = asyncio.run(session.submit("write it"))
    assert paused.status is TurnStatus.PAUSED and paused.reason == "approval_required"

    waiting = asyncio.run(session.resume(paused.turn_id, extend={"tokens": 100}))
    assert waiting.status is TurnStatus.PAUSED and waiting.pending_approvals == paused.pending_approvals
    assert not (workspace / "f.txt").exists()
    assert not any(i.kind == ItemKind.TOOL_RESULT for i in session.items())
    assert any(i.kind == ItemKind.BUDGET_EXTENSION for i in session.items())

    done = asyncio.run(session.resume(paused.turn_id, approval={"c1": "allow"}))
    assert done.status is TurnStatus.COMPLETED
    assert (workspace / "f.txt").read_text() == "requires consent"


def test_extend_only_resume_without_pending_approvals_has_no_settlement_notice(
    workspace: Path, open_ws: Callable[..., Any]
) -> None:
    """M3 负形:budget_exhausted 暂停(无待批项)extend-only 续跑 → 无披露。"""
    session = open_ws(
        ScriptedAdapter([_resp("", (("c1", "read", {"path": "f.txt"}),)), _resp("done")]),
        options=SessionOptions(budget=Limits(steps=0)),
    )
    (workspace / "f.txt").write_text("x", encoding="utf-8")
    paused = asyncio.run(session.submit("read it"))
    assert paused.status is TurnStatus.PAUSED and paused.reason == "budget_exhausted"
    done = asyncio.run(session.resume(paused.turn_id, extend={"steps": 5}))
    assert done.status is TurnStatus.COMPLETED
    assert not any(n.kind == "extend_settles_pending" for n in done.notices)


def test_second_round_reused_call_id_pending_visible_and_approvable(
    workspace: Path, open_ws: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """C-1:同 turn 第二轮复用 call_0 但参数不同 → 新一轮 request 必须呈现且可批。

    第一轮 decision 与第二轮 request 的 call_id 相同;旧实现按裸 call_id 抑制
    待批项,导致 PAUSED 的 ``pending_approvals == ()``——人类没有任何可批项,
    resume 又被守卫拒绝,只能翻日志手打。修复后抑制条件是
    ``(call_id, args_digest)``;这里走完真实 submit → resume(approval) →
    resume(approval) 的端到端链路,并断言两个文件都被批准写入。
    """
    monkeypatch.setattr(permission, "decide", lambda *a: Decision.ask("test"))
    args_a = {"path": "a.txt", "content": "A-content"}
    args_b = {"path": "b.txt", "content": "B-content"}
    session = open_ws(
        ScriptedAdapter(
            [
                _resp("", (("call_0", "write", args_a),)),
                _resp("", (("call_0", "write", args_b),)),
                _resp("all approved and done"),
            ]
        )
    )

    first = asyncio.run(session.submit("go"))
    assert first.status is TurnStatus.PAUSED
    assert [(p.call_id, p.args_digest) for p in first.pending_approvals] == [
        ("call_0", args_digest(args_a))
    ]

    second = asyncio.run(session.resume(first.turn_id, approval={"call_0": "allow"}))
    assert second.status is TurnStatus.PAUSED
    # C-1 核心:第一轮 decision 不得吞掉第二轮(同 id、不同 digest)的新请求
    assert [(p.call_id, p.args_digest) for p in second.pending_approvals] == [
        ("call_0", args_digest(args_b))
    ]

    done = asyncio.run(session.resume(first.turn_id, approval={"call_0": "allow"}))
    assert done.status is TurnStatus.COMPLETED and done.output == "all approved and done"
    assert (workspace / "a.txt").read_text(encoding="utf-8") == "A-content"
    assert (workspace / "b.txt").read_text(encoding="utf-8") == "B-content"
    assert session.result(first.turn_id).pending_approvals == ()


def test_resume_approval_denies_writes_denied_result(
    workspace: Path, open_ws: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(permission, "decide", lambda *a: Decision.ask("test"))
    args = {"path": "f.txt", "content": "nope"}
    session = open_ws(ScriptedAdapter([_resp("", (("c1", "write", args),)), _resp("denied path")]))

    paused = asyncio.run(session.submit("write it"))
    assert paused.status is TurnStatus.PAUSED

    done = asyncio.run(session.resume(paused.turn_id, approval={"c1": "deny"}))
    assert done.status is TurnStatus.COMPLETED and done.output == "denied path"
    assert not (workspace / "f.txt").exists()

    def _check(other: Store) -> list[Any]:
        return [i.payload for i in other.read_turn_items(paused.turn_id) if i.kind == ItemKind.TOOL_RESULT]

    results = _with_other_store(workspace, _check)
    assert len(results) == 1 and results[0]["status"] == "denied"


def test_resume_approval_requires_review_under_the_current_revision(
    workspace: Path, open_ws: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A legacy call ID cannot carry an approval from an obsolete policy into a new one."""
    monkeypatch.setattr(permission, "decide", lambda *a: Decision.ask("test"))
    args = {"path": "f.txt", "content": "revision bound"}
    first = open_ws(ScriptedAdapter([_resp("", (("c1", "write", args),)), _resp("不可达")]))
    paused = asyncio.run(first.submit("write it"))
    assert paused.status is TurnStatus.PAUSED

    # Reopening with a different policy invalidates the old request.
    new_policy = PermissionPolicy(filesystem=(PathRule(path="extra", access="read"),))
    assert new_policy.revision != PermissionPolicy().revision
    second = open_ws(ScriptedAdapter([_resp("all done")]), policy=new_policy, thread_id=first.thread_id)
    repaused = asyncio.run(second.resume(paused.turn_id, approval={"c1": "allow"}))
    assert repaused.status is TurnStatus.PAUSED
    assert repaused.pending_approvals[0].request_seq > paused.pending_approvals[0].request_seq
    assert not (workspace / "f.txt").exists()
    assert not any(item.kind == ItemKind.APPROVAL_DECISION for item in second.items())

    done = asyncio.run(second.resume(paused.turn_id, approval={"c1": "allow"}))
    assert done.status is TurnStatus.COMPLETED and done.output == "all done"
    assert (workspace / "f.txt").read_text(encoding="utf-8") == "revision bound"

    def _check(other: Store) -> list[Any]:
        return [i.payload for i in other.read_turn_items(paused.turn_id) if i.kind == ItemKind.APPROVAL_DECISION]

    decisions = _with_other_store(workspace, _check)
    assert len(decisions) == 1
    assert decisions[0]["policy_revision"] == new_policy.revision


# ---------------------------------------------------------------------------
# K-2(B32 同族):策略修订后 re-ask 的待批项必须可见
# ---------------------------------------------------------------------------


def test_stale_revision_reask_pending_visible_and_approvable(
    workspace: Path, open_ws: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """批准 → 崩溃(dispatch 前)→ 策略修订变化 → resume:待批项不得被陈旧的
    request/decision 抑制(K-2)。

    复现路径:未 started 的调用携带 rev1 的 request+decision;新 revision 的
    session resume(confirm) → 管道判陈旧批准无效并 re-ask。若 request 去重与
    pending 抑制不看 revision,既不会写新 request,旧 decision 又会吞掉展示 →
    PAUSED 且 pending_approvals == (),人类无从批准。
    """
    monkeypatch.setattr(permission, "decide", lambda *a: Decision.ask("test"))
    new_policy = PermissionPolicy(filesystem=(PathRule(path="extra", access="read"),))
    assert new_policy.revision != PermissionPolicy().revision
    args = {"path": "f.txt", "content": "revision reask"}
    digest = args_digest(args)
    call = ("c1", "write", args)
    old_policy = PermissionPolicy()
    session = open_ws(ScriptedAdapter([_resp("", (call,)), _resp("all done")]), policy=new_policy)
    turn_id = _dead_turn(
        workspace,
        session,
        [
            _model_response_entry("write it", (call,)),
            ItemEntry(
                kind=ItemKind.APPROVAL_REQUEST,
                payload={
                    "call_id": "c1",
                    "name": "write",
                    "input": args,
                    "effects": ("write_workspace",),
                    "targets": (),
                    "input_hash": digest,
                    "policy_revision": old_policy.revision,
                },
            ),
            ItemEntry(
                kind=ItemKind.APPROVAL_DECISION,
                payload={
                    "call_id": "c1",
                    "decision": "allow",
                    "input_hash": digest,
                    "destination": "once",
                    "policy_revision": old_policy.revision,
                },
            ),
        ],
    )

    paused = asyncio.run(session.resume(turn_id, confirm=True))
    assert paused.status is TurnStatus.PAUSED
    # K-2 核心:陈旧 decision 不得抑制 re-ask,新 request 必须呈现。
    assert [(p.call_id, p.args_digest) for p in paused.pending_approvals] == [("c1", digest)]
    requests = [
        i.payload
        for i in _with_other_store(
            workspace,
            lambda other: other.read_turn_items(turn_id),
        )
        if i.kind == ItemKind.APPROVAL_REQUEST
    ]
    assert len(requests) == 2  # rev1 旧请求 + rev2 新请求(去重键含 revision)
    assert requests[-1]["policy_revision"] == new_policy.revision

    done = asyncio.run(session.resume(turn_id, approval={"c1": "allow"}))
    assert done.status is TurnStatus.COMPLETED and done.output == "all done"
    assert (workspace / "f.txt").read_text(encoding="utf-8") == "revision reask"


# ---------------------------------------------------------------------------
# 守卫与错误面
# ---------------------------------------------------------------------------


def test_resume_and_result_guards(workspace: Path, open_ws: Callable[..., Any]) -> None:
    session = open_ws(ScriptedAdapter([_resp("fin")]))

    with pytest.raises(ValueError, match="unknown turn_id"):
        asyncio.run(session.resume("nope"))
    with pytest.raises(ValueError, match="unknown turn_id"):
        session.status("nope")
    with pytest.raises(ValueError, match="unknown turn_id"):
        session.result("nope")

    done = asyncio.run(session.submit("hello"))
    assert done.status is TurnStatus.COMPLETED
    with pytest.raises(ValueError, match="not resumable"):
        asyncio.run(session.resume(done.turn_id, confirm=True))

    def _make(other: Store) -> str:
        other.ensure_thread("foreign-thread")
        foreign_turn = f"dead-{uuid4().hex}"
        create_turn(other, turn_id=foreign_turn, thread_id="foreign-thread", binding={})
        return foreign_turn

    foreign_turn = _with_other_store(workspace, _make)
    with pytest.raises(ValueError, match="different thread"):
        asyncio.run(session.resume(foreign_turn, confirm=True))


# ---------------------------------------------------------------------------
# 评审修复 #2:resume 的映射校验必须发生在 transition(RUNNING) 之前——
# 非法 approval/reconcile 输入不得把 turn 留在无执行者的 RUNNING(下次
# open_session 的 sweep 会把它误标 interrupted,伪造"进程死亡"现场)。
# ---------------------------------------------------------------------------


def _turn_item_counts(other: Store, turn_id: str) -> tuple[int, int, int, int]:
    """(总条数, turn_status, approval_decision, tool_result)——失败 resume 须四项全不动。"""
    items = other.read_turn_items(turn_id)
    return (
        len(items),
        sum(1 for i in items if i.kind == ItemKind.TURN_STATUS),
        sum(1 for i in items if i.kind == ItemKind.APPROVAL_DECISION),
        sum(1 for i in items if i.kind == ItemKind.TOOL_RESULT),
    )


def _facts(workspace: Path, turn_id: str) -> tuple[int, int, int, int]:
    return _with_other_store(workspace, lambda other: _turn_item_counts(other, turn_id))


def test_resume_paused_unknown_approval_id_raises_before_transition(
    workspace: Path, open_ws: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(permission, "decide", lambda *a: Decision.ask("test"))
    args = {"path": "f.txt", "content": "x"}
    session = open_ws(ScriptedAdapter([_resp("", (("c1", "write", args),)), _resp("all done")]))
    paused = asyncio.run(session.submit("write it"))
    assert paused.status is TurnStatus.PAUSED and paused.reason == "approval_required"

    before = _facts(workspace, paused.turn_id)

    with pytest.raises(ValueError, match="no approval_request"):
        asyncio.run(session.resume(paused.turn_id, approval={"nonexistent_call_id": "allow"}))
    assert session.status(paused.turn_id).status == "paused"  # 绝不滞留 RUNNING
    assert _facts(workspace, paused.turn_id) == before  # 零 transition、零写入

    with pytest.raises(ValueError, match="allow/deny"):
        asyncio.run(session.resume(paused.turn_id, approval={"c1": "maybe"}))  # type: ignore[dict-item]
    assert session.status(paused.turn_id).status == "paused"
    assert _facts(workspace, paused.turn_id) == before

    # 失败输入不排队的合法续跑仍然工作
    done = asyncio.run(session.resume(paused.turn_id, approval={"c1": "allow"}))
    assert done.status is TurnStatus.COMPLETED and done.output == "all done"


def test_resume_paused_bad_reconcile_raises_before_transition(
    workspace: Path, open_ws: Callable[..., Any]
) -> None:
    session = open_ws(ScriptedAdapter([_resp("reconciled and done")]))
    call = ("c1", "bash", {"command": "true"})
    turn_id = _dead_turn(workspace, session, [_model_response_entry("running bash", (call,)), _tool_call_entry(*call)])
    asyncio.run(session.resume(turn_id, confirm=True))  # → PAUSED/outcome_unknown
    assert session.status(turn_id).status == "paused"

    before = _facts(workspace, turn_id)

    with pytest.raises(ValueError, match="not found in turn"):
        asyncio.run(session.resume(turn_id, reconcile={"nonexistent_call_id": "ok"}))
    assert session.status(turn_id).status == "paused"
    assert _facts(workspace, turn_id) == before

    with pytest.raises(ValueError, match="ok/failed"):
        asyncio.run(session.resume(turn_id, reconcile={"c1": "bogus"}))  # type: ignore[dict-item]
    assert session.status(turn_id).status == "paused"
    assert _facts(workspace, turn_id) == before

    done = asyncio.run(session.resume(turn_id, reconcile={"c1": "ok"}))
    assert done.status is TurnStatus.COMPLETED and done.output == "reconciled and done"


def test_resume_interrupted_bad_reconcile_stays_interrupted(
    workspace: Path, open_ws: Callable[..., Any]
) -> None:
    """INTERRUPTED 路径同理:校验失败绝不先转 RUNNING(否则 sweep 场景失真)。"""
    session = open_ws(ScriptedAdapter([_resp("never reached via bad input")]))
    call = ("c1", "bash", {"command": "true"})
    turn_id = _dead_turn(workspace, session, [_model_response_entry("running bash", (call,)), _tool_call_entry(*call)])
    assert session.status(turn_id).status == "interrupted"
    before = _facts(workspace, turn_id)

    with pytest.raises(ValueError, match="not found in turn"):
        asyncio.run(session.resume(turn_id, confirm=True, reconcile={"typo_id": "ok"}))
    assert session.status(turn_id).status == "interrupted"
    assert _facts(workspace, turn_id) == before

    paused = asyncio.run(session.resume(turn_id, confirm=True))  # 合法确认仍走 outcome_unknown 矩阵
    assert paused.status is TurnStatus.PAUSED and paused.unknown_calls == ("c1",)


# ---------------------------------------------------------------------------
# 评审修复 #3:PAUSED 守卫要求**非空**映射——approval={} 等空映射不是人工决策,
# 放行会静默丢弃待决审批(transition RUNNING → classify 写 not_executed → 完成)。
# ---------------------------------------------------------------------------


def test_resume_paused_empty_maps_rejected(
    workspace: Path, open_ws: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(permission, "decide", lambda *a: Decision.ask("test"))
    args = {"path": "f.txt", "content": "approved content"}
    session = open_ws(ScriptedAdapter([_resp("", (("c1", "write", args),)), _resp("all done")]))
    paused = asyncio.run(session.submit("write it"))
    assert paused.status is TurnStatus.PAUSED

    before = _facts(workspace, paused.turn_id)

    with pytest.raises(ValueError, match="approval or reconcile"):
        asyncio.run(session.resume(paused.turn_id, approval={}))
    assert session.status(paused.turn_id).status == "paused"
    assert _facts(workspace, paused.turn_id) == before

    with pytest.raises(ValueError, match="approval or reconcile"):
        asyncio.run(session.resume(paused.turn_id, reconcile={}))
    assert session.status(paused.turn_id).status == "paused"
    assert _facts(workspace, paused.turn_id) == before
    assert not (workspace / "f.txt").exists()  # 审批未被静默丢弃,工具未执行

    done = asyncio.run(session.resume(paused.turn_id, approval={"c1": "allow"}))  # 非空映射照常
    assert done.status is TurnStatus.COMPLETED and done.output == "all done"
    assert (workspace / "f.txt").read_text(encoding="utf-8") == "approved content"


# ---------------------------------------------------------------------------
# composition:thread_id 边界校验 + 打开即 sweep
# ---------------------------------------------------------------------------


def test_build_session_validates_thread_id(workspace: Path) -> None:
    for bad in ("", "a/b", "..", "x\x00y", "a\\b"):
        with pytest.raises(ValueError):
            open_session(workspace, ScriptedAdapter([]), thread_id=bad)


def test_build_session_sweeps_dead_turn_on_open(workspace: Path) -> None:
    """打开即 sweep:同 thread 的 dead running turn → interrupted;confirm 后可续跑。"""
    first = open_session(workspace, ScriptedAdapter([]), thread_id="alpha")
    turn_id = _dead_turn(workspace, first, [_model_response_entry("was running", ())])
    first.close()

    second = open_session(workspace, ScriptedAdapter([_resp("swept and resumed")]), thread_id="alpha")
    try:
        assert second.status(turn_id).status == "interrupted"
        result = asyncio.run(second.resume(turn_id, confirm=True))
        assert result.status is TurnStatus.COMPLETED
    finally:
        second.close()


def test_resume_approval_keeps_remaining_declarations(workspace: Path, open_ws: Callable[..., Any]) -> None:
    calls = (
        ("first", "write", {"path": "a.txt", "content": "A"}),
        ("second", "write", {"path": "b.txt", "content": "B"}),
        ("read", "read", {"path": "a.txt"}),
    )
    policy = PermissionPolicy(tools=(ToolRule(pattern="write", decision="ask"),))
    first = open_ws(ScriptedAdapter([_resp("", calls)]), policy=policy)
    step = asyncio.run(first.submit("Write both files and read back the first."))
    assert [pending.call_id for pending in step.pending_approvals] == ["first"]

    resumed = open_ws(ScriptedAdapter([_resp("done")]), thread_id=first.thread_id, policy=policy)
    second = asyncio.run(resumed.resume(step.turn_id, approval={"first": "allow"}))
    assert second.status is TurnStatus.PAUSED
    assert [pending.call_id for pending in second.pending_approvals] == ["second"]
    assert (workspace / "a.txt").read_text() == "A"
    assert not (workspace / "b.txt").exists()

    final = asyncio.run(resumed.resume(step.turn_id, approval={"second": "allow"}))
    assert final.status is TurnStatus.COMPLETED
    assert (workspace / "b.txt").read_text() == "B"
    results = [i for i in resumed.items() if i.kind == ItemKind.TOOL_RESULT]
    assert [(i.payload["call_id"], i.payload["status"]) for i in results] == [
        ("first", "ok"), ("second", "ok"), ("read", "ok"),
    ]


def test_unknown_write_holds_new_requests_until_reconciled(workspace: Path, open_ws: Callable[..., Any]) -> None:
    (workspace / "evidence.txt").write_text("durable original evidence")
    policy = PermissionPolicy(tools=(ToolRule(pattern="write", decision="ask"),))
    unknown = ("uncertain", "bash", {"command": "touch should_not_run"})
    safe = ("safe", "read", {"path": "evidence.txt"})
    deferred = ("deferred", "write", {"path": "after.txt", "content": "later"})
    session = open_ws(ScriptedAdapter([_resp("", (safe, deferred)), _resp("done")]), policy=policy)
    turn_id = _dead_turn(
        workspace,
        session,
        [
            _model_response_entry("", (unknown, safe, deferred)),
            _tool_call_entry(*unknown),
        ],
    )

    paused = asyncio.run(session.resume(turn_id, confirm=True))
    assert paused.status is TurnStatus.PAUSED and paused.unknown_calls == ("uncertain",)
    results = [i.payload for i in session.items() if i.kind == ItemKind.TOOL_RESULT]
    assert {p["call_id"]: p["status"] for p in results} == {
        "uncertain": "outcome_unknown",
        "safe": "not_executed",
        "deferred": "not_executed",
    }
    assert session.adapter.last_request is None
    assert not (workspace / "should_not_run").exists()

    approval = asyncio.run(session.resume(turn_id, reconcile={"uncertain": "ok"}))
    assert [pending.call_id for pending in approval.pending_approvals] == ["deferred"]
    assert any(
        i.kind == ItemKind.TOOL_RESULT and i.payload.get("call_id") == "safe" and i.payload["status"] == "ok"
        for i in session.items()
    )
    final = asyncio.run(session.resume(turn_id, approval={"deferred": "allow"}))
    assert final.status is TurnStatus.COMPLETED
    assert (workspace / "after.txt").read_text() == "later"
