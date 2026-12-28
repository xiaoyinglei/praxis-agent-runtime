"""Approval is bound to a committed declaration, input hash and current policy."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from praxis.core import permission
from praxis.core.agents import ChildHandle, ChildStatus, SubagentManager
from praxis.core.approvals import pending_approval_summaries
from praxis.core.events import EventBus
from praxis.core.pipeline import ExecCtx, execute
from praxis.core.statemachine import TurnStatus, transition
from praxis.interfaces.sdk import ScriptedAdapter, open_session
from praxis.protocol.items import Item, ItemKind
from praxis.protocol.json import JsonValue
from praxis.protocol.messages import ToolCall
from praxis.protocol.models import ModelResponse, Usage
from praxis.protocol.permission import Decision, PermissionContext
from praxis.protocol.policy import PermissionPolicy
from praxis.protocol.sandbox import ToolExecContext
from praxis.protocol.tools import (
    CancellationMode,
    InterruptBehavior,
    ResolvedUse,
    ResultStatus,
    Tool,
    ToolDefinition,
    ToolEffect,
    ToolReturn,
    args_digest,
)
from praxis.store.log import ItemEntry, Store
from praxis.store.turns import create_turn, get_turn
from praxis.tools.builtins.filesystem import create_read_tool
from tests.praxis.tool_facts import declare

ARGS_A = {"path": "f.txt"}
ARGS_B = {"path": "OTHER.txt"}
WINDOW_1 = 11
WINDOW_2 = 12


# ---------------------------------------------------------------------------
# 管道级脚手架(与 test_pipeline.py 同口径:turn 以 running 起步)
# ---------------------------------------------------------------------------


def _ctx(store: Store, workspace: Path) -> ExecCtx:
    (workspace / "f.txt").write_text("hello window", encoding="utf-8")
    policy = PermissionPolicy()
    turn = create_turn(store, turn_id="turn-1", thread_id="thread-1", binding={})
    return ExecCtx(
        store=store,
        bus=EventBus(),
        workspace=workspace,
        tools={"read": create_read_tool(workspace)},
        permissions=PermissionContext(workspace=str(workspace), policy=policy, mode="on-request"),
        turn_id=turn.turn_id,
        thread_id="thread-1",
        policy_revision=policy.revision,
    )


@pytest.fixture
def ctx(store: Store, workspace: Path) -> ExecCtx:
    return _ctx(store, workspace)


def _put_decision(
    ctx: ExecCtx,
    *,
    digest: str,
    window_seq: int,
    revision: str | None = None,
) -> None:
    payload: dict[str, JsonValue] = {
        "call_id": "c1",
        "request_seq": _requests(ctx)[-1].seq,
        "decision": "allow",
        "source": "user",
        "input_hash": digest,
        "declaration_seq": window_seq,
        "policy_revision": ctx.policy_revision if revision is None else revision,
    }
    ctx.store.append_items(ctx.thread_id, ctx.turn_id, [ItemEntry(ItemKind.APPROVAL_DECISION, payload)])


def _resume(ctx: ExecCtx) -> None:
    transition(ctx.store, ctx.bus, ctx.turn_id, TurnStatus.RUNNING, reason="resumed")


def _kinds(ctx: ExecCtx) -> list[str]:
    return [i.kind for i in ctx.store.read_turn_items(ctx.turn_id)]


def _requests(ctx: ExecCtx) -> list[Item]:
    return [i for i in ctx.store.read_turn_items(ctx.turn_id) if i.kind == ItemKind.APPROVAL_REQUEST]


# ---------------------------------------------------------------------------
# ① 主案:跨窗复用同 call_id + 同 digest → 必须重新 ask(R-T7-2 闭合)
# ---------------------------------------------------------------------------


def test_cross_window_same_call_id_same_digest_reasks(
    ctx: ExecCtx, monkeypatch: pytest.MonkeyPatch
) -> None:
    """轮 1(window 11)获批并执行;轮 2(window 12)同 id 同 digest → re-ask。

    旧语义(窗口无关绑定)会沿用轮 1 的 once 批准直接执行——本测试钉死闭合。
    """
    monkeypatch.setattr(permission, "decide", lambda *a: Decision.ask("test"))
    digest = args_digest(ARGS_A)
    call_1 = declare(ToolCall("c1", "read", dict(ARGS_A)), ctx)
    assert asyncio.run(execute(call_1, ctx)).status is ResultStatus.PAUSED
    assert _requests(ctx)[0].payload["declaration_seq"] == call_1.declaration_seq  # request 携带声明窗口
    _put_decision(ctx, digest=digest, window_seq=call_1.declaration_seq)
    _resume(ctx)
    assert asyncio.run(execute(call_1, ctx)).status is ResultStatus.OK

    # 轮 2:新声明窗口,同 call_id、同参数、同 revision——不得继承轮 1 批准。
    call_2 = declare(ToolCall("c1", "read", dict(ARGS_A)), ctx)
    assert asyncio.run(execute(call_2, ctx)).status is ResultStatus.PAUSED
    reqs = _requests(ctx)
    assert len(reqs) == 2  # B32 抑制升级 (window, call_id, digest):新窗口必须写新请求
    assert reqs[0].payload["declaration_seq"] == call_1.declaration_seq
    assert reqs[1].payload["declaration_seq"] == call_2.declaration_seq
    assert reqs[1].payload["input_hash"] == digest
    assert _kinds(ctx).count(ItemKind.TOOL_DISPATCH) == 1  # 轮 2 未 dispatch

    # 轮 2 获批后在同窗执行恰好一次。
    _put_decision(ctx, digest=digest, window_seq=call_2.declaration_seq)
    _resume(ctx)
    assert asyncio.run(execute(call_2, ctx)).status is ResultStatus.OK
    assert _kinds(ctx).count(ItemKind.TOOL_DISPATCH) == 2
    assert len(_requests(ctx)) == 2  # 同窗重入不重复写请求


def _resp(content: str, calls: tuple[tuple[str, str, dict[str, Any]], ...] = ()) -> ModelResponse:
    return ModelResponse(
        content=content,
        tool_calls=tuple(ToolCall(call_id=c, name=n, input=a) for c, n, a in calls),
        usage=Usage(input_tokens=1, output_tokens=1),
        finish_reason="tool_calls" if calls else "stop",
    )


def test_session_cross_window_reuse_reasks_end_to_end(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """① 端到端:submit → resume(批准) → 轮 2 同 id 同 digest 必须再 PAUSED 且可批。"""
    monkeypatch.setattr(permission, "decide", lambda *a: Decision.ask("test"))
    args = {"path": "a.txt", "content": "same-content"}
    digest = args_digest(args)
    adapter = ScriptedAdapter(
        [
            _resp("", (("call_0", "write", args),)),
            _resp("", (("call_0", "write", args),)),
            _resp("all done"),
        ]
    )
    session = open_session(workspace, adapter)
    try:
        first = asyncio.run(session.submit("go"))
        assert first.status is TurnStatus.PAUSED
        assert [(p.call_id, p.args_digest) for p in first.pending_approvals] == [("call_0", digest)]

        second = asyncio.run(session.resume(first.turn_id, approval={"call_0": "allow"}))
        # R-T7-2 闭合核心:轮 1 已执行,轮 2 同 id 同 digest 不得沿用 once 批准。
        assert second.status is TurnStatus.PAUSED
        assert second.reason == "approval_required"
        assert [(p.call_id, p.args_digest) for p in second.pending_approvals] == [("call_0", digest)]

        items = session.store.read_turn_items(first.turn_id)
        reqs = [i for i in items if i.kind == ItemKind.APPROVAL_REQUEST]
        decisions = [i for i in items if i.kind == ItemKind.APPROVAL_DECISION]
        assert len(reqs) == 2 and len(decisions) == 1
        assert reqs[0].payload["declaration_seq"] != reqs[1].payload["declaration_seq"]
        assert decisions[0].payload["declaration_seq"] == reqs[0].payload["declaration_seq"]
        assert sum(1 for i in items if i.kind == ItemKind.TOOL_DISPATCH) == 1  # 只有轮 1 执行

        third = asyncio.run(session.resume(first.turn_id, approval={"call_0": "allow"}))
        assert third.status is TurnStatus.COMPLETED and third.output == "all done"
        assert (workspace / "a.txt").read_text(encoding="utf-8") == "same-content"
        items = session.store.read_turn_items(first.turn_id)
        assert sum(1 for i in items if i.kind == ItemKind.TOOL_DISPATCH) == 2
        assert sum(1 for i in items if i.kind == ItemKind.APPROVAL_DECISION) == 2
        assert session.result(first.turn_id).pending_approvals == ()
    finally:
        session.close()


# ---------------------------------------------------------------------------
# ② 同窗重入:K-2 零回退
# ---------------------------------------------------------------------------


def test_same_window_reentry_executes_without_reask(
    ctx: ExecCtx, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(permission, "decide", lambda *a: Decision.ask("test"))
    call = declare(ToolCall("c1", "read", dict(ARGS_A)), ctx)
    assert asyncio.run(execute(call, ctx)).status is ResultStatus.PAUSED
    _put_decision(ctx, digest=args_digest(ARGS_A), window_seq=call.declaration_seq)
    _resume(ctx)
    assert asyncio.run(execute(call, ctx)).status is ResultStatus.OK
    assert len(_requests(ctx)) == 1
    assert _kinds(ctx).count(ItemKind.TOOL_DISPATCH) == 1


def test_same_window_ask_reentry_dedups_request(
    ctx: ExecCtx, monkeypatch: pytest.MonkeyPatch
) -> None:
    """未批准的同窗重入仍幂等去重(K-2):不重复写 request。"""
    monkeypatch.setattr(permission, "decide", lambda *a: Decision.ask("test"))
    call = declare(ToolCall("c1", "read", dict(ARGS_A)), ctx)
    assert asyncio.run(execute(call, ctx)).status is ResultStatus.PAUSED
    _resume(ctx)
    assert asyncio.run(execute(call, ctx)).status is ResultStatus.PAUSED
    assert len(_requests(ctx)) == 1


def test_forged_arguments_cannot_reuse_an_open_declaration(ctx: ExecCtx) -> None:
    from dataclasses import replace

    call = declare(ToolCall("c1", "read", ARGS_A), ctx)
    with pytest.raises(ValueError, match="does not match"):
        asyncio.run(execute(replace(call, input=ARGS_B), ctx))
    assert _kinds(ctx) == [ItemKind.OPERATOR_REQUEST]
    assert asyncio.run(execute(call, ctx)).status is ResultStatus.OK


def _toy(name: str, run: Any, *, effects: frozenset[ToolEffect] = frozenset()) -> Tool:
    return Tool(
        definition=ToolDefinition(name=name, description=f"{name} toy", input_schema={"type": "object"}),
        validate_input=lambda arguments: arguments,
        run=run,
        static_effects=effects,
        resolve_use=lambda arguments: ResolvedUse(effects=effects, targets=()),
        idempotent=True,
        concurrency_safe=True,
        cancellation_mode=CancellationMode.COOPERATIVE,
        interrupt_behavior=InterruptBehavior.CANCEL,
        timeout_seconds=30,
        max_model_output_bytes=64_000,
    )


def test_parent_cannot_approve_child_turn(workspace: Path) -> None:
    """③ 子 PAUSED 待批:父 Session.resume(子 turn) 必须被 thread 校验拒绝(零写入);
    人类对子 session 直接批准续跑,子的 decision 绑定子自己的声明窗口。"""
    holder: list[SubagentManager] = []
    handles: list[ChildHandle] = []
    statuses: list[ChildStatus] = []

    async def spawn_run(arguments: Mapping[str, JsonValue], exec_ctx: ToolExecContext) -> ToolReturn:
        handle = await holder[0].spawn("child task")
        handles.append(handle)
        statuses.append(await holder[0].wait(handle.child_thread_id, timeout=5.0))
        return ToolReturn(output=handle.child_thread_id)

    async def ask_run(arguments: Mapping[str, JsonValue], exec_ctx: ToolExecContext) -> ToolReturn:
        return ToolReturn(output="approved run")

    # NETWORK 无 url target → allow_rules 覆盖不成立 → fallback ask(子面暂停)。
    tools = [_toy("spawn_probe", spawn_run), _toy("ask_probe", ask_run, effects=frozenset({ToolEffect.NETWORK}))]
    adapter = ScriptedAdapter(
        [
            _resp("", (("s1", "spawn_probe", {}),)),
            _resp("", (("a1", "ask_probe", {}),)),
            _resp("parent done"),
            _resp("child done after approval"),
        ]
    )

    async def scenario() -> None:
        parent = open_session(workspace, adapter, tools=tools, thread_id="parent")
        manager = SubagentManager(parent=parent, store=parent.store)
        holder.append(manager)
        try:
            result = await parent.submit("go")
            assert result.status is TurnStatus.COMPLETED
            handle = handles[0]
            status = statuses[0]
            assert status.state == "paused"
            assert len(status.pending_approvals) == 1
            call_id = status.pending_approvals[0].call_id

            child_items_before = parent.store.read_items(handle.child_thread_id)
            with pytest.raises(ValueError, match="different thread"):
                await parent.resume(handle.child_root_turn_id, approval={call_id: "allow"})
            # 父替子批被拒 = 零写入:子 turn 仍 paused,item 一条不多。
            assert get_turn(parent.store, handle.child_root_turn_id).status == "paused"  # type: ignore[union-attr]
            assert parent.store.read_items(handle.child_thread_id) == child_items_before

            # 人类直面子 session:独立打开同库子 thread,批准续跑(同窗绑定)。
            child = open_session(
                workspace, adapter, thread_id=handle.child_thread_id, db_path=parent.store.db_path
            )
            try:
                resumed = await child.resume(handle.child_root_turn_id, approval={call_id: "allow"})
                assert resumed.status is TurnStatus.COMPLETED
                assert resumed.output == "child done after approval"
            finally:
                await child.aclose()

            items = parent.store.read_turn_items(handle.child_root_turn_id)
            declaration = next(
                i.seq for i in items if i.kind == ItemKind.MODEL_RESPONSE and i.payload.get("tool_calls")
            )
            request = next(i for i in items if i.kind == ItemKind.APPROVAL_REQUEST)
            decision = next(i for i in items if i.kind == ItemKind.APPROVAL_DECISION)
            assert request.payload["declaration_seq"] == declaration
            assert decision.payload["declaration_seq"] == declaration  # 子审批绑定子自己的声明窗口
            assert (await manager.wait(handle.child_thread_id, timeout=5.0)).state == "done"
        finally:
            await manager.aclose()
            await parent.aclose()

    asyncio.run(scenario())


# ---------------------------------------------------------------------------
# ④ 2³ 穷举:policy_revision / digest / window 任一漂移 → re-ask
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("window_drift", [False, True], ids=["window-same", "window-drift"])
@pytest.mark.parametrize("digest_drift", [False, True], ids=["digest-same", "digest-drift"])
@pytest.mark.parametrize("revision_drift", [False, True], ids=["revision-same", "revision-drift"])
def test_drift_matrix_exhaustive(
    ctx: ExecCtx,
    monkeypatch: pytest.MonkeyPatch,
    window_drift: bool,
    digest_drift: bool,
    revision_drift: bool,
) -> None:
    """三维各单独漂移及组合(8 例):只有全匹配才执行,任一漂移一律 re-ask。"""
    monkeypatch.setattr(permission, "decide", lambda *a: Decision.ask("test"))
    call = declare(ToolCall("c1", "read", ARGS_A), ctx)
    assert asyncio.run(execute(call, ctx)).status is ResultStatus.PAUSED
    _put_decision(
        ctx,
        digest=args_digest(ARGS_B if digest_drift else ARGS_A),
        window_seq=call.declaration_seq + int(window_drift),
        revision="0" * 64 if revision_drift else None,
    )
    _resume(ctx)
    result = asyncio.run(execute(call, ctx))
    if window_drift or digest_drift or revision_drift:
        assert result.status is ResultStatus.PAUSED
        assert all(i.kind != ItemKind.TOOL_DISPATCH for i in ctx.store.read_turn_items(ctx.turn_id))
    else:
        assert result.status is ResultStatus.OK
        assert _kinds(ctx).count(ItemKind.TOOL_DISPATCH) == 1


# ---------------------------------------------------------------------------
# ⑤ legacy 缺 window 键:fail-closed(决策面缺维=无效;读端 fail-open 只保护渲染)
# ---------------------------------------------------------------------------


def _approval_items(store: Store, entries: Sequence[ItemEntry]) -> list[Item]:
    create_turn(store, turn_id="turn-x", thread_id="thread-x", binding={})
    store.append_items("thread-x", "turn-x", list(entries))
    return store.read_turn_items("turn-x")


def test_pending_summaries_unbound_decision_never_suppresses(store: Store) -> None:
    """展示面同口径:无声明引用的 decision 不得抑制带窗请求(B32 同族防卡死)。"""
    revision = PermissionPolicy().revision
    digest = args_digest(ARGS_A)
    items = _approval_items(
        store,
        [
            ItemEntry(
                kind=ItemKind.APPROVAL_REQUEST,
                payload={
                    "call_id": "c1",
                    "name": "read",
                    "input_hash": digest,
                    "effects": ("read_workspace",),
                    "policy_revision": revision,
                    "declaration_seq": WINDOW_1,
                },
            ),
            ItemEntry(
                kind=ItemKind.APPROVAL_DECISION,
                payload={
                    "call_id": "c1",
                    "decision": "allow",
                    "source": "user",
                    "input_hash": digest,
                    "destination": "once",
                    "policy_revision": revision,
                },
            ),
        ],
    )
    summaries = pending_approval_summaries(items, policy_revision=revision)
    assert [(s.call_id, s.args_digest) for s in summaries] == [("c1", digest)]


def test_pending_summaries_window_drift_shows_new_request(store: Store) -> None:
    """轮 1 已批(window 11),轮 2 同 id 同 digest 新窗请求(window 12)必须呈现。"""
    revision = PermissionPolicy().revision
    digest = args_digest(ARGS_A)
    items = _approval_items(
        store,
        [
            ItemEntry(
                kind=ItemKind.APPROVAL_REQUEST,
                payload={
                    "call_id": "c1",
                    "name": "read",
                    "input_hash": digest,
                    "effects": ("read_workspace",),
                    "policy_revision": revision,
                    "declaration_seq": WINDOW_1,
                },
            ),
            ItemEntry(
                kind=ItemKind.APPROVAL_DECISION,
                payload={
                    "call_id": "c1",
                    "decision": "allow",
                    "source": "user",
                    "input_hash": digest,
                    "destination": "once",
                    "policy_revision": revision,
                    "declaration_seq": WINDOW_1,
                },
            ),
            ItemEntry(
                kind=ItemKind.APPROVAL_REQUEST,
                payload={
                    "call_id": "c1",
                    "name": "read",
                    "input_hash": digest,
                    "effects": ("read_workspace",),
                    "policy_revision": revision,
                    "declaration_seq": WINDOW_2,
                },
            ),
        ],
    )
    summaries = pending_approval_summaries(items, policy_revision=revision)
    assert [(s.call_id, s.args_digest) for s in summaries] == [("c1", digest)]
    # 同窗决策则抑制(②的展示面):把轮 2 请求的窗口改回 11 即无可批项。
    same_window = [
        Item(
            item_id=i.item_id,
            thread_id=i.thread_id,
            turn_id=i.turn_id,
            seq=i.seq,
            kind=i.kind,
            payload={**i.payload, "declaration_seq": WINDOW_1} if i.kind == ItemKind.APPROVAL_REQUEST else i.payload,
            created_at=i.created_at,
        )
        for i in items
    ]
    assert pending_approval_summaries(same_window, policy_revision=revision) == ()
