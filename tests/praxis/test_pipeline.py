"""Task 12:唯一工具管道 —— 路径 + 审批摘要绑定回归(设计 §5.4;硬规则 3)。

仓库无 pytest-asyncio:与 test_tools_builtin.py 同风格,asyncio.run 包装。
monkeypatch praxis.core.permission.decide 证明管道真实经过唯一决策入口
——阶段 2 换 decide 实现,不换接线(Review Focus 4:digest 绑定无懈可击)。
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, cast

import pytest

from praxis.core import permission
from praxis.core.events import EventBus
from praxis.core.pipeline import ExecCtx, execute
from praxis.core.statemachine import TurnStatus, transition
from praxis.protocol.items import ItemKind
from praxis.protocol.json import thaw_json
from praxis.protocol.messages import ToolCall
from praxis.protocol.permission import Decision, PermissionContext
from praxis.protocol.policy import NetworkPolicy, PermissionPolicy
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
    ToolTarget,
    args_digest,
    json_schema_input,
)
from praxis.store.artifacts import ArtifactStore
from praxis.store.log import ItemEntry, Store
from praxis.store.turns import create_turn, get_turn
from praxis.tools.builtins.command import create_bash_tool
from praxis.tools.builtins.filesystem import create_read_tool
from tests.praxis.tool_facts import declare, dispatch

ARGS_A = {"path": "f.txt"}
ARGS_B = {"path": "OTHER.txt"}


def make_ctx(
    store: Store,
    bus: EventBus,
    workspace: Path,
    tools: dict[str, Tool],
    artifacts: ArtifactStore | None = None,
) -> ExecCtx:
    """turn 一律以 running 起步:transition(RUNNING→PAUSED) 才合法。"""
    policy = PermissionPolicy()
    turn = create_turn(store, turn_id="turn-1", thread_id="thread-1", binding={})
    return ExecCtx(
        store=store,
        bus=bus,
        workspace=workspace,
        tools=tools,
        permissions=PermissionContext(
            workspace=str(workspace), policy=policy, mode="on-request"
        ),
        turn_id=turn.turn_id,
        thread_id="thread-1",
        policy_revision=policy.revision,
        artifacts=artifacts,
    )


@pytest.fixture
def ctx(store: Store, workspace: Path) -> ExecCtx:
    (workspace / "f.txt").write_text("hello pipeline")
    return make_ctx(store, EventBus(), workspace, {"read": create_read_tool(workspace)})


def _decision_item(ctx: ExecCtx, verdict: str, digest: str, *, revision: str | None = None) -> None:
    request = next(i for i in reversed(ctx.store.read_turn_items(ctx.turn_id)) if i.kind == ItemKind.APPROVAL_REQUEST)
    ctx.store.append_items(
        ctx.thread_id,
        ctx.turn_id,
        [
            ItemEntry(
                ItemKind.APPROVAL_DECISION,
                {
                    "request_seq": request.seq,
                    "call_id": request.payload["call_id"],
                    "decision": verdict,
                    "source": "user",
                    "input_hash": digest,
                    "policy_revision": ctx.policy_revision if revision is None else revision,
                    "declaration_seq": request.payload["declaration_seq"],
                },
            ),
        ],
    )


def _resume(ctx: ExecCtx) -> None:
    """恢复语义(Task 13):批准回合回到 running 后才重放 execute。"""
    transition(ctx.store, ctx.bus, ctx.turn_id, TurnStatus.RUNNING, reason="resumed")


# ---------------------------------------------------------------------------
# brief Step 1:六个路径测试
# ---------------------------------------------------------------------------


def test_execute_allow_appends_call_then_result(ctx: ExecCtx) -> None:
    r = asyncio.run(dispatch(ToolCall("c1", "read", dict(ARGS_A)), ctx))
    items = ctx.store.read_turn_items(ctx.turn_id)
    kinds = [i.kind for i in items]
    assert kinds == [ItemKind.OPERATOR_REQUEST, ItemKind.TOOL_DISPATCH, ItemKind.TOOL_RESULT]  # call 先于执行落库
    assert r.status is ResultStatus.OK
    # 占位符替换:工具返回 "pending",管道落库/返回前换成真实 call id
    assert r.call_id == "c1" and r.name == "read"
    declaration, call_item, result_item = items
    assert call_item.payload["call_id"] == "c1"
    assert call_item.payload["input_hash"] == args_digest(ARGS_A)
    assert list(call_item.payload["effects"]) == ["read_workspace"]
    assert call_item.payload["idempotent"] is True
    # T2:来源分类的持久事实,默认 builtin(§5.10 替代 revision 前缀分类)。
    assert call_item.payload["source"] == "builtin"
    assert result_item.payload["status"] == "ok"
    assert result_item.payload["dispatch_id"] == call_item.item_id
    assert result_item.payload["declaration_seq"] == declaration.seq
    assert result_item.payload["output"]["text"] == "hello pipeline"
    turn = get_turn(ctx.store, ctx.turn_id)
    assert turn is not None and turn.status == "running"  # allow 不动状态机


def test_ask_pauses_and_writes_request(ctx: ExecCtx, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(permission, "decide", lambda *a: Decision.ask("test"))
    r = asyncio.run(dispatch(ToolCall("c1", "read", dict(ARGS_A)), ctx))
    assert r.status is ResultStatus.PAUSED
    assert r.call_id == "c1"
    turn = get_turn(ctx.store, ctx.turn_id)
    assert turn is not None and turn.status == "paused"
    items = ctx.store.read_turn_items(ctx.turn_id)
    reqs = [i for i in items if i.kind == ItemKind.APPROVAL_REQUEST]
    assert len(reqs) == 1
    payload = reqs[0].payload
    assert payload["call_id"] == "c1"
    assert payload["name"] == "read"
    assert payload["input_hash"] == args_digest(ARGS_A)
    assert payload["policy_revision"] == ctx.policy_revision
    assert list(payload["effects"]) == ["read_workspace"]
    assert payload["targets"][0]["kind"] == "path"  # type: ignore[index]
    assert all(i.kind != ItemKind.TOOL_DISPATCH for i in items)  # ask 不得执行,更不落 tool_call


def test_ask_reentry_does_not_duplicate_request(
    ctx: ExecCtx, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(permission, "decide", lambda *a: Decision.ask("test"))
    call = declare(ToolCall("c1", "read", dict(ARGS_A)), ctx)
    assert asyncio.run(execute(call, ctx)).status is ResultStatus.PAUSED
    _resume(ctx)
    assert asyncio.run(execute(call, ctx)).status is ResultStatus.PAUSED
    reqs = [i for i in ctx.store.read_turn_items(ctx.turn_id) if i.kind == ItemKind.APPROVAL_REQUEST]
    assert len(reqs) == 1  # 同 call_id + 同 digest 幂等重入


def test_reentry_with_changed_args_reasks(ctx: ExecCtx, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(permission, "decide", lambda *a: Decision.ask("test"))
    assert asyncio.run(dispatch(ToolCall("c1", "read", dict(ARGS_A)), ctx)).status is ResultStatus.PAUSED
    _decision_item(ctx, "allow", args_digest(ARGS_A))
    _resume(ctx)
    r = asyncio.run(dispatch(ToolCall("c1", "read", dict(ARGS_B)), ctx))
    assert r.status is ResultStatus.PAUSED  # Review Focus 4:不得沿用旧批准
    items = ctx.store.read_turn_items(ctx.turn_id)
    reqs = [i for i in items if i.kind == ItemKind.APPROVAL_REQUEST]
    assert len(reqs) == 2
    assert reqs[-1].payload["input_hash"] == args_digest(ARGS_B)  # 新 ask 用新 digest
    assert all(i.kind != ItemKind.TOOL_DISPATCH for i in items)


def test_second_round_same_call_id_different_args_never_inherits_approval(
    ctx: ExecCtx, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(permission, "decide", lambda *a: Decision.ask("test"))
    call = declare(ToolCall("c1", "read", dict(ARGS_A)), ctx)
    assert asyncio.run(execute(call, ctx)).status is ResultStatus.PAUSED
    _decision_item(ctx, "allow", args_digest(ARGS_A))
    _resume(ctx)
    assert asyncio.run(execute(call, ctx)).status is ResultStatus.OK

    r = asyncio.run(dispatch(ToolCall("c1", "read", dict(ARGS_B)), ctx))
    assert r.status is ResultStatus.PAUSED  # 不得沿用第一轮批准
    items = ctx.store.read_turn_items(ctx.turn_id)
    reqs = [i for i in items if i.kind == ItemKind.APPROVAL_REQUEST]
    assert len(reqs) == 2
    assert reqs[0].payload["input_hash"] == args_digest(ARGS_A)
    assert reqs[-1].payload["input_hash"] == args_digest(ARGS_B)
    # 第一轮恰好执行一次;第二轮未 dispatch(tool_call 只来自第一轮)
    assert len([i for i in items if i.kind == ItemKind.TOOL_DISPATCH]) == 1


def test_reentry_with_matching_digest_executes(ctx: ExecCtx, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(permission, "decide", lambda *a: Decision.ask("test"))
    call = declare(ToolCall("c1", "read", dict(ARGS_A)), ctx)
    assert asyncio.run(execute(call, ctx)).status is ResultStatus.PAUSED
    _decision_item(ctx, "allow", args_digest(ARGS_A))
    _resume(ctx)
    r = asyncio.run(execute(call, ctx))
    assert r.status is ResultStatus.OK
    items = ctx.store.read_turn_items(ctx.turn_id)
    assert len([i for i in items if i.kind == ItemKind.TOOL_DISPATCH]) == 1  # 只执行一次
    assert len([i for i in items if i.kind == ItemKind.TOOL_RESULT]) == 1


def test_deny_returns_denied_result(ctx: ExecCtx, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(permission, "decide", lambda *a: Decision.deny("rule"))
    r = asyncio.run(dispatch(ToolCall("c1", "read", dict(ARGS_A)), ctx))
    assert r.status is ResultStatus.DENIED and r.error.code == "permission_denied"
    assert (r.error is not None) and r.error.message == "rule"
    items = ctx.store.read_turn_items(ctx.turn_id)
    assert [i.kind for i in items] == [ItemKind.OPERATOR_REQUEST, ItemKind.TOOL_RESULT]
    assert items[-1].payload["error"]["message"] == "rule"


def test_invalid_input_is_result_not_exception(ctx: ExecCtx) -> None:
    r = asyncio.run(dispatch(ToolCall("c1", "read", {}), ctx))  # 缺 path
    assert r.status is ResultStatus.ERROR and r.error.code == "invalid_input"
    assert isinstance(r.error.message, str) and r.error.message  # 有界消息非空
    items = ctx.store.read_turn_items(ctx.turn_id)
    assert [i.kind for i in items] == [
        ItemKind.OPERATOR_REQUEST,
        ItemKind.TOOL_RESULT,
    ]  # 无 result 才叫 pending:此处有 result
    assert items[-1].payload["error"]["code"] == "invalid_input"


def test_read_mixed_line_and_byte_modes_is_invalid_input(ctx: ExecCtx) -> None:
    # Task 10:行/字节模式互斥在 validate_input 层拒绝,管道归一为 invalid_input 结果
    r = asyncio.run(dispatch(ToolCall("c1", "read", {"path": "f.txt", "start_line": 1, "offset": 0}), ctx))
    assert r.status is ResultStatus.ERROR and r.error.code == "invalid_input"
    assert [i.kind for i in ctx.store.read_turn_items(ctx.turn_id)] == [ItemKind.OPERATOR_REQUEST, ItemKind.TOOL_RESULT]


def test_malformed_path_is_invalid_input_result(ctx: ExecCtx) -> None:
    # checked_path 对嵌入 NUL 的畸形路径抛 OSError/ValueError;管道必须归一为结果(B10 家族),
    # 且非校验异常带类型名前缀(编码 bug 不被伪装成用户输入错误)
    r = asyncio.run(dispatch(ToolCall("c1", "read", {"path": "bad\x00name"}), ctx))
    assert r.status is ResultStatus.ERROR and r.error.code == "invalid_input"
    assert (r.error is not None) and isinstance(r.error.message, str) and r.error.message
    assert r.error.message.split(":", 1)[0] in {"OSError", "ValueError"}
    assert "embedded null" in r.error.message
    assert [i.kind for i in ctx.store.read_turn_items(ctx.turn_id)] == [ItemKind.OPERATOR_REQUEST, ItemKind.TOOL_RESULT]


def test_unknown_tool_is_result_not_exception(ctx: ExecCtx) -> None:
    r = asyncio.run(dispatch(ToolCall("c1", "nope", {}), ctx))
    assert r.status is ResultStatus.ERROR and r.error.code == "unknown_tool"
    assert [i.kind for i in ctx.store.read_turn_items(ctx.turn_id)] == [ItemKind.OPERATOR_REQUEST, ItemKind.TOOL_RESULT]


# ---------------------------------------------------------------------------
# Step 8:占位符替换 + 模型输出字节上限
# ---------------------------------------------------------------------------


def _echo_tool(max_bytes: int, text: str = "x" * 100) -> Tool:
    schema = {"type": "object", "properties": {}, "additionalProperties": False}
    validate = json_schema_input(schema)

    async def run(arguments: dict, exec_ctx: ToolExecContext) -> ToolReturn:
        return ToolReturn(output=text)

    return Tool(
        definition=ToolDefinition(name="echo", description="echo toy", input_schema=schema),
        validate_input=validate,
        run=run,
        static_effects=frozenset(),
        resolve_use=lambda arguments: ResolvedUse(effects=frozenset(), targets=()),
        idempotent=True,
        concurrency_safe=True,
        cancellation_mode=CancellationMode.COOPERATIVE,
        interrupt_behavior=InterruptBehavior.CANCEL,
        timeout_seconds=30,
        max_model_output_bytes=max_bytes,
    )


def test_output_bounded_to_model_limit(store: Store, workspace: Path) -> None:
    """降级路径(artifacts=None):旧字节截断语义,无 artifact 落盘。"""
    ctx = make_ctx(store, EventBus(), workspace, {"echo": _echo_tool(10)})
    r = asyncio.run(dispatch(ToolCall("c1", "echo", {}), ctx))
    assert r.call_id == "c1"  # pending 占位符已替换
    assert r.evidence["output_truncated"] and len(r.output.encode()) <= 10
    assert r.evidence.get("artifact_digest") is None
    result_item = ctx.store.read_turn_items(ctx.turn_id)[-1]
    assert result_item.payload["evidence"]["output_truncated"] is True
    assert result_item.payload["output"] == "x" * 7 + "…"  # type: ignore[index]


def test_output_externalized_when_artifacts_injected(
    store: Store, workspace: Path, tmp_path: Path
) -> None:
    """新语义:注入 artifacts 后超限结果写时外部化(B22:全文只存一份)。"""
    artifacts = ArtifactStore(tmp_path / "artifacts")
    full = "y" * 10_000
    ctx = make_ctx(
        store, EventBus(), workspace, {"echo": _echo_tool(1024, text=full)}, artifacts=artifacts
    )
    r = asyncio.run(dispatch(ToolCall("c1", "echo", {}), ctx))

    digest = cast("str", r.evidence["artifact_digest"])
    assert r.evidence["output_truncated"] and r.evidence["artifact_bytes"] == 10_000
    assert artifacts.get(digest) == full.encode("utf-8")
    assert f"artifact://{digest}" in r.output and len(r.output.encode("utf-8")) <= 1024
    result_item = ctx.store.read_turn_items(ctx.turn_id)[-1]
    assert result_item.payload["evidence"]["artifact_digest"] == digest
    assert full not in json.dumps(thaw_json(cast("Any", result_item.payload)))
    assert result_item.payload["output"] == r.output  # type: ignore[index]


# ---------------------------------------------------------------------------
# Task 7 R5:审批重入硬化 —— 新鲜 deny 终局 / revision 绑定 / 执行时地板守卫
# ---------------------------------------------------------------------------


def _floor_write_tool(target: Path, runs: list[int]) -> Tool:
    """resolve_use 直指任意 target 的写工具(不经 checked_path 围栏):
    地板目标由此进入决策/守卫,模拟 ask 规则放行后批准落笔的重入现场。"""
    schema: dict = {"type": "object", "properties": {}, "additionalProperties": False}

    async def run(arguments: dict, exec_ctx: ToolExecContext) -> ToolReturn:
        runs.append(1)
        return ToolReturn(output="ran")

    return Tool(
        definition=ToolDefinition(name="floorwriter", description="floor target toy", input_schema=schema),
        validate_input=json_schema_input(schema),
        run=run,
        static_effects=frozenset({ToolEffect.WRITE_WORKSPACE}),
        resolve_use=lambda arguments: ResolvedUse(
            effects=frozenset({ToolEffect.WRITE_WORKSPACE}),
            targets=(ToolTarget(kind="path", value=str(target)),),
        ),
        idempotent=False,
        concurrency_safe=False,
        cancellation_mode=CancellationMode.COOPERATIVE,
        interrupt_behavior=InterruptBehavior.CANCEL,
        timeout_seconds=30,
        max_model_output_bytes=4096,
    )


def test_reentry_with_stale_revision_reasks(ctx: ExecCtx, monkeypatch: pytest.MonkeyPatch) -> None:
    """R5(b):digest 一致但 policy_revision 过期 → 批准作废,走新鲜 decide(re-ask)。"""
    monkeypatch.setattr(permission, "decide", lambda *a: Decision.ask("test"))
    call = declare(ToolCall("c1", "read", dict(ARGS_A)), ctx)
    assert asyncio.run(execute(call, ctx)).status is ResultStatus.PAUSED
    _decision_item(ctx, "allow", args_digest(ARGS_A), revision="0" * 64)  # 非当前 revision
    _resume(ctx)
    r = asyncio.run(execute(call, ctx))
    assert r.status is ResultStatus.PAUSED  # 过期批准不得执行
    items = ctx.store.read_turn_items(ctx.turn_id)
    assert all(i.kind != ItemKind.TOOL_DISPATCH for i in items)
    reqs = [i for i in items if i.kind == ItemKind.APPROVAL_REQUEST]
    assert len(reqs) == 1  # 同 call_id+digest 幂等,不重复写请求


def test_once_approval_does_not_cross_declarations(ctx: ExecCtx, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(permission, "decide", lambda *a: Decision.ask("test"))
    call = declare(ToolCall("c1", "read", ARGS_A), ctx)
    assert asyncio.run(execute(call, ctx)).status == ResultStatus.PAUSED
    _decision_item(ctx, "allow", args_digest(ARGS_A))
    _resume(ctx)
    assert asyncio.run(execute(call, ctx)).status == ResultStatus.OK
    assert asyncio.run(dispatch(ToolCall("c1", "read", ARGS_A), ctx)).status == ResultStatus.PAUSED
    items = ctx.store.read_turn_items(ctx.turn_id)
    assert [i.kind for i in items].count(ItemKind.TOOL_DISPATCH) == 1
    assert [i.kind for i in items].count(ItemKind.APPROVAL_REQUEST) == 2


def test_unbound_decision_cannot_approve(ctx: ExecCtx, monkeypatch: pytest.MonkeyPatch) -> None:
    """An approval without the request and policy binding must fail closed."""
    monkeypatch.setattr(permission, "decide", lambda *a: Decision.ask("test"))
    call = declare(ToolCall("c1", "read", dict(ARGS_A)), ctx)
    assert asyncio.run(execute(call, ctx)).status is ResultStatus.PAUSED
    ctx.store.append_items(
        ctx.thread_id,
        ctx.turn_id,
        [
            ItemEntry(
                kind=ItemKind.APPROVAL_DECISION,
                payload={
                    "call_id": "c1",
                    "decision": "allow",
                    "input_hash": args_digest(ARGS_A),
                    "destination": "session",
                },
            )
        ],
    )
    _resume(ctx)
    r = asyncio.run(execute(call, ctx))
    assert r.status is ResultStatus.PAUSED
    assert all(i.kind != ItemKind.TOOL_DISPATCH for i in ctx.store.read_turn_items(ctx.turn_id))


def test_fresh_deny_not_overridden_by_bound_allow(ctx: ExecCtx, monkeypatch: pytest.MonkeyPatch) -> None:
    """R5(a):新鲜 decide deny(规则)是终局——digest/revision 全匹配的 bound allow 不得翻案。"""
    monkeypatch.setattr(permission, "decide", lambda *a: Decision.deny("rule: hard deny"))
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(permission, "decide", lambda *a: Decision.ask("test"))
        call = declare(ToolCall("c1", "read", dict(ARGS_A)), ctx)
        assert asyncio.run(execute(call, ctx)).status == ResultStatus.PAUSED
    _decision_item(ctx, "allow", args_digest(ARGS_A))
    _resume(ctx)
    r = asyncio.run(execute(call, ctx))
    assert r.status is ResultStatus.DENIED and r.error.code == "permission_denied"
    assert r.error.message == "rule: hard deny"
    assert [
        i.kind
        for i in ctx.store.read_turn_items(ctx.turn_id)
        if i.kind in (ItemKind.APPROVAL_DECISION, ItemKind.TOOL_RESULT)
    ] == [
        ItemKind.APPROVAL_DECISION,
        ItemKind.TOOL_RESULT,
    ]


def test_fresh_floor_deny_not_overridden_by_bound_allow(store: Store, workspace: Path) -> None:
    """R5(a):新鲜地板 deny 同样终局(真实 decide,非 monkeypatch)。"""
    (workspace / ".git").mkdir()
    runs: list[int] = []
    tool = _floor_write_tool(workspace / ".git" / "config", runs)
    ctx = make_ctx(store, EventBus(), workspace, {"floorwriter": tool})
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(permission, "decide", lambda *a: Decision.ask("test"))
        call = declare(ToolCall("c1", "floorwriter", {}), ctx)
        assert asyncio.run(execute(call, ctx)).status == ResultStatus.PAUSED
    _decision_item(ctx, "allow", args_digest({}))
    _resume(ctx)
    r = asyncio.run(execute(call, ctx))
    assert r.status is ResultStatus.DENIED and r.error.code == "permission_denied"
    assert isinstance(r.error.message, str) and r.error.message.startswith("floor:")
    assert runs == []
    assert all(i.kind != ItemKind.TOOL_DISPATCH for i in ctx.store.read_turn_items(ctx.turn_id))


def test_fresh_sandbox_deny_not_overridden_by_bound_allow(store: Store, workspace: Path) -> None:
    """R5(a):沙箱不可用的新鲜 deny 终局(bound allow 不得把 bash 放进无沙箱执行)。"""
    policy = PermissionPolicy(network=NetworkPolicy(decision="allow"))
    turn = create_turn(store, turn_id="turn-1", thread_id="thread-1", binding={})
    ctx = ExecCtx(
        store=store,
        bus=EventBus(),
        workspace=workspace,
        tools={"bash": create_bash_tool(workspace)},
        permissions=PermissionContext(workspace=str(workspace), policy=policy, mode="on-request"),
        turn_id=turn.turn_id,
        thread_id="thread-1",
        policy_revision=policy.revision,
    )
    args = {"command": "echo should-not-run"}
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(permission, "decide", lambda *a: Decision.ask("test"))
        call = declare(ToolCall("c1", "bash", args), ctx)
        assert asyncio.run(execute(call, ctx)).status == ResultStatus.PAUSED
    _decision_item(ctx, "allow", args_digest(args))
    _resume(ctx)
    r = asyncio.run(execute(call, ctx))
    assert r.status is ResultStatus.DENIED and r.error.message == "sandbox_unavailable"
    assert all(i.kind != ItemKind.TOOL_DISPATCH for i in ctx.store.read_turn_items(ctx.turn_id))


def test_floor_guard_denies_approved_floor_target(
    store: Store, workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R5(c):ask 规则 + 地板目标 → 批准 → 执行时守卫仍 deny(地板不可批准)。"""
    monkeypatch.setattr(permission, "decide", lambda *a: Decision.ask("test"))
    (workspace / ".git").mkdir()
    runs: list[int] = []
    tool = _floor_write_tool(workspace / ".git" / "config", runs)
    ctx = make_ctx(store, EventBus(), workspace, {"floorwriter": tool})

    call = declare(ToolCall("c1", "floorwriter", {}), ctx)
    assert asyncio.run(execute(call, ctx)).status is ResultStatus.PAUSED
    _decision_item(ctx, "allow", args_digest({}))
    _resume(ctx)
    r = asyncio.run(execute(call, ctx))

    assert r.status is ResultStatus.DENIED and r.error.code == "permission_denied"
    assert isinstance(r.error.message, str) and r.error.message.startswith("floor:")
    assert runs == []  # 从未 dispatch
    items = ctx.store.read_turn_items(ctx.turn_id)
    assert all(i.kind != ItemKind.TOOL_DISPATCH for i in items)
    assert len([i for i in items if i.kind == ItemKind.TOOL_RESULT]) == 1


def test_floor_guard_checks_real_symlink_candidate(
    store: Store, workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R5(c) 双候选:词法路径干净、realpath 命中地板 → 守卫仍 deny(symlink 不转移豁免)。"""
    monkeypatch.setattr(permission, "decide", lambda *a: Decision.ask("test"))
    (workspace / ".git").mkdir()
    (workspace / "link").symlink_to(workspace / ".git")
    runs: list[int] = []
    tool = _floor_write_tool(workspace / "link" / "config", runs)
    ctx = make_ctx(store, EventBus(), workspace, {"floorwriter": tool})

    call = declare(ToolCall("c1", "floorwriter", {}), ctx)
    assert asyncio.run(execute(call, ctx)).status is ResultStatus.PAUSED
    _decision_item(ctx, "allow", args_digest({}))
    _resume(ctx)
    r = asyncio.run(execute(call, ctx))

    assert r.status is ResultStatus.DENIED and r.error.code == "permission_denied"
    assert isinstance(r.error.message, str) and r.error.message.startswith("floor:")
    assert runs == []
    assert all(i.kind != ItemKind.TOOL_DISPATCH for i in ctx.store.read_turn_items(ctx.turn_id))
