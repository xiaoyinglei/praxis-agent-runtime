"""Task 13:最小 turn 循环 —— 取消/失败语义保真(设计 §5.4/§5.12;findings B15/B11)。

仓库无 pytest-asyncio:与 test_pipeline.py 同风格,asyncio.run 包装。
ScriptedAdapter 驱动真实循环;剧本耗尽(ScriptExhausted)天然走异常边界,
这正是错误边界真实存在的证明。B15 回归 = CANCELLED 是独立结局而非 FAILED;
B11 回归 = FAILED 的 reason 携带真实异常文本而非笼统标签。
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from praxis.adapters.models.scripted import ScriptedAdapter
from praxis.core import permission
from praxis.core.budget import BudgetTracker
from praxis.core.completion import CompletionBlocker, CompletionEvidence
from praxis.core.context import build_context, to_messages
from praxis.core.events import Subscription
from praxis.core.session import SessionModel
from praxis.core.statemachine import TurnStatus, transition
from praxis.core.turn import ModelTurn, TurnIdentity, run_turn
from praxis.protocol.budget import Limits
from praxis.protocol.channels import ChannelForbiddenError
from praxis.protocol.events import Event, ModelResponseReceived, TurnStatusChanged
from praxis.protocol.hooks import HookOutcome, HookSetup, HookSpec
from praxis.protocol.items import Item, ItemKind
from praxis.protocol.json import JsonValue
from praxis.protocol.messages import ToolCall
from praxis.protocol.models import (
    ModelEvent,
    ModelResponse,
    ModelSettings,
    ModelTextDelta,
    Usage,
    WireRequest,
)
from praxis.protocol.permission import Decision, PermissionContext
from praxis.protocol.policy import PermissionPolicy
from praxis.protocol.sandbox import ToolExecContext
from praxis.protocol.tools import (
    BoundCall,
    CancellationMode,
    InterruptBehavior,
    ResolvedUse,
    Tool,
    ToolDefinition,
    ToolEffect,
    ToolReturn,
    args_digest,
    json_schema_input,
)
from praxis.store.log import ItemEntry, Store
from praxis.store.turns import create_turn, get_turn
from praxis.tools.builtins.filesystem import create_read_tool, create_write_tool
from tests.praxis.tool_facts import allow_permission, turn_context

THREAD = "thread-1"
TURN = "turn-1"
_EMPTY_SCHEMA: dict[str, Any] = {"type": "object", "properties": {}, "additionalProperties": False}


# ---------------------------------------------------------------------------
# 脚手架
# ---------------------------------------------------------------------------


def _turn(store: Store) -> None:
    """running 起步的真实 turn:create_turn 的 INSERT 即 running,无需 transition。"""
    store.ensure_thread(THREAD)
    create_turn(store, turn_id=TURN, thread_id=THREAD, binding={})


def _resp(
    content: str,
    calls: tuple[tuple[str, str, dict[str, Any]], ...] = (),
    *,
    reasoning: str = "",
) -> ModelResponse:
    return ModelResponse(
        content=content,
        tool_calls=tuple(ToolCall(call_id=c, name=n, input=a) for c, n, a in calls),
        usage=Usage(input_tokens=3, output_tokens=5),
        finish_reason="tool_calls" if calls else "stop",
        reasoning=reasoning,
    )


def _deps(
    store: Store,
    bus: Any,
    workspace: Path,
    adapter: Any,
    tools: Mapping[str, Tool],
) -> ModelTurn:
    return ModelTurn(
        dispatch=turn_context(store, bus, workspace, TurnIdentity(TURN, THREAD), tools=tools),
        model=SessionModel(adapter=adapter),
        system_prompt="test-agent system prompt",
    )


def _toy_tool(
    name: str,
    *,
    on_run: Callable[[], None] | None = None,
    hang: asyncio.Event | None = None,
) -> Tool:
    validate = json_schema_input(_EMPTY_SCHEMA)

    async def run(arguments: Mapping[str, JsonValue], exec_ctx: ToolExecContext) -> ToolReturn:
        if on_run is not None:
            on_run()
        if hang is not None:
            hang.set()
            await asyncio.sleep(30)
        return ToolReturn(output=f"{name}:ok")

    return Tool(
        definition=ToolDefinition(name=name, description=f"{name} toy", input_schema=_EMPTY_SCHEMA),
        validate_input=validate,
        run=run,
        static_effects=frozenset(),
        resolve_use=lambda arguments: ResolvedUse(effects=frozenset(), targets=()),
        idempotent=True,
        concurrency_safe=True,
        cancellation_mode=CancellationMode.COOPERATIVE,
        interrupt_behavior=InterruptBehavior.CANCEL,
        timeout_seconds=30,
        max_model_output_bytes=4096,
    )


def _drain(sub: Subscription) -> list[Event]:
    events: list[Event] = []
    while True:
        try:
            events.append(sub.queue.get_nowait())
        except asyncio.QueueEmpty:
            return events


# ---------------------------------------------------------------------------
# brief Step 1:six sketches
# ---------------------------------------------------------------------------


def test_single_answer_reads_history_once_on_entry_and_once_for_completion(
    store: Store, bus: Any, workspace: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _turn(store)
    store.append_items(THREAD, TURN, [ItemEntry(ItemKind.USER_MESSAGE, {"text": "hello"})])
    snapshots: list[tuple[ItemKind, ...]] = []
    read = store.read_turn_items

    def observe(turn_id: str) -> list[Item]:
        items = read(turn_id)
        snapshots.append(tuple(item.kind for item in items))
        return items

    monkeypatch.setattr(store, "read_turn_items", observe)
    deps = _deps(store, bus, workspace, ScriptedAdapter([_resp("done")]), {})

    result = asyncio.run(run_turn(deps))

    assert result.status is TurnStatus.COMPLETED
    assert [snapshot.count(ItemKind.MODEL_RESPONSE) for snapshot in snapshots] == [0, 1]


def test_completion_pause_does_not_reopen_authority_after_commit(
    store: Store, bus: Any, workspace: Path,
) -> None:
    _turn(store)
    deps = _deps(store, bus, workspace, ScriptedAdapter([_resp("done")]), {})
    waiting = CompletionEvidence("head", "waiting", (CompletionBlocker("ci_pending", "CI", "wait"),), ())

    def refresh() -> PermissionContext:
        turn = get_turn(store, TURN)
        if turn is not None and turn.status != TurnStatus.RUNNING:
            raise RuntimeError("the execution lease is already released")
        return deps.dispatch.permissions

    deps = replace(
        deps, dispatch=replace(deps.dispatch, refresh_permissions=refresh), completion_evidence=lambda: waiting
    )
    result = asyncio.run(run_turn(deps))

    assert (result.status, result.reason) == (TurnStatus.PAUSED, "completion_waiting")


def test_multitool_turn_completes(store: Store, bus: Any, workspace: Path) -> None:
    """resp1 调 write+read 两个工具,resp2 纯文本收尾:B12 管道写 item、循环不重复。"""
    _turn(store)
    store.append_items(
        THREAD, TURN, [ItemEntry(kind=ItemKind.USER_MESSAGE, payload={"text": "write then read"})]
    )
    adapter = ScriptedAdapter(
        [
            _resp("", (("c1", "write", {"path": "note.txt", "content": "hello multitool"}),
                       ("c2", "read", {"path": "note.txt"}))),
            _resp("完成"),
        ]
    )
    deps = _deps(
        store,
        bus,
        workspace,
        adapter,
        {"write": create_write_tool(workspace), "read": create_read_tool(workspace)},
    )

    result = asyncio.run(run_turn(deps))

    assert result.status is TurnStatus.COMPLETED and result.output == "完成"
    assert result.turn_id == TURN and result.reason == "model_finished"
    assert result.pending_approvals == () and result.unknown_calls == ()
    kinds = [i.kind for i in store.read_items(THREAD)]
    assert kinds.count(ItemKind.TOOL_DISPATCH) == 2 and kinds.count(ItemKind.TOOL_RESULT) == 2
    assert kinds.count(ItemKind.MODEL_RESPONSE) == 2
    assert (workspace / "note.txt").read_text() == "hello multitool"
    turn = get_turn(store, TURN)
    assert turn is not None and turn.status == "completed"


def test_shared_calls_overlap_and_keep_exclusive_barriers(
    store: Store, bus: Any, workspace: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _turn(store)
    store.append_items(THREAD, TURN, [ItemEntry(ItemKind.USER_MESSAGE, {"text": "run tools"})])
    monkeypatch.setattr(permission, "decide", lambda *args: Decision.allow("test"))
    second_finished = asyncio.Event()
    first_finished = asyncio.Event()
    exclusive_finished = asyncio.Event()
    first = _toy_tool("first")
    second = _toy_tool("second")
    exclusive = _toy_tool("exclusive")
    ran_after: list[bool] = []
    after = _toy_tool("after", on_run=lambda: ran_after.append(exclusive_finished.is_set()))

    async def run_first(args: Mapping[str, JsonValue], ctx: ToolExecContext) -> ToolReturn:
        await asyncio.wait_for(second_finished.wait(), 1)
        first_finished.set()
        return await first.run(args, ctx)

    async def run_second(args: Mapping[str, JsonValue], ctx: ToolExecContext) -> ToolReturn:
        assert not first_finished.is_set()
        second_finished.set()
        return await second.run(args, ctx)

    async def run_exclusive(args: Mapping[str, JsonValue], ctx: ToolExecContext) -> ToolReturn:
        assert first_finished.is_set() and second_finished.is_set()
        await asyncio.sleep(0)
        exclusive_finished.set()
        return await exclusive.run(args, ctx)

    # Even an opted-in tool must be exclusive for an actual mutating invocation.
    effects = frozenset({ToolEffect.WRITE_WORKSPACE})
    tools = {
        "first": replace(first, run=run_first),
        "second": replace(second, run=run_second),
        "exclusive": replace(exclusive, run=run_exclusive, static_effects=effects,
                             resolve_use=lambda _: ResolvedUse(effects, ())),
        "after": after,
    }
    names = tuple(tools)
    adapter = ScriptedAdapter([_resp("", tuple((name, name, {}) for name in names)), _resp("done")])
    result = asyncio.run(run_turn(_deps(store, bus, workspace, adapter, tools)))

    assert result.status is TurnStatus.COMPLETED
    assert ran_after == [True]
    items = store.read_turn_items(TURN)
    assert [i.payload["call_id"] for i in items if i.kind == ItemKind.TOOL_RESULT] == [
        "second", "first", "exclusive", "after",
    ]
    assert all(i.payload["status"] == "ok" for i in items if i.kind == ItemKind.TOOL_RESULT)
    assert adapter.last_request is not None
    assert tuple(m.result.call_id for m in adapter.last_request.messages if m.role == "tool") == names


@pytest.mark.parametrize("cancel", [False, True])
def test_shared_batch_drains_before_pause_or_cancel(
    store: Store, bus: Any, workspace: Path, monkeypatch: pytest.MonkeyPatch, cancel: bool,
) -> None:
    _turn(store)
    store.append_items(THREAD, TURN, [ItemEntry(ItemKind.USER_MESSAGE, {"text": "run tools"})])
    first = _toy_tool("first")
    both_running = asyncio.Event()
    release = asyncio.Event()
    running_count = 0
    drained_count = 0
    later_calls: list[str] = []

    def decide(tool: Tool, use: ResolvedUse, context: PermissionContext) -> Decision:
        return Decision.ask("test") if tool.definition.name == "ask" else Decision.allow("test")

    monkeypatch.setattr(permission, "decide", decide)

    async def hold_read(args: Mapping[str, JsonValue], ctx: ToolExecContext) -> ToolReturn:
        nonlocal running_count, drained_count
        running_count += 1
        if running_count == 2:
            both_running.set()
        try:
            await release.wait()
            return await first.run(args, ctx)
        finally:
            await asyncio.sleep(0)
            drained_count += 1

    tools = {
        "first": replace(first, run=hold_read),
        "second": replace(_toy_tool("second"), run=hold_read),
        "ask": _toy_tool("ask", on_run=lambda: later_calls.append("ask")),
        "later": _toy_tool("later", on_run=lambda: later_calls.append("later")),
    }
    adapter = ScriptedAdapter([_resp("", tuple((name, name, {}) for name in tools)), _resp("unreachable")])

    async def run() -> None:
        task = asyncio.create_task(run_turn(_deps(store, bus, workspace, adapter, tools)))
        await asyncio.wait_for(both_running.wait(), 1)
        await asyncio.sleep(0)
        turn = get_turn(store, TURN)
        assert turn is not None and turn.status == "running"
        if cancel:
            task.cancel()
        else:
            release.set()
        result = await task
        assert result.status is (TurnStatus.INTERRUPTED if cancel else TurnStatus.PAUSED)
        assert drained_count == 2
        assert [approval.call_id for approval in result.pending_approvals] == ([] if cancel else ["ask"])

    asyncio.run(run())
    assert later_calls == []


def test_model_response_item_keeps_reasoning_separate_from_content(
    store: Store, bus: Any, workspace: Path
) -> None:
    """reasoning 独立入 item payload;content 只有正文,投影绝不回灌思考文本。"""
    _turn(store)
    store.append_items(
        THREAD, TURN, [ItemEntry(kind=ItemKind.USER_MESSAGE, payload={"text": "hi"})]
    )
    adapter = ScriptedAdapter([_resp("answer", reasoning="chain of thought")])
    deps = _deps(store, bus, workspace, adapter, {})

    result = asyncio.run(run_turn(deps))

    assert result.status is TurnStatus.COMPLETED and result.output == "answer"
    response_item = next(
        item for item in store.read_items(THREAD) if item.kind == ItemKind.MODEL_RESPONSE
    )
    assert response_item.payload["content"] == "answer"
    assert response_item.payload["reasoning"] == "chain of thought"
    projected = to_messages(build_context(store.read_items(THREAD)))
    assert [m.content for m in projected if m.role == "assistant"] == ["answer"]


def test_task_shutdown_is_resumable(store: Store, bus: Any, workspace: Path) -> None:
    """Closing the owning task leaves the Turn resumable without a user cancel fact."""
    _turn(store)
    started = asyncio.Event()
    adapter = ScriptedAdapter([_resp("", (("c1", "hang", {}),)), _resp("不可达")])
    deps = _deps(store, bus, workspace, adapter, {"hang": _toy_tool("hang", hang=started)})

    async def scenario() -> Any:
        task = asyncio.create_task(run_turn(deps))
        await started.wait()
        await asyncio.sleep(0.01)  # 让循环确认挂进 execute 内部
        task.cancel()
        return await task

    result = asyncio.run(scenario())

    assert result.status is TurnStatus.INTERRUPTED
    assert result.reason == "executor_stopped"
    turn = get_turn(store, TURN)
    assert turn is not None and turn.status == "interrupted"
    assert not [item for item in store.read_turn_items(TURN) if item.kind == ItemKind.TOOL_RESULT]


class _BrokenAdapter(ScriptedAdapter):
    """stream 永远抛 provider 异常:真实 provider 故障的替身(core 只走流式)。"""

    async def stream(self, req: WireRequest) -> AsyncIterator[ModelEvent]:
        raise RuntimeError("provider 503")
        yield ModelTextDelta("")  # pragma: no cover — 让函数成为 async generator


def test_untyped_executor_error_still_leaves_recoverable_turn(store: Store, bus: Any, workspace: Path) -> None:
    """Untyped exceptions expose their type while preserving the Turn."""
    _turn(store)
    sub = bus.subscribe()
    adapter = _BrokenAdapter([])
    deps = _deps(store, bus, workspace, adapter, {"noop": _toy_tool("noop")})

    result = asyncio.run(run_turn(deps))

    assert result.status is TurnStatus.INTERRUPTED
    assert result.output == ""
    assert result.reason == "executor_error:RuntimeError"
    (event,) = [e for e in _drain(sub) if isinstance(e, TurnStatusChanged) and e.to_status == "interrupted"]
    assert event.reason == result.reason
    turn = get_turn(store, TURN)
    assert turn is not None and turn.status == "interrupted"


class _ForbiddenAdapter(ScriptedAdapter):
    async def stream(self, req: WireRequest) -> AsyncIterator[ModelEvent]:
        raise ChannelForbiddenError()
        yield ModelTextDelta("")  # pragma: no cover


def test_failure_settles_all_tool_windows_and_open_model_claims(store: Store, bus: Any, workspace: Path) -> None:
    _turn(store)
    store.ensure_thread("child-thread")
    create_turn(store, turn_id="child", thread_id="child-thread", binding={"parent_turn_id": TURN})
    store.append_items(THREAD, TURN, [ItemEntry(ItemKind.CHILD_ALLOCATION, {
        "allocation_id": "child-allocation", "parent_turn_id": TURN,
        "child_thread_id": "child-thread", "child_root_turn_id": "child",
    })])
    for started in (True, False):
        call_id = "same-id"
        (declaration,) = store.append_items(
            THREAD,
            TURN,
            [
                ItemEntry(
                    ItemKind.MODEL_RESPONSE,
                    {
                        "content": "",
                        "tool_calls": ({"type": "tool_call", "call_id": call_id, "name": "noop", "input": {}},),
                    },
                )
            ],
        )
        if started:
            store.append_items(
                THREAD,
                TURN,
                [
                    ItemEntry(
                        ItemKind.TOOL_DISPATCH,
                        {
                            "permission": allow_permission(),
                            "call_id": call_id,
                            "name": "noop",
                            "declaration_seq": declaration.seq,
                        },
                    )
                ],
            )
    store.append_items(THREAD, TURN, [
        ItemEntry(ItemKind.MODEL_BUDGET_CLAIM, {"claim_id": "unstarted", "tokens": 100}),
        ItemEntry(ItemKind.MODEL_BUDGET_CLAIM, {"claim_id": "dispatched", "tokens": 100}),
        ItemEntry(ItemKind.MODEL_BUDGET_DISPATCH, {"claim_id": "dispatched"}),
    ])
    second = Store(store.db_path, read_only=True)
    seen: list[str] = []
    emit = bus.emit

    class ObserveTransition:
        previews_requested = False

        def emit(self, event: Event) -> None:
            if isinstance(event, TurnStatusChanged) and event.to_status == TurnStatus.FAILED:
                seen.extend(item.kind for item in second.read_turn_items("child"))
            emit(event)

    try:
        deps = _deps(store, ObserveTransition(), workspace, _ForbiddenAdapter([]), {"noop": _toy_tool("noop")})
        result = asyncio.run(run_turn(deps))
    finally:
        second.close()

    assert result.status is TurnStatus.FAILED and result.unknown_calls == ("same-id",)
    assert seen == [ItemKind.CANCEL_REQUEST]
    items = store.read_turn_items(TURN)
    assert [item.payload["status"] for item in items if item.kind == ItemKind.TOOL_RESULT] == [
        "outcome_unknown", "not_executed",
    ]
    assert {
        item.payload["claim_id"]: item.payload["outcome"]
        for item in items if item.kind == ItemKind.MODEL_BUDGET_SETTLED
    } == {"unstarted": "not_sent", "dispatched": "unknown"}
    assert items[-1].kind == ItemKind.TURN_STATUS


def test_ci_turns_pending_during_stop_and_pauses_without_a_further_sample(
    store: Store, bus: Any, workspace: Path,
) -> None:
    _turn(store)
    pending = False

    def evaluate() -> CompletionEvidence:
        if not pending:
            return CompletionEvidence("head", "ready", (), ())
        return CompletionEvidence("head", "waiting", (CompletionBlocker("ci_pending", "CI", "wait"),), ())

    async def allow_stop(_spec: HookSpec, _request: Mapping[str, JsonValue]) -> HookOutcome:
        nonlocal pending
        pending = True
        return HookOutcome("allowed")

    hooks = HookSetup((HookSpec("final-check", "1", "Stop", ("/bin/true",), str(workspace)),), allow_stop)
    deps = _deps(store, bus, workspace, ScriptedAdapter([_resp("done")]), {})
    deps = replace(deps, dispatch=replace(deps.dispatch, hooks=hooks), completion_evidence=evaluate)
    result = asyncio.run(run_turn(deps))

    assert (result.status, result.reason) == (TurnStatus.PAUSED, "completion_waiting")
    items = store.read_turn_items(TURN)
    assert [item.payload["digest"] for item in items if item.kind == ItemKind.COMPLETION_CANDIDATE] == [
        "ready", "waiting",
    ]
    assert sum(item.kind == ItemKind.MODEL_RESPONSE for item in items) == 1
    assert not any(item.kind == ItemKind.COMPLETION_FEEDBACK for item in items)


def test_publication_requirements_can_progress_before_waiting_for_ci(
    store: Store, bus: Any, workspace: Path,
) -> None:
    _turn(store)
    adapter = ScriptedAdapter([_resp("ready for release"), _resp("still preparing release")])
    evidence = CompletionEvidence("head", "missing", (
        CompletionBlocker("publication_required", "open_pr"),
        CompletionBlocker("ci_current_checks_required", "CI", "wait"),
    ), ())
    deps = replace(_deps(store, bus, workspace, adapter, {}), completion_evidence=lambda: evidence)

    result = asyncio.run(run_turn(deps))

    assert (result.status, result.reason) == (TurnStatus.PAUSED, "completion_blocked")
    feedback, = [item for item in store.read_turn_items(TURN) if item.kind == ItemKind.COMPLETION_FEEDBACK]
    assert "publication_required (open_pr)" in feedback.payload["text"]
    assert "ci_current_checks_required" not in feedback.payload["text"]


def test_stop_continuation_preserves_shared_step_budget_after_child_spends_last_step(
    store: Store, bus: Any, workspace: Path,
) -> None:
    store.ensure_thread(THREAD)
    create_turn(store, turn_id=TURN, thread_id=THREAD, binding={"budget": {"steps": 1}})
    budget = BudgetTracker(store=store, thread_id=THREAD, turn_id=TURN, root_limits=Limits(steps=1), unit_costs=None)

    async def spend_child_step(_spec: HookSpec, _request: Mapping[str, JsonValue]) -> HookOutcome:
        store.ensure_thread("child-thread")
        create_turn(store, turn_id="child", thread_id="child-thread", binding={"parent_turn_id": TURN})
        store.append_items(THREAD, TURN, [ItemEntry(ItemKind.CHILD_ALLOCATION, {
            "allocation_id": "child-allocation", "parent_turn_id": TURN,
            "child_thread_id": "child-thread", "child_root_turn_id": "child", "grant": {}, "requested": {},
            "workspace_mode": "read_only", "source": "model",
        })])
        child = BudgetTracker(
            store=store, thread_id="child-thread", turn_id="child", root_limits=Limits(), unit_costs=None,
        )
        request = ScriptedAdapter([_resp("")]).build_request([], [], ModelSettings())
        claim = child.start_model(request)
        assert claim is not None
        child.settle_model(
            claim,
            Usage(1, 1),
            [
                ItemEntry(
                    ItemKind.MODEL_RESPONSE,
                    {
                        "content": "",
                        "tool_calls": ({"type": "tool_call", "call_id": "read-child", "name": "read", "input": {}},),
                    },
                )
            ],
        )
        return HookOutcome("blocked", "continue")

    hooks = HookSetup((HookSpec("final-check", "1", "Stop", ("/bin/true",), str(workspace)),), spend_child_step)
    deps = _deps(store, bus, workspace, ScriptedAdapter([_resp("done")]), {})
    deps = replace(deps, dispatch=replace(deps.dispatch, hooks=hooks, budget=budget))
    result = asyncio.run(run_turn(deps))

    assert (result.status, result.reason, result.budget_dimension) == (TurnStatus.PAUSED, "budget_exhausted", "steps")
    assert not any(item.kind == ItemKind.COMPLETION_FEEDBACK for item in store.read_turn_items(TURN))


def test_loop_has_no_independent_round_cutoff(store: Store, bus: Any, workspace: Path) -> None:
    _turn(store)
    script = [_resp("", ((f"c{i}", "noop", {}),)) for i in range(55)]
    adapter = ScriptedAdapter([*script, _resp("delivered")])
    result = asyncio.run(run_turn(_deps(store, bus, workspace, adapter, {"noop": _toy_tool("noop")})))
    assert result.status is TurnStatus.COMPLETED and result.output == "delivered"
    assert sum(item.kind == ItemKind.TOOL_RESULT for item in store.read_turn_items(TURN)) == 55


def test_steering_enters_at_step_boundary(store: Store, bus: Any, workspace: Path) -> None:
    """第一轮工具执行期间 append steering → 第二轮 build_request 的 messages 含该文本。"""

    def inject() -> None:
        store.append_items(
            THREAD,
            TURN,
            [ItemEntry(kind=ItemKind.STEERING, payload={"text": "改用更短的总结"})],
        )

    _turn(store)
    adapter = ScriptedAdapter([_resp("", (("c1", "inject", {}),)), _resp("完成")])
    deps = _deps(store, bus, workspace, adapter, {"inject": _toy_tool("inject", on_run=inject)})

    result = asyncio.run(run_turn(deps))

    assert result.status is TurnStatus.COMPLETED
    assert adapter.last_request is not None  # 即第二次 build_request
    messages = adapter.last_request.messages
    assert messages[0].role == "system" and messages[0].content == deps.system_prompt
    assert any(m.role == "user" and m.content == "改用更短的总结" for m in messages)


def test_slow_subscriber_does_not_block_turn(store: Store, bus: Any, workspace: Path) -> None:
    """订阅者永不消费、队列灌满 → emit 走 QueueFull 丢弃路径,turn 照常 COMPLETED(硬规则 4 动态面)。"""
    _turn(store)
    adapter = ScriptedAdapter([_resp("完成")])
    deps = _deps(store, bus, workspace, adapter, {"noop": _toy_tool("noop")})

    async def scenario() -> Any:
        sub = bus.subscribe()
        while True:
            try:
                sub.queue.put_nowait(ModelResponseReceived(turn_id="filler", content_preview="x"))
            except asyncio.QueueFull:
                break
        return await run_turn(deps)

    result = asyncio.run(scenario())

    assert result.status is TurnStatus.COMPLETED
    assert bus.dropped_total >= 1


# ---------------------------------------------------------------------------
# PAUSED / resume_calls:审批重入路径(T14 会话层依赖的循环面)
# ---------------------------------------------------------------------------


def test_ask_pauses_with_pending_approvals(
    store: Store, bus: Any, workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(permission, "decide", lambda *a: Decision.ask("test"))
    _turn(store)
    args = {"path": "note.txt", "content": "x"}
    adapter = ScriptedAdapter([_resp("", (("c1", "write", args),)), _resp("不可达")])
    deps = _deps(store, bus, workspace, adapter, {"write": create_write_tool(workspace)})

    result = asyncio.run(run_turn(deps))

    assert result.status is TurnStatus.PAUSED  # transition 由管道完成,循环不重复
    assert result.reason == "approval_required"
    assert len(result.pending_approvals) == 1
    summary = result.pending_approvals[0]
    assert summary.call_id == "c1" and summary.tool_name == "write"
    assert summary.args_digest == args_digest(args)
    assert "write_workspace" in summary.effects
    assert not (workspace / "note.txt").exists()  # ask 不得执行
    turn = get_turn(store, TURN)
    assert turn is not None and turn.status == "paused"


def test_resume_calls_execute_then_complete(
    store: Store, bus: Any, workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """批准落笔 + RUNNING 后走 resume_calls:重放执行恰好一次,然后进模型循环收尾。"""
    monkeypatch.setattr(permission, "decide", lambda *a: Decision.ask("test"))
    _turn(store)
    args = {"path": "note.txt", "content": "hello resume"}
    adapter = ScriptedAdapter([_resp("", (("c1", "write", args),)), _resp("完成")])
    deps = _deps(store, bus, workspace, adapter, {"write": create_write_tool(workspace)})

    paused = asyncio.run(run_turn(deps))
    assert paused.status is TurnStatus.PAUSED

    # Task 14 语义:approval_decision item + 回合回 RUNNING,然后带 resume_calls 重入
    # Task 7 R5(b) 迁移:决策必须 stamp 批准时刻的 policy_revision(与 _deps 的
    # 默认策略一致),否则按 legacy 缺 revision fail-closed 作废 → re-ask。
    # Task 14 接口适配:决策携带声明窗口(声明 c1 的 model_response seq,与
    # Session._write_approval_decisions 从 request 携带窗口的真实落笔一致),
    # 否则缺维 fail-closed 作废 → re-ask。
    declaration_seq = next(i.seq for i in store.read_turn_items(TURN) if i.kind == ItemKind.MODEL_RESPONSE)
    store.append_items(
        THREAD,
        TURN,
        [
            ItemEntry(
                kind=ItemKind.APPROVAL_DECISION,
                payload={
                    "call_id": "c1",
                    "decision": "allow",
                    "source": "user",
                    "request_seq": next(
                        i.seq for i in store.read_turn_items(TURN) if i.kind == ItemKind.APPROVAL_REQUEST
                    ),
                    "input_hash": args_digest(args),
                    "destination": "session",
                    "policy_revision": PermissionPolicy().revision,
                    "declaration_seq": declaration_seq,
                },
            )
        ],
    )
    transition(store, bus, TURN, TurnStatus.RUNNING, reason="resumed")

    resumed = asyncio.run(run_turn(deps, resume_calls=[BoundCall("c1", "write", args, declaration_seq)]))

    assert resumed.status is TurnStatus.COMPLETED and resumed.output == "完成"
    assert resumed.pending_approvals == ()  # 已有 decision 的 call 不再计入待批
    assert (workspace / "note.txt").read_text() == "hello resume"
    kinds = [i.kind for i in store.read_turn_items(TURN)]
    assert kinds.count(ItemKind.TOOL_DISPATCH) == 1  # 重放只执行一次
    assert kinds.count(ItemKind.TOOL_RESULT) == 1
    assert kinds.count(ItemKind.APPROVAL_REQUEST) == 1
    assert kinds.count(ItemKind.MODEL_RESPONSE) == 2


def test_unknown_tool_calls_surface_in_result(store: Store, bus: Any, workspace: Path) -> None:
    """未知工具不炸循环:pipeline 已落 error result,循环把 call id 收进 unknown_calls 供上层展示。"""
    _turn(store)
    adapter = ScriptedAdapter([_resp("", (("c9", "nope", {}),)), _resp("已纠正")])
    deps = _deps(store, bus, workspace, adapter, {"noop": _toy_tool("noop")})

    result = asyncio.run(run_turn(deps))

    assert result.status is TurnStatus.COMPLETED
    assert result.unknown_calls == ("c9",)
    assert result.unknown_tool_calls == ("c9",)
    assert result.pending_resolutions == () and result.resume_actions == ()
    items = store.read_turn_items(TURN)
    assert [i.kind for i in items].count(ItemKind.TOOL_DISPATCH) == 0  # 未知工具不落 tool_call
    err = [i for i in items if i.kind == ItemKind.TOOL_RESULT][0]
    assert err.payload["error"]["code"] == "unknown_tool"


def test_loop_keeps_the_newest_identical_read_without_skipping_dispatch(store, bus, workspace):
    _turn(store)
    body = "long line with context\n" * 240
    (workspace / "example.py").write_text(body)
    adapter = ScriptedAdapter([
        _resp("", ((f"r{i}", "read", {"path": "example.py"}),)) for i in range(3)
    ] + [_resp("done")])
    deps = _deps(store, bus, workspace, adapter, {"read": create_read_tool(workspace)})
    assert asyncio.run(run_turn(deps)).status is TurnStatus.COMPLETED

    items = store.read_turn_items(TURN)
    receipts = [item for item in items if item.kind == ItemKind.TOOL_RESULT]
    assert len([item for item in items if item.kind == ItemKind.TOOL_DISPATCH]) == len(receipts) == 3
    assert all(item.payload["output"]["text"] == body for item in receipts)
    tools = [m for m in adapter.last_request.messages if m.role == "tool"]
    assert [m.result.call_id for m in tools] == ["r0", "r1", "r2"]
    assert tools[-1].result.output["text"] == body
    assert all(body not in m.content for m in tools[:-1])
    assert all(f"seq:{receipts[-1].seq}" in m.content for m in tools[:-1])
    answer = next(item for item in reversed(items) if item.kind == ItemKind.MODEL_RESPONSE)
    assert answer.payload["context"]["repeated_reads"] == {str(receipts[-1].seq): receipts[-2].seq}


@pytest.mark.parametrize("change", ["path", "bytes", "offset"])
def test_loop_preserves_distinct_observations_even_with_matching_text(store, bus, workspace, change):
    _turn(store)
    body = "abcd" * 1100
    for name in ("first", "second"):
        (workspace / name).write_text(body)

    def edit():
        if change == "bytes":
            (workspace / "first").write_text("new!" + body[4:])

    second = {"path": "second" if change == "path" else "first"}
    if change == "offset":
        second["offset"] = 0
    adapter = ScriptedAdapter([
        _resp("", (("a", "read", {"path": "first"}),)),
        _resp("", (("b", "intervene", {}),)),
        _resp("", (("c", "read", second),)),
        _resp("done"),
    ])
    deps = _deps(store, bus, workspace, adapter, {
        "read": create_read_tool(workspace), "intervene": _toy_tool("intervene", on_run=edit),
    })
    assert asyncio.run(run_turn(deps)).status is TurnStatus.COMPLETED
    tools = {
        message.result.call_id: message.result.output["text"]
        for message in adapter.last_request.messages
        if message.result and message.result.call_id in ("a", "c")
    }
    assert tools["a"] == body and tools["c"] == (workspace / second["path"]).read_text()


def test_repeated_partial_reads_keep_both_pages_and_do_not_claim_files_unchanged(store, bus, workspace):
    _turn(store)
    (workspace / "large").write_text("abcd" * 1500)
    args = {"path": "large", "max_bytes": 2048}
    adapter = ScriptedAdapter([_resp("", ((cid, "read", args),)) for cid in ("a", "b")] + [_resp("done")])
    deps = _deps(store, bus, workspace, adapter, {"read": create_read_tool(workspace)})
    assert asyncio.run(run_turn(deps)).status is TurnStatus.COMPLETED
    tools = [m.result.output for m in adapter.last_request.messages if m.role == "tool"]
    # A repeated partial observation must still carry both the cursor and the complete page.
    assert tools == [{"truncated": True, "size_bytes": 6000, "next_offset": 2048, "text": "abcd" * 512}] * 2


def test_loop_restores_prior_observation_after_checkpoint_and_reopen(store, bus, workspace):
    _turn(store)
    body = "def lookup(): return 123\n" * 100
    (workspace / "lib.py").write_text(body)
    read = create_read_tool(workspace)
    args = {"path": "lib.py"}
    adapter = ScriptedAdapter([_resp("", (("old", "read", args),))])
    deps = _deps(store, bus, workspace, adapter, {"read": read})
    assert asyncio.run(run_turn(deps)).status is TurnStatus.INTERRUPTED
    receipt = next(item for item in store.read_turn_items(TURN) if item.kind == ItemKind.TOOL_RESULT)
    store.append_items(THREAD, TURN, [
        ItemEntry(ItemKind.SUMMARY, {"text": "Previous work"}),
        ItemEntry(ItemKind.COMPACTION_BOUNDARY, {
            "algorithm_version": "v2", "source_through_seq": receipt.seq, "retained_seqs": (),
        }),
    ])
    transition(store, bus, TURN, TurnStatus.RUNNING, reason="resume_confirmed")
    adapter = ScriptedAdapter([_resp("", (("new", "read", args),)), _resp("done")])
    resumed = _deps(store, bus, workspace, adapter, {"read": read})
    assert asyncio.run(run_turn(resumed)).status is TurnStatus.COMPLETED
    tool, = [m for m in adapter.last_request.messages if m.role == "tool"]
    assert tool.result.output["text"] == body
    latest = next(i for i in reversed(store.read_turn_items(TURN)) if i.kind == ItemKind.MODEL_RESPONSE)
    assert list(latest.payload["context"]["repeated_reads"].values()) == [receipt.seq]
