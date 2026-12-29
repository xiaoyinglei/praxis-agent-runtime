"""Scripted units and durable budget admission facts."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Mapping
from dataclasses import replace
from pathlib import Path
from sqlite3 import Connection

import pytest
from httpx import ConnectError

from praxis.adapters.models.scripted import ScriptedAdapter, scripted_response_from_entry
from praxis.core.agents import SubagentManager
from praxis.core.budget import BudgetTracker, fold_turn_facts
from praxis.core.events import EventBus
from praxis.core.pipeline import ExecCtx, execute
from praxis.core.tool_discovery import tool_revision
from praxis.interfaces.sdk import HostJobs, bind_model, open_session
from praxis.protocol.agents import ROOT_WORKSPACE_KEY
from praxis.protocol.budget import Limits, allocation_payload, cancel_request_payload
from praxis.protocol.items import ItemKind
from praxis.protocol.json import JsonValue
from praxis.protocol.models import (
    CostMicros,
    ModelEvent,
    ModelResponse,
    ModelSettings,
    Usage,
    WireRequest,
    usage_payload,
)
from praxis.protocol.permission import PermissionContext, SandboxAvailability
from praxis.protocol.policy import NetworkPolicy, PermissionPolicy
from praxis.protocol.retry import ModelDispatchRefusedError
from praxis.protocol.sandbox import SandboxSpec, ToolExecContext
from praxis.protocol.session import SessionOptions
from praxis.protocol.tools import (
    BoundCall,
    CancellationMode,
    InterruptBehavior,
    ResolvedUse,
    ResultStatus,
    Tool,
    ToolDefinition,
    ToolEffect,
    ToolReturn,
)
from praxis.store.log import ItemEntry, Store
from praxis.store.turns import create_turn, get_turn
from tests.praxis.tool_facts import allow_permission


def test_scripted_entry_preserves_exact_token_usage() -> None:
    response = scripted_response_from_entry(
        0, {"content": "done", "usage": {"input_tokens": 7, "output_tokens": 3}},
    )
    assert response.usage == Usage(7, 3)
    assert scripted_response_from_entry(0, {"content": "historical"}).usage == Usage(0, 0)


@pytest.mark.parametrize("invalid", [-1, True, 3.5, "7"])
def test_scripted_entry_rejects_invalid_usage_numbers(invalid: object) -> None:
    with pytest.raises(ValueError, match="usage"):
        scripted_response_from_entry(
            0, {"content": "done", "usage": {"input_tokens": invalid, "output_tokens": 0}},
        )


def test_web_cancel_committed_during_sandbox_compile_prevents_dispatch(store: Store, workspace: Path) -> None:
    thread, turn = "web-budget", "web-turn"
    store.ensure_thread(thread)
    create_turn(store, turn_id=turn, thread_id=thread, binding={"budget": {"web_requests": 1}})
    effects = frozenset({ToolEffect.NETWORK, ToolEffect.EXECUTE_PROCESS})
    policy = PermissionPolicy(network=NetworkPolicy(decision="allow"))
    dispatched: list[str] = []

    async def run(_args: Mapping[str, JsonValue], _ctx: ToolExecContext) -> ToolReturn:
        dispatched.append("network side effect")
        return ToolReturn(output="")

    tool = Tool(
        definition=ToolDefinition(name="web_fetch", description="Web budget fixture.", input_schema={"type": "object"}),
        validate_input=lambda args: args, run=run, static_effects=effects,
        resolve_use=lambda _args: ResolvedUse(effects=effects, targets=()),
        idempotent=True, concurrency_safe=True, cancellation_mode=CancellationMode.COOPERATIVE,
        interrupt_behavior=InterruptBehavior.CANCEL, timeout_seconds=5, max_model_output_bytes=4000,
    )
    (declaration,) = store.append_items(
        thread,
        turn,
        [
            ItemEntry(
                ItemKind.MODEL_RESPONSE,
                {
                    "content": "",
                    "request": {
                        "through_seq": 0,
                        "tool_versions": {"web_fetch": tool_revision(tool)},
                        "instruction_versions": {},
                    },
                    "tool_calls": [{"type": "tool_call", "call_id": "fetch", "name": "web_fetch", "input": {}}],
                },
            )
        ],
    )
    second_connection = Store(store.db_path)
    try:
        def cancel_while_compiling(_policy: PermissionContext, _use: ResolvedUse, root: Path) -> SandboxSpec:
            second_connection.append_items(thread, turn, [ItemEntry(
                ItemKind.CANCEL_REQUEST, cancel_request_payload(source="user", parent_turn_id=None),
            )])
            return SandboxSpec(backend="seatbelt", argv_prefix=("/usr/bin/sandbox-exec",),
                               scratch_dir=str(root / "scratch"))

        ctx = ExecCtx(
            store=store, bus=EventBus(), workspace=workspace, tools={"web_fetch": tool},
            permissions=PermissionContext(workspace=str(workspace), policy=policy, mode="bypass",
                                          sandbox=SandboxAvailability(backend="seatbelt", available=True)),
            turn_id=turn, thread_id=thread,
            budget=BudgetTracker(store=store, thread_id=thread, turn_id=turn,
                                 root_limits=Limits(web_requests=1), unit_costs=None),
            compile_sandbox=cancel_while_compiling,
        )
        result = asyncio.run(
            execute(BoundCall(call_id="fetch", name="web_fetch", input={}, declaration_seq=declaration.seq), ctx)
        )
    finally:
        second_connection.close()
    assert dispatched == []
    assert result.status is ResultStatus.NOT_EXECUTED
    items = store.read_turn_items(turn)
    assert not any(item.kind == ItemKind.TOOL_DISPATCH for item in items)
    assert fold_turn_facts(items, unit_costs=None).web_requests == 0


def test_child_allocation_recalculates_after_competing_usage(
    workspace: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        adapter = ScriptedAdapter([
            scripted_response_from_entry(0, {"content": "parent complete"}),
            scripted_response_from_entry(1, {"content": "maintenance complete"}),
        ])
        parent = open_session(workspace, adapter, options=SessionOptions(budget=Limits(tokens=1000)), tools=())
        manager = SubagentManager(parent=parent, store=parent.store)
        writer = Store(parent.store.db_path)
        try:
            anchor = await parent.submit("Create a durable anchor.")
            factory = parent.child_session_factory
            assert factory is not None
            grants: list[int | None] = []

            def contended_factory(**kwargs):
                grants.append(kwargs["limits"].tokens)
                if len(grants) == 1:
                    writer.append_items(parent.thread_id, anchor.turn_id, [ItemEntry(
                        ItemKind.MODEL_RESPONSE, {
                            "content": "", "tool_calls": [], "usage": usage_payload(Usage(300, 0)),
                        },
                    )])
                return factory(**kwargs)

            monkeypatch.setattr(parent, "_child_session_factory", contended_factory)
            child = await manager.spawn(
                "Extract a fact.", source="memory", parent_turn_id=anchor.turn_id,
                maintenance_purpose="memory_extract",
            )
            turn = get_turn(parent.store, child.child_root_turn_id)
            assert turn is not None
            assert child.grant.tokens == 350
            assert turn.binding["budget"] == {"tokens": 350}
            assert grants == [500, 350]
            allocations = [
                item for item in parent.store.read_turn_items(anchor.turn_id)
                if item.kind == ItemKind.CHILD_ALLOCATION
            ]
            assert len(allocations) == 1
            assert allocations[0].payload["grant"] == {"tokens": 350}
        finally:
            writer.close()
            await manager.aclose()
            await parent.aclose()

    asyncio.run(run())


def test_reapplying_model_settlement_reuses_the_committed_result(store: Store) -> None:
    thread, turn = "settlement-thread", "settlement-turn"
    store.ensure_thread(thread)
    create_turn(store, turn_id=turn, thread_id=thread, binding={})
    tracker = BudgetTracker(
        store=store, thread_id=thread, turn_id=turn,
        root_limits=Limits(tokens=100), unit_costs=None,
    )
    response = scripted_response_from_entry(
        0, {"content": "received", "usage": {"input_tokens": 3, "output_tokens": 1}},
    )
    request = ScriptedAdapter([response]).build_request((), (), ModelSettings())
    claim_id = tracker.start_model(request)
    assert claim_id is not None
    entries = [ItemEntry(ItemKind.MODEL_RESPONSE, {
        "content": "received",
        "tool_calls": (),
        "usage": usage_payload(response.usage),
    })]
    first = tracker.settle_model(claim_id, response.usage, entries)
    assert tracker.settle_model(claim_id, response.usage, entries) == first
    items = store.read_turn_items(turn)
    assert sum(item.kind == ItemKind.MODEL_RESPONSE for item in items) == 1
    assert sum(item.kind == ItemKind.MODEL_BUDGET_SETTLED for item in items) == 1
    assert fold_turn_facts(items, unit_costs=None).tokens == 4


def test_uncapped_model_dispatch_does_not_read_turn_history(store: Store, workspace: Path) -> None:
    thread, turn = "uncapped-thread", "uncapped-turn"
    limits = Limits(web_requests=2, browser_requests=1)
    store.ensure_thread(thread)
    create_turn(store, turn_id=turn, thread_id=thread, binding={
        ROOT_WORKSPACE_KEY: str(workspace), "budget": {"web_requests": 2, "browser_requests": 1},
    })
    history = [ItemEntry(ItemKind.USER_MESSAGE, {"text": "large previous message" * 500}) for _ in range(32)]
    store.append_items(thread, turn, history)
    tracker = BudgetTracker(store=store, thread_id=thread, turn_id=turn, root_limits=limits, unit_costs=None)
    request = ScriptedAdapter([scripted_response_from_entry(0, {"content": "done"})]).build_request(
        (), (), ModelSettings(),
    )
    statements: list[str] = []
    authorizations: list[bool] = []

    def authorize(conn: Connection) -> None:
        authorizations.append(conn.in_transaction)

    store.transact(lambda conn: conn.set_trace_callback(statements.append))
    try:
        claim_id = tracker.start_model(request, authorize_dispatch=authorize)
    finally:
        store.transact(lambda conn: conn.set_trace_callback(None))
    assert claim_id is None
    assert authorizations == [True]
    assert not any(f"FROM items WHERE turn_id = '{turn}' ORDER BY seq" in sql for sql in statements)
    assert [item.kind for item in store.read_turn_items(turn)] == [ItemKind.USER_MESSAGE] * len(history)


def test_capped_admission_uses_persisted_budget_after_reopen(tmp_path: Path) -> None:
    db_path = tmp_path / "budget.sqlite"
    thread, turn = "capped-thread", "capped-turn"
    limits = Limits(tokens=2_000, cost_micros=2_000, steps=1)
    prices = CostMicros(input_per_1m=100_000, output_per_1m=100_000)

    def tracker(store: Store) -> BudgetTracker:
        return BudgetTracker(store=store, thread_id=thread, turn_id=turn, root_limits=limits, unit_costs=prices)

    writer = Store(db_path)
    try:
        create_turn(writer, turn_id=turn, thread_id=thread, binding={ROOT_WORKSPACE_KEY: str(tmp_path)})
        writer.append_items(thread, turn, [
            ItemEntry(ItemKind.MODEL_RESPONSE, {"usage": usage_payload(Usage(1, 1)), "tool_calls": []})
            for _ in range(256)
        ])
        assert tracker(writer).refresh().used.cost_micros == 256
    finally:
        writer.close()

    request = ScriptedAdapter([scripted_response_from_entry(0, {"content": "done"})]).build_request(
        (), (), ModelSettings(),
    )
    reader, other = Store(db_path), Store(db_path)
    try:
        other.append_items(thread, turn, [
            ItemEntry(ItemKind.USER_MESSAGE, {"text": "large unrelated history " * 500}),
            ItemEntry(ItemKind.MODEL_RESPONSE, {"usage": usage_payload(Usage(1, 1)), "tool_calls": []}),
        ])
        sqlite_steps: list[None] = []

        def record_step() -> int:
            sqlite_steps.append(None)
            return 0

        observed = tracker(reader)
        reader.transact(lambda conn: conn.set_progress_handler(record_step, 1))
        try:
            claim_id = observed.start_model(request)
        finally:
            reader.transact(lambda conn: conn.set_progress_handler(None, 0))
        assert claim_id is not None
        assert observed.node.used.cost_micros == 257
        assert len(sqlite_steps) < 1_500
        with pytest.raises(ModelDispatchRefusedError, match="budget_exhausted") as refusal:
            tracker(other).start_model(request)
        assert refusal.value.dimension == "steps"
        observed.fail_model(claim_id, not_sent=True)
        assert tracker(other).start_model(request) is not None
    finally:
        reader.close()
        other.close()


def test_budget_projection_matches_archive_after_each_lifecycle_change(tmp_path: Path) -> None:
    db_path = tmp_path / "archive.sqlite"
    thread, turn = "archive-thread", "archive-turn"
    rates = CostMicros(input_per_1m=124_000, output_per_1m=810_000, cache_read_per_1m=100_000)
    other_rates = CostMicros(input_per_1m=1_000_000, output_per_1m=200_000)
    entries = (
        ItemEntry(ItemKind.TURN_STATUS, {"to": "running"}),
        ItemEntry(
            ItemKind.MODEL_RESPONSE,
            {
                "claim_id": "late",
                "usage": usage_payload(Usage(3, 1, 2)),
                "tool_calls": [{"type": "tool_call", "call_id": "call_0", "name": "web_fetch", "input": {}}],
            },
        ),
        ItemEntry(
            ItemKind.TOOL_DISPATCH,
            {
                "permission": allow_permission(),
                "call_id": "call_0",
                "name": "web_fetch",
                "declaration_seq": 2,
                "web_dispatch_accounting": True,
                "budget_browser": True,
            },
        ),
        ItemEntry(
            ItemKind.TOOL_RESULT,
            {
                "call_id": "call_0",
                "name": "web_fetch",
                "declaration_seq": 2,
                "web_dispatch_accounting": True,
                "evidence": {"browser_render": False},
            },
        ),
        ItemEntry(
            ItemKind.TOOL_RESULT,
            {
                "call_id": "call_0",
                "name": "web_fetch",
                "declaration_seq": 2,
                "web_dispatch_accounting": True,
                "evidence": {"browser_render": True},
            },
        ),
        ItemEntry(
            ItemKind.MODEL_BUDGET_CLAIM,
            {
                "claim_id": "late",
                "epoch": 1,
                "tokens": 8,
                "cost_micros": 5,
                "steps": 1,
            },
        ),
        ItemEntry(
            ItemKind.MODEL_BUDGET_CLAIM,
            {
                "claim_id": "never-sent",
                "epoch": 1,
                "tokens": 10,
                "cost_micros": 7,
                "steps": 1,
            },
        ),
        ItemEntry(ItemKind.MODEL_BUDGET_DISPATCH, {"claim_id": "late"}),
        ItemEntry(ItemKind.TURN_STATUS, {"to": "interrupted"}),
        ItemEntry(
            ItemKind.MODEL_RESPONSE,
            {
                "claim_id": "late",
                "usage": usage_payload(Usage(1, 1)),
                "tool_calls": [],
            },
        ),
        ItemEntry(
            ItemKind.MODEL_BUDGET_SETTLED,
            {
                "claim_id": "late",
                "outcome": "settled",
                "tokens": 2,
                "cost_micros": 1,
            },
        ),
        ItemEntry(
            ItemKind.MODEL_RESPONSE,
            {
                "usage": usage_payload(Usage(1, 1)),
                "tool_calls": [{"type": "tool_call", "call_id": "call_0", "name": "web_fetch", "input": {}}],
            },
        ),
        ItemEntry(ItemKind.TOOL_DISPATCH, {"call_id": "call_0", "name": "web_fetch"}),
        ItemEntry(ItemKind.TOOL_RESULT, {"call_id": "call_0", "name": "web_fetch", "status": "denied"}),
        ItemEntry(ItemKind.COMPLETION_FEEDBACK, {"response_seq": 12}),
        ItemEntry(ItemKind.COMPLETION_FEEDBACK, {"response_seq": 12}),
        ItemEntry(ItemKind.BUDGET_EXTENSION, {"limits_delta": {"tokens": 50, "cost_micros": -1}}),
    )
    writer = Store(db_path)
    try:
        writer.append_items(thread, turn, entries[:5])
        initial = BudgetTracker(store=writer, thread_id=thread, turn_id=turn, root_limits=Limits(tokens=100),
                                unit_costs=rates)
        assert initial.refresh().used == fold_turn_facts(writer.read_turn_items(turn), unit_costs=rates)
    finally:
        writer.close()

    reader, writer = Store(db_path), Store(db_path)
    try:
        for entry in entries[5:]:
            writer.append_items(thread, turn, [entry])
            for prices in (rates, other_rates, None):
                tracker = BudgetTracker(store=reader, thread_id=thread, turn_id=turn,
                                        root_limits=Limits(tokens=100), unit_costs=prices)
                node = tracker.refresh()
                assert node.used == fold_turn_facts(writer.read_turn_items(turn), unit_costs=prices)
                assert node.limits == Limits(tokens=150 if entry is entries[-1] else 100)
    finally:
        reader.close()
        writer.close()


@pytest.mark.parametrize("next_operation", ["first_web_call", "first_child_grant"])
def test_first_admission_after_uncapped_model_history_is_bounded(
    store: Store, workspace: Path, next_operation: str,
) -> None:
    thread, turn = "uncapped", "long-running"
    limits = Limits(web_requests=10, browser_requests=2)
    prices = CostMicros(input_per_1m=100_000, output_per_1m=100_000)
    create_turn(store, turn_id=turn, thread_id=thread, binding={
        ROOT_WORKSPACE_KEY: str(workspace), "budget": {"web_requests": 10, "browser_requests": 2},
    })
    adapter = ScriptedAdapter([scripted_response_from_entry(0, {"content": "done"})])
    request = adapter.build_request((), (), ModelSettings())
    tracker = BudgetTracker(store=store, thread_id=thread, turn_id=turn, root_limits=limits, unit_costs=prices)
    usage = Usage(1, 1)
    for _ in range(128):
        claim = tracker.start_model(request)
        assert claim is None
        response = tracker.settle_model(
            claim,
            usage,
            [
                ItemEntry(
                    ItemKind.MODEL_RESPONSE,
                    {
                        "usage": usage_payload(usage),
                        "tool_calls": [
                            {"type": "tool_call", "call_id": "call_0", "name": "read", "input": {"path": "file.txt"}}
                        ],
                    },
                )
            ],
        )[0]
        store.append_items(
            thread,
            turn,
            [
                ItemEntry(
                    ItemKind.TOOL_DISPATCH, {"permission": allow_permission(), "call_id": "call_0", "name": "read", "declaration_seq": response.seq}
                ),
                ItemEntry(ItemKind.TOOL_RESULT, {"call_id": "call_0", "name": "read", "declaration_seq": response.seq}),
            ],
        )

    sqlite_steps = 0

    def record_step() -> int:
        nonlocal sqlite_steps
        sqlite_steps += 1
        return 0

    store.transact(lambda conn: conn.set_progress_handler(record_step, 1))
    try:
        if next_operation == "first_web_call":
            admission = tracker.commit_web_dispatch(
                ItemEntry(ItemKind.TOOL_DISPATCH, {"call_id": "web_0", "name": "web_fetch"}),
                browser=False,
                permitted=lambda _items: True,
            )
            assert admission.allowed
            used = tracker.node.used
        else:
            grant, observed = tracker.child_grant(Limits(web_requests=4), lambda _conn, _state: None)
            assert grant.web_requests == 4
            used = observed.path[0].used
    finally:
        store.transact(lambda conn: conn.set_progress_handler(None, 0))
    assert (used.tokens, used.cost_micros, used.steps) == (256, 128, 128)
    assert sqlite_steps < 1_800


def test_uncapped_model_dispatch_checks_cancellation_in_authorization_transaction(
    store: Store, workspace: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    thread, turn = "uncapped-thread", "uncapped-turn"
    store.ensure_thread(thread)
    create_turn(store, turn_id=turn, thread_id=thread, binding={ROOT_WORKSPACE_KEY: str(workspace)})
    tracker = BudgetTracker(store=store, thread_id=thread, turn_id=turn, root_limits=Limits(), unit_costs=None)
    request = ScriptedAdapter([scripted_response_from_entry(0, {"content": "done"})]).build_request(
        (), (), ModelSettings(),
    )
    authorize: list[str] = []
    writer = Store(store.db_path)
    transact = store.transact

    def cancel_before_admission(write):
        writer.append_items(thread, turn, [ItemEntry(
            ItemKind.CANCEL_REQUEST, cancel_request_payload(source="user", parent_turn_id=None),
        )])
        return transact(write)

    try:
        with monkeypatch.context() as patch:
            patch.setattr(store, "transact", cancel_before_admission)
            with pytest.raises(ModelDispatchRefusedError, match="cancel_requested"):
                tracker.start_model(request, authorize_dispatch=lambda _conn: authorize.append(turn))
    finally:
        writer.close()
    assert not authorize
    assert [item.kind for item in store.read_turn_items(turn)] == [ItemKind.CANCEL_REQUEST]


@pytest.mark.parametrize("legacy_child", [False, True])
def test_local_ancestor_model_limit_applies_to_uncapped_child(
    store: Store, workspace: Path, legacy_child: bool,
) -> None:
    root_thread, root_turn = "root-thread", "root-turn"
    child_thread, child_turn = "child-thread", "child-turn"
    store.ensure_thread(root_thread)
    store.ensure_thread(child_thread)
    create_turn(store, turn_id=root_turn, thread_id=root_thread, binding={
        ROOT_WORKSPACE_KEY: str(workspace), "budget": {"steps": 0},
    })
    child_binding: dict[str, JsonValue] = {ROOT_WORKSPACE_KEY: str(workspace)}
    if not legacy_child:
        child_binding.update(parent_turn_id=root_turn, root_turn_id=child_turn)
    create_turn(store, turn_id=child_turn, thread_id=child_thread, binding=child_binding)
    store.append_items(root_thread, root_turn, [ItemEntry(ItemKind.CHILD_ALLOCATION, allocation_payload(
        allocation_id="child-allocation", parent_turn_id=root_turn, child_thread_id=child_thread,
        child_root_turn_id=child_turn, workspace_mode="read_only", workspace=str(workspace),
        grant=Limits(), requested=None, source="model",
    ))])
    tracker = BudgetTracker(
        store=store, thread_id=child_thread, turn_id=child_turn, root_limits=Limits(), unit_costs=None,
    )
    request = ScriptedAdapter([scripted_response_from_entry(0, {"content": "done"})]).build_request(
        (), (), ModelSettings(),
    )
    with pytest.raises(ModelDispatchRefusedError, match="budget_exhausted") as refused:
        tracker.start_model(request)
    assert refused.value.dimension == "steps"


@pytest.mark.parametrize("background", [False, True])
def test_contention_pause_can_resume_with_the_same_allowance(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, background: bool,
) -> None:
    async def run() -> None:
        response = scripted_response_from_entry(0, {"content": "completed once"})
        session = open_session(
            workspace, ScriptedAdapter([response]), options=SessionOptions(budget=Limits(tokens=100)), tools=()
        )
        writer = Store(session.store.db_path)
        read_snapshot = BudgetTracker.refresh
        try:
            def refresh_and_race(tracker: BudgetTracker):
                node = read_snapshot(tracker)
                writer.append_items(session.thread_id, node.turn_id, [
                    ItemEntry(ItemKind.USER_MESSAGE, {"text": "Concurrent append"}),
                ])
                return node

            with monkeypatch.context() as patch:
                patch.setattr(BudgetTracker, "refresh", refresh_and_race)
                paused = await session.submit("Resume me after contention.")
            assert paused.status.value == "paused" and paused.reason == "budget_contention"
            assert not any(
                item.kind == ItemKind.MODEL_BUDGET_DISPATCH
                for item in session.store.read_turn_items(paused.turn_id)
            )
            if background:
                host = HostJobs(session)
                epoch = session.status_seq(paused.turn_id)
                assert epoch is not None
                job = host.enqueue_resume("resume-after-contention", paused.turn_id, status_seq=epoch)
                assert (await host.run(job.job_id)).state == "finished"
                completed = session.result(paused.turn_id)
            else:
                completed = await session.resume(paused.turn_id)
            assert completed.turn_id == paused.turn_id
            assert completed.status.value == "completed" and completed.output == "completed once"
        finally:
            writer.close()
            await session.aclose()

    asyncio.run(run())


def test_compaction_releases_capacity_after_confirmed_connection_failure(workspace: Path) -> None:
    class UnavailableSummary(ScriptedAdapter):
        async def complete(self, req: WireRequest) -> ModelResponse:
            raise ConnectError("connection refused before writing request")

    async def run() -> None:
        response = scripted_response_from_entry(
            0, {"content": "ordinary response", "usage": {"output_tokens": 10}},
        )
        prices = CostMicros(output_per_1m=1_000_000)
        model = replace(
            bind_model(UnavailableSummary([response]), unit_costs=prices),
            compact_limit_tokens=1, measure_tokens=lambda _req: 1000,
        )
        session = open_session(workspace, model, options=SessionOptions(budget=Limits(cost_micros=10)), tools=())
        try:
            session.store.append_items(session.thread_id, None, [
                ItemEntry(ItemKind.USER_MESSAGE, {"text": f"historical input {index}"})
                for index in range(10)
            ])
            result = await session.submit("Continue with the current request.")
            assert result.status.value == "completed" and result.output == "ordinary response"
            items = session.store.read_turn_items(result.turn_id)
            assert [item.payload["outcome"] for item in items if item.kind == ItemKind.MODEL_BUDGET_SETTLED] == [
                "not_sent", "settled",
            ]
            assert fold_turn_facts(items, unit_costs=prices).cost_micros == 10
        finally:
            await session.aclose()

    asyncio.run(run())


@pytest.mark.parametrize("same_window", [True, False])
def test_web_budget_counts_actual_dispatches_with_reused_provider_ids(
    workspace: Path, same_window: bool,
) -> None:
    dispatched: list[JsonValue] = []

    async def run(args: Mapping[str, JsonValue], _ctx: ToolExecContext) -> ToolReturn:
        dispatched.append(args["ordinal"])
        return ToolReturn(output="")

    tool = Tool(
        definition=ToolDefinition(
            name="web_fetch", description="Count actual dispatch.", input_schema={"type": "object"},
        ),
        validate_input=lambda args: args, run=run, static_effects=frozenset(),
        resolve_use=lambda _args: ResolvedUse(effects=frozenset(), targets=()),
        idempotent=True, concurrency_safe=True, cancellation_mode=CancellationMode.COOPERATIVE,
        interrupt_behavior=InterruptBehavior.CANCEL, timeout_seconds=5, max_model_output_bytes=4000,
    )
    declarations = [
        {"type": "tool_call", "call_id": "fetch", "name": "web_fetch", "input": {"ordinal": ordinal}}
        for ordinal in range(3)
    ]
    windows = [declarations] if same_window else [[call] for call in declarations]
    responses = [
        scripted_response_from_entry(index, {
            "content": "", "tool_calls": calls, "usage": {"input_tokens": 2, "output_tokens": 3},
        })
        for index, calls in enumerate(windows)
    ]
    responses.append(scripted_response_from_entry(3, {"content": "done"}))
    session = open_session(
        workspace,
        ScriptedAdapter(responses),
        tools=(tool,),
        options=SessionOptions(budget=Limits(tokens=100, web_requests=2)),
    )
    try:
        result = asyncio.run(session.submit("Fetch at most two times."))
        items = session.store.read_turn_items(result.turn_id)
        facts = fold_turn_facts(items, unit_costs=None)
        dispatch_items = [item for item in items if item.kind == ItemKind.TOOL_DISPATCH]
        if same_window:
            assert dispatched == []
            assert not dispatch_items and facts.web_requests == 0
            assert result.status.value == "failed" and result.reason == "duplicate_tool_call_id"
            (response,) = [item for item in items if item.kind == ItemKind.MODEL_RESPONSE]
            assert response.payload["tool_calls"] == ()
            rejected = response.payload["rejected_tool_calls"]
            assert isinstance(rejected, tuple) and len(rejected) == 3
            (settlement,) = [item for item in items if item.kind == ItemKind.MODEL_BUDGET_SETTLED]
            assert settlement.payload["outcome"] == "settled" and facts.tokens == 5
        else:
            assert dispatched == [0, 1]
            assert len(dispatch_items) == facts.web_requests == 2
            errors = [item.payload.get("error", {}).get("code") for item in items if item.kind == ItemKind.TOOL_RESULT]
            assert errors == [None, None, "web_request_budget_exceeded"]
            assert result.status.value == "completed" and result.output == "done"
    finally:
        session.close()


def test_shared_script_rejects_a_stale_frame_before_consuming_the_next_one(workspace: Path) -> None:
    async def run() -> None:
        ready = asyncio.Event()
        entrants = 0

        class ContendedScript(ScriptedAdapter):
            async def stream(self, req: WireRequest) -> AsyncIterator[ModelEvent]:
                nonlocal entrants
                entrants += 1
                if entrants == 2:
                    ready.set()
                await ready.wait()
                async for event in super().stream(req):
                    yield event

        adapter = ContendedScript([
            scripted_response_from_entry(0, {"content": "small", "usage": {"output_tokens": 1}}),
            scripted_response_from_entry(1, {"content": "expensive", "usage": {"output_tokens": 1000}}),
        ])
        first = open_session(
            workspace, adapter, thread_id="one", options=SessionOptions(budget=Limits(tokens=100)), tools=()
        )
        second = open_session(
            workspace, adapter, thread_id="two", options=SessionOptions(budget=Limits(tokens=100)), tools=()
        )
        try:
            turns = await asyncio.wait_for(asyncio.gather(first.submit("Go."), second.submit("Go.")), timeout=5)
            assert sorted(turn.status.value for turn in turns) == ["completed", "interrupted"]
            spent = []
            for session, turn in zip((first, second), turns, strict=True):
                items = session.store.read_turn_items(turn.turn_id)
                spent.append(fold_turn_facts(items, unit_costs=None).tokens)
                if turn.status.value == "failed":
                    (settlement,) = [item for item in items if item.kind == ItemKind.MODEL_BUDGET_SETTLED]
                    assert settlement.payload["outcome"] == "not_sent"
            assert sorted(spent) == [0, 1]
            third = open_session(
                workspace, adapter, thread_id="three", options=SessionOptions(budget=Limits(tokens=2000)), tools=()
            )
            try:
                result = await third.submit("Use the remaining response.")
                assert result.status.value == "completed" and result.output == "expensive"
            finally:
                await third.aclose()
        finally:
            await first.aclose()
            await second.aclose()

    asyncio.run(run())
