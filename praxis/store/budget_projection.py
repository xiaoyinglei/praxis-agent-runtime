"""Advance the durable per-turn budget projection from new accounting facts.

The cursor and all derived state commit together. A reopened writer can resume
from that cursor, and an old database starts from zero using the same reducer.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from sqlite3 import Connection
from typing import Any

from praxis.protocol.budget import Limits
from praxis.protocol.budget_facts import (
    CLAIM_ID,
    WEB_BROWSER_CLAIM,
    WEB_DISPATCH_ACCOUNTING,
    WEB_TOOL_NAMES,
    AllocationSpec,
    UsageFacts,
    billable_web_result,
    browser_render,
    estimate_cost,
    extension_delta,
    nonneg_int,
    parse_allocation,
    usage_component,
)
from praxis.protocol.items import Item, ItemKind
from praxis.protocol.models import CostMicros, Usage, declared_tool_calls
from praxis.store.budget import BudgetProjectionRows


@dataclass(slots=True)
class _Counters:
    epoch: int = 0
    status: str | None = None
    usage: UsageFacts = field(default_factory=UsageFacts)
    undelivered: UsageFacts = field(default_factory=UsageFacts)
    dispatched_steps: int = 0
    extension: dict[str, int] = field(default_factory=dict)
    usage_costs: dict[str, int] = field(default_factory=dict)

    def add_unclaimed_usage(self, component: tuple[int, int, int], sign: int) -> None:
        model_usage = Usage(*component)
        self.usage += UsageFacts(tokens=sign * model_usage.total_tokens)
        for key in self.usage_costs:
            rates = CostMicros(*(int(value) for value in key.split(",")))
            self.usage_costs[key] += sign * estimate_cost(model_usage, rates)

    def roll_epoch(self, item: Item) -> None:
        # Only an unstarted claim from this epoch can expire. A billable
        # dispatch keeps its token/cost hold even after an interruption.
        self.usage -= self.undelivered + UsageFacts(steps=self.dispatched_steps)
        self.undelivered = UsageFacts()
        self.dispatched_steps = 0
        self.epoch = item.seq
        status = item.payload.get("to")
        self.status = status if isinstance(status, str) else None


@dataclass(frozen=True, slots=True)
class CurrentBudget:
    usage: UsageFacts
    extension: Mapping[str, int]
    epoch: int
    status: str | None
    allocations: tuple[AllocationSpec, ...]


def _claim_charge(claim: dict[str, Any], epoch: int) -> tuple[UsageFacts, UsageFacts, int]:
    if not claim or claim.get("outcome") == "not_sent":
        return UsageFacts(), UsageFacts(), 0
    same_epoch = claim["epoch"] == epoch
    started = claim.get("started", False)
    if not same_epoch and not started:
        return UsageFacts(), UsageFacts(), 0
    step = claim["steps"] if "outcome" not in claim and same_epoch else 0
    charge = UsageFacts(tokens=claim["tokens"], cost_micros=claim["cost_micros"], steps=step)
    return charge, UsageFacts() if started else charge, step if started else 0


def _model_fact(rows: BudgetProjectionRows, state: _Counters, item: Item) -> None:
    payload = item.payload
    claim_id = payload.get(CLAIM_ID)
    claim = rows.entry("model_claim", claim_id) if isinstance(claim_id, str) else {}
    if item.kind in (ItemKind.MODEL_RESPONSE, ItemKind.SUMMARY):
        component = usage_component(payload)
        if not claim and component is not None and any(component):
            rows.add_usage(item.seq, claim_id if isinstance(claim_id, str) else None, component)
            state.add_unclaimed_usage(component, 1)
        raw_calls = payload.get("tool_calls")
        if item.kind == ItemKind.MODEL_RESPONSE and isinstance(raw_calls, (list, tuple)) and raw_calls:
            state.usage += UsageFacts(steps=1)
        return
    if not isinstance(claim_id, str):
        return

    before, before_undelivered, before_steps = _claim_charge(claim, state.epoch)
    if item.kind == ItemKind.MODEL_BUDGET_CLAIM:
        if claim:
            return
        for component in rows.remove_claim_usage(claim_id):
            state.add_unclaimed_usage(component, -1)
        claim = {"epoch": payload.get("epoch"), **{
            key: nonneg_int(payload.get(key)) for key in ("tokens", "cost_micros", "steps")
        }}
    elif item.kind == ItemKind.MODEL_BUDGET_DISPATCH and claim:
        claim["started"] = True
    elif item.kind == ItemKind.MODEL_BUDGET_SETTLED and claim and "outcome" not in claim:
        outcome = payload.get("outcome")
        if not claim.get("started") and outcome != "not_sent":
            return
        claim["outcome"] = outcome
        if outcome == "settled":
            claim["tokens"] = nonneg_int(payload.get("tokens"))
            claim["cost_micros"] = nonneg_int(payload.get("cost_micros"))
    else:
        return
    after, after_undelivered, after_steps = _claim_charge(claim, state.epoch)
    state.usage += after - before
    state.undelivered += after_undelivered - before_undelivered
    state.dispatched_steps += after_steps - before_steps
    rows.put_entry("model_claim", claim_id, claim)


def _web_window_charge(window: dict[str, Any]) -> UsageFacts:
    result_seq = window.get("result_seq", 0)
    rendered = window.get("rendered")
    dispatch_seq = window.get("dispatch_seq", 0)
    if dispatch_seq:
        # The dispatch was already charged. The latest result can only adjust
        # its browser component, and only if published after the dispatch.
        browser_delta = (
            int(rendered) - int(window["browser"]) if result_seq > dispatch_seq and rendered is not None else 0
        )
        return UsageFacts(browser_requests=browser_delta)
    if result_seq:
        billable = window["billable"]
        return UsageFacts(web_requests=int(billable), browser_requests=int(billable and rendered is True))
    return UsageFacts(web_requests=int(window.get("web", False) and window.get("started", False)))


def _change_web_window(
    rows: BudgetProjectionRows, state: _Counters, call_id: str, seq: int, **updates: Any,
) -> None:
    window = rows.entry("web_window", call_id, seq)
    before = _web_window_charge(window)
    window.update(updates)
    state.usage += _web_window_charge(window) - before
    rows.put_entry("web_window", call_id, window, seq)


def _legacy_call_charge(call: dict[str, Any]) -> int:
    return int(call.get("legacy", False) and not call.get("model_declared") and not call.get("orphan_result"))


def _change_web_call(
    rows: BudgetProjectionRows, state: _Counters, call_id: str, call: dict[str, Any], **updates: Any,
) -> None:
    before = _legacy_call_charge(call)
    call.update(updates)
    state.usage += UsageFacts(web_requests=_legacy_call_charge(call) - before)
    rows.put_entry("web_call", call_id, call)


def _declarations(rows: BudgetProjectionRows, state: _Counters, item: Item) -> None:
    raw_calls = item.payload.get("tool_calls")
    if item.kind == ItemKind.MODEL_RESPONSE and isinstance(raw_calls, (list, tuple)):
        # Legacy unmatched calls are suppressed by the raw model declaration,
        # including malformed declarations that cannot open a window.
        for raw in raw_calls:
            call_id = raw.get("call_id") if isinstance(raw, Mapping) else None
            if isinstance(call_id, str):
                call = rows.entry("web_call", call_id)
                _change_web_call(rows, state, call_id, call, model_declared=True)
    seen: set[str] = set()
    for declaration in declared_tool_calls(item) or ():
        call_id = declaration.call_id
        if call_id in seen:
            continue
        seen.add(call_id)
        call = rows.entry("web_call", call_id)
        _change_web_call(rows, state, call_id, call, latest_declaration=item.seq)
        _change_web_window(rows, state, call_id, item.seq, declared=True, web=declaration.name in WEB_TOOL_NAMES)


def _web_fact(rows: BudgetProjectionRows, state: _Counters, item: Item) -> None:
    payload = item.payload
    call_id = payload.get("call_id")
    name = payload.get("tool_name")
    web = isinstance(name, str) and name in WEB_TOOL_NAMES
    accounted = payload.get(WEB_DISPATCH_ACCOUNTING) is True
    billable = not accounted and billable_web_result(item)
    browser_claim = payload.get(WEB_BROWSER_CLAIM) is True
    if not isinstance(call_id, str):
        if item.kind == ItemKind.TOOL_CALL and web:
            state.usage += UsageFacts(web_requests=1, browser_requests=int(accounted and browser_claim))
        elif item.kind == ItemKind.TOOL_RESULT and billable:
            state.usage += UsageFacts(web_requests=1, browser_requests=int(browser_render(item) is True))
        return

    call = rows.entry("web_call", call_id)
    explicit = payload.get("window_seq")
    window_seq = call.get("latest_declaration", 0) if explicit is None else 0
    if (
        type(explicit) is int and 0 < explicit < item.seq
        and rows.entry("web_window", call_id, explicit).get("declared")
    ):
        window_seq = explicit
    if item.kind == ItemKind.TOOL_RESULT:
        if not window_seq:
            _change_web_call(rows, state, call_id, call, orphan_result=True)
        _change_web_window(rows, state, call_id, window_seq, result_seq=item.seq,
                           billable=billable, rendered=browser_render(item))
        return

    if window_seq:
        _change_web_window(rows, state, call_id, window_seq, started=True)
    if web and accounted:
        state.usage += UsageFacts(web_requests=1, browser_requests=int(browser_claim))
        if explicit is None or type(explicit) is int and 0 < explicit < (1 << 63):
            _change_web_window(rows, state, call_id, explicit or 0, dispatch_seq=item.seq, browser=browser_claim)
    elif web:
        _change_web_call(rows, state, call_id, call, legacy=True)


_MODEL_FACTS = frozenset({
    ItemKind.MODEL_RESPONSE, ItemKind.SUMMARY, ItemKind.MODEL_BUDGET_CLAIM,
    ItemKind.MODEL_BUDGET_DISPATCH, ItemKind.MODEL_BUDGET_SETTLED,
})


def _project(rows: BudgetProjectionRows, state: _Counters, item: Item) -> None:
    kind = item.kind
    if kind in _MODEL_FACTS:
        _model_fact(rows, state, item)
    if kind in (ItemKind.MODEL_RESPONSE, ItemKind.OPERATOR_REQUEST):
        _declarations(rows, state, item)
    elif kind in (ItemKind.TOOL_CALL, ItemKind.TOOL_RESULT):
        _web_fact(rows, state, item)
    elif kind == ItemKind.TURN_STATUS:
        state.roll_epoch(item)
    elif kind == ItemKind.COMPLETION_FEEDBACK:
        response_seq = item.payload.get("response_seq")
        if type(response_seq) is int and not rows.entry("completion", str(response_seq)):
            rows.put_entry("completion", str(response_seq), {"counted": True})
            state.usage += UsageFacts(steps=1)
    elif kind == ItemKind.BUDGET_EXTENSION:
        for dimension, amount in extension_delta(item).items():
            state.extension[dimension] = state.extension.get(dimension, 0) + amount
    elif kind == ItemKind.CHILD_ALLOCATION and (allocation := parse_allocation(item)) is not None:
        rows.put_entry("allocation", allocation.allocation_id, asdict(allocation))


def _advance(
    rows: BudgetProjectionRows, unit_costs: CostMicros | None, *, new_facts: Sequence[Item] = (),
) -> tuple[_Counters, str | None]:
    previous_seq, raw = rows.read()
    for field_name in ("usage", "undelivered"):
        if field_name in raw:
            raw[field_name] = UsageFacts(**raw[field_name])
    state = _Counters(**raw)
    seq = previous_seq
    unit_key = None
    registered_price = False
    if unit_costs is not None and not unit_costs.is_zero:
        unit_key = f"{unit_costs.input_per_1m},{unit_costs.output_per_1m},{unit_costs.cache_read_per_1m}"
        if unit_key not in state.usage_costs:
            # The legacy fold applied the selected tariff to each unclaimed
            # usage record, rounding up per response. Keep that exact result
            # and initialize a new tariff only when first requested.
            state.usage_costs[unit_key] = sum(
                estimate_cost(Usage(*component), unit_costs) for component in rows.unclaimed_usage()
            )
            registered_price = True
    # When called by the event writer, the new facts are already in hand.
    # The bounded range covers only an old database or previously unseen writes.
    before = new_facts[0].seq if new_facts else None
    for item in rows.changes_since(previous_seq, before=before):
        _project(rows, state, item)
        seq = item.seq
    for item in new_facts:
        _project(rows, state, item)
        seq = item.seq
    if seq != previous_seq or registered_price:
        rows.write(seq, asdict(state))
    return state, unit_key


def advance_budget_tx(conn: Connection, thread_id: str, turn_id: str, facts: Sequence[Item]) -> None:
    """Keep active Turn counters current when the corresponding facts commit."""
    _advance(BudgetProjectionRows(conn, thread_id, turn_id), None, new_facts=facts)


def register_budget_tariff_tx(conn: Connection, thread_id: str, turn_id: str, unit_costs: CostMicros) -> None:
    """Apply a configured tariff before an unreserved receipt starts accruing usage."""
    _advance(BudgetProjectionRows(conn, thread_id, turn_id), unit_costs)


def current_budget_tx(
    conn: Connection, thread_id: str, turn_id: str, unit_costs: CostMicros | None,
) -> CurrentBudget:
    rows = BudgetProjectionRows(conn, thread_id, turn_id)
    state, unit_key = _advance(rows, unit_costs)
    allocations = tuple(
        AllocationSpec(**{**entry, "grant": Limits(**entry["grant"])}) for entry in rows.entries("allocation")
    )
    cost = state.usage_costs[unit_key] if unit_key is not None else 0
    return CurrentBudget(state.usage + UsageFacts(cost_micros=cost), state.extension,
                         state.epoch, state.status, allocations)
