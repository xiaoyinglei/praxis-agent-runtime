"""A result closes precisely one declared call and, when dispatched, its exact attempt."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from praxis.core.context import build_context, to_messages
from praxis.core.recovery import PendingCall, classify_pending
from praxis.interfaces.sdk import Item, ItemKind, ScriptedAdapter, ToolCall
from praxis.protocol.call_history import call_history
from praxis.protocol.models import ModelMessage
from praxis.protocol.tools import (
    CancellationMode,
    InterruptBehavior,
    ResolvedUse,
    Tool,
    ToolDefinition,
    ToolEffect,
    ToolReturn,
)
from praxis.store.log import ItemEntry
from tests.praxis.test_session_resume import _dead_turn, _model_response_entry, _resp, _tool_call_entry
from tests.praxis.test_session_resume import open_ws as open_ws
from tests.praxis.tool_facts import dispatched, fact, model, settled, window

_TURN = "turn-1"


def mk(seq: int, kind: str, payload: Mapping[str, Any], turn_id: str | None = _TURN) -> Item:
    return fact(seq, kind, payload, turn_id)


def results(items):
    return [m.result for m in to_messages(items) if m.role == "tool"]


@pytest.mark.parametrize("turns", [("one", "one"), ("one", "two")])
@pytest.mark.parametrize("gap", [None, 0, 1])
def test_reused_id_keeps_each_turn_and_declaration_separate(turns, gap):
    batches = [
        window("read", value, call_id="call_0", start=1 + i * 3, turn=turns[i]) for i, value in enumerate(("A", "B"))
    ]
    if gap is not None:
        batches[gap].pop()
    items = batches[0] + batches[1]
    expected = [value for i, value in enumerate(("A", "B")) if i != gap]
    assert [r.output for r in results(build_context(items))] == expected
    assert [r.output for r in results(items[::-1])] == expected
    assert len(call_history(items).results) == len(expected)


@pytest.mark.parametrize("damage", ["duplicate", "wrong_type", "missing_name", "array", "missing_input"])
def test_malformed_declaration_does_not_admit_a_partial_batch(damage):
    declaration, sent, result = window("read", "OK")
    block = dict(declaration.payload["tool_calls"][0])
    if damage == "wrong_type":
        block["type"] = "tool_result"
    if damage == "missing_name":
        del block["name"]
    if damage == "array":
        block["input"] = []
    if damage == "missing_input":
        del block["input"]
    if damage != "duplicate":
        block["call_id"] = "other"
    invalid = replace(
        declaration, payload={**declaration.payload, "tool_calls": (*declaration.payload["tool_calls"], block)}
    )
    assert not to_messages([invalid, sent, result])
    assert call_history([invalid, sent, result]).issues


@pytest.mark.parametrize(
    "change",
    [
        {"declaration_seq": None},
        {"declaration_seq": 0},
        {"declaration_seq": True},
        {"declaration_seq": 8},
        {"dispatch_id": None},
        {"dispatch_id": "wrong"},
        {"status": "unknown"},
        {"name": "other"},
        {"call_id": "other"},
        {"resolves_seq": 1},
        {"status": "denied"},
        {"status": "not_executed"},
        {"error": {"code": "unexpected", "message": "contradiction"}},
    ],
)
def test_invalid_or_mismatched_receipt_cannot_close_or_leak(change):
    declaration, sent, result = window("read", "SECRET")
    invalid = replace(result, payload={**result.payload, **change})
    assert results([declaration, sent, invalid]) == []
    assert results([invalid]) == []
    assert call_history([declaration, sent, invalid]).issues
    valid = replace(result, seq=4)
    assert [r.output for r in results([declaration, sent, invalid, valid])] == ["SECRET"]


def test_malformed_and_dangling_receipts_are_skipped_without_synthesis():
    declaration, sent, result = window("read", "not public")
    missing = replace(result, payload={k: v for k, v in result.payload.items() if k != "output"})
    for invalid in (missing, replace(result, turn_id="different")):
        assert [m.role for m in to_messages([declaration, sent, invalid])] == ["assistant"]
    assert to_messages([sent, missing, result]) == []


@pytest.mark.parametrize("status", ["error", "denied", "not_executed"])
def test_pre_dispatch_error_has_no_fabricated_attempt(status):
    call = ToolCall("c", "read", {})
    declared = model(1, call)
    error = settled(3, declared, call, status=status)
    steering = fact(2, ItemKind.STEERING, {"text": "later"})
    messages = to_messages([declared, steering, error])
    assert [m.role for m in messages] == ["assistant", "tool", "user"]
    assert messages[1].result.error.code == status and not messages[1].result.has_output
    assert not results([declared, replace(error, payload={**error.payload, "output": None})])


def test_late_results_require_current_dispatch_and_a_strict_retry_chain():
    declaration, first, old = window("read", "stale")
    retry = replace(first, item_id="attempt2", seq=3, payload={**first.payload, "retry_of": first.item_id})
    late = replace(old, seq=4)
    current = replace(old, seq=5, payload={**old.payload, "dispatch_id": "attempt2", "output": "current"})
    items = [declaration, first, retry, late, current]
    assert not results(items[:4])
    assert [r.output for r in results(items)] == ["current"]
    assert [r.output for r in results(items[::-1])] == ["current"]
    assert call_history(items).issues == ["stale or mismatched tool fact at seq=4 for ('turn', 1, 'receipt')"]


@pytest.mark.parametrize("status", ["ok", "error", "timeout", "cancelled"])
def test_only_explicit_resolution_of_the_same_unknown_can_replace_a_receipt(status):
    call = ToolCall("c", "read", {})
    declaration = model(1, call)
    sent = dispatched(2, declaration, call)
    uncertain = settled(3, declaration, call, sent, status="outcome_unknown")
    invalid = settled(4, declaration, call, sent, status=status, output="wrong", resolves_seq=2)
    duplicate = settled(5, declaration, call, sent, status=status, output="duplicate")
    valid = settled(6, declaration, call, sent, status=status, output="correct", resolves_seq=3)
    after = settled(7, declaration, call, sent, status=status, output="later", resolves_seq=6)
    items = [declaration, sent, uncertain, invalid, duplicate]
    assert results(items)[0].error.code == "outcome_unknown"
    items.extend([valid, after])
    assert [r.output for r in results(items[::-1])] == ["correct"]
    assert results(items)[0].has_output
    assert (results(items)[0].error is None) == (status == "ok")


@given(
    st.lists(
        st.lists(
            st.sampled_from(["waiting", "never", "sent", "ok", "denied", "error", "unknown", "resolved"]),
            min_size=1,
            max_size=5,
        ),
        min_size=1,
        max_size=6,
    ),
    st.data(),
)
@settings(deadline=None, max_examples=180)
def test_each_batch_projects_only_its_real_receipts_in_declaration_order(batches, data):
    items = []
    expected = []
    for i, batch in enumerate(batches):
        calls = [ToolCall(f"call_{j}", "read", {"page": i}) for j in range(len(batch))]
        declaration = model(len(items) + 1, *calls, turn=f"t{i // 2}")
        items.append(declaration)
        expected.append(("assistant", tuple(c.call_id for c in calls)))
        responses = {}
        for j in data.draw(st.permutations(range(len(batch)))):
            state = batch[j]
            call = calls[j]
            if state == "waiting":
                continue
            if state in ("never", "denied"):
                receipt = settled(
                    len(items) + 1, declaration, call, status="not_executed" if state == "never" else "denied"
                )
            else:
                sent = dispatched(len(items) + 1, declaration, call)
                items.append(sent)
                if state == "sent":
                    continue
                if state in ("unknown", "resolved"):
                    receipt = settled(len(items) + 1, declaration, call, sent, status="outcome_unknown")
                    if state == "resolved":
                        items.append(receipt)
                        receipt = settled(
                            len(items) + 1, declaration, call, sent, output=[i, j], resolves_seq=receipt.seq
                        )
                else:
                    receipt = settled(len(items) + 1, declaration, call, sent, status=state, output=[i, j])
            items.append(receipt)
            responses[j] = (call.call_id, receipt.payload.get("output"), receipt.payload.get("error", {}).get("code"))
        expected.extend(("tool", responses[j]) for j in sorted(responses))
    assert not call_history(items).issues
    messages = to_messages(data.draw(st.permutations(items)))
    actual = [
        (
            m.role,
            tuple(c.call_id for c in m.tool_calls)
            if m.role == "assistant"
            else (
                m.result.call_id,
                list(m.result.output) if m.result.has_output else None,
                m.result.error.code if m.result.error else None,
            ),
        )
        for m in messages
    ]
    assert actual == expected


@st.composite
def junk_streams(draw: st.DrawFn) -> list[Item]:
    kinds = st.sampled_from(
        [
            "user_message",
            "steering",
            "model_response",
            "tool_dispatch",
            "tool_result",
            "approval_request",
            "approval_decision",
            "turn_status",
            "summary",
            "compaction_boundary",
            "mystery-kind",
        ]
    )
    values = st.recursive(
        st.none() | st.booleans() | st.integers(-5, 5) | st.text(max_size=5),
        lambda children: st.lists(children, max_size=3) | st.dictionaries(st.text(max_size=4), children, max_size=3),
        max_leaves=6,
    )
    payload = st.dictionaries(st.text(max_size=8), values, max_size=4)
    size = draw(st.integers(0, 12))
    items = [
        mk(seq, draw(kinds), draw(payload), turn_id=draw(st.sampled_from([_TURN, None]))) for seq in range(1, size + 1)
    ]
    return list(draw(st.permutations(items)))


@given(junk_streams())
@settings(deadline=None, max_examples=200)
def test_to_messages_never_raises_on_arbitrary_junk(items: list[Item]) -> None:
    assert all(isinstance(m, ModelMessage) for m in to_messages(items))


def _tool(name: str, *, idempotent: bool) -> Tool:
    return Tool(
        definition=ToolDefinition(name=name, description=f"{name} tool", input_schema={"type": "object"}),
        validate_input=lambda arguments: arguments,
        run=lambda arguments, exec_ctx: ToolReturn(output=""),
        static_effects=frozenset({ToolEffect.READ_WORKSPACE}),
        resolve_use=lambda arguments: ResolvedUse(effects=frozenset({ToolEffect.READ_WORKSPACE}), targets=()),
        idempotent=idempotent,
        concurrency_safe=True,
        cancellation_mode=CancellationMode.COOPERATIVE,
        interrupt_behavior=InterruptBehavior.CANCEL,
        timeout_seconds=30.0,
        max_model_output_bytes=4096,
    )


_TOOLS: Mapping[str, Tool] = {
    "read": _tool("read", idempotent=True),
    "bash": _tool("bash", idempotent=False),
}


@pytest.mark.parametrize("started", [False, True])
@pytest.mark.parametrize("name", ["read", "bash"])
def test_classify_pending_second_round_uses_only_its_own_result(started, name):
    items = window(name, "first", call_id="call_0")
    call = ToolCall("call_0", name, {"path": "b"})
    declaration = model(4, call)
    items.append(declaration)
    if started:
        sent = dispatched(5, declaration, call)
        items.append(sent)
    assert classify_pending(items, _TOOLS) == [PendingCall(call, started, name == "read")]
    if started:
        items.append(settled(6, declaration, call, sent, output="second"))
    else:
        items.append(settled(5, declaration, call, status="not_executed"))
    assert classify_pending(items, _TOOLS) == []


def test_resume_reused_call_id_provider_request_has_no_orphan(workspace: Path, open_ws):
    first = ("call_0", "read", {"path": "a.txt"})
    second = ("call_0", "read", {"path": "b.txt"})
    (workspace / "b.txt").write_text("DO NOT REPLAY")
    adapter = ScriptedAdapter([_resp("done")])
    session = open_ws(adapter)
    turn_id = _dead_turn(
        workspace,
        session,
        [
            _model_response_entry("", (first,)),
            _tool_call_entry(*first),
            ItemEntry(ItemKind.TOOL_RESULT, {"call_id": "call_0", "status": "ok"}),
            _model_response_entry("", (second,)),
            _tool_call_entry(*second),
        ],
    )
    paused = asyncio.run(session.resume(turn_id, confirm=True))
    assert paused.unknown_calls == ("call_0",) and adapter.last_request is None
    done = asyncio.run(session.resume(turn_id, reconcile={"call_0": "failed"}))
    assert done.output == "done"
    messages = [m for m in adapter.last_request.messages if m.role in ("assistant", "tool")]
    assert [m.role for m in messages] == ["assistant", "tool", "assistant", "tool"]
    assert messages[1].result.output == "confirmed"
    assert messages[3].result.error.code == "user_reconciled_failed"
    assert "DO NOT REPLAY" not in str(messages)
    assert session.status(turn_id).status == "completed"
