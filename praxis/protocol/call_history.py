"""Pair facts only with their exact declaration, dispatch and prior receipt."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from praxis.protocol.items import Item, ItemKind
from praxis.protocol.messages import ToolCall, ToolResult
from praxis.protocol.models import declared_tool_calls

type DeclarationKey = tuple[str | None, int, str]
type ResultRef = tuple[int, int]  # seq and position in the original input


def matches_window_fact(
    item: Item,
    name: str,
    dispatch_id: str | None,
    previous: int | None,
    *,
    unknown: bool = False,
) -> bool:
    """The index writer and replay must accept exactly the same transitions."""
    p = item.payload
    if item.kind == ItemKind.TOOL_DISPATCH:
        permission = p.get("permission")
        return (
            p.get("name") == name
            and isinstance(permission, Mapping)
            and permission.get("decision") == "allow"
            and previous is None
            and (p.get("retry_of") == dispatch_id if dispatch_id else "retry_of" not in p)
        )
    if p.get("name", name) != name or p.get("dispatch_id") != dispatch_id:
        return False
    status = p.get("status")
    if status not in ("ok", "error", "denied", "not_executed", "outcome_unknown", "timeout", "cancelled"):
        return False
    if previous is None:
        if "resolves_seq" in p:
            return False
    elif not unknown or p.get("resolves_seq") != previous or status not in ("ok", "error", "timeout", "cancelled"):
        return False
    if not dispatch_id:
        if status not in ("error", "denied", "not_executed") or any(
            k in p for k in ("dispatch_id", "output", "evidence")
        ):
            return False
    elif status in ("denied", "not_executed"):
        return False
    if status == "denied":
        decision = p.get("permission")
        if not isinstance(decision, Mapping) or decision.get("decision") != "deny":
            return False
    elif "permission" in p or "access" in p:
        return False
    if status == "outcome_unknown" and "output" in p:
        return False
    try:
        result = ToolResult.from_payload(p)
    except (ValueError, TypeError):
        return False
    return (result.error is None) == (status == "ok")


@dataclass(slots=True)
class CallHistory:
    declarations: dict[DeclarationKey, ToolCall] = field(default_factory=dict)
    dispatches: dict[DeclarationKey, str] = field(default_factory=dict)
    results: dict[DeclarationKey, ResultRef] = field(default_factory=dict)
    owners: dict[int, DeclarationKey] = field(default_factory=dict)
    issues: list[str] = field(default_factory=list)


def call_history(items: Sequence[Item]) -> CallHistory:
    history = CallHistory()
    for index, item in sorted(enumerate(items), key=lambda entry: entry[1].seq):
        if item.kind in (ItemKind.MODEL_RESPONSE, ItemKind.OPERATOR_REQUEST, ItemKind.PROGRAM_REQUEST):
            calls = declared_tool_calls(item)
            if calls is None:
                history.issues.append(f"malformed or duplicate declaration at seq={item.seq}")
                continue
            for call in calls:
                history.declarations[item.turn_id, item.seq, call.call_id] = call
            continue
        if item.kind not in (ItemKind.TOOL_DISPATCH, ItemKind.TOOL_RESULT):
            continue
        call_id, seq = item.payload.get("call_id"), item.payload.get("declaration_seq")
        if not isinstance(call_id, str) or type(seq) is not int or seq >= item.seq:
            history.issues.append(f"invalid declaration reference at seq={item.seq} for call {call_id!r}")
            continue
        owner = item.turn_id, seq, call_id
        declaration = history.declarations.get(owner)
        if declaration is None:
            history.issues.append(f"missing declaration at seq={item.seq} for {owner!r}")
            continue
        prior = history.results.get(owner)
        if not matches_window_fact(
            item,
            declaration.name,
            history.dispatches.get(owner),
            prior[0] if prior else None,
            unknown=bool(prior and items[prior[1]].payload.get("status") == "outcome_unknown"),
        ):
            history.issues.append(f"stale or mismatched tool fact at seq={item.seq} for {owner!r}")
            continue
        history.owners[item.seq] = owner
        if item.kind == ItemKind.TOOL_DISPATCH:
            history.dispatches[owner] = item.item_id
        else:
            history.results[owner] = item.seq, index
    return history


def pair_tool_results(items: Sequence[Item]) -> dict[DeclarationKey, ResultRef]:
    return call_history(items).results
