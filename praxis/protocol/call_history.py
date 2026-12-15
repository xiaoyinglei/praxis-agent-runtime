"""Resolve the declarations, dispatches and receipts of one ordered thread."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field

from praxis.protocol.items import Item, ItemKind
from praxis.protocol.models import ModelToolCall, declared_tool_calls

type DeclarationKey = tuple[str | None, int, str]
type ResultRef = tuple[int, int]  # seq and position in the original input


def declared_window(
    item: Item, call_id: str, recent: Mapping[tuple[str | None, str], DeclarationKey],
    declarations: Collection[DeclarationKey],
) -> DeclarationKey | None:
    window = item.payload.get("window_seq")
    if window is None:
        return recent.get((item.turn_id, call_id))
    if type(window) is not int or window >= item.seq:
        return None
    key = item.turn_id, window, call_id
    return key if key in declarations else None


def matches_window_fact(item: Item, name: str, dispatch_id: str | None) -> bool:
    """Legacy facts may omit identifiers. Explicit identifiers must agree."""
    tool_name = item.payload.get("tool_name")
    if tool_name is not None and tool_name != name:
        return False
    ref = item.payload.get("dispatch_item_id")
    return item.kind == ItemKind.TOOL_CALL or ref is None or ref == dispatch_id


@dataclass(slots=True)
class CallHistory:
    declarations: dict[DeclarationKey, ModelToolCall] = field(default_factory=dict)
    dispatches: dict[DeclarationKey, str] = field(default_factory=dict)
    results: dict[DeclarationKey, ResultRef] = field(default_factory=dict)
    orphans: set[DeclarationKey] = field(default_factory=set)
    # Retain superseded records' ownership for compaction and audit.
    owners: dict[int, DeclarationKey] = field(default_factory=dict)
    issues: list[str] = field(default_factory=list)


def call_history(items: Sequence[Item]) -> CallHistory:
    history = CallHistory()
    recent: dict[tuple[str | None, str], DeclarationKey] = {}
    legacy: dict[tuple[str | None, str], int] = {}
    for index, item in sorted(enumerate(items), key=lambda entry: entry[1].seq):
        calls = declared_tool_calls(item)
        if calls is not None:
            for call in calls:
                key = item.turn_id, item.seq, call.call_id
                if key in history.declarations:
                    history.issues.append(f"duplicate declaration at seq={item.seq} for {call.call_id!r}")
                    continue
                history.declarations[key] = call
                recent[item.turn_id, call.call_id] = key
            continue
        if item.kind not in (ItemKind.TOOL_CALL, ItemKind.TOOL_RESULT):
            continue
        call_id = item.payload.get("call_id")
        if not isinstance(call_id, str):
            history.issues.append(f"missing call_id at seq={item.seq}")
            continue
        owner = declared_window(item, call_id, recent, history.declarations)
        if owner is None:
            if item.payload.get("window_seq") is not None:
                history.issues.append(f"invalid declaration reference at seq={item.seq}")
            elif item.kind == ItemKind.TOOL_RESULT:
                legacy[item.turn_id, call_id] = item.seq
            continue
        history.owners[item.seq] = owner
        declaration = history.declarations[owner]
        if not matches_window_fact(item, declaration.name, history.dispatches.get(owner)):
            history.issues.append(f"stale or mismatched tool fact at seq={item.seq} for {owner!r}")
            continue
        if item.kind == ItemKind.TOOL_CALL:
            history.dispatches[owner] = item.item_id
            history.results.pop(owner, None)
        else:
            history.results[owner] = item.seq, index
    history.orphans = {(turn, seq, cid) for (turn, cid), seq in legacy.items()}
    return history


def pair_tool_results(
    items: Sequence[Item],
) -> tuple[dict[DeclarationKey, ResultRef], set[DeclarationKey]]:
    history = call_history(items)
    return history.results, history.orphans
