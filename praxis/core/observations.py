"""Resolve durable tool observations once for all Turn-local consumers."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

from praxis.core.context import tool_result_text
from praxis.protocol.call_history import call_history
from praxis.protocol.items import Item, ItemKind
from praxis.protocol.json import canonical_json
from praxis.protocol.messages import ToolCall
from praxis.protocol.tools import ToolEffect


@dataclass(frozen=True, slots=True)
class ToolObservation:
    """An effective receipt, with the exact declaration and any verified dispatch."""

    declaration: Item
    call: ToolCall
    dispatch: Item | None
    result: Item

    @property
    def builtin(self) -> bool:
        return self.dispatch is not None and self.dispatch.payload.get("source") == "builtin"


def effective_observations(
    items: Sequence[Item],
    batch: Sequence[Item],
    *,
    after_seq: int,
) -> dict[int, ToolObservation]:
    """Pair just the additions unless a late result requires an earlier window."""
    results = [item for item in batch if item.kind == ItemKind.TOOL_RESULT]
    if not results:
        return {}
    late = any(
        type(window := item.payload.get("declaration_seq")) is not int or window <= after_seq for item in results
    )
    source = items if late else batch
    history = call_history(source)
    declarations = {i.seq: i for i in source if i.kind in (ItemKind.MODEL_RESPONSE, ItemKind.OPERATOR_REQUEST)}
    dispatches = {i.item_id: i for i in source if i.kind == ItemKind.TOOL_DISPATCH}
    observed: dict[int, ToolObservation] = {}
    for item in results:
        owner = history.owners.get(item.seq)
        if (
            owner is None
            or owner[1] not in declarations
            or owner not in history.results
            or history.results[owner][0] != item.seq
        ):
            continue
        dispatch_id = item.payload.get("dispatch_id")
        dispatch = dispatches.get(dispatch_id) if isinstance(dispatch_id, str) else None
        observed[item.seq] = ToolObservation(declarations[owner[1]], history.declarations[owner], dispatch, item)
    return observed


class ReadObservations:
    """Track identical successful reads without ever bypassing a dispatch."""

    def __init__(self, turn_id: str) -> None:
        self._turn_id = turn_id
        self._last: dict[bytes, tuple[bytes, int]] = {}
        self._previous: dict[int, int] = {}

    def record(self, observation: ToolObservation) -> None:
        if observation.dispatch is None or not observation.builtin:
            return
        call = observation.dispatch.payload
        seq, result = observation.result.seq, observation.result.payload
        if (
            call.get("idempotent") is not True
            or call.get("effects") != (ToolEffect.READ_WORKSPACE,)
            or call.get("workspace_writable")
            or result.get("status") != "ok"
            or isinstance(output := result.get("output"), Mapping)
            and output.get("truncated")
            or not isinstance(args := call.get("input_hash"), str)
        ):
            return
        target = canonical_json((call.get("name"), args, call.get("targets")))
        key = hashlib.sha256(target.encode()).digest()
        body = canonical_json((result.get("evidence"), result.get("output")))
        digest = hashlib.sha256(body.encode()).digest()
        prior = self._last.get(key)
        if prior and prior[0] == digest:
            self._previous[seq] = prior[1]
        self._last[key] = digest, seq

    def retain(self, visible: Sequence[Item]) -> None:
        """Only prune after a committed checkpoint, never during candidate measurement."""
        self._previous = {i.seq: self._previous[i.seq] for i in visible if i.seq in self._previous}

    def project(self, visible: list[Item]) -> dict[str, int]:
        """Keep the latest body in full, preserve every call pair, and report fresh matches."""
        matches: dict[str, int] = {}
        latest: dict[int, int] = {}
        fresh = True
        for index in reversed(range(len(visible))):
            item = visible[index]
            if item.turn_id != self._turn_id:
                continue
            if item.kind == ItemKind.MODEL_RESPONSE:
                fresh = False
            if item.kind != ItemKind.TOOL_RESULT or item.payload.get("elided"):
                continue
            seq = item.seq
            previous = self._previous.get(seq)
            if previous is not None:
                if fresh:
                    matches[str(seq)] = previous
                latest[previous] = latest.get(seq, seq)
            if seq in latest:
                text = f"[seq:{seq} identical read, full result at seq:{latest[seq]} below]"
                if len(text) >= len(tool_result_text(item.payload)):
                    continue
            elif previous is not None:
                text = f"[seq:{seq} unchanged from the same read at seq:{previous}]\n{tool_result_text(item.payload)}"
            else:
                continue
            visible[index] = replace(
                item,
                payload={
                    **item.payload,
                    **({"output": text} if seq in latest or isinstance(item.payload.get("output"), str) else {}),
                },
            )
        return matches
