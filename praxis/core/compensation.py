"""Close unresolved calls without replay. Settle program children before their parent."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final, Literal

from praxis.protocol.call_history import call_history, pair_tool_results
from praxis.protocol.items import Item, ItemKind
from praxis.protocol.json import JsonValue
from praxis.protocol.messages import ToolCall
from praxis.protocol.tools import ResultStatus, Tool
from praxis.store.log import ItemEntry

#: 清算文案(按终态语境):interrupted 两条逐字 = 旧 session 私有常量(提取零变化)。
NOT_EXECUTED_TEXTS: Final[Mapping[str, str]] = {
    "cancelled": "[not executed: turn cancelled before dispatch]",
    "interrupted": "[not executed: turn interrupted before dispatch]",
    "failed": "[not executed: turn failed before dispatch]",
}
OUTCOME_UNKNOWN_TEXTS: Final[Mapping[str, str]] = {
    "cancelled": "[outcome unknown: turn cancelled during execution]",
    "interrupted": "[outcome unknown: process died during execution]",
    "failed": "[outcome unknown: turn failed during execution]",
}


@dataclass(frozen=True, slots=True)
class UnresolvedCall:
    call: ToolCall
    started: bool
    idempotent: bool
    declaration_seq: int
    dispatch_item_id: str | None = None


def unclosed_windows(items: Sequence[Item], tools: Mapping[str, Tool]) -> list[UnresolvedCall]:
    history = call_history(items)
    unresolved: list[UnresolvedCall] = []
    for key, call in history.declarations.items():
        if key in history.results:
            continue
        tool = tools.get(call.name)
        unresolved.append(UnresolvedCall(
            call=call, started=key in history.dispatches,
            idempotent=tool.idempotent if tool is not None else False,
            declaration_seq=key[1], dispatch_item_id=history.dispatches.get(key),
        ))
    programs = {i.seq for i in items if i.kind == ItemKind.PROGRAM_REQUEST}
    return sorted(unresolved, key=lambda u: u.declaration_seq not in programs)


def text_result_entry(
    call_id: str,
    tool_name: str,
    status: ResultStatus,
    text: str,
    metadata: Mapping[str, JsonValue],
    *,
    declaration_seq: int,
    dispatch_item_id: str | None = None,
    resolves_seq: int | None = None,
) -> ItemEntry:
    payload: dict[str, JsonValue] = {
        "declaration_seq": declaration_seq, "call_id": call_id, "name": tool_name, "status": status.value
    }
    if status == ResultStatus.OK:
        payload["output"] = text
    else:
        code = "user_reconciled_failed" if status == ResultStatus.ERROR else metadata.get("reason", status.value)
        payload["error"] = {"code": code, "message": text}
    if dispatch_item_id and metadata:
        payload["evidence"] = metadata
    if resolves_seq is not None:
        payload["resolves_seq"] = resolves_seq
    if dispatch_item_id is not None:
        payload["dispatch_id"] = dispatch_item_id
    return ItemEntry(kind=ItemKind.TOOL_RESULT, payload=payload)


def settlement_outcome(
    started: bool, *, text_for: Literal["cancelled", "interrupted", "failed"]
) -> tuple[ResultStatus, str]:
    """唯一清算矩阵(T16 ㉔):started → outcome_unknown;未 started → not_executed。

    close_unresolved(终态清算)、resume 决策矩阵(session._classify_and_prepare)
    与 cancel 检查点(pipeline._cancel_refusal)共用这一份 status/文案映射——
    ``ResultStatus.NOT_EXECUTED`` 字面构造只在本模块(CI 规则 27/计划㉔)。
    消费面只取矩阵产物,不得另写第二份映射或裸构造 not_executed。
    """
    if started:
        return ResultStatus.OUTCOME_UNKNOWN, OUTCOME_UNKNOWN_TEXTS[text_for]
    return ResultStatus.NOT_EXECUTED, NOT_EXECUTED_TEXTS[text_for]


def close_unresolved(
    items: Sequence[Item],
    tools: Mapping[str, Tool],
    *,
    text_for: Literal["cancelled", "interrupted", "failed"],
) -> tuple[list[ItemEntry], list[str]]:
    """在判据层上生成全组清算 entries + outcome_unknown 清单(B29 无早退)。

    started → outcome_unknown(无论幂等与否:清算不重放,已 dispatch 的调用
    结局只能如实标未知);未 started → not_executed。返回的 entries 由调用方
    落库(本函数纯函数);unknown ids 供 TurnResult/PAUSED 展示面。
    """
    entries: list[ItemEntry] = []
    unknown_ids: list[str] = []
    for unresolved in unclosed_windows(items, tools):
        call = unresolved.call
        status, text = settlement_outcome(unresolved.started, text_for=text_for)
        entries.append(text_result_entry(
            call.call_id, call.name, status, text, {}, declaration_seq=unresolved.declaration_seq,
            dispatch_item_id=unresolved.dispatch_item_id,
        ))
        if unresolved.started:
            unknown_ids.append(call.call_id)
    return entries, unknown_ids


def unknown_tool_results(items: Sequence[Item]) -> dict[str, list[tuple[int, Item]]]:
    """Only an effective, dispatched unknown receipt can be reconciled."""
    unknown: dict[str, list[tuple[int, Item]]] = {}
    for (_, seq, cid), (_, index) in pair_tool_results(items).items():
        if items[index].payload.get("status") == ResultStatus.OUTCOME_UNKNOWN:
            unknown.setdefault(cid, []).append((seq, items[index]))
    return unknown
