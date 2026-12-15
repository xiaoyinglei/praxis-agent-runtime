"""Model attempt history, stream previews and serialization of completed responses."""

from __future__ import annotations

import math
import time
from collections.abc import AsyncIterator, Mapping, Sequence
from typing import TYPE_CHECKING, Literal, cast

from praxis.protocol.events import ModelOutputDelta, ModelOutputPreview, ModelRetried
from praxis.protocol.items import Item, ItemKind
from praxis.protocol.json import JsonValue
from praxis.protocol.models import (
    ModelAdapter,
    ModelEvent,
    ModelReasoningDelta,
    ModelResponse,
    ModelTextDelta,
    ModelToolCallDelta,
    Usage,
    WireRequest,
    usage_payload,
)
from praxis.protocol.retry import AttemptOutcome, AttemptRecord, RetryAtSource
from praxis.store.log import ItemEntry

if TYPE_CHECKING:
    from praxis.core.turn import TurnDeps, TurnState


def model_response_entry(
    resp: ModelResponse, *, reject_calls: bool = False, completion_input_seq: int | None = None,
    reasoning_scope: str | None = None, request_basis: Mapping[str, JsonValue] | None = None,
) -> ItemEntry:
    """payload 约定(Task 14/recovery 消费,勿漂移):tool_calls 条目为
    {call_id, name, arguments},arguments 缺席即 {}——to_messages 按同一形状重建。
    reasoning 是独立键，可按来源回传给要求此字段的提供商。"""
    calls: tuple[JsonValue, ...] = tuple(
        {"call_id": c.call_id, "name": c.name, "arguments": c.arguments} for c in resp.tool_calls
    )
    payload: dict[str, JsonValue] = {
        "content": resp.content,
        "tool_calls": () if reject_calls else calls,
        # H-1:D2 契约的完整 usage(source/cached/reasoning 不再丢)。
        "usage": usage_payload(resp.usage),
        "finish_reason": resp.finish_reason,
        "termination": resp.termination,
        "invalid_calls": resp.invalid_calls,
        "reasoning": resp.reasoning,
    }
    if request_basis is not None:
        payload["request_basis"] = request_basis
    if reject_calls:
        payload["rejected_tool_calls"] = calls
    if reasoning_scope is not None:
        payload["reasoning_scope"] = reasoning_scope
    if completion_input_seq is not None:
        payload["completion_input_seq"] = completion_input_seq
    return ItemEntry(kind=ItemKind.MODEL_RESPONSE, payload=payload)


def _epoch_value(value: object) -> float | None:
    """JSON 数字 → 有限 epoch;bool 不算数字(JSON true/false 常被误读)。"""
    if type(value) is int:
        return float(value)
    if type(value) is float and math.isfinite(value):
        return value
    return None


def attempt_records_from_items(items: Sequence[Item]) -> list[AttemptRecord]:
    """从本 turn 的 item 重建尝试记录(畸形 payload fail-open 跳过)。

    调用方传入本 turn 的 item 序列(``item.turn_id == turn_id``);本函数只
    认识 kind,对未知/畸形 payload 一律跳过——读路径不因一条坏记录炸 turn。
    ``model_attempt`` 是 append-only 事实,重试机制与 clock floor 都只读它,
    因此跨进程重启无需第二本调度账(B27 在结构上消亡)。
    """
    records: list[AttemptRecord] = []
    for item in items:
        if item.kind != ItemKind.MODEL_ATTEMPT:
            continue
        payload = item.payload
        attempt = payload.get("attempt")
        kind = payload.get("kind")
        retry_at = payload.get("retry_at")
        dispatched_at = _epoch_value(payload.get("dispatched_at"))
        output_started = payload.get("output_started")
        outcome = payload.get("outcome")
        source = payload.get("retry_at_source")
        if type(attempt) is not int or attempt < 0:
            continue
        if not isinstance(kind, str) or not kind:
            continue
        if not isinstance(outcome, str) or outcome not in ("ok", "failed"):
            continue
        if type(output_started) is not bool or dispatched_at is None:
            continue
        retry_value = None if retry_at is None else _epoch_value(retry_at)
        if retry_at is not None and retry_value is None:
            continue
        if source not in (None, "retry_after", "backoff"):
            continue
        records.append(
            AttemptRecord(
                attempt=attempt,
                kind=kind,
                retry_at=retry_value,
                dispatched_at=dispatched_at,
                output_started=output_started,
                outcome=cast(AttemptOutcome, outcome),
                retry_at_source=cast(RetryAtSource | None, source),
            )
        )
    return records


def _model_attempt_entry(record: AttemptRecord) -> ItemEntry:
    """一条尝试事实的 item 形状(与 attempt_records_from_items 严格互为逆)。"""
    payload: dict[str, JsonValue] = {
        "attempt": record.attempt,
        "kind": record.kind,
        "retry_at": record.retry_at,
        "dispatched_at": record.dispatched_at,
        "output_started": record.output_started,
        "outcome": record.outcome,
        "retry_at_source": record.retry_at_source,
    }
    return ItemEntry(kind=ItemKind.MODEL_ATTEMPT, payload=payload)


def persist_attempts(
    deps: TurnDeps, state: TurnState, attempts: Sequence[AttemptRecord], start_index: int
) -> None:
    """把机制新追加的尝试记录写成 model_attempt item,并 emit 重试提示。

    只写 ``start_index`` 之后的新记录:历史记录来自本 turn 已落库的 item,
    重写会产生重复账。写入是纯 INSERT(store 不变量),事件永不阻塞。
    """
    new_records = list(attempts[start_index:])
    if not new_records:
        return
    deps.store.append_items(
        state.thread_id, state.turn_id, [_model_attempt_entry(record) for record in new_records]
    )
    for record in new_records:
        if record.outcome == "failed" and record.retry_at is not None:
            deps.bus.emit(
                ModelRetried(
                    turn_id=state.turn_id,
                    attempt=record.attempt,
                    kind=record.kind,
                    retry_at=record.retry_at,
                )
            )


def emit_output_deltas(deps: TurnDeps, state: TurnState, events: Sequence[ModelEvent]) -> None:
    """最终成功那次尝试的增量按序 emit 一次;失败尝试的帧从不出现。"""
    for event in events:
        if isinstance(event, ModelTextDelta) and event.text:
            deps.bus.emit(ModelOutputDelta(turn_id=state.turn_id, kind="text", text=event.text))
        elif isinstance(event, ModelReasoningDelta) and event.text:
            deps.bus.emit(
                ModelOutputDelta(turn_id=state.turn_id, kind="reasoning", text=event.text)
            )
        elif isinstance(event, ModelToolCallDelta) and event.arguments_fragment:
            deps.bus.emit(
                ModelOutputDelta(
                    turn_id=state.turn_id, kind="tool_arguments", text=event.arguments_fragment
                )
            )


async def preview_stream(
    deps: TurnDeps, state: TurnState, adapter: ModelAdapter, request: WireRequest, attempt: str,
) -> AsyncIterator[ModelEvent]:
    live = deps.bus.previews_requested
    prompt_tokens = (
        deps.measure_tokens(request) if live and deps.measure_tokens is not None
        else request.prompt_tokens
    )
    initial = Usage(prompt_tokens, 0, source="estimated") if prompt_tokens is not None else None
    deps.bus.emit(ModelOutputPreview(state.turn_id, attempt, "start", usage=initial))
    completed = False
    output_bytes = reasoning_bytes = 0
    last_activity: Literal["reasoning", "tool_arguments", "answering"] | None = None
    next_update = 0.0
    try:
        async for frame in adapter.stream(request):
            if live and isinstance(frame, (ModelTextDelta, ModelReasoningDelta, ModelToolCallDelta)):
                activity: Literal["reasoning", "tool_arguments", "answering"]
                if isinstance(frame, ModelReasoningDelta):
                    activity = "reasoning"
                    size = len(frame.text.encode("utf-8"))
                    reasoning_bytes += size
                elif isinstance(frame, ModelToolCallDelta):
                    activity = "tool_arguments"
                    size = len((frame.name_fragment + frame.arguments_fragment).encode("utf-8"))
                else:
                    activity = "answering"
                    size = len(frame.text.encode("utf-8"))
                output_bytes += size
                now = time.monotonic()
                if size and (activity != last_activity or now >= next_update):
                    estimated = Usage(
                        prompt_tokens or 0, (output_bytes + 3) // 4,
                        reasoning_tokens=(reasoning_bytes + 3) // 4, source="estimated",
                    ) if prompt_tokens is not None else None
                    deps.bus.emit(ModelOutputPreview(
                        state.turn_id, attempt, "progress", activity=activity, usage=estimated,
                    ))
                    last_activity = activity
                    next_update = now + 0.2
            if isinstance(frame, ModelTextDelta) and frame.text:
                deps.bus.emit(ModelOutputPreview(state.turn_id, attempt, "text", frame.text))
            yield frame
        completed = True
    finally:
        if not completed:
            deps.bus.emit(ModelOutputPreview(state.turn_id, attempt, "discard"))
