"""Approval request identity and append-only decisions for a paused turn."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from sqlite3 import Connection
from typing import Literal

from praxis.protocol.items import Item, ItemKind
from praxis.protocol.json import JsonValue
from praxis.protocol.permission import ApprovalSummary, ReadyApproval
from praxis.protocol.tools import args_digest
from praxis.store.log import ItemEntry, append_items_tx
from praxis.store.tool_state import read_declared_call_tx
from praxis.store.turns import Turn


def current_pause(items: Sequence[Item]) -> tuple[int, tuple[Item, ...]] | None:
    """Return the approval pause and the request it references (with legacy fallback)."""
    statuses = [item for item in items if item.kind == ItemKind.TURN_STATUS]
    if not statuses:
        return None
    pause = statuses[-1]
    if pause.payload.get("to") != "paused" or pause.payload.get("reason") != "approval_required":
        return None
    linked = pause.payload.get("approval_request_seq")
    if type(linked) is int:
        return pause.seq, tuple(
            item for item in items if item.kind == ItemKind.APPROVAL_REQUEST and item.seq == linked
        )
    previous_seq = statuses[-2].seq if len(statuses) > 1 else 0
    requests = tuple(
        item for item in items
        if item.kind == ItemKind.APPROVAL_REQUEST and previous_seq < item.seq < pause.seq
    )
    return pause.seq, requests


def decision_for_request(items: Sequence[Item], request_seq: int) -> Item | None:
    return next(
        (
            item for item in items
            if item.kind == ItemKind.APPROVAL_DECISION and item.payload.get("request_seq") == request_seq
        ),
        None,
    )


def ready_approvals(turn: Turn, items: Sequence[Item]) -> tuple[ReadyApproval, ...]:
    pause = current_pause(items)
    if turn.status != "paused" or pause is None:
        return ()
    pause_seq, requests = pause
    decided = {
        item.payload["request_seq"]
        for item in items
        if item.kind == ItemKind.APPROVAL_DECISION and item.payload.get("pause_seq") == pause_seq
        and type(item.payload.get("request_seq")) is int
    }
    consumed = {
        item.payload["request_seq"]
        for item in items
        if item.kind == ItemKind.APPROVAL_CONSUMED and item.payload.get("pause_seq") == pause_seq
        and type(item.payload.get("request_seq")) is int
    }
    return tuple(
        ReadyApproval(turn.turn_id, request.seq, pause_seq)
        for request in requests if request.seq in decided and request.seq not in consumed
    )


def validate_request_tx(conn: Connection, request: Item) -> None:
    call_id = request.payload.get("call_id")
    window_seq = request.payload.get("window_seq")
    args = request.payload.get("arguments")
    declaration = (
        read_declared_call_tx(conn, request.turn_id, call_id, window_seq, open_only=True)
        if request.turn_id is not None and isinstance(call_id, str) and type(window_seq) is int else None
    )
    if (
        declaration is None
        or declaration.tool_name != request.payload.get("tool_name")
        or declaration.dispatch_item_id is not None
        or not isinstance(args, Mapping)
        or args_digest(args) != request.payload.get("args_digest")
    ):
        raise ValueError(f"invalid approval request {request.seq}: declaration window or argument digest mismatch")


def record_decision(
    conn: Connection,
    turn: Turn,
    request: Item,
    pause_seq: int,
    verdict: str,
    revision: str,
    existing: Item | None,
    *,
    source: Literal["human", "model"] = "human",
    review_seq: int | None = None,
    authorization_seq: int | None = None,
) -> int:
    """Append the first decision, or return the identity of an identical retry."""
    if verdict not in ("allow", "deny"):
        raise ValueError(f"approval verdict must be allow/deny, got {verdict!r}")
    if existing is not None:
        if existing.payload.get("verdict") != verdict:
            raise ValueError(f"approval conflict: request {request.seq} already has a different verdict")
        return existing.seq
    payload: dict[str, JsonValue] = {
        "request_seq": request.seq,
        "pause_seq": pause_seq,
        "call_id": request.payload["call_id"],
        "verdict": verdict,
        "args_digest": request.payload["args_digest"],
        "destination": "once",
        "source": source,
        "policy_revision": revision,
        "window_seq": request.payload["window_seq"],
    }
    if review_seq is not None:
        payload["review_seq"] = review_seq
    if authorization_seq is not None:
        payload["authorization_seq"] = authorization_seq
    if "tool_binding" in request.payload:
        payload["tool_binding"] = request.payload["tool_binding"]
    return append_items_tx(
        conn, turn.thread_id, turn.turn_id, [ItemEntry(kind=ItemKind.APPROVAL_DECISION, payload=payload)]
    )[0].seq


def consume_decision(
    conn: Connection,
    turn: Turn,
    request: Item,
    pause_seq: int,
    decision_seq: int | None,
    *,
    outcome: Literal["accepted", "stale_revision", "mode_recheck"],
) -> None:
    append_items_tx(conn, turn.thread_id, turn.turn_id, [ItemEntry(
        kind=ItemKind.APPROVAL_CONSUMED,
        payload={
            "request_seq": request.seq,
            "pause_seq": pause_seq,
            "decision_seq": decision_seq,
            "call_id": request.payload["call_id"],
            "window_seq": request.payload["window_seq"],
            "outcome": outcome,
        },
    )])


def matches_window(item: Item, call_id: str, window_seq: int | None) -> bool:
    return (
        item.payload.get("call_id") == call_id
        and "window_seq" in item.payload
        and item.payload["window_seq"] == window_seq
    )


def stale_decision(items: Sequence[Item], call_id: str, window_seq: int | None) -> bool:
    """An invalidation clears the bound decision for this window until a fresh approval."""
    for item in reversed(items):
        if not matches_window(item, call_id, window_seq):
            continue
        if item.kind == ItemKind.APPROVAL_CONSUMED:
            return item.payload.get("outcome") == "stale_revision"
        if item.kind == ItemKind.APPROVAL_DECISION:
            return False
    return False


def pending_approval_summaries(
    items: Sequence[Item], *, policy_revision: str
) -> tuple[ApprovalSummary, ...]:
    """本 turn 内没有**当前 revision 有效**决策的 approval_request。

    turn 层与 Session 层共用这一个判据(K-2:不再各写一份)。读 item 而非缓存
    内存状态:item 日志是唯一事实源;同 call_id 多条请求取最新一条(re-ask 的
    摘要用新参数 digest)。

    抑制条件(C-1 + K-2 + Task 14):一个请求只有在**同**
    ``(window_seq, call_id, args_digest)`` 且决策的 ``policy_revision`` 等于
    当前 revision 时才算已决策。与管道 ``_bound_decision_valid`` 同口径——
    陈旧 revision/跨窗的批准在重入时作废并 re-ask,若展示面仍按裸 digest
    抑制,就会停在 PAUSED 且 ``pending_approvals == ()``(B32 同族卡死)。
    digest 不同即另一个动作,窗口不同即另一次声明,都必须呈现。legacy
    decision 缺 window_seq 键一律不算已决策(fail-closed,与管道 presence
    判据逐字一致);畸形 window 值同理排除。
    """
    decided: set[tuple[int | None, str, str]] = set()
    decided_requests: set[int] = set()
    for item in items:
        if item.kind != ItemKind.APPROVAL_DECISION:
            continue
        call_id = item.payload.get("call_id")
        digest = item.payload.get("args_digest")
        revision = item.payload.get("policy_revision")
        window = item.payload.get("window_seq")
        if (
            isinstance(call_id, str)
            and isinstance(digest, str)
            and revision == policy_revision
            and "window_seq" in item.payload
            and (window is None or type(window) is int)
        ):
            request_seq = item.payload.get("request_seq")
            if type(request_seq) is int:
                decided_requests.add(request_seq)
            else:
                decided.add((window, call_id, digest))
    latest_requests: dict[str, Item] = {}
    for item in items:
        if item.kind != ItemKind.APPROVAL_REQUEST:
            continue
        call_id = item.payload.get("call_id")
        if isinstance(call_id, str):
            latest_requests[call_id] = item
    pending: dict[str, ApprovalSummary] = {}
    for call_id, item in latest_requests.items():
        payload = item.payload
        tool_name = payload.get("tool_name")
        digest = payload.get("args_digest")
        if not isinstance(tool_name, str) or not isinstance(digest, str):
            continue
        if item.seq in decided_requests or (payload.get("window_seq"), call_id, digest) in decided:
            continue
        effects: tuple[str, ...] = ()
        raw_effects = payload.get("effects")
        if isinstance(raw_effects, (list, tuple)):
            effects = tuple(e for e in raw_effects if isinstance(e, str))
        pending[call_id] = ApprovalSummary(
            call_id=call_id, tool_name=tool_name, args_digest=digest, effects=effects, request_seq=item.seq
        )
    return tuple(pending.values())
