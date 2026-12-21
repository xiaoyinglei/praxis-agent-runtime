"""Praxis 状态机：TurnStatus 枚举、TRANSITIONS 转换表与 transition() 入口。

设计 §5.2 · findings B11（reason 结构性消亡）· 硬规则 3/5（write_status 唯一调用方）。

public API
----------
- TurnStatus(StrEnum) : running | paused | interrupted | completed | failed | cancelled
- TRANSITIONS: dict[TurnStatus, frozenset[TurnStatus]]  (逐字 §5.2)
- IllegalTransition(RuntimeError): turn_id / from_status / to_status
- transition(store, bus, turn_id, to, *, reason) -> Turn
    读当前 → 校验 TRANSITIONS → turns.write_status → 广播 TurnStatusChanged → 返回 Turn
    reason 是必填关键字参数 (B11)。
"""

from __future__ import annotations

from collections.abc import Callable
from enum import StrEnum
from sqlite3 import Connection
from typing import TYPE_CHECKING

from praxis.protocol.events import TurnStatusChanged
from praxis.protocol.items import ItemKind
from praxis.protocol.json import JsonValue
from praxis.store.log import ItemEntry, Store, append_items_tx, read_child_allocations_tx, read_thread_items_tx
from praxis.store.turns import Turn, get_turn_tx, write_status_tx

if TYPE_CHECKING:
    from praxis.core.events import EventBus


# ---------------------------------------------------------------------------
# Enum + Transition Table (§5.2 verbatim)
# ---------------------------------------------------------------------------


class TurnStatus(StrEnum):
    RUNNING = "running"
    PAUSED = "paused"
    INTERRUPTED = "interrupted"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


#: Transitions table — each value is the allowed destination set.
#: Terminal states (COMPLETED, FAILED, CANCELLED) map to empty frozenset().
TRANSITIONS: dict[TurnStatus, frozenset[TurnStatus]] = {
    TurnStatus.RUNNING: frozenset({
        TurnStatus.PAUSED,
        TurnStatus.COMPLETED,
        TurnStatus.FAILED,
        TurnStatus.CANCELLED,
        TurnStatus.INTERRUPTED,
    }),
    TurnStatus.PAUSED: frozenset({
        TurnStatus.RUNNING,
        TurnStatus.CANCELLED,
        TurnStatus.INTERRUPTED,
    }),
    TurnStatus.INTERRUPTED: frozenset({
        TurnStatus.RUNNING,
        TurnStatus.CANCELLED,
    }),
    TurnStatus.COMPLETED: frozenset(),
    TurnStatus.FAILED: frozenset(),
    TurnStatus.CANCELLED: frozenset(),
}


# ---------------------------------------------------------------------------
# Exception
# ---------------------------------------------------------------------------


class IllegalTransition(RuntimeError):  # noqa: N818 — design §5.2 name
    """Raised when a state change violates the TRANSITIONS table."""

    def __init__(self, turn_id: str, from_status: str, to_status: str) -> None:
        self.turn_id = turn_id
        self.from_status = from_status
        self.to_status = to_status
        super().__init__(
            f"Illegal transition for turn {turn_id!r}: "
            f"{from_status!r} → {to_status!r}"
        )


# ---------------------------------------------------------------------------
# Module-level function — sole caller of write_status in praxis/
# ---------------------------------------------------------------------------


def _notify_parent_tx(conn: Connection, child: Turn, reason: str) -> None:
    """Record a blocked or final state atomically with its transition, including on resume."""
    parent_id = child.binding.get("parent_turn_id")
    if not isinstance(parent_id, str) or child.binding.get("memory_maintenance"):
        return
    parent = get_turn_tx(conn, parent_id)
    if parent is None or not TRANSITIONS[TurnStatus(parent.status)]:
        return
    allocations = read_child_allocations_tx(conn, child.turn_id, child.thread_id)
    if len(allocations) != 1:
        return
    allocation = allocations[0]
    facts = allocation.payload
    if (
        allocation.thread_id != parent.thread_id or allocation.turn_id != parent_id
        or facts.get("parent_turn_id") != parent_id or facts.get("source") == "memory"
        or facts.get("child_thread_id") != child.thread_id or facts.get("child_root_turn_id") != child.turn_id
    ):
        return
    payload: dict[str, JsonValue] = {
        "allocation_id": facts.get("allocation_id"), "child_thread_id": child.thread_id,
        "child_root_turn_id": child.turn_id, "workspace_mode": facts.get("workspace_mode"),
        "workspace": facts.get("workspace"), "status": child.status, "reason": reason,
    }
    if child.status == TurnStatus.COMPLETED:
        responses = read_thread_items_tx(
            conn, child.thread_id, turn_id=child.turn_id, kinds=(ItemKind.MODEL_RESPONSE,), newest_first=True, limit=1,
        )
        answer = responses[0].payload.get("content") if responses else None
        if isinstance(answer, str):
            payload["conclusion"] = answer[:2048]
            payload["truncated"] = len(answer) > 2048
    append_items_tx(conn, parent.thread_id, parent_id, [ItemEntry(ItemKind.CHILD_RESULT, payload)])


def transition(
    store: Store,
    bus: EventBus,
    turn_id: str,
    to: TurnStatus,
    *,
    reason: str,
    prepare: Callable[[Connection, Turn], None] | None = None,
    approval_request_seq: int | Callable[[Connection, Turn], int] | None = None,
    budget_dimension: str | None = None,
) -> Turn:
    """Commit a legal transition with optional evidence, then publish its event.

    ``prepare`` receives the current turn and SQLite connection after validation.
    It can append related facts with the transaction helpers. Raising rolls back
    both those facts and the transition. It must use the connection directly.
    """

    def _commit(conn: Connection) -> tuple[Turn, Turn]:
        old = get_turn_tx(conn, turn_id)
        from_status = old.status if old is not None else ""
        if old is None or to not in TRANSITIONS[TurnStatus(from_status)]:
            raise IllegalTransition(turn_id=turn_id, from_status=from_status, to_status=to.value)
        if prepare is not None:
            prepare(conn, old)
        request_seq = approval_request_seq(conn, old) if callable(approval_request_seq) else approval_request_seq
        updated = write_status_tx(
            conn, old, to.value, reason=reason, approval_request_seq=request_seq, budget_dimension=budget_dimension,
        )
        if to != TurnStatus.RUNNING:
            _notify_parent_tx(conn, updated, reason)
        return old, updated

    old, updated = store.transact(_commit)
    bus.emit(TurnStatusChanged(
        turn_id=turn_id,
        thread_id=old.thread_id,
        from_status=old.status,
        to_status=to.value,
        reason=reason,
    ))
    return updated
