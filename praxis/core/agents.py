"""Praxis 子代理原语(设计 §5.13 四条已拍板语义;阶段4 T5;B2/B14 主战场)。

四条语义与本模块的对应:

1. **同库独立 thread**:子代理有自己的 thread_id/turn_id,items 写自己的
   thread,但库是父库(子工作区是独立目录时 Store 仍指向父库文件——
   composition.build_child_session 经 ``Store.db_path`` 绑定)。执行锁按子
   thread 独立持有(read_only 共享父工作区时锁文件同目录不同名;write 子
   工作区内独立锁文件族),sweep 覆盖全库。
2. **显式级联**:`cascade_for` 是级联的**唯一实现**(R-T5-2)——Session 终态
   路径(CANCELLED/FAILED)与 recovery sweep 路径(INTERRUPTED)都调它;
   级联是代码逻辑不是状态机语义(TRANSITIONS 零父子规则)。幂等:子已终态/
   已有未处理 cancel_request → 跳过;只到直接子,孙代逐跳自发收敛。
3. **resume 不连带子**:子 Session 是独立实例,父 resume(confirm=True) 只
   驱动本 turn;子有自己的 interrupted 标记需各自确认(结构成立,测试钉)。
4. **预算树结算**:grant = ``limits_merge_grant(requested, parent.remaining)``
   (B2:份额上限是算法,默认永不吸干父);任一有界维 grant ≤ 0 →
   ``ChildGrantError`` 拒 spawn。settle 是推导不是写:子根 turn 终态事实 →
   build_tree 折叠归还残额。interrupted/paused/running 子继续占用份额
   (R-T5-1:可被 resume 的子不能提前归还预算)。

spawn 序(brief 钉死):guard(父非终态/深度/总数/并发)→ build_tree(父) →
grant → provisioner.prepare(write;失败 → allocation 不写)→ 子 Session 构造
(先于事务:其 sweep 看不到尚未存在的子根 turn)→ **同一 BEGIN IMMEDIATE**
取子执行锁后写 child_allocation、子任务和根 turn → asyncio.create_task
把同一执行锁交给子 driver。driver task 持引用;wait 用
``asyncio.wait``——过期**不取消** driver(R-T5-4,旧 subagents.py:199-201
先例逐条移植)。

children 注册表 = child_allocation items 折叠(无表列);TurnResult 尾部注记
字段 ``children_summary`` 由 Session._execute 完成后经 ``children_summary``
折叠并入(零既有构造破坏)。

core 纯度:子 Session 工厂经 composition 注入(Session.child_session_factory),
本模块不 import composition/adapters;provisioner 只认识 protocol 结构签名。

阶段4 T6 收口:
- 数据形状(ChildHandle/ChildStatus/ChildSummary/ChildGrantError/
  ChildLimitError/AGENT_TOOL_NAMES)迁居 protocol.agents(工具面协议签名
  需要它们,tools 不 import core);本模块原样 re-export,既有调用方零改动。
- R-T5-7:并发/总数 guard 按 **session 全家族**计(旧 check_child_limits
  parity):折叠父 turn 根血统下所有 child_allocation(跨 turn/跨 thread),
  不是 per-turn;depth 仍按血统参数。
- ㉒:driver 收尾 shield——teardown 窗口内再来 cancel 不打断子 Session
  关闭(Store 写者线程必须收敛);manager.aclose 经 composition 挂进
  Session 收尾链(integrations)。
"""

from __future__ import annotations

import asyncio
import logging
import math
import os
import sqlite3
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Protocol
from uuid import uuid4

from praxis.core.approvals import pending_approval_summaries
from praxis.core.budget import (
    BUDGET_CAS_ATTEMPTS,
    BudgetTracker,
    FamilyBudgetSnapshot,
    close_model_claims,
    fold_turn_facts,
    protected_tail,
)
from praxis.core.compensation import close_unresolved, unknown_tool_results
from praxis.core.completion import ToolProof, child_disposition
from praxis.core.delivery import dispatch_results
from praxis.core.events import EventBus
from praxis.core.execution import resolve_execution_location, resolve_execution_location_tx, workspace_identity
from praxis.core.locks import ThreadBusy, ThreadExecutionLock, WorkspaceWriteLock, thread_execution_lock
from praxis.core.statemachine import TRANSITIONS, TurnStatus, transition
from praxis.protocol.agents import (
    AGENT_TOOL_NAMES,
    CHILD_ASSEMBLY_KEY,
    ChildActiveError,
    ChildGrantError,
    ChildHandle,
    ChildLimitError,
    ChildStateLabel,
    ChildStatus,
    ChildSummary,
    child_assembly_payload,
)
from praxis.protocol.budget import (
    ALLOCATION_SOURCES,
    SUBAGENT_LIMITS_DEFAULT,
    Limits,
    allocation_payload,
    cancel_request_payload,
    limits_payload,
)
from praxis.protocol.items import Item, ItemKind
from praxis.protocol.json import JsonValue
from praxis.protocol.tools import Tool
from praxis.protocol.workspaces import (
    ApplyResult,
    ChildWorkspaceProvisioner,
    ManagedChildWorkspace,
    ManagedChildWorkspaceProvisioner,
    WorkspaceInspection,
    WorkspaceMode,
)
from praxis.store.log import (
    ItemEntry,
    Store,
    append_items_tx,
    last_control_seq_tx,
    read_thread_allocations_tx,
    read_thread_items_tx,
    read_turn_items_tx,
    thread_tail_seq_tx,
    turn_has_item_tx,
)
from praxis.store.turns import Turn, create_turn_tx, get_turn, get_turn_tx

if TYPE_CHECKING:
    from praxis.core.session import Session

logger = logging.getLogger(__name__)

_STATUS_TO_LABEL: Final[Mapping[str, ChildStateLabel]] = {
    "running": "running",
    "paused": "paused",
    "interrupted": "interrupted",
    "completed": "done",
    "failed": "failed",
    "cancelled": "cancelled",
}


class ChildSessionFactory(Protocol):
    """composition 注入的子 Session 工厂结构签名(parent 由组合根闭包绑定)。

    内部仍调 build_session——Session 构造唯一点不破(CI 规则 7)。
    """

    def __call__(
        self,
        *,
        workspace: Path,
        thread_id: str,
        limits: Limits,
        tool_subset: Sequence[Tool],
        workspace_mode: WorkspaceMode,
    ) -> Session: ...


# ---------------------------------------------------------------------------
# children 注册表折叠(child_allocation items,无表列;读端 fail-open)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _AllocationRef:
    """一条 child_allocation 的身份读形(预算折叠在 core.budget,这里只取键)。"""

    allocation_id: str
    child_thread_id: str
    child_root_turn_id: str
    parent_turn_id: str
    workspace: str
    workspace_mode: str
    source: str


def _parse_ref(item: Item) -> _AllocationRef | None:
    payload = item.payload
    allocation_id = payload.get("allocation_id")
    child_thread_id = payload.get("child_thread_id")
    child_root_turn_id = payload.get("child_root_turn_id")
    if (
        not isinstance(allocation_id, str)
        or not allocation_id
        or not isinstance(child_thread_id, str)
        or not child_thread_id
        or not isinstance(child_root_turn_id, str)
        or not child_root_turn_id
    ):
        return None
    parent_turn_id = payload.get("parent_turn_id")
    workspace = payload.get("workspace")
    workspace_mode = payload.get("workspace_mode")
    return _AllocationRef(
        allocation_id=allocation_id,
        child_thread_id=child_thread_id,
        child_root_turn_id=child_root_turn_id,
        parent_turn_id=parent_turn_id if isinstance(parent_turn_id, str) else (item.turn_id or ""),
        workspace=workspace if isinstance(workspace, str) else "",
        workspace_mode=workspace_mode if isinstance(workspace_mode, str) else "read_only",
        source="memory" if payload.get("source") == "memory" else "model",
    )


def _allocation_refs(items: Sequence[Item], turn_id: str) -> tuple[_AllocationRef, ...]:
    """本 turn 的 child_allocation 折叠(注册表 = items,seq 升序;畸形跳过)。"""
    refs: list[_AllocationRef] = []
    for item in sorted(items, key=lambda entry: entry.seq):
        if item.kind != ItemKind.CHILD_ALLOCATION or item.turn_id != turn_id:
            continue
        ref = _parse_ref(item)
        if ref is not None:
            refs.append(ref)
    return tuple(refs)


def worker_limits(host: Mapping[str, int] | None, binding: Mapping[str, JsonValue] | None = None) -> dict[str, int]:
    """Old Turns inherit host defaults. A recorded ceiling can only tighten them."""
    limits = dict(SUBAGENT_LIMITS_DEFAULT)
    for recorded, source in ((False, host), (True, binding.get("subagent_limits") if binding else None)):
        if source is None:
            continue
        if not isinstance(source, Mapping):
            raise ValueError("invalid subagent limits")
        for name, value in source.items():
            if name not in limits:
                raise ValueError(f"unknown subagent limit: {name!r}")
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"subagent limit {name!r} must be a non-negative integer")
            limits[name] = min(value, limits[name]) if recorded else value
    return limits


def _family_usage(
    conn: sqlite3.Connection, root_thread_id: str, snapshot: FamilyBudgetSnapshot,
) -> tuple[tuple[str, ...], int]:
    """Return one parent Turn per model allocation, and the active count including maintenance."""
    pending = [root_thread_id]
    scanned: set[str] = set()
    allocations: dict[str, _AllocationRef] = {}
    while pending:
        thread = pending.pop()
        if thread in scanned:
            continue
        scanned.add(thread)
        snapshot.watch_thread(conn, thread)
        for item in read_thread_allocations_tx(conn, thread):
            ref = _parse_ref(item)
            if ref is not None and ref.child_thread_id != root_thread_id:
                allocations[ref.child_root_turn_id] = ref
                pending.append(ref.child_thread_id)
    active = 0
    for turn_id in allocations:
        turn = snapshot.watch_turn(conn, turn_id)
        if turn is None or TRANSITIONS[TurnStatus(turn.status)]:
            active += 1
    return tuple(ref.parent_turn_id for ref in allocations.values() if ref.source == "model"), active


# ---------------------------------------------------------------------------
# 级联唯一实现(R-T5-2)+ TurnResult 注记折叠
# ---------------------------------------------------------------------------


def cascade_for(store: Store, parent_thread_id: str, parent_turn_id: str) -> int:
    """Write idempotent cancellation requests for a parent's live children."""
    return store.transact(lambda conn: cascade_for_tx(conn, parent_thread_id, parent_turn_id))


def cascade_for_tx(conn: sqlite3.Connection, parent_thread_id: str, parent_turn_id: str) -> int:
    """Append child cancellation requests atomically with the parent transition."""
    cascaded = 0
    allocations = read_thread_allocations_tx(conn, parent_thread_id)
    for ref in _allocation_refs(allocations, parent_turn_id):
        turn = get_turn_tx(conn, ref.child_root_turn_id)
        if turn is None or turn.thread_id != ref.child_thread_id:
            continue
        if not TRANSITIONS[TurnStatus(turn.status)]:
            continue
        if last_control_seq_tx(conn, ref.child_root_turn_id, ItemKind.CANCEL_REQUEST):
            continue
        append_items_tx(
            conn,
            ref.child_thread_id,
            ref.child_root_turn_id,
            [
                ItemEntry(
                    kind=ItemKind.CANCEL_REQUEST,
                    payload=cancel_request_payload(source="parent", parent_turn_id=parent_turn_id),
                )
            ],
        )
        cascaded += 1
    return cascaded


def cancel_turn(
    store: Store, bus: EventBus, workspace: Path, thread_id: str, turn_id: str,
    *, parent_turn_id: str | None, task: asyncio.Task[Any] | None,
) -> str:
    """Use one cancellation protocol for roots and children, even after a restart."""
    request = ItemEntry(ItemKind.CANCEL_REQUEST, cancel_request_payload(source="user", parent_turn_id=parent_turn_id))

    def current(conn: sqlite3.Connection) -> Turn:
        turn = get_turn_tx(conn, turn_id)
        if turn is None:
            raise ValueError(f"unknown turn_id: {turn_id!r}")
        if turn.thread_id != thread_id:
            raise ValueError(f"turn {turn_id!r} belongs to a different thread ({turn.thread_id!r})")
        return turn

    def record(conn: sqlite3.Connection) -> TurnStatus:
        status = TurnStatus(current(conn).status)
        if not TRANSITIONS[status]:
            raise ValueError(f"turn {turn_id!r} is {status.value}; terminal turns cannot be cancelled")
        if not turn_has_item_tx(conn, turn_id, ItemKind.CANCEL_REQUEST):
            append_items_tx(conn, thread_id, turn_id, [request])
        return status

    def settle(conn: sqlite3.Connection, turn: Turn) -> None:
        if (
            turn.thread_id != thread_id
            or resolve_execution_location_tx(conn, turn, store.db_path).workspace != workspace
        ):
            raise ValueError("cancellation belongs to a different execution workspace")
        items = read_turn_items_tx(conn, turn_id)
        entries, _ = close_unresolved(items, {}, text_for="cancelled")
        entries.extend(close_model_claims(items))
        if not any(item.kind == ItemKind.CANCEL_REQUEST for item in items):
            entries.insert(0, request)
        if entries:
            append_items_tx(conn, thread_id, turn_id, entries)
        cascade_for_tx(conn, thread_id, turn_id)

    def settle_idle() -> bool:
        turn = store.snapshot(current)
        idle = (TurnStatus.PAUSED, TurnStatus.INTERRUPTED)
        if turn.status not in idle:
            return False
        if resolve_execution_location(store, turn).workspace != workspace:
            raise ValueError("cancellation belongs to a different execution workspace")
        try:
            ownership = thread_execution_lock(workspace, thread_id)
        except ThreadBusy:
            return False
        with ownership:
            if store.snapshot(current).status not in idle:
                return False
            transition(store, bus, turn_id, TurnStatus.CANCELLED, reason="cancelled_by_user", prepare=settle)
            return True

    if settle_idle():
        return "cancelled"
    status = store.transact(record)
    if status is TurnStatus.RUNNING and task is not None and not task.done():
        task.cancel()
        return "signalled"
    if status in (TurnStatus.PAUSED, TurnStatus.INTERRUPTED) and settle_idle():
        return "cancelled"
    return "queued"


def children_summary(store: Store, thread_id: str, turn_id: str) -> tuple[ChildSummary, ...]:
    def read(conn: sqlite3.Connection) -> tuple[ChildSummary, ...]:
        items = read_turn_items_tx(conn, turn_id)
        return children_summary_tx(conn, thread_id, items, tuple(dispatch_results(items)))
    return store.snapshot(read)


def children_summary_tx(
    conn: sqlite3.Connection, thread_id: str, items: Sequence[Item], receipts: Sequence[ToolProof],
) -> tuple[ChildSummary, ...]:
    summaries: list[ChildSummary] = []
    for item in items:
        if item.kind != ItemKind.CHILD_ALLOCATION or item.thread_id != thread_id or (ref := _parse_ref(item)) is None:
            continue
        integration = None
        if ref.workspace_mode == "write":
            integration, _ = child_disposition(receipts, item, ref.child_thread_id)
        row = conn.execute(
            "SELECT status FROM turns WHERE turn_id = ? AND thread_id = ?",
            (ref.child_root_turn_id, ref.child_thread_id),
        ).fetchone()
        state: ChildStateLabel = _STATUS_TO_LABEL.get(row[0], "running") if row else "running"
        summaries.append(
            ChildSummary(
                child_thread_id=ref.child_thread_id,
                child_root_turn_id=ref.child_root_turn_id,
                state=state,
                integration=integration,
            )
        )
    return tuple(summaries)


async def wait_for_child_activity(
    store: Store, thread_id: str, turn_id: str, *, timeout: float, after: int | None = None,
) -> tuple[ChildSummary, ...]:
    """Observe this turn's workers and wake on a state change or parent input.

    Read from the shared ledger so a resumed worker need not have a local driver.
    No locks or transactions are held across sleeps.
    """
    refs = [
        ref for ref in _allocation_refs(store.snapshot(lambda conn: read_thread_items_tx(
            conn, thread_id, turn_id=turn_id, kinds=(ItemKind.CHILD_ALLOCATION,),
        )), turn_id) if ref.source == "model"
    ]
    if not refs:
        return ()

    def observe(conn: sqlite3.Connection) -> tuple[tuple[ChildSummary, ...], int]:
        statuses = []
        for ref in refs:
            child = get_turn_tx(conn, ref.child_root_turn_id)
            if child is None or child.thread_id != ref.child_thread_id:
                raise ValueError("child allocation has no matching turn")
            statuses.append(ChildSummary(
                child.thread_id, child.turn_id, _STATUS_TO_LABEL[child.status],
            ))
        # Include thread-wide steering as well as turn-scoped controls. The
        # caller checks channel eligibility before consuming the new input.
        return tuple(statuses), thread_tail_seq_tx(conn, thread_id)

    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    initial, cursor = store.snapshot(observe)
    states, latest = initial, cursor
    while states == initial and latest <= (cursor if after is None else after):
        if not any(child.state == "running" for child in states):
            break
        remaining = deadline - loop.time()
        if remaining <= 0:
            break
        await asyncio.sleep(min(0.1, remaining))
        states, latest = store.snapshot(observe)
    return states


# ---------------------------------------------------------------------------
# SubagentManager
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class _Driver:
    """一个子的本进程驱动登记:task 持引用(wait 不取消),session 供收尾。"""

    session: Session
    task: asyncio.Task[Any]
    root_turn_id: str
    workspace: Path
    workspace_mode: WorkspaceMode
    policy_revision: str


@contextmanager
def _child_workspace_lease(
    workspace: Path | None,
    child_thread_id: str,
    reconcile: Callable[[Path, int], bool] | None,
    identity: tuple[int, int] | None = None,
) -> Iterator[int | None]:
    if workspace is None:
        yield None
        return
    try:
        entry = workspace.lstat()
    except FileNotFoundError:
        yield None
        return
    if workspace != workspace.resolve() or (
        identity is not None and (entry.st_dev, entry.st_ino) != identity
    ):
        raise ValueError("child workspace path no longer identifies its original directory")
    try:
        with thread_execution_lock(workspace, child_thread_id), WorkspaceWriteLock(workspace) as lock:
            if not lock.try_acquire():
                raise ChildActiveError("child workspace still has an active writer")
            root = os.fstat(lock.fd)
            if (root.st_dev, root.st_ino) != (entry.st_dev, entry.st_ino):
                raise ValueError("child workspace changed while acquiring child locks")
            if reconcile is not None and not reconcile(workspace, lock.fd):
                raise ChildActiveError("child workspace has an unresolved command")
            yield lock.fd
    except ThreadBusy as exc:
        raise ChildActiveError("child thread is still executing") from exc


def sweep_child_workspaces(
    workspace: Path,
    store: Store,
    provisioner: ManagedChildWorkspaceProvisioner,
    reconcile: Callable[[Path, int], bool],
) -> None:
    """Retry managed removals against the original database and child locks."""
    def has_allocation(candidate: ManagedChildWorkspace) -> bool:
        # Any claim matching either persisted child identity prevents orphan collection.
        return bool(store.read_child_allocations(candidate.child_root_turn_id, candidate.child_thread_id))

    for candidate in provisioner.cleanup_candidates(workspace, store.db_path):
        try:
            if not candidate.discard_requested and has_allocation(candidate):
                continue
            with _child_workspace_lease(
                candidate.lock_path, candidate.child_thread_id,
                reconcile if candidate.lock_path == candidate.workspace else None, candidate.workspace_identity,
            ) as descriptor:
                provisioner.cleanup(candidate, workspace_fd=descriptor, has_allocation=has_allocation)
        except ChildActiveError:
            continue
        except (OSError, RuntimeError, ValueError):
            logger.warning("managed child cleanup deferred for %s", candidate.workspace, exc_info=True)


class SubagentManager:
    """一个父 Session 的子代理编排面(T6 挂工具后生效;构造仅当工具表含 agent 工具)。

    ``limits_cfg`` 取用 ``dict(SUBAGENT_LIMITS_DEFAULT)`` 合并覆盖(不可变
    映射没有 .copy());未知键/负值/bool 边界拒绝(旧 child_limits 纪律)。
    """

    def __init__(
        self,
        *,
        parent: Session,
        store: Store,
        limits_cfg: Mapping[str, int] = SUBAGENT_LIMITS_DEFAULT,
        output_reserve: int | None = None,
        provisioner: ChildWorkspaceProvisioner | None = None,
        reconcile_workspace_writers: Callable[[Path, int], bool] | None = None,
        save_bundle: Callable[[bytes], str] | None = None,
    ) -> None:
        self.parent = parent
        self._store = store
        self._output_reserve = output_reserve
        self._provisioner = provisioner
        self._reconcile_workspace_writers = reconcile_workspace_writers
        self._save_bundle = save_bundle
        self._limits = worker_limits(limits_cfg)
        self._drivers: dict[str, _Driver] = {}

    def worker_state(self, conn: sqlite3.Connection, turn: Turn) -> tuple[int, int]:
        """One narrow advisory read. Admission still observes the entire family transactionally."""
        limits = worker_limits(self._limits, turn.binding)
        # Keep the current family row outermost. Reordering this join by kind alone
        # repeatedly scans every allocation in the database for each descendant.
        usage = conn.execute("""
            WITH RECURSIVE family(thread, child, parent, source) AS (
                SELECT ?, NULL, NULL, NULL
                UNION
                SELECT json_extract(i.payload, '$.child_thread_id'),
                       json_extract(i.payload, '$.child_root_turn_id'),
                       coalesce(json_extract(i.payload, '$.parent_turn_id'), i.turn_id),
                       json_extract(i.payload, '$.source')
                FROM family f CROSS JOIN items i ON i.thread_id = f.thread AND i.kind = ?
            )
            SELECT f.parent, f.source, t.status
            FROM family f LEFT JOIN turns t ON t.turn_id = f.child
            WHERE f.child IS NOT NULL AND f.thread != ?
        """, (self.parent.thread_id, ItemKind.CHILD_ALLOCATION, self.parent.thread_id))
        total = assigned = active = 0
        for parent, source, status in usage:
            if source != "memory":
                total += 1
                assigned += parent == turn.turn_id
            if status is None or TRANSITIONS[TurnStatus(status)]:
                active += 1
        slots = min(limits["max_total"] - total, limits["max_concurrent"] - active)
        return (max(0, slots) if limits["max_depth"] else 0), assigned

    # -- spawn ----------------------------------------------------------------

    async def spawn(
        self,
        task: str,
        *,
        context_summary: str = "",
        requested: Limits | None = None,
        workspace_mode: WorkspaceMode = "read_only",
        depth: int = 0,
        source: str = "model",
        parent_turn_id: str | None = None,
        maintenance_purpose: str | None = None,
        observe_maintenance: Callable[[sqlite3.Connection, FamilyBudgetSnapshot], None] | None = None,
        register_maintenance: Callable[[sqlite3.Connection, str], bool] | None = None,
    ) -> ChildHandle:
        """分配份额并启动一个子代理(序见模块 docstring;guard 先于任何写入)。

        T11:``source="memory"`` = memory maintenance 子分配(唯一 spawn 原语,
        不开第二条路径)。差异仅三点:锚 turn 经 ``parent_turn_id`` 显式给定
        且**允许终态**(Q6:维护在源 turn 完成后学习);子工具表为空(旧
        bounded tool-free maintenance turn parity);binding 记
        ``memory_maintenance``/``maintenance_purpose``(stage 答案崩溃复用
        与选源跳过消费)。份额仍走 ``limits_merge_grant`` **无例外规则**
        (R-PF-5):父无限 → grant=requested parity;父有界 → 份额截断,
        不足 ChildGrantError 由调用方 retry_after 重试。
        """
        if source not in ALLOCATION_SOURCES:
            raise ValueError(f"unknown allocation source: {source!r} (expected model/memory)")
        inherited: dict[str, JsonValue] = {}
        if source == "memory":
            if parent_turn_id is None:
                raise ValueError("source='memory' requires parent_turn_id (the terminal anchor turn)")
            if not maintenance_purpose:
                raise ValueError("source='memory' requires a non-empty maintenance_purpose")
            if workspace_mode != "read_only":
                raise ValueError("memory maintenance children must be read_only")
            anchor = get_turn(self._store, parent_turn_id)
            if anchor is None or TRANSITIONS[TurnStatus(anchor.status)]:
                raise ChildLimitError(f"memory anchor {parent_turn_id!r} must be terminal")
            location = resolve_execution_location(self._store, anchor)
            if location.workspace != self.parent.workspace or location.child_assembly is not None:
                raise ChildLimitError(f"memory anchor {parent_turn_id!r} is outside this root workspace")
            parent_thread_id = location.thread_id
            limits = worker_limits(self._limits, anchor.binding)
        else:
            if observe_maintenance is not None or register_maintenance is not None:
                raise ValueError("maintenance callbacks require a memory allocation")
            if parent_turn_id is not None:
                raise ValueError("parent_turn_id override is only valid for source='memory'")
            parent_thread_id = self.parent.thread_id
            parent_turn_id = self.parent.active_turn_id
            if parent_turn_id is None:
                raise RuntimeError("spawn requires an executing parent turn (called outside turn execution)")
            parent_turn = get_turn(self._store, parent_turn_id)
            if parent_turn is None or not TRANSITIONS[TurnStatus(parent_turn.status)]:
                raise ChildLimitError(f"parent turn {parent_turn_id!r} is terminal; cannot spawn children")
            limits = worker_limits(self._limits, parent_turn.binding)
            for key in ("model", "model_alias", "reasoning_effort", "tool_mode"):
                if key in parent_turn.binding:
                    inherited[key] = parent_turn.binding[key]
        if isinstance(depth, bool) or not isinstance(depth, int) or depth < 0:
            raise ValueError("depth must be a non-negative integer")
        if depth + 1 > limits["max_depth"]:
            raise ChildLimitError(
                f"subagent depth limit exceeded (max_depth={limits['max_depth']})"
            )
        tracker = BudgetTracker(
            store=self._store,
            thread_id=parent_thread_id,
            turn_id=parent_turn_id,
            root_limits=self.parent.turn_budget_limits(parent_turn_id),
            unit_costs=self.parent.unit_costs,
        )

        def observe_family(conn: sqlite3.Connection, snapshot: FamilyBudgetSnapshot) -> None:
            anchor = snapshot.watch_turn(conn, parent_turn_id)
            if anchor is None or anchor.thread_id != parent_thread_id:
                raise ChildLimitError(f"parent turn {parent_turn_id!r} is unavailable")
            active_anchor = bool(TRANSITIONS[TurnStatus(anchor.status)])
            if source == "model" and not active_anchor:
                raise ChildLimitError(f"parent turn {parent_turn_id!r} is terminal; cannot spawn children")
            if source == "memory" and (
                active_anchor or resolve_execution_location_tx(conn, anchor, self._store.db_path) != location
            ):
                raise ChildLimitError(f"memory anchor {parent_turn_id!r} changed")
            if observe_maintenance is not None:
                observe_maintenance(conn, snapshot)
            parents, active = _family_usage(conn, snapshot.root_thread_id, snapshot)
            if source == "model" and len(parents) >= limits["max_total"]:
                raise ChildLimitError(
                    f"subagent total count limit exceeded (max_total={limits['max_total']})"
                )
            if active >= limits["max_concurrent"]:
                raise ChildLimitError(
                    f"subagent concurrent limit exceeded (max_concurrent={limits['max_concurrent']})"
                )

        def preview_grant() -> tuple[Limits, FamilyBudgetSnapshot]:
            candidate, observed = tracker.child_grant(requested, observe_family)
            prices = self.parent.unit_costs
            if candidate.cost_micros is not None and (prices is None or prices.is_zero):
                raise ChildGrantError("pricing_unavailable: child cost limit requires configured model prices")
            for dimension in fields(candidate):
                value = getattr(candidate, dimension.name)
                if value is not None and value <= 0:
                    raise ChildGrantError(
                        f"parent budget exhausted in dimension {dimension.name!r}; no child share available"
                    )
            # The first ordinary request must reserve the configured output
            # plus a nonempty prompt. Actual wire admission remains authoritative.
            if source == "model" and candidate.tokens is not None and self._output_reserve is not None:
                usable = candidate.tokens - protected_tail(candidate.tokens)
                if usable <= self._output_reserve:
                    raise ChildGrantError(
                        f"child grant leaves {usable} usable tokens before input, "
                        f"but each request reserves {self._output_reserve} output tokens. "
                        "Keep required limits. Omit only a discretionary max_tokens cap or work locally."
                    )
            return candidate, observed

        grant, observed = preview_grant()
        child_thread_id = uuid4().hex
        child_root_turn_id = uuid4().hex
        allocation_id = uuid4().hex
        factory = self.parent.child_session_factory
        if factory is None:
            raise RuntimeError("child session factory not wired (composition.build_session)")
        preparation = ExitStack()
        provisioner = self._provisioner
        if workspace_mode == "write":
            if provisioner is None:
                raise ValueError(
                    "workspace_mode='write' requires a ChildWorkspaceProvisioner "
                    "(not wired before T7); use read_only or inject a provisioner"
                )
            # prepare 失败 → 异常传播,allocation 不写(T7 序)。
            if isinstance(provisioner, ManagedChildWorkspaceProvisioner):
                child_workspace = preparation.enter_context(provisioner.prepare_for_allocation(
                    self.parent.workspace, child_thread_id, parent_db=self._store.db_path,
                    child_root_turn_id=child_root_turn_id, allocation_id=allocation_id,
                ))
            else:
                child_workspace = provisioner.prepare(self.parent.workspace, child_thread_id, workspace_mode)
        else:
            # read_only 共享父工作区;权限收窄(intersection + 拒 WRITE/
            # DESTRUCTIVE)在 build_child_session 构造期完成。
            child_workspace = self.parent.workspace
        # 结构深度门:子工具表 = 父表减 agent 五件(T6 挂工具后生效)。
        # T11:maintenance 子工具表为空(旧 tool-free bounded turn parity)。
        tool_subset = (
            ()
            if source == "memory"
            else tuple(tool for name, tool in self.parent.tools.items() if name not in AGENT_TOOL_NAMES)
        )
        binding: dict[str, JsonValue] = {
            **inherited,
            "parent_turn_id": parent_turn_id,
            "root_turn_id": child_root_turn_id,
            "depth": depth + 1,
            "workspace_identity": workspace_identity(Path(child_workspace)),
        }
        # R-FINAL-C1:子装配身份钉进子根 turn binding——跨进程/CLI 裸 resume
        # 经 build_child_session 等价装配重建子身份(ceiling/persist_always/
        # db_path 路由)的唯一事实源。绝对路径化:resume 侧不依赖打开时 cwd。
        binding[CHILD_ASSEMBLY_KEY] = child_assembly_payload(
            workspace_mode=workspace_mode,
            workspace=str(Path(child_workspace).resolve()),
            parent_db_path=str(Path(self.parent.store.db_path).resolve()),
            parent_workspace=str(Path(self.parent.workspace).resolve()),
        )
        if source == "memory":
            binding["memory_maintenance"] = True
            binding["maintenance_purpose"] = maintenance_purpose

        text = f"{context_summary}\n\n{task}" if context_summary else task

        def _tx(conn: sqlite3.Connection) -> bool:
            # Compare the observed scope before this transaction appends its own facts.
            if register_maintenance is not None and not register_maintenance(conn, child_root_turn_id):
                return False
            payload = allocation_payload(
                allocation_id=allocation_id,
                parent_turn_id=parent_turn_id,
                child_thread_id=child_thread_id,
                child_root_turn_id=child_root_turn_id,
                workspace_mode=workspace_mode,
                workspace=str(child_workspace),
                grant=grant,
                requested=requested,
                source=source,
            )
            append_items_tx(
                conn,
                parent_thread_id,
                parent_turn_id,
                [ItemEntry(kind=ItemKind.CHILD_ALLOCATION, payload=payload)],
            )
            append_items_tx(
                conn, child_thread_id, child_root_turn_id,
                [ItemEntry(kind=ItemKind.USER_MESSAGE, payload={"text": text})],
            )
            create_turn_tx(
                conn, turn_id=child_root_turn_id, thread_id=child_thread_id,
                binding={**binding, "budget": limits_payload(grant)},
            )
            return True

        ownership: ThreadExecutionLock | None = None
        child_session: Session | None = None
        admitted = False
        started = False
        try:
            for attempt in range(BUDGET_CAS_ATTEMPTS):
                # 构造及执行锁都在写事务外，冲突时按新份额重建。
                if attempt:
                    grant, observed = preview_grant()
                child_session = factory(
                    workspace=child_workspace,
                    thread_id=child_thread_id,
                    limits=grant,
                    tool_subset=tool_subset,
                    workspace_mode=workspace_mode,
                )
                ownership = child_session.claim_execution()
                self._store.ensure_thread(child_thread_id)
                if tracker.commit_if_current(observed, _tx):
                    admitted = True
                    preparation.close()
                    break
                ownership.close()
                ownership = None
                await child_session.aclose()
                child_session = None
            else:
                raise ChildGrantError("budget changed during child allocation")

            assert child_session is not None and ownership is not None
            claim = ownership
            owned_session = child_session

            async def drive() -> None:
                nonlocal started
                started = True
                try:
                    await self._drive(owned_session, child_root_turn_id, claim)
                finally:
                    claim.close()

            driver = drive()
            try:
                driver_task = asyncio.create_task(driver, name=f"child:{child_root_turn_id}")
            except BaseException:
                driver.close()
                raise
        except BaseException:
            if ownership is not None:
                ownership.close()
            if child_session is not None:
                try:
                    await child_session.aclose()
                except Exception:  # noqa: BLE001 — 收尾容忍,不掩盖原始异常
                    logger.warning("child session teardown after failed spawn failed", exc_info=True)
            preparation.close()
            if not admitted and workspace_mode == "write" and provisioner is not None:
                try:
                    self._discard_workspace(provisioner, child_workspace, child_thread_id, allocation_id)
                except Exception:  # noqa: BLE001 — 保留原准入失败
                    logger.warning("child worktree teardown after failed spawn failed", exc_info=True)
            raise
        finally:
            preparation.close()
        self._drivers[child_thread_id] = _Driver(
            session=child_session,
            task=driver_task,
            root_turn_id=child_root_turn_id,
            workspace=child_workspace,
            workspace_mode=workspace_mode,
            policy_revision=child_session.permissions.policy.revision,
        )
        def on_driver_done(finished: asyncio.Task[None]) -> None:
            # Cancellation before the coroutine starts skips its finally block.
            if not started:
                claim.close()
                child_session.close()
            if not finished.cancelled():
                finished.exception()

        driver_task.add_done_callback(on_driver_done)
        # 保留既有调度顺序，让子 driver 先起步。
        await asyncio.sleep(0)
        return ChildHandle(
            child_thread_id=child_thread_id,
            child_root_turn_id=child_root_turn_id,
            allocation_id=allocation_id,
            workspace=child_workspace,
            workspace_mode=workspace_mode,
            grant=grant,
        )

    async def _drive(
        self, session: Session, root_turn_id: str, ownership: ThreadExecutionLock
    ) -> None:
        """driver task 本体:驱动子 session 执行预创建的根 turn,收尾关子 Session。

        turn 级失败已由 run_turn 错误边界收敛为 FAILED;这里只兜装配级异常。
        子 Session 的 Store 是独立实例(同库文件),driver 结束即关闭——
        不留写者线程孤儿;wait/send 经 manager 的 store 重建事实。

        ㉒ 收尾竞态承重:teardown 经 shield 独立 task 执行——request_cancel/
        aclose 读 RUNNING 后子恰终结时,后续 cancel 落在 teardown 窗口也不
        打断子 Session 关闭(否则 Store 写者线程成孤儿)。driver 在 teardown
        完成前绝不结束;期间收到的 cancel 记下来,收尾完成后重抛保持 task
        的 cancelled 结局。manager.aclose 的 gather 因此等到完整收敛。
        """
        try:
            await session.drive_owned(root_turn_id, ownership)
        except Exception:  # noqa: BLE001 — driver 边界:不上抛,只记日志
            logger.exception("child driver for turn %s failed", root_turn_id)
        finally:
            closer = asyncio.ensure_future(session.aclose())
            cancelled = False
            while not closer.done():
                try:
                    await asyncio.shield(closer)
                except asyncio.CancelledError:
                    cancelled = True
                except Exception:  # noqa: BLE001 — 收尾容忍(与 Session._close_runtime 同语义)
                    logger.warning("child session teardown failed", exc_info=True)
                    break
            if cancelled:
                raise asyncio.CancelledError

    # -- wait/send/request_cancel ----------------------------------------------

    async def wait(
        self, child_thread_id: str, *, timeout: float = 10.0, maintenance_anchor: str | None = None
    ) -> ChildStatus:
        """等子终结(或超时如实返回当前状态);timeout 钳到 0..60。

        旧 subagents.py:199-201 先例逐条移植:asyncio.wait 过期**不取消**
        driver——子继续跑,父只是不再等(R-T5-4)。
        """
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout):
            raise ValueError("wait timeout must be a finite number")
        clamped = max(0.0, min(60.0, float(timeout)))
        ref = self._ref_for(child_thread_id, maintenance_anchor=maintenance_anchor)
        driver = self._drivers.get(child_thread_id)
        if clamped:
            loop = asyncio.get_running_loop()
            deadline = loop.time() + clamped
            if driver is not None and not driver.task.done():
                # asyncio.wait never cancels the driver when a wait expires.
                await asyncio.wait({driver.task}, timeout=clamped)
            # After a reopen or independent child resume the old driver is
            # absent or finished. Observe the same durable turn until deadline.
            while (remaining := deadline - loop.time()) > 0:
                turn = get_turn(self._store, ref.child_root_turn_id)
                if turn is None or turn.status != TurnStatus.RUNNING:
                    break
                await asyncio.sleep(min(0.1, remaining))
        return self._child_status(ref)

    async def wait_any(self, *, timeout: float = 10.0) -> tuple[ChildSummary, ...]:
        turn_id = self.parent.active_turn_id
        if turn_id is None:
            raise ValueError("wait_any requires an executing parent turn")
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout):
            raise ValueError("wait timeout must be a finite number")
        return await wait_for_child_activity(
            self._store, self.parent.thread_id, turn_id, timeout=max(0.0, min(60.0, timeout)),
        )

    async def send(self, child_thread_id: str, message: str) -> None:
        """Queue input for the allocated turn, atomically with its liveness check."""
        ref = self._ref_for(child_thread_id)

        def steer(conn: sqlite3.Connection) -> None:
            child = get_turn_tx(conn, ref.child_root_turn_id)
            if (child is None or child.thread_id != child_thread_id
                    or child.status not in (TurnStatus.RUNNING, TurnStatus.PAUSED)
                    or last_control_seq_tx(conn, child.turn_id, ItemKind.CANCEL_REQUEST)):
                raise ValueError("child is no longer accepting input")
            append_items_tx(conn, child_thread_id, child.turn_id, [
                ItemEntry(kind=ItemKind.STEERING, payload={"text": message}),
            ])

        self._store.transact(steer)

    def request_cancel(self, child_thread_id: str) -> str:
        """Cancel an active driver or settle a paused child under its own thread claim."""
        ref = self._ref_for(child_thread_id)
        driver = self._drivers.get(child_thread_id)
        return cancel_turn(
            self._store, EventBus(), Path(ref.workspace), ref.child_thread_id, ref.child_root_turn_id,
            parent_turn_id=ref.parent_turn_id, task=driver.task if driver else None,
        )

    async def aclose(self) -> None:
        """Stop local child drivers and wait for their Sessions to release ownership."""
        tasks = [driver.task for driver in self._drivers.values() if not driver.task.done()]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    # -- integrate 交付面(T8)-------------------------------------------------

    def _integration_target(
        self, child_thread_id: str
    ) -> tuple[_AllocationRef, ChildWorkspaceProvisioner]:
        """integrate 三动作共用前置:write 子 + provisioner 接线 + 子终态。

        子须终态(completed/failed/cancelled;旧 child_workspaces parity):
        running/paused/interrupted 都拒——子工作区还在被消费时绝不 diff/apply/
        discard。读不到子 turn 保守拒绝(fail-open 同 _child_is_active 方向)。
        read_only 子/provisioner 未接线抛 ValueError(工具面如实上抛,管道
        唯一归一 tool_error,不发明第二套错误码)。
        """
        ref = self._ref_for(child_thread_id)
        if ref.workspace_mode != "write":
            raise ValueError(
                f"child {child_thread_id!r} is read_only; only write-mode children "
                "have an isolated workspace to integrate"
            )
        provisioner = self._provisioner
        if provisioner is None:
            raise ValueError(
                "write-mode child workspace provisioner is not wired; cannot integrate"
            )
        turn = get_turn(self._store, ref.child_root_turn_id)
        if turn is None or TRANSITIONS[TurnStatus(turn.status)]:
            raise ChildActiveError(
                f"child {child_thread_id!r} is still active; integrate requires a "
                "terminal child (completed/failed/cancelled)"
            )
        return ref, provisioner

    def _inspect_child(
        self, ref: _AllocationRef, provisioner: ChildWorkspaceProvisioner, paths: Sequence[str] | None,
        read_allowed: Callable[[Path], bool] | None, *, compare_parent: bool = False,
    ) -> WorkspaceInspection:
        workspace = Path(ref.workspace)
        if isinstance(provisioner, ManagedChildWorkspaceProvisioner):
            return provisioner.inspect(
                workspace, paths=paths, read_allowed=read_allowed, allocation_id=ref.allocation_id,
                compare_parent=self.parent.workspace if compare_parent else None,
            )
        return provisioner.inspect(workspace, paths=paths, read_allowed=read_allowed)

    def integrate_inspect(
        self, child_thread_id: str, *, paths: Sequence[str] | None = None,
        read_allowed: Callable[[Path], bool] | None = None,
    ) -> WorkspaceInspection:
        """子工作区变更的有界读面(路径集/双方 sha 表/≤200_000 预览)。"""
        ref, provisioner = self._integration_target(child_thread_id)
        inspection = self._inspect_child(ref, provisioner, paths, read_allowed, compare_parent=True)
        if inspection.bundle is not None and self._save_bundle is not None:
            digest = self._save_bundle(inspection.bundle)
            return replace(inspection, bundle_artifact=f"artifact://{digest}")
        return inspection

    def integrate_apply(
        self, child_thread_id: str, *, paths: Sequence[str] | None = None,
        bundle_id: str | None = None, workspace_fd: int | None = None,
        read_allowed: Callable[[Path], bool] | None = None, write_allowed: Callable[[Path], bool] | None = None,
    ) -> ApplyResult:
        """Apply the inspected selection and retain its evidence through any conflict."""
        ref, provisioner = self._integration_target(child_thread_id)
        if not bundle_id:
            raise ValueError("inspect the selected child paths first and supply the reviewed bundle_id")
        workspace = Path(ref.workspace)
        # A terminal turn may still own a background command. Freeze the raw
        # bytes only after reconciling writers, just as for explicit discard.
        with _child_workspace_lease(workspace, child_thread_id, self._reconcile_workspace_writers) as fd:
            if fd is None:
                raise ValueError("child workspace no longer exists")
            inspection = self._inspect_child(ref, provisioner, paths, read_allowed)
            bundle = inspection.bundle if inspection.bundle is not None else provisioner.diff(workspace, paths=paths)
        if inspection.bundle_id != bundle_id:
            raise ValueError("child workspace bundle changed; inspect the selected paths again")
        previous = (
            item.payload.get("metadata")
            for item in self._store.read_items(self.parent.thread_id)
            if item.kind == ItemKind.TOOL_RESULT
            and item.payload.get("tool_name") == "integrate_child_workspace"
            and item.payload.get("status") == "ok"
        )
        if not any(
            isinstance(metadata, Mapping) and metadata.get("action") == "inspect"
            and metadata.get("child_thread_id") == child_thread_id and metadata.get("bundle_id") == bundle_id
            for metadata in previous
        ):
            raise ValueError("inspect the selected child bundle before applying it")
        artifact = None
        if inspection.bundle is not None and self._save_bundle is not None:
            artifact = f"artifact://{self._save_bundle(bundle)}"
        applied = provisioner.apply(
            self.parent.workspace, bundle, preimages=inspection.preimages,
            workspace_fd=workspace_fd, write_allowed=write_allowed,
            exact_targets=True,
        )
        return replace(applied, bundle_artifact=artifact)

    def integrate_discard(self, child_thread_id: str) -> None:
        """Discard a terminal child's workspace using its persisted allocation."""
        ref, provisioner = self._integration_target(child_thread_id)
        self._discard_workspace(provisioner, Path(ref.workspace), child_thread_id, ref.allocation_id)

    def _discard_workspace(
        self, provisioner: ChildWorkspaceProvisioner, workspace: Path, child_thread_id: str, allocation_id: str,
    ) -> None:
        managed = provisioner if isinstance(provisioner, ManagedChildWorkspaceProvisioner) else None
        parent_db, parent = self._store.db_path, self.parent.workspace
        lock_path: Path | None = workspace
        identity: tuple[int, int] | None = None
        if managed is not None:
            candidate = next((
                entry for entry in managed.cleanup_candidates(parent, parent_db)
                if entry.workspace == workspace and entry.child_thread_id == child_thread_id
                and entry.allocation_id == allocation_id
            ), None)
            if candidate is None:
                if os.path.lexists(workspace):
                    raise ValueError("cannot prove ownership of the original child workspace")
                return
            lock_path, identity = candidate.lock_path, candidate.workspace_identity
        reconcile = self._reconcile_workspace_writers if lock_path == workspace else None
        with _child_workspace_lease(lock_path, child_thread_id, reconcile, identity) as descriptor:
            if managed is not None:
                managed.discard_managed(
                    parent, workspace, parent_db=parent_db, allocation_id=allocation_id, workspace_fd=descriptor,
                )
            elif descriptor is not None:
                provisioner.discard(workspace)

    # -- 内部重建 --------------------------------------------------------------

    def _ref_for(self, child_thread_id: str, *, maintenance_anchor: str | None = None) -> _AllocationRef:
        """Resolve an allocation from the parent thread or the supplied maintenance anchor."""
        items = (
            self._store.read_items(self.parent.thread_id)
            if maintenance_anchor is None
            else self._store.read_turn_items(maintenance_anchor)
        )
        for item in items:
            if item.kind != ItemKind.CHILD_ALLOCATION:
                continue
            if item.payload.get("child_thread_id") != child_thread_id:
                continue
            ref = _parse_ref(item)
            if ref is not None and ref.source == ("model" if maintenance_anchor is None else "memory"):
                return ref
        raise ValueError(f"unknown child thread {child_thread_id!r} (no allocation in parent thread)")

    def _child_status(self, ref: _AllocationRef) -> ChildStatus:
        """从 append-only 事实重建子的展示面(不依赖子 Session 实例存活)。"""
        turn, items = self._store.snapshot(lambda conn: (
            get_turn_tx(conn, ref.child_root_turn_id), read_turn_items_tx(conn, ref.child_root_turn_id),
        ))
        if turn is None or turn.thread_id != ref.child_thread_id:
            raise ValueError("child allocation has no matching turn")
        state = _STATUS_TO_LABEL[turn.status]
        reason = next((i.payload.get("reason") for i in reversed(items) if i.kind == ItemKind.TURN_STATUS), "")
        conclusion = ""
        for item in reversed(items):
            if state == "done" and item.kind == ItemKind.MODEL_RESPONSE:
                content = item.payload.get("content")
                if isinstance(content, str):
                    conclusion = content
                break
        driver = self._drivers.get(ref.child_thread_id)
        # 跨进程/重启后无 driver:revision 未知 → 空串(无决策匹配,待批全量
        # 呈现——展示面 fail-open,不藏待批项)。
        revision = driver.policy_revision if driver is not None else ""
        facts = fold_turn_facts(items, unit_costs=self.parent.unit_costs)
        return ChildStatus(
            state=state,
            conclusion=conclusion,
            pending_approvals=pending_approval_summaries(items, policy_revision=revision),
            unknown_calls=tuple(unknown_tool_results(items)),
            steps_used=facts.steps,
            cost_used=facts.cost_micros,
            workspace=ref.workspace,
            reason=reason if isinstance(reason, str) else "",
            child_root_turn_id=turn.turn_id,
        )
