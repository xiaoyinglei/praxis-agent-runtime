"""预算树:事实折叠、子份额占用与 admission 判据(设计 §5.5;阶段4 T2)。

预算树从 append-only 事实派生。准入使用 SQLite 增量投影，纯函数折叠仍可用于
恢复、历史查询和验证。事实来源包括：
- tokens/cost 来自 ``model_response.payload.usage`` 与 ``summary.payload.usage``;
- steps 是声明轮计数(见 ``fold_turn_facts`` docstring,控制器裁决 R-PF-4);
- web/browser 请求数来自 ``tool_result`` 与未闭合的 web ``tool_call``;
- 父 ``budget_extension`` 增量折叠进 limits;
- 子 ``child_allocation`` 按 ``child_reader(child_thread_id)`` 读子线程事实,子根
  turn 的终态 turn_status 决定份额是否归还——**settle 是推导不是写**(无 settle
  item,守恒由"事实只增"保证)。

模型预留、派发与结算是 append-only 事实。预算占用包括未结算的可计费派发，
收到真实用量时原子替换预留。子节点超出原始 grant 的占用才消耗祖先的额外余量。

core 纯度:本模块零 adapter 依赖;``store`` 只在 ``build_tree``/``BudgetTracker``
经参数注入读取。
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from sqlite3 import Connection
from typing import Final, Literal
from uuid import uuid4

from praxis.core.compensation import unclosed_windows
from praxis.core.context import pair_tool_results
from praxis.core.execution import has_child_binding
from praxis.protocol.agents import ROOT_WORKSPACE_KEY
from praxis.protocol.budget import BUDGET_CONTENTION_REASON, Limits, limits_from_payload, limits_merge_grant
from praxis.protocol.budget_facts import (
    BUDGET_DIMENSIONS,
    CLAIM_ID,
    MODEL_DIMENSIONS,
    WEB_BROWSER_CLAIM,
    billable_web_result,
    browser_render,
    charged_browser,
    extend_limits,
    extension_delta,
    nonneg_int,
    parse_allocation,
    usage_component,
)
from praxis.protocol.budget_facts import (
    WEB_DISPATCH_ACCOUNTING as WEB_DISPATCH_ACCOUNTING,
)
from praxis.protocol.budget_facts import (
    WEB_REQUEST_BUDGET_EXCEEDED as WEB_REQUEST_BUDGET_EXCEEDED,
)
from praxis.protocol.budget_facts import (
    WEB_TOOL_NAMES as WEB_TOOL_NAMES,
)
from praxis.protocol.budget_facts import (
    UsageFacts as UsageFacts,
)
from praxis.protocol.budget_facts import (
    estimate_cost as estimate_cost,
)
from praxis.protocol.items import Item, ItemKind
from praxis.protocol.json import JsonValue
from praxis.protocol.models import CostMicros, Usage, WireRequest
from praxis.protocol.retry import ModelDispatchRefusedError, ModelFailure, proven_not_sent
from praxis.store.budget import latest_budget_cancel_tx
from praxis.store.budget_projection import CurrentBudget, current_budget_tx, register_budget_tariff_tx
from praxis.store.log import (
    AppendedItem,
    ItemEntry,
    Store,
    append_items_tx,
    last_control_seq_tx,
    read_child_allocations_tx,
    read_model_settlement_tx,
    thread_tail_seq_tx,
)
from praxis.store.turns import Turn, get_turn_tx

# 子分配的生命周期标签。终态只表达"份额结算完毕",失败原因仍看子 turn 的
# turn_status.reason(本模块不复制该信息)。
type ChildState = Literal["active", "done", "cancelled", "interrupted"]

_PROTECTED_TAIL_CAP: Final[int] = 8_192
BUDGET_CAS_ATTEMPTS: Final[int] = 5

type BudgetInputMeasure = Callable[[WireRequest], tuple[int, str]]

# 子根 turn 的终态 → 份额结算标签。failed 与 completed 都表示"不再消耗",
# 结算语义相同;cancelled 保留独立标签供调用方区分(设计 §5.13 级联取消)。
_CHILD_TERMINAL_STATES: Final[Mapping[str, ChildState]] = {
    "completed": "done",
    "failed": "done",
    "cancelled": "cancelled",
}


# ---------------------------------------------------------------------------
# 数据形状
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class ChildAllocation:
    """一条 ``child_allocation`` 事实的折叠结果。

    ``grant`` 是 spawn 时按份额公式定下的上限(写端事实);``used`` 不是 payload
    字段,而是本模块按 child_reader 读到的子树事实算出的**推导量**。state 由子根
    turn 的最后 turn_status 决定;读不到子事实时保守 ``active``(份额全额占用)。
    """

    allocation_id: str
    child_thread_id: str
    child_root_turn_id: str
    grant: Limits
    source: str
    state: ChildState
    used: UsageFacts = field(default_factory=UsageFacts)
    reserved: UsageFacts = field(default_factory=UsageFacts)


@dataclass
class BudgetNode:
    """一个 turn 的预算节点。

    ``used`` 含本人事实与全部子分配子树的已用事实(守恒:``exposure = used +
    reserved``);``reserved`` 只含 state=active 子分配的未用份额。``unit_costs``
    是 admission 的 fail-closed 判据所需元数据,不是事实账的一部分。
    """

    turn_id: str
    limits: Limits
    used: UsageFacts
    children: dict[str, ChildAllocation] = field(default_factory=dict)
    under_accounted: bool = False
    unit_costs: CostMicros | None = None

    @property
    def reserved(self) -> UsageFacts:
        """Σ active 子分配的 grant−已用(逐维下钳 ≥0)。"""
        return _reserved(self.children)[0]


@dataclass(frozen=True, slots=True)
class Admission:
    """一次 dispatch 的准入结论;reason 只在拒绝时非空。

    ``dimension``(R-T3-6)是拒绝时的耗尽维名(tokens/cost_micros/steps/
    web_requests/browser_requests;pricing_unavailable 归 cost_micros)——
    供上层(CLI 文案)点名耗尽维与对应补预算出路;放行时恒 None。
    """

    allowed: bool
    reason: str = ""
    dimension: str | None = None


def _model_claim_facts(items: Sequence[Item]) -> tuple[dict[str, Item], set[str], dict[str, Item]]:
    claims: dict[str, Item] = {}
    started: set[str] = set()
    settled: dict[str, Item] = {}
    for item in items:
        claim_id = item.payload.get(CLAIM_ID)
        if not isinstance(claim_id, str):
            continue
        if item.kind == ItemKind.MODEL_BUDGET_CLAIM:
            claims.setdefault(claim_id, item)
        elif item.kind == ItemKind.MODEL_BUDGET_DISPATCH and claim_id in claims:
            started.add(claim_id)
        elif item.kind == ItemKind.MODEL_BUDGET_SETTLED and (
            claim_id in started or claim_id in claims and item.payload.get("outcome") == "not_sent"
        ):
            settled.setdefault(claim_id, item)
    return claims, started, settled


def close_model_claims(items: Sequence[Item]) -> list[ItemEntry]:
    """Settle every remaining claim at a terminal boundary without discarding unknown usage."""
    claims, started, settled = _model_claim_facts(items)
    return [
        ItemEntry(ItemKind.MODEL_BUDGET_SETTLED, {
            CLAIM_ID: claim_id, "outcome": "unknown" if claim_id in started else "not_sent",
        })
        for claim_id in claims if claim_id not in settled
    ]


def _attempt_charge(items: Sequence[Item]) -> tuple[UsageFacts, frozenset[str]]:
    """Fold the model claim lifecycle, including conservative unknown wire outcomes."""
    claims, started, settled = _model_claim_facts(items)
    epoch = max((item.seq for item in items if item.kind == ItemKind.TURN_STATUS), default=0)
    usage = UsageFacts()
    for claim_id, item in claims.items():
        receipt = settled.get(claim_id)
        outcome = receipt.payload.get("outcome") if receipt is not None else None
        if outcome == "not_sent" or (claim_id not in started and item.payload.get("epoch") != epoch):
            continue
        charge = receipt.payload if receipt is not None and outcome == "settled" else item.payload
        usage += UsageFacts(
            tokens=nonneg_int(charge.get("tokens")), cost_micros=nonneg_int(charge.get("cost_micros")),
            # Once there is a receipt, the declaration itself is the source of step usage.
            steps=(
                nonneg_int(item.payload.get("steps"))
                if receipt is None and item.payload.get("epoch") == epoch else 0
            ),
        )
    return usage, frozenset(claims)


def fold_turn_facts(items: Sequence[Item], *, unit_costs: CostMicros | None) -> UsageFacts:
    """把一个 turn 的 items 折叠成五维已用事实。

    **steps 口径** 由持久化声明、已结算模型额度及完成反馈计算。
    恢复已有调用不创建新声明，不会因重开重复计步。

    **web 保守面**:web ``tool_call`` 已落库(= reserve-before-IO:dispatch 前
    写入),但其声明窗口没有配对 ``tool_result`` ⇒ dispatch 后中断,保守记 1
    (旧 ``agent_runtime/harness/budget_ops.py:284-322`` reserve 语义的 parity;
    禁止 import)。有结果时按结果 status 计费,不重复计。窗口归属见下条。

    **web 拒绝豁免(T15)**:``error_code == WEB_REQUEST_BUDGET_EXCEEDED`` 的
    结果是 dispatch 前预算拒绝(管道 gate 自产,零网络 IO),与 denied /
    not_executed 同族**不计费**——否则 ``resume --extend-web-requests 1`` 的
    增量会被拒绝结果本身吃掉,永远续不上(旧 reserve 失败不占配额 parity)。

    tokenization ``source="estimated"`` 照单计入:事实来自 provider 的估算帧,
    来源标签不改记账。``unit_costs`` 为 None 时 cost 维只能是 0(有 cost 限额的
    turn 由 ``admit_dispatch`` fail-closed 挡在 dispatch 之前)。

    **web/browser 窗口化(R-FINAL-I1)**:计费按 ``pair_tool_results`` 的声明
    窗口键 ``(turn_id, 声明 seq, call_id)`` 归属——B31 真实 provider 每轮重编号
    call_0,跨窗复用同一裸 call_id 不再互相去重(每声明窗口计一次)。未配对
    tool_call 的保守计数经 ``unclosed_windows``(同一 pair 判据)按窗口计;
    无声明的遗留 tool_call(旧日志/外部写入)保留裸 call_id 去重的保守面。
    """
    model_charge, claim_ids = _attempt_charge(items)
    tokens = model_charge.tokens
    cost_micros = model_charge.cost_micros
    steps = model_charge.steps
    continued: set[int] = set()
    for item in items:
        if item.kind == ItemKind.COMPLETION_FEEDBACK:
            response = item.payload.get("response_seq")
            if type(response) is int:
                continued.add(response)
            continue
        if item.kind not in (ItemKind.MODEL_RESPONSE, ItemKind.SUMMARY):
            continue
        component = usage_component(item.payload)
        claim_id = item.payload.get(CLAIM_ID)
        if component is not None and (not isinstance(claim_id, str) or claim_id not in claim_ids):
            input_tokens, output_tokens, cached_input_tokens = component
            # input/output 已各自包含 cache/reasoning 子集,总量不重复相加。
            tokens += input_tokens + output_tokens
            if unit_costs is not None:
                cost_micros += estimate_cost(
                    Usage(
                        input_tokens=input_tokens,
                        output_tokens=output_tokens,
                        cached_input_tokens=cached_input_tokens,
                    ),
                    unit_costs,
                )
        if item.kind == ItemKind.MODEL_RESPONSE:
            raw_calls = item.payload.get("tool_calls")
            if isinstance(raw_calls, (list, tuple)) and len(raw_calls) > 0:
                steps += 1

    web_requests, browser_requests = _web_browser_facts(items)
    return UsageFacts(
        tokens=tokens,
        cost_micros=cost_micros,
        steps=steps + len(continued),
        web_requests=web_requests,
        browser_requests=browser_requests,
    )


def _web_browser_facts(items: Sequence[Item]) -> tuple[int, int]:
    """Charge committed dispatches and use results only to settle browser usage.

    Records predating dispatch accounting remain readable through the historical
    window/result projection. A new result cannot itself create a charge.
    """
    paired, orphans = pair_tool_results(items)
    by_seq = {item.seq: item for item in items}
    latest_dispatch: dict[tuple[str | None, int | None, str], tuple[int, bool]] = {}
    web = 0
    browser = 0
    for item in items:
        if item.kind != ItemKind.TOOL_CALL or item.payload.get(WEB_DISPATCH_ACCOUNTING) is not True:
            continue
        name = item.payload.get("tool_name")
        if not isinstance(name, str) or name not in WEB_TOOL_NAMES:
            continue
        reserved = item.payload.get(WEB_BROWSER_CLAIM) is True
        web += 1
        browser += int(reserved)
        call_id, window_seq = item.payload.get("call_id"), item.payload.get("window_seq")
        if isinstance(call_id, str) and (window_seq is None or type(window_seq) is int):
            latest_dispatch[item.turn_id, window_seq, call_id] = (item.seq, reserved)

    def settle(result: Item, dispatch: tuple[int, bool] | None) -> None:
        nonlocal web, browser
        if dispatch is not None:
            if result.seq > dispatch[0]:
                browser += int(charged_browser(result, dispatch[1])) - int(dispatch[1])
        elif result.payload.get(WEB_DISPATCH_ACCOUNTING) is not True and billable_web_result(result):
            web += 1
            browser += int(browser_render(result) is True)

    for key, (_seq, position) in paired.items():
        settle(items[position], latest_dispatch.get(key))
    orphan_call_ids: set[str] = set()
    for turn_id, seq, orphan_id in orphans:
        orphan_call_ids.add(orphan_id)
        orphan_item = by_seq.get(seq)
        if orphan_item is not None:
            settle(orphan_item, latest_dispatch.get((turn_id, None, orphan_id)))
    for item in items:
        if item.kind == ItemKind.TOOL_RESULT and not isinstance(item.payload.get("call_id"), str):
            settle(item, None)

    # An unresolved historical dispatch with no result remains a conservative charge.
    declared_call_ids: set[str] = set()
    for item in items:
        if item.kind != ItemKind.MODEL_RESPONSE:
            continue
        raw_calls = item.payload.get("tool_calls")
        if isinstance(raw_calls, (list, tuple)):
            for entry in raw_calls:
                if isinstance(entry, Mapping):
                    declared_id = entry.get("call_id")
                    if isinstance(declared_id, str):
                        declared_call_ids.add(declared_id)
    for unresolved in unclosed_windows(items, {}):
        if unresolved.started and unresolved.call.name in WEB_TOOL_NAMES:
            declaration = by_seq[unresolved.declaration_seq]
            if (declaration.turn_id, declaration.seq, unresolved.call.call_id) not in latest_dispatch:
                web += 1
    # 4b. 无声明的遗留 tool_call:裸 call_id 去重保守计(有孤儿结果则让位)。
    seen_legacy: set[str] = set()
    for item in items:
        if item.kind != ItemKind.TOOL_CALL or item.payload.get(WEB_DISPATCH_ACCOUNTING) is True:
            continue
        legacy_name = item.payload.get("tool_name")
        if not isinstance(legacy_name, str) or legacy_name not in WEB_TOOL_NAMES:
            continue
        legacy_id = item.payload.get("call_id")
        if not isinstance(legacy_id, str):
            web += 1  # 无 id 无法证明有结果:逐条保守计(旧 parity)。
            continue
        if legacy_id in declared_call_ids or legacy_id in orphan_call_ids or legacy_id in seen_legacy:
            continue
        seen_legacy.add(legacy_id)
        web += 1
    return web, browser


# ---------------------------------------------------------------------------
# 保护尾 / exposure / remaining / admission
# ---------------------------------------------------------------------------


def protected_tail(limit: int | None) -> int:
    """收尾/恢复专用的 token 保护尾。

    逐字移植旧 ``agent_runtime/budget/accounting.py:187-195``
    ``protected_tokens_for_limit``(禁止 import):
    ``None → 0``;``limit ≤ 1 → 0``;否则
    ``min(8192, max(1, limit // 10), limit - 1)``。普通模型调用不得吃保护尾,
    compaction 续作可以(旧 ``ensure_token_headroom(allow_protected=...)``)。
    """
    if limit is None:
        return 0
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
        raise ValueError("token limit must be a non-negative integer or None")
    if limit <= 1:
        return 0
    return min(_PROTECTED_TAIL_CAP, max(1, limit // 10), limit - 1)


def exposure(node: BudgetNode) -> UsageFacts:
    """已用 + active 子分配未用份额;唯一预算占用面。"""
    return node.used + node.reserved


def _remaining_dim(limit: int | None, used: int) -> int | None:
    if limit is None:
        return None
    return max(limit - used, 0)


def remaining(node: BudgetNode) -> Limits:
    """各维剩余;无限维保持 None。超额时下钳 0(exposure 仍诚实显示超额)。"""
    used = exposure(node)
    return Limits(
        tokens=_remaining_dim(node.limits.tokens, used.tokens),
        cost_micros=_remaining_dim(node.limits.cost_micros, used.cost_micros),
        steps=_remaining_dim(node.limits.steps, used.steps),
        web_requests=_remaining_dim(node.limits.web_requests, used.web_requests),
        browser_requests=_remaining_dim(node.limits.browser_requests, used.browser_requests),
    )


def normal_token_remaining(node: BudgetNode) -> int | None:
    """普通调用可用的 token 余量(扣除保护尾);无限维返回 None。

    旧 ``accounting.py:205-212 normal_token_remaining`` 语义。
    """
    token_remaining = remaining(node).tokens
    if token_remaining is None:
        return None
    return max(token_remaining - protected_tail(node.limits.tokens), 0)


def admit_dispatch(node: BudgetNode, *, needs_compaction: bool) -> Admission:
    """模型 dispatch 前的唯一准入判据。

    顺序:
    1. cost 限额生效而单价缺失/全零 ⇒ ``pricing_unavailable``(fail-closed,
       绝不按 0 计;旧 ``PricingUnavailableError`` 的 praxis 形);
    2. tokens 维:普通调用有效上限 = ``limit − protected_tail``,compaction 可
       使用完整 limit;exposure ≥ 有效上限即耗尽;
    3. cost/steps 维:exposure ≥ limit 即耗尽;
    4. web/browser 维不在这里判(工具 dispatch 由 ``admit_web_request`` gate)。

    任何耗尽都返回 ``budget_exhausted``;成功 reason 为空串。
    """
    cost_limit = node.limits.cost_micros
    if cost_limit is not None and (node.unit_costs is None or node.unit_costs.is_zero):
        return Admission(False, "pricing_unavailable", "cost_micros")

    used = exposure(node)
    token_limit = node.limits.tokens
    if token_limit is not None:
        effective_limit = (
            token_limit
            if needs_compaction
            else max(token_limit - protected_tail(token_limit), 0)
        )
        if used.tokens >= effective_limit:
            return Admission(False, "budget_exhausted", "tokens")
    if cost_limit is not None and used.cost_micros >= cost_limit:
        return Admission(False, "budget_exhausted", "cost_micros")
    if node.limits.steps is not None and used.steps >= node.limits.steps:
        return Admission(False, "budget_exhausted", "steps")
    return Admission(True, "")


# ---------------------------------------------------------------------------
# 预算树构建
# ---------------------------------------------------------------------------


def _reserved(children: Mapping[str, ChildAllocation]) -> tuple[UsageFacts, bool]:
    """active 子分配的未用份额(逐维下钳)与 under_accounted 旗标。"""
    reserved: dict[str, int] = {dim: 0 for dim in BUDGET_DIMENSIONS}
    under_accounted = False
    for child in children.values():
        for dim in BUDGET_DIMENSIONS:
            grant = getattr(child.grant, dim)
            unused = 0
            nested = getattr(child.reserved, dim)
            if child.state == "active" and grant is not None:
                unused = grant - getattr(child.used, dim)
                under_accounted |= unused < nested
            reserved[dim] += max(unused, nested)
    return (
        UsageFacts(
            tokens=reserved["tokens"],
            cost_micros=reserved["cost_micros"],
            steps=reserved["steps"],
            web_requests=reserved["web_requests"],
            browser_requests=reserved["browser_requests"],
        ),
        under_accounted,
    )


def _fold_extensions(base: Limits, items: Sequence[Item]) -> Limits:
    """把 ``budget_extension`` 增量累加到 limits。

    规则(只增不减):
    - 多次扩展逐维累加;
    - 无限维(None)没有可增的余量,保持 None(扩展不能把无限变有界);
    - 负增量/畸形 delta 忽略(fail-open:items 是开放事实集合)。
    """
    for item in items:
        if item.kind == ItemKind.BUDGET_EXTENSION:
            base = extend_limits(base, extension_delta(item))
    return base


def _child_state(items: Sequence[Item]) -> ChildState:
    """子根 turn 最后一条 turn_status 决定状态;无状态/非终态 ⇒ active。

    控制器裁决:终态 {completed, failed, cancelled} 结算未用份额;
    {paused, interrupted, running} 保守 active(份额继续占用——被打断的子
    可能被 recovery 续跑,不能提前归还预算)。ChildState.interrupted 留给
    T4/T5 的显式级联标签,本折叠不产出。
    """
    status_items = [item for item in items if item.kind == ItemKind.TURN_STATUS]
    if not status_items:
        return "active"
    last = max(status_items, key=lambda entry: entry.seq)
    to = last.payload.get("to")
    if not isinstance(to, str):
        return "active"
    return _CHILD_TERMINAL_STATES.get(to, "active")


def _fold_children(
    items: Sequence[Item],
    *,
    unit_costs: CostMicros | None,
    reader: Callable[[str], Sequence[Item]],
    visited: frozenset[tuple[str, str]],
) -> dict[str, ChildAllocation]:
    """折叠本层 child_allocation;子事实经注入 reader 读取。"""
    children: dict[str, ChildAllocation] = {}
    for item in sorted(items, key=lambda entry: entry.seq):
        if item.kind != ItemKind.CHILD_ALLOCATION:
            continue
        spec = parse_allocation(item)
        if spec is None:
            continue
        pair = (spec.child_thread_id, spec.child_root_turn_id)
        if pair in visited:
            # 病态环(如分配指回祖先):保守 active + 全额占用,绝不递归失控。
            used = UsageFacts()
            reserved = UsageFacts()
            state: ChildState = "active"
        else:
            try:
                raw_child_items = reader(spec.child_thread_id)
            except Exception:  # noqa: BLE001 — 读不到子事实 ⇒ 保守全额占用
                raw_child_items = ()
            child_items = [
                entry for entry in raw_child_items if entry.turn_id == spec.child_root_turn_id
            ]
            used, grandchildren, _grand_under = _fold_subtree(
                child_items,
                unit_costs=unit_costs,
                reader=reader,
                visited=visited | {pair},
            )
            reserved, _ = _reserved(grandchildren)
            state = _child_state(child_items)
        children[spec.allocation_id] = ChildAllocation(
            allocation_id=spec.allocation_id,
            child_thread_id=spec.child_thread_id,
            child_root_turn_id=spec.child_root_turn_id,
            grant=spec.grant,
            source=spec.source,
            state=state,
            used=used,
            reserved=reserved,
        )
    return children


def _fold_subtree(
    items: Sequence[Item],
    *,
    unit_costs: CostMicros | None,
    reader: Callable[[str], Sequence[Item]],
    visited: frozenset[tuple[str, str]],
) -> tuple[UsageFacts, dict[str, ChildAllocation], bool]:
    """一个 turn 的子树事实:本人 + 全部后代已用;reserved 只看本层 active 子。"""
    own = fold_turn_facts(items, unit_costs=unit_costs)
    children = _fold_children(items, unit_costs=unit_costs, reader=reader, visited=visited)
    total = own
    for child in children.values():
        total = total + child.used
    _reserved_facts, under_accounted = _reserved(children)
    return total, children, under_accounted


def build_tree(
    store: Store,
    *,
    thread_id: str,
    turn_id: str,
    root_limits: Limits,
    unit_costs: CostMicros | None,
    child_reader: Callable[[str], Sequence[Item]] | None = None,
) -> BudgetNode:
    """从 append-only 事实重建一个 turn 的预算节点。

    - 父 items 只取 ``item.turn_id == turn_id``(预算按 turn 计);
    - limits = root_limits + 本 turn 的 ``budget_extension`` 增量;
    - 子分配按 ``child_allocation`` 事实读子线程(单测注入 ``child_reader``;
      生产默认 ``store.read_items``),子事实只取 ``child_root_turn_id`` 的 items;
    - 子终态 ⇒ 未用份额在 exposure 中推导式归还(不写 settle item);
    - 子线程不存在/为空/reader 异常 ⇒ 保守 active 全额占用。
    """
    reader: Callable[[str], Sequence[Item]] = (
        child_reader if child_reader is not None else store.read_items
    )
    parent_items = [item for item in store.read_items(thread_id) if item.turn_id == turn_id]
    return _fold_node(parent_items, reader, thread_id, turn_id, root_limits, unit_costs)


def _fold_node(
    parent_items: Sequence[Item], reader: Callable[[str], Sequence[Item]], thread_id: str,
    turn_id: str, root_limits: Limits, unit_costs: CostMicros | None,
) -> BudgetNode:
    limits = _fold_extensions(root_limits, parent_items)
    used, children, under_accounted = _fold_subtree(
        parent_items,
        unit_costs=unit_costs,
        reader=reader,
        visited=frozenset({(thread_id, turn_id)}),
    )
    return BudgetNode(
        turn_id=turn_id,
        limits=limits,
        used=used,
        children=children,
        under_accounted=under_accounted,
        unit_costs=unit_costs,
    )


@dataclass(frozen=True, slots=True)
class FamilyBudgetSnapshot:
    # Leaf first. Each ancestor's children include the link to the preceding node.
    path: tuple[BudgetNode, ...]
    root_thread_id: str
    thread_tails: dict[str, int]
    turns: dict[str, Turn | None]
    target_epoch: int
    cancel_items: tuple[Item, ...]

    def watch_thread(self, conn: Connection, thread_id: str) -> None:
        if thread_id not in self.thread_tails:
            self.thread_tails[thread_id] = thread_tail_seq_tx(conn, thread_id)

    def watch_turn(self, conn: Connection, turn_id: str) -> Turn | None:
        if turn_id not in self.turns:
            self.turns[turn_id] = get_turn_tx(conn, turn_id)
        return self.turns[turn_id]

    def current(self, conn: Connection) -> bool:
        return (
            all(thread_tail_seq_tx(conn, thread) == seq for thread, seq in self.thread_tails.items())
            and all(get_turn_tx(conn, turn_id) == turn for turn_id, turn in self.turns.items())
        )


def _binding_limits(turn: Turn | None) -> Limits:
    raw = turn.binding.get("budget") if turn is not None else None
    if isinstance(raw, Mapping):
        try:
            return limits_from_payload(raw)
        except (TypeError, ValueError):
            pass  # Older malformed bindings are read as unlimited by Session as well.
    return Limits.UNLIMITED


def _has_model_limit(limits: Limits) -> bool:
    return any(getattr(limits, dimension) is not None for dimension in MODEL_DIMENSIONS)


def _family_snapshot(
    conn: Connection, thread_id: str, turn_id: str, limits: Limits, unit_costs: CostMicros | None,
) -> FamilyBudgetSnapshot:
    lineage = [(thread_id, turn_id)]
    turns: dict[str, Turn | None] = {turn_id: get_turn_tx(conn, turn_id)}
    current = turns[turn_id]
    while current is not None:
        parent_id = current.binding.get("parent_turn_id")
        if parent_id is None:
            historical = [
                item for item in read_child_allocations_tx(conn, current.turn_id, current.thread_id)
                if item.payload.get("child_root_turn_id") == current.turn_id
            ]
            if len(historical) > 1:
                raise ValueError("ambiguous historical budget parent")
            if historical:
                parent_id = historical[0].payload.get("parent_turn_id")
            elif not has_child_binding(current.binding):
                break
        if not isinstance(parent_id, str) or not parent_id:
            raise ValueError("missing budget parent identity")
        if parent_id in turns:
            raise ValueError("cyclic budget family binding")
        current = get_turn_tx(conn, parent_id)
        if current is None:
            raise ValueError(f"budget parent turn {parent_id!r} is missing")
        turns[parent_id] = current
        lineage.append((current.thread_id, parent_id))

    tails: dict[str, int] = {}
    budgets: dict[tuple[str, str], CurrentBudget] = {}
    nodes: dict[tuple[str, str], BudgetNode] = {}

    def load(pair: tuple[str, str]) -> CurrentBudget:
        if pair in budgets:
            return budgets[pair]
        thread, participant = pair
        if participant not in turns:
            turns[participant] = get_turn_tx(conn, participant)
        if thread not in tails:
            tails[thread] = thread_tail_seq_tx(conn, thread)
        budgets[pair] = current_budget_tx(conn, thread, participant, unit_costs)
        return budgets[pair]

    def build(pair: tuple[str, str], visited: frozenset[tuple[str, str]]) -> BudgetNode:
        current = load(pair)
        visited = visited | {pair}
        children: dict[str, ChildAllocation] = {}
        used = current.usage
        for spec in current.allocations:
            child_pair = spec.child_thread_id, spec.child_root_turn_id
            child_used, child_reserved = UsageFacts(), UsageFacts()
            state: ChildState = "active"
            if child_pair not in visited:
                child_node = build(child_pair, visited)
                child_used, child_reserved = child_node.used, child_node.reserved
                child_status = budgets[child_pair].status
                if child_status is not None:
                    state = _CHILD_TERMINAL_STATES.get(child_status, "active")
            used += child_used
            children[spec.allocation_id] = ChildAllocation(
                spec.allocation_id, spec.child_thread_id, spec.child_root_turn_id, spec.grant,
                spec.source, state, child_used, child_reserved,
            )
        participant = pair[1]
        base_limits = limits if pair == lineage[0] else _binding_limits(turns[participant])
        _, under_accounted = _reserved(children)
        node = BudgetNode(participant, extend_limits(base_limits, current.extension), used,
                          children, under_accounted, unit_costs)
        nodes[pair] = node
        return node

    build(lineage[-1], frozenset())
    path = tuple(nodes[pair] if pair in nodes else build(pair, frozenset()) for pair in lineage)
    # A bound child cannot spend as an independent root if an allocation was lost or corrupted.
    for child, parent in zip(path, path[1:], strict=False):
        _allocation_for(parent, child.turn_id)
    return FamilyBudgetSnapshot(path, lineage[-1][0], tails, turns, budgets[lineage[0]].epoch,
                                latest_budget_cancel_tx(conn, thread_id, turn_id))


def _allocation_for(parent: BudgetNode, turn_id: str) -> ChildAllocation:
    matches = [child for child in parent.children.values() if child.child_root_turn_id == turn_id]
    if len(matches) != 1:
        raise ValueError(f"budget child turn {turn_id!r} has no unique parent allocation")
    return matches[0]


def _project_ancestor_increment(child: ChildAllocation, amount: UsageFacts) -> UsageFacts:
    used = child.used + child.reserved
    projected = []
    for dimension in BUDGET_DIMENSIONS:
        grant = getattr(child.grant, dimension) if child.state == "active" else None
        current = getattr(used, dimension)
        projected.append(max(current + getattr(amount, dimension), grant or 0) - max(current, grant or 0))
    return UsageFacts(*projected)


def _admit_family(
    path: Sequence[BudgetNode], amount: UsageFacts, dimensions: Sequence[str], *,
    protected: bool = False, check_exhausted: bool = False, model: bool = False,
) -> Admission:
    """Check node-local limits and only the uncovered increment at each ancestor."""
    for index, node in enumerate(path):
        if index:
            amount = _project_ancestor_increment(_allocation_for(node, path[index - 1].turn_id), amount)
        used = exposure(node)
        if model and node.limits.cost_micros is not None and (node.unit_costs is None or node.unit_costs.is_zero):
            return Admission(False, "pricing_unavailable", "cost_micros")
        for dimension in dimensions:
            limit = getattr(node.limits, dimension)
            increment = getattr(amount, dimension)
            if limit is None or (index and increment == 0):
                continue
            if dimension == "tokens" and protected:
                limit -= protected_tail(limit)
            consumed = getattr(used, dimension)
            if consumed + increment > limit or (index == 0 and check_exhausted and consumed >= limit):
                return Admission(False, "budget_exhausted", dimension)
    return Admission(True)


# ---------------------------------------------------------------------------
# BudgetTracker:run_turn/pipeline 的唯一持有面
# ---------------------------------------------------------------------------


class BudgetTracker:
    """Read one family snapshot and commit admissions against its observed version."""

    def __init__(
        self,
        *,
        store: Store,
        thread_id: str,
        turn_id: str,
        root_limits: Limits,
        unit_costs: CostMicros | None,
        child_reader: Callable[[str], Sequence[Item]] | None = None,
        measure_input: BudgetInputMeasure | None = None,
        classify_failure: Callable[[BaseException], ModelFailure] | None = None,
        approval_review: bool = False,
        review_unit_costs: CostMicros | None = None,
    ) -> None:
        self._store = store
        self._thread_id = thread_id
        self._turn_id = turn_id
        self._root_limits = root_limits
        self._unit_costs = unit_costs
        self._child_reader = child_reader
        self._measure_input = measure_input
        self._classify_failure = classify_failure
        self._approval_review = approval_review
        self._request_unit_costs = review_unit_costs if approval_review else unit_costs
        self._node: BudgetNode | None = None
        self._snapshot: FamilyBudgetSnapshot | None = None

    def refresh(self) -> BudgetNode:
        """Rebuild the budget view and capture the observed family for the writer CAS."""
        if self._child_reader is None:
            self._snapshot = self._store.transact(lambda conn: _family_snapshot(
                conn, self._thread_id, self._turn_id, self._root_limits, self._unit_costs,
            ))
            self._node = self._snapshot.path[0]
            return self._node
        self._node = build_tree(
            self._store,
            thread_id=self._thread_id,
            turn_id=self._turn_id,
            root_limits=self._root_limits,
            unit_costs=self._unit_costs,
            child_reader=self._child_reader,
        )
        return self._node

    @property
    def node(self) -> BudgetNode:
        """最近一次折叠;从未 refresh 时惰性重建(不改变事实,只是读)。"""
        if self._node is None:
            return self.refresh()
        return self._node

    def admit_dispatch(self, *, needs_compaction: bool) -> Admission:
        return admit_dispatch(self.node, needs_compaction=needs_compaction)

    def _read_family(self) -> FamilyBudgetSnapshot:
        self.refresh()
        assert self._snapshot is not None, "durable admission requires a real Store snapshot"
        return self._snapshot

    def commit_if_current(
        self, snapshot: FamilyBudgetSnapshot, write: Callable[[Connection], bool | None],
    ) -> bool:
        """Commit against the family snapshot. The callback can decline before any writes."""
        def commit(conn: Connection) -> bool:
            if not snapshot.current(conn):
                return False
            return write(conn) is not False

        return self._store.transact(commit)

    def child_grant(
        self, requested: Limits | None, observe: Callable[[Connection, FamilyBudgetSnapshot], None],
    ) -> tuple[Limits, FamilyBudgetSnapshot]:
        """Preview a new child allocation under the same family CAS as provider attempts."""
        def observe_current(conn: Connection, family: FamilyBudgetSnapshot) -> bool:
            if not family.current(conn):
                return False
            observe(conn, family)
            return True

        for _ in range(BUDGET_CAS_ATTEMPTS):
            # Catch up durable counters in a writer transaction. Resolve workspace
            # identities in a consistent read transaction after releasing the write lock.
            family = self._read_family()
            if not self._store.snapshot(partial(observe_current, family=family)):
                continue
            path = family.path
            available = remaining(path[0])
            grant = limits_merge_grant(requested, available)
            bounded_grant: dict[str, int | None] = {}
            for dim in BUDGET_DIMENSIONS:
                cap = getattr(grant, dim)
                covered = 0
                for child, ancestor in zip(path, path[1:], strict=False):
                    allocation = _allocation_for(ancestor, child.turn_id)
                    shared = getattr(allocation.grant, dim) if allocation.state == "active" else 0
                    allocated_use = getattr(allocation.used + allocation.reserved, dim)
                    covered += max((shared or 0) - allocated_use, 0)
                    room = getattr(remaining(ancestor), dim)
                    if room is not None:
                        available_in_family = covered + room
                        cap = available_in_family if cap is None else min(cap, available_in_family)
                bounded_grant[dim] = cap
            return Limits(**bounded_grant), family

        raise RuntimeError("budget family kept changing during child grant")

    def start_model(
        self, request: WireRequest | None, *, compaction: bool = False, use_tail: bool = False,
        authorize_dispatch: Callable[[Connection], None] | None = None,
    ) -> str | None:
        """Commit one model reservation and publish dispatch before opening provider I/O."""
        if (
            not self._approval_review
            and self._child_reader is None
            and not _has_model_limit(self._root_limits)
            and self._store.transact(lambda conn: self._authorize_uncapped_root(conn, authorize_dispatch))
        ):
            return None

        claim_id = uuid4().hex
        prices = self._request_unit_costs
        usage = request.local_usage if request is not None else None
        if usage is None and prices is not None:
            # The provider may bill any of its input/cache rates; hold the upper rate.
            prices = CostMicros(
                input_per_1m=max(prices.input_per_1m, prices.cache_read_per_1m, prices.cache_write_per_1m),
                output_per_1m=prices.output_per_1m,
            )
        source = "scripted"
        for _ in range(BUDGET_CAS_ATTEMPTS):
            snapshot = self._read_family()
            if snapshot.cancel_items:
                raise ModelDispatchRefusedError("cancel_requested")
            if not self._approval_review and not any(_has_model_limit(node.limits) for node in snapshot.path):
                if self.commit_if_current(snapshot, authorize_dispatch or (lambda _conn: None)):
                    return None
                continue
            if usage is None:
                if request is not None and request.serialized_json:
                    input_tokens, source = (
                        self._measure_input(request) if self._measure_input is not None
                        else (len(request.serialized_json.encode("utf-8")), "utf8_bytes")
                    )
                    usage = Usage(input_tokens, request.max_output_tokens)
                elif any(
                    node.limits.tokens is not None or node.limits.cost_micros is not None
                    for node in snapshot.path
                ):
                    raise ModelDispatchRefusedError("unbounded_wire_request", "tokens")
                else:
                    usage = Usage(0, 0)
                    source = "unbounded_metrics"
            if self._approval_review and (prices is None or prices.is_zero) and any(
                node.limits.cost_micros is not None for node in snapshot.path
            ):
                raise ModelDispatchRefusedError("pricing_unavailable", "cost_micros")
            amount = UsageFacts(tokens=usage.total_tokens, cost_micros=estimate_cost(usage, prices) if prices else 0,
                                steps=0 if compaction or self._approval_review else 1)
            dimensions = ("tokens", "cost_micros") if self._approval_review else MODEL_DIMENSIONS
            admission = _admit_family(snapshot.path, amount, dimensions, protected=not use_tail,
                                      check_exhausted=True, model=not self._approval_review)
            if not admission.allowed:
                raise ModelDispatchRefusedError(admission.reason, admission.dimension)
            epoch = snapshot.target_epoch
            purpose = "approval_review" if self._approval_review else "compaction" if compaction else "sampling"
            entry = ItemEntry(ItemKind.MODEL_BUDGET_CLAIM, {
                CLAIM_ID: claim_id, "epoch": epoch, "purpose": purpose,
                "tokens": amount.tokens, "cost_micros": amount.cost_micros, "steps": amount.steps,
                "model": request.model if request is not None else None, "source": source,
                "input_tokens": usage.input_tokens, "output_tokens": usage.output_tokens,
            })

            def hold(conn: Connection, entry: ItemEntry = entry) -> None:
                append_items_tx(conn, self._thread_id, self._turn_id, [entry])

            if self.commit_if_current(snapshot, hold):
                try:
                    if authorize_dispatch is None:
                        self.mark_model_dispatched(claim_id, epoch)
                    else:
                        self.mark_model_dispatched(claim_id, epoch, authorize_dispatch=authorize_dispatch)
                except (PermissionError, ModelDispatchRefusedError):
                    self.fail_model(claim_id, not_sent=True)
                    raise
                return claim_id
        raise ModelDispatchRefusedError(BUDGET_CONTENTION_REASON)

    def _authorize_uncapped_root(
        self, conn: Connection, authorize_dispatch: Callable[[Connection], None] | None,
    ) -> bool:
        """Admit a known root using only its binding, lineage and cancellation records."""
        turn = get_turn_tx(conn, self._turn_id)
        if turn is None or turn.thread_id != self._thread_id or has_child_binding(turn.binding):
            return False
        workspace = turn.binding.get(ROOT_WORKSPACE_KEY)
        if not isinstance(workspace, str) or not workspace:
            return False
        # An extension can only increase a cap that already exists in the base limits.
        raw_budget = turn.binding.get("budget")
        if raw_budget is not None:
            if not isinstance(raw_budget, Mapping):
                return False
            try:
                if _has_model_limit(limits_from_payload(raw_budget)):
                    return False
            except (TypeError, ValueError):
                return False
        # The historical allocator could record the parent only in its allocation item.
        if any(
            item.payload.get("child_root_turn_id") == turn.turn_id
            for item in read_child_allocations_tx(conn, turn.turn_id, turn.thread_id)
        ):
            return False
        if turn.status != "running" or last_control_seq_tx(conn, turn.turn_id, ItemKind.CANCEL_REQUEST):
            raise ModelDispatchRefusedError("cancel_requested")
        if authorize_dispatch is not None:
            authorize_dispatch(conn)
        return True

    def mark_model_dispatched(
        self, claim_id: str, epoch: int, *, authorize_dispatch: Callable[[Connection], None] | None = None,
    ) -> None:
        """Recheck cancellation at the final commitment point for a held request."""
        def begin(conn: Connection) -> None:
            turn = get_turn_tx(conn, self._turn_id)
            expected_status = "paused" if self._approval_review else "running"
            if turn is not None and turn.status != expected_status:
                raise ModelDispatchRefusedError("cancel_requested")
            if (last_control_seq_tx(conn, self._turn_id, ItemKind.TURN_STATUS) != epoch
                    or last_control_seq_tx(conn, self._turn_id, ItemKind.CANCEL_REQUEST)):
                raise ModelDispatchRefusedError("cancel_requested")
            if authorize_dispatch is not None:
                authorize_dispatch(conn)
            append_items_tx(conn, self._thread_id, self._turn_id, [
                ItemEntry(ItemKind.MODEL_BUDGET_DISPATCH, {CLAIM_ID: claim_id}),
            ])

        self._store.transact(begin)

    def fail_model(self, claim_id: str, *, not_sent: bool = False) -> None:
        self._commit_model_receipt(claim_id, [ItemEntry(ItemKind.MODEL_BUDGET_SETTLED, {
            CLAIM_ID: claim_id, "outcome": "not_sent" if not_sent else "unknown",
        })])

    def fail_model_exception(self, claim_id: str | None, error: BaseException) -> None:
        if claim_id is not None:
            self.fail_model(
                claim_id, not_sent=(
                    self._classify_failure is not None and proven_not_sent(self._classify_failure(error))
                ),
            )

    def _commit_model_receipt(
        self, claim_id: str, batch: Sequence[ItemEntry], accept: Callable[[Connection], bool] | None = None,
    ) -> list[AppendedItem]:
        def write(conn: Connection) -> list[AppendedItem]:
            settled = read_model_settlement_tx(conn, self._turn_id, claim_id)
            if settled:
                return settled
            # Even a discarded summary consumed provider usage. Keep its final settlement.
            selected = batch if accept is None or accept(conn) else batch[-1:]
            return append_items_tx(conn, self._thread_id, self._turn_id, selected)

        return self._store.transact(write)

    def settle_model(
        self, claim_id: str | None, usage: Usage, entries: Sequence[ItemEntry], *,
        accept: Callable[[Connection], bool] | None = None,
    ) -> list[AppendedItem]:
        """Append the result and settlement atomically; keep a cap for missing usage."""
        batch = list(entries)
        if claim_id is not None:
            batch = [ItemEntry(entry.kind, {**entry.payload, CLAIM_ID: claim_id}) for entry in batch]
            receipt: dict[str, JsonValue] = {CLAIM_ID: claim_id, "outcome": "unknown"}
            if usage.source == "provider":
                receipt.update(outcome="settled", tokens=usage.total_tokens,
                               cost_micros=estimate_cost(usage, self._request_unit_costs)
                               if self._request_unit_costs else 0)
            batch.append(ItemEntry(ItemKind.MODEL_BUDGET_SETTLED, receipt))
            return self._commit_model_receipt(claim_id, batch, accept)
        if not batch:
            return []
        unit_costs = self._unit_costs
        if accept is None and (unit_costs is None or unit_costs.is_zero):
            return self._store.append_items(self._thread_id, self._turn_id, batch)

        def write(conn: Connection) -> list[AppendedItem]:
            if accept is not None and not accept(conn):
                return []
            if unit_costs is not None and not unit_costs.is_zero:
                register_budget_tariff_tx(conn, self._thread_id, self._turn_id, unit_costs)
            return append_items_tx(conn, self._thread_id, self._turn_id, batch)

        return self._store.transact(write)

    def commit_completion_step(self, feedback: ItemEntry) -> Admission:
        """Charge continuation after a no-tool model response against current family usage."""
        amount = UsageFacts(steps=1)
        for _ in range(BUDGET_CAS_ATTEMPTS):
            snapshot = self._read_family()
            if snapshot.cancel_items:
                return Admission(False, "cancel_requested")
            admission = _admit_family(snapshot.path, amount, ("steps",))
            if not admission.allowed:
                return admission

            def write(conn: Connection) -> None:
                append_items_tx(conn, self._thread_id, self._turn_id, [feedback])

            if self.commit_if_current(snapshot, write):
                return admission
        return Admission(False, BUDGET_CONTENTION_REASON)

    def commit_web_dispatch(
        self, entry: ItemEntry, *, browser: bool,
        permitted: Callable[[Sequence[Item]], bool],
        window_seq: int | None = None,
        authorize_dispatch: Callable[[Connection], None] | None = None,
    ) -> Admission:
        """The window's TOOL_CALL is both admission and the durable web dispatch fact."""
        amount = UsageFacts(web_requests=1, browser_requests=int(browser))
        dimensions = ("web_requests", "browser_requests") if browser else ("web_requests",)
        entry = ItemEntry(entry.kind, {
            **entry.payload, WEB_DISPATCH_ACCOUNTING: True, WEB_BROWSER_CLAIM: browser, "window_seq": window_seq,
        })
        for _ in range(BUDGET_CAS_ATTEMPTS):
            snapshot = self._read_family()
            if not permitted(snapshot.cancel_items):
                return Admission(False, "cancel_requested")
            admission = _admit_family(snapshot.path, amount, dimensions)
            if not admission.allowed:
                return admission

            def write(conn: Connection) -> None:
                if authorize_dispatch is not None:
                    authorize_dispatch(conn)
                append_items_tx(conn, self._thread_id, self._turn_id, [entry])

            if self.commit_if_current(snapshot, write):
                return admission
        return Admission(False, BUDGET_CONTENTION_REASON)
