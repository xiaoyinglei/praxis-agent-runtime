"""Shared budget fact decoders and charging rules."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final

from praxis.protocol.budget import Limits, limits_from_payload
from praxis.protocol.items import Item, ItemKind
from praxis.protocol.json import JsonValue
from praxis.protocol.models import CostMicros, Usage

CLAIM_ID: Final[str] = "claim_id"
WEB_BROWSER_CLAIM: Final[str] = "budget_browser"

MODEL_DIMENSIONS: Final[tuple[str, ...]] = ("tokens", "cost_micros", "steps")
BUDGET_DIMENSIONS: Final[tuple[str, ...]] = (
    *MODEL_DIMENSIONS,
    "web_requests",
    "browser_requests",
)


# 派发检查和预算重放共用同一组 Web 工具名。
BROWSER_TOOL_NAMES: Final[frozenset[str]] = frozenset({
    "browser_open", "browser_inspect", "browser_interact", "browser_screenshot", "browser_share",
})
WEB_TOOL_NAMES: Final[frozenset[str]] = frozenset({"web_fetch", "web_search"}) | BROWSER_TOOL_NAMES
WEB_DISPATCH_ACCOUNTING: Final[str] = "web_dispatch_accounting"

# T15:web dispatch gate 超限拒绝的错误码(旧 harness/session.py:1279 parity)。
# 唯一定义点:管道写拒绝结果、折叠豁免计费都引用它,不另写第二份字符串。
WEB_REQUEST_BUDGET_EXCEEDED: Final[str] = "web_request_budget_exceeded"

# 一条 web tool_result 证明请求已占用配额的 status 集合。denied / paused /
# not_executed 都发生在 dispatch 之前，不占请求配额；outcome_unknown 是
# dispatch 后失联（session 补偿写 unknown），按旧 reserve-before-IO 语义仍计 1
# ——brief 的 {ok,error,timeout,cancelled} 是计划笔误，控制器裁决 R-T2-1 覆盖。
_BILLABLE_WEB_STATUSES: Final[frozenset[str]] = frozenset(
    {"ok", "error", "timeout", "cancelled", "outcome_unknown"}
)

_MICROS_PER_MILLION: Final[int] = 1_000_000


@dataclass(frozen=True, slots=True)
class UsageFacts:
    """五维已用事实;每维都是非负计数(超额由 exposure 诚实暴露)。"""

    tokens: int = 0
    cost_micros: int = 0
    steps: int = 0
    web_requests: int = 0
    browser_requests: int = 0

    def __add__(self, other: UsageFacts) -> UsageFacts:
        return UsageFacts(
            tokens=self.tokens + other.tokens,
            cost_micros=self.cost_micros + other.cost_micros,
            steps=self.steps + other.steps,
            web_requests=self.web_requests + other.web_requests,
            browser_requests=self.browser_requests + other.browser_requests,
        )

    def __sub__(self, other: UsageFacts) -> UsageFacts:
        return UsageFacts(
            tokens=self.tokens - other.tokens,
            cost_micros=self.cost_micros - other.cost_micros,
            steps=self.steps - other.steps,
            web_requests=self.web_requests - other.web_requests,
            browser_requests=self.browser_requests - other.browser_requests,
        )


@dataclass(frozen=True, slots=True)
class AllocationSpec:
    """通过 fail-open 校验的 child_allocation payload 读形。"""

    allocation_id: str
    child_thread_id: str
    child_root_turn_id: str
    grant: Limits
    source: str


# ---------------------------------------------------------------------------
# 将每百万 token 单价折算到单次费用，向上取整。
# ---------------------------------------------------------------------------


def estimate_cost(usage: Usage, cost: CostMicros) -> int:
    """按每百万 token 单价算 micros,整个和**向上取整一次**(旧 ``_ceil_cost``)。

    - ``Usage.input_tokens`` 含 cached 子集:未缓存部分按 input 单价、cached 部分
      按 cache_read 单价;cache_read 未配置(0)时回落 input 单价(旧 pricing 的
      ``None → input_rate`` 语义,CostMicros 用 0 表示未配置);
    - reasoning 是 output 的子集(models.Usage 契约),不重复计价;
    - ``Usage`` 没有 cache-write 计数字段,该分量天然为 0。
    """
    cached = max(usage.cached_input_tokens, 0)
    uncached = max(usage.input_tokens - cached, 0)
    cache_rate = cost.cache_read_per_1m or cost.input_per_1m
    numerator = (
        uncached * cost.input_per_1m
        + cached * cache_rate
        + usage.output_tokens * cost.output_per_1m
    )
    if numerator <= 0:
        return 0
    return (numerator + _MICROS_PER_MILLION - 1) // _MICROS_PER_MILLION


# ---------------------------------------------------------------------------
# 事实折叠
# ---------------------------------------------------------------------------


def nonneg_int(value: JsonValue) -> int:
    """JSON 数字 → 非负 int;bool/字符串/负数一律按 0(fail-open)。"""
    if isinstance(value, bool) or not isinstance(value, int):
        return 0
    return value if value > 0 else 0


def usage_component(payload: Mapping[str, JsonValue]) -> tuple[int, int, int] | None:
    """payload.usage → (input, output, cached);usage 缺失/畸形返回 None。"""
    raw = payload.get("usage")
    if not isinstance(raw, Mapping):
        return None
    return (
        nonneg_int(raw.get("input_tokens")),
        nonneg_int(raw.get("output_tokens")),
        nonneg_int(raw.get("cached_input_tokens")),
    )


def billable_web_result(item: Item) -> bool:
    """一条 tool_result 是否证明 web 请求已占用配额(T15 预算拒绝豁免同口径)。"""
    tool_name = item.payload.get("tool_name")
    status = item.payload.get("status")
    return (
        isinstance(tool_name, str)
        and tool_name in WEB_TOOL_NAMES
        and isinstance(status, str)
        and status in _BILLABLE_WEB_STATUSES
        and item.payload.get("error_code") != WEB_REQUEST_BUDGET_EXCEEDED
    )


def browser_render(item: Item) -> bool | None:
    metadata = item.payload.get("metadata")
    rendered = metadata.get("browser_render") if isinstance(metadata, Mapping) else None
    return rendered if isinstance(rendered, bool) else None


def browser_adjustment(claimed: bool, rendered: bool | None) -> int:
    return 0 if rendered is None else int(rendered) - int(claimed)


def model_charge(
    amounts: Mapping[str, JsonValue], *, started: bool, current: bool, settled: bool, outcome: object,
) -> UsageFacts:
    """A receipt supersedes the reservation. An uncertain dispatch remains billable."""
    if outcome == "not_sent" or not (started or current):
        return UsageFacts()
    return UsageFacts(
        tokens=nonneg_int(amounts.get("tokens")), cost_micros=nonneg_int(amounts.get("cost_micros")),
        steps=nonneg_int(amounts.get("steps")) if current and not settled else 0,
    )


def declares_step(item: Item) -> bool:
    calls = item.payload.get("tool_calls")
    return item.kind == ItemKind.MODEL_RESPONSE and isinstance(calls, (list, tuple)) and bool(calls)


def raw_model_call_ids(item: Item) -> tuple[str, ...]:
    """Historical unmatched dispatches use raw IDs even if a declaration was malformed."""
    calls = item.payload.get("tool_calls")
    if item.kind != ItemKind.MODEL_RESPONSE or not isinstance(calls, (list, tuple)):
        return ()
    return tuple(key for call in calls if isinstance(call, Mapping) and isinstance(key := call.get("call_id"), str))


def parse_allocation(item: Item) -> AllocationSpec | None:
    """child_allocation payload → 读形;畸形 payload 跳过(fail-open 读端)。"""
    payload = item.payload
    allocation_id = payload.get("allocation_id")
    child_thread_id = payload.get("child_thread_id")
    child_root_turn_id = payload.get("child_root_turn_id")
    raw_grant = payload.get("grant")
    if (
        not isinstance(allocation_id, str)
        or not allocation_id
        or not isinstance(child_thread_id, str)
        or not child_thread_id
        or not isinstance(child_root_turn_id, str)
        or not child_root_turn_id
        or not isinstance(raw_grant, Mapping)
    ):
        return None
    try:
        grant = limits_from_payload(raw_grant)
    except (TypeError, ValueError):
        return None
    source = payload.get("source")
    return AllocationSpec(
        allocation_id=allocation_id,
        child_thread_id=child_thread_id,
        child_root_turn_id=child_root_turn_id,
        grant=grant,
        source=source if isinstance(source, str) else "unknown",
    )


def extension_delta(item: Item) -> dict[str, int]:
    raw_delta = item.payload.get("limits_delta")
    if not isinstance(raw_delta, Mapping):
        return {}
    try:
        delta = limits_from_payload(raw_delta)
    except (TypeError, ValueError):
        return {}
    return {dim: change for dim in BUDGET_DIMENSIONS if (change := getattr(delta, dim)) and change > 0}


def extend_limits(base: Limits, delta: Mapping[str, int]) -> Limits:
    return Limits(**{
        dim: None if (current := getattr(base, dim)) is None else current + delta.get(dim, 0)
        for dim in BUDGET_DIMENSIONS
    })
