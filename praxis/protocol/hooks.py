"""hook 协议数据:command hook 的唯一表示与结算事实(设计 §5.14;3B 笔记 §4)。

旧实现有三份 hook 表示(dataclass / binding dict / rollout manifest)和
handler-callable 双入口两种信任模型;这里只保留 **command hook** 一种:
``HookSpec.argv`` 是绝对路径命令,运行器(T4)只 spawn 它。

- ``HookEvent`` 支持 PreToolUse、PostToolUse 和 Stop。Stop 消费完成候选，
  不使用工具选择器。
- ``HookSpec`` 校验移植旧 ``LifecycleHook.__post_init__``:name/revision 1–128、
  timeout ∈ (0,30] 默认 5.0、argv 非空且 argv[0] 为绝对路径、
  tool_names/effects 是精确非空字符串,effects 按 ``ToolEffect`` 规范化;
  两个选择器都为空 = 该轴上不筛选(Pre/Post 都按 tool name 或 effects 匹配)。
- ``HookOutcome`` 是运行期结算事实的唯一形状;feedback 在构造期截断到
  ``MAX_FEEDBACK_BYTES``(旧 ``HookDecision`` 是抛错;这里是"截断"语义,
  避免运行器把超长宿主输出变成异常)。
- ``hook_invocation_id`` 与 ``fold_hook_items`` 是纯数据函数(设计 3B 笔记 §4):
  幂等身份只由 ``turn_id|event|hook_name|digest`` 决定;``started``/``settled``
  item 的投影在协议层完成,core 与 adapters 都可消费。运行器的实际 spawn 在
  ``adapters/hooks/runner.py``,不触达 store。
- ``HookSetup`` 是会话装配面(§5.14):已校验 ``specs`` + 注入的 ``SpawnHook``
  机制签名;纯数据 + Callable,不持有 store/进程资源,Session.close 无需收尾。
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from praxis.protocol.items import Item
from praxis.protocol.json import JsonValue
from praxis.protocol.tools import ToolEffect

HookEvent = Literal["PreToolUse", "PostToolUse", "Stop"]
HookStatus = Literal[
    "allowed",
    "blocked",
    "observed",
    "timeout",
    "error",
    "unavailable",
    "unknown",
]

MAX_HOOKS = 16
MAX_FEEDBACK_BYTES = 2048
MAX_HOOK_STDOUT_BYTES = 16_385
MAX_HOOKS_CONFIG_BYTES = 65_537
MAX_STOP_ANSWER_BYTES = 16_384
HOOK_EVENTS: tuple[HookEvent, ...] = ("PreToolUse", "PostToolUse", "Stop")
STOP_HOOK_SELECTOR_ERROR = "Stop hooks do not accept tool_names or effects"

_STATUSES: tuple[HookStatus, ...] = (
    "allowed",
    "blocked",
    "observed",
    "timeout",
    "error",
    "unavailable",
    "unknown",
)
_MAX_NAME_CHARS = 128
_MAX_TIMEOUT_SECONDS = 30.0
_DEFAULT_TIMEOUT_SECONDS = 5.0


def _truncate_utf8(value: str, limit: int) -> str:
    """按 UTF-8 字节数截断,不产生半个码点。"""
    data = value.encode("utf-8")
    if len(data) <= limit:
        return value
    return data[:limit].decode("utf-8", "ignore")


def _bounded_event(value: object) -> str:
    text = value if isinstance(value, str) else type(value).__name__
    text = " ".join(text.split())
    return text if len(text) <= 64 else f"{text[:63]}…"


@dataclass(frozen=True, slots=True)
class HookSpec:
    """一个已校验的 command hook。

    ``directory`` 是配置文件父目录(绝对路径):它是 T4 运行器的 spawn cwd,
    也是 revision identity 的输入之一。``revision`` 是配置内容的规范化摘要
    (由 ``adapters/hooks/config.py`` 唯一计算)。
    """

    name: str
    revision: str
    event: HookEvent
    argv: tuple[str, ...]
    directory: str
    tool_names: frozenset[str] = frozenset()
    effects: frozenset[str] = frozenset()
    timeout_seconds: float = _DEFAULT_TIMEOUT_SECONDS

    def __post_init__(self) -> None:
        if self.event not in HOOK_EVENTS:
            raise ValueError(f"invalid hook event: {_bounded_event(self.event)}")
        if self.event == "Stop" and (self.tool_names or self.effects):
            raise ValueError(STOP_HOOK_SELECTOR_ERROR)
        if any(
            not isinstance(value, str) or not value.strip() or len(value) > _MAX_NAME_CHARS
            for value in (self.name, self.revision)
        ):
            raise ValueError("hook name and revision must have 1–128 characters")
        if (
            not isinstance(self.directory, str)
            or not self.directory
            or "\0" in self.directory
            or not Path(self.directory).is_absolute()
        ):
            raise ValueError("hook directory must be a non-empty absolute path")

        argv = self.argv
        if not isinstance(argv, (list, tuple)) or not argv:
            raise ValueError("hook argv must be a non-empty tuple of strings")
        if any(not isinstance(argument, str) or "\0" in argument for argument in argv):
            raise ValueError("hook argv must contain strings without NUL bytes")
        if not Path(argv[0]).is_absolute():
            raise ValueError("hook argv[0] must be an absolute path")
        object.__setattr__(self, "argv", tuple(argv))

        seconds = self.timeout_seconds
        if (
            type(seconds) not in {int, float}
            or not math.isfinite(seconds)
            or not 0 < seconds <= _MAX_TIMEOUT_SECONDS
        ):
            raise ValueError("hook timeout must be greater than 0 and at most 30 seconds")
        object.__setattr__(self, "timeout_seconds", float(seconds))

        for field_name in ("tool_names", "effects"):
            values = getattr(self, field_name)
            if not isinstance(values, (list, tuple, set, frozenset)) or isinstance(
                values, (str, bytes)
            ):
                raise ValueError(f"hook {field_name} must contain exact non-empty names")
            if any(
                not isinstance(value, str) or not value.strip() or value.strip() != value
                for value in values
            ):
                raise ValueError(f"hook {field_name} must contain exact non-empty names")
            if field_name == "effects":
                normalized: frozenset[str] = frozenset(ToolEffect(value).value for value in values)
            else:
                normalized = frozenset(values)
            object.__setattr__(self, field_name, normalized)


@dataclass(frozen=True, slots=True)
class HookOutcome:
    """一次 hook 调用的结算事实;feedback 构造期截断到 2048 字节。"""

    status: HookStatus
    feedback: str = ""
    source: str = ""

    def __post_init__(self) -> None:
        if self.status not in _STATUSES:
            raise ValueError(f"invalid hook status: {self.status!r}")
        if not isinstance(self.feedback, str) or not isinstance(self.source, str):
            raise ValueError("hook outcome feedback and source must be strings")
        if len(self.feedback.encode("utf-8")) > MAX_FEEDBACK_BYTES:
            object.__setattr__(
                self, "feedback", _truncate_utf8(self.feedback, MAX_FEEDBACK_BYTES)
            )


type SpawnHook = Callable[[HookSpec, Mapping[str, JsonValue]], Awaitable[HookOutcome]]


@dataclass(frozen=True, slots=True)
class HookSetup:
    """一次会话的 hook 装配:已校验 specs + 注入的 spawn 机制。

    纯数据 + Callable(协议层合法):``spawn`` 是机制签名,core 不 import
    adapters——生产实现由 composition 绑定 ``spawn_hook(kill_group=
    signal_group)``。本对象不持有 store/进程资源,Session.close 无需 hook 收尾。
    """

    specs: tuple[HookSpec, ...]
    spawn: SpawnHook


def stop_hook_request(
    turn_id: str,
    answer: str,
    version: str,
    *,
    stop_hook_active: bool,
) -> dict[str, JsonValue]:
    """Send only the bounded completion candidate and its identity to a Stop hook."""
    return {
        "turn_id": turn_id,
        "answer": _truncate_utf8(answer, MAX_STOP_ANSWER_BYTES),
        "version": version,
        "stop_hook_active": stop_hook_active,
    }


def hook_invocation_id(
    turn_id: str, event: HookEvent, hook_name: str, digest: str
) -> str:
    """稳定的 hook 调用身份:``"hook_" + sha256(turn_id|event|name|digest)[:32]``。

    同一 Turn 内重入(审批恢复)必须得到同一身份,才能用 ``fold_hook_items``
    复用已结算结论、不重复 spawn。``digest`` 契约(R-T5-2):**Pre 与 Post 都
    使用参数摘要 ``args_digest(arguments)``**——Post 刻意不用结果摘要:结果
    摘要会在 cancel→resume 重执行时改变,导致 Post hook 再 spawn 一次,重新
    引入调用幂等性要防止的副作用重复;同参数下观察复用是可接受的。该有意
    差异(旧实现按结果 digested)由 T21 parity 对照表钉住。

    Stop 使用包含候选声明序号、hook revision 和证据摘要的 digest。
    """
    payload = "|".join((turn_id, event, hook_name, digest))
    return "hook_" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


def fold_hook_items(items: Sequence[Item], invocation_id: str) -> HookOutcome | None:
    """从 append-only items 投影一次 hook 调用的结算结论。

    - 有合法 ``settled`` 记录 ⇒ 优先采用结算结果。工具 hook 使用首条，Stop
      使用序号最新的结算，允许操作者通过追加记录确认中断的调用。
    - 仅 ``started`` 无 ``settled`` ⇒ ``HookOutcome("unknown", "crash before
      settlement")``——调用方必须按**阻断**处理(fail-closed);
    - 无匹配记录 ⇒ ``None``(从未发生,可安全 spawn)。

    malformed payload(非 mapping/未知 phase/非法 status/非 str feedback 或 Stop source)
    一律跳过,绝不抛异常:损坏的宿主数据不是当前调用的崩溃点。
    """
    saw_started = False
    latest_stop: tuple[int, HookOutcome] | None = None
    for item in items:
        payload = item.payload
        if not isinstance(payload, Mapping):
            continue
        if payload.get("invocation_id") != invocation_id:
            continue
        phase = payload.get("phase")
        if phase == "settled":
            status = payload.get("status")
            feedback = payload.get("feedback", "")
            if status not in _STATUSES or not isinstance(feedback, str):
                continue
            if payload.get("event") != "Stop":
                return HookOutcome(status, feedback)
            source = payload.get("source", "")
            if isinstance(source, str) and (latest_stop is None or item.seq > latest_stop[0]):
                latest_stop = (item.seq, HookOutcome(status, feedback, source))
            continue
        if phase == "started":
            saw_started = True
    if latest_stop is not None:
        return latest_stop[1]
    if saw_started:
        return HookOutcome("unknown", "crash before settlement")
    return None
