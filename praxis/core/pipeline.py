"""Praxis 唯一工具管道(设计 §5.4;硬规则 3;findings S 类结构预防)。

模型调用、CLI、子代理、resume 一律经 ``execute()`` 执行工具——不存在第二条
路径。审批按 item 记录(approval_request / approval_decision),结论与
``args_digest`` + 声明窗口 ``window_seq`` 互相绑定:参数变化或跨窗复用
call_id 即作废旧批准(重新 ask),杜绝"批准 A 参数、执行 B 参数"与
"批准这一次、沿用下一次"(R-T7-2 闭合)。

Session 持有 Turn 执行权及本地取消信号。一次工具批次持有本地任务和共享准入，
每个调用通过 ExecCtx 读取已提交的取消、审批及声明窗口。派发与审批暂停在写事务内
复核当前状态。原始事件与工具状态投影一起提交，进程重开后可直接使用该投影。

execute 步骤序(与代码一一对应):
1. 未知工具 / 输入校验失败 → 直接写 tool_result(error_code
   ``unknown_tool``/``invalid_input``)返回——已有 result 即非 pending,
   recovery 不会列它,故不写 tool_call item、不发 started/finished;
1.5. T4 cancel 检查点:本 turn 已有 ``cancel_request(seq > 本调用最新声明
   窗口)`` → 拒绝新 dispatch(不写任何 item;清算归 turn 收敛的
   close_unresolved 单点)——幂等重入安全,批准重放绝不绕过 queued 取消;
2. ``resolve_use`` + ``permission.decide``(经模块属性调用:唯一决策入口);
   注入 hooks 时先在 decide 之前结算 PreToolUse(§5.14):started/settled item
   按 ``hook_invocation_id`` 幂等折叠(审批重入不重复 spawn),非 allowed 的
   hook 结论作为 HookDecision 进入唯一 decide——**hook allow 结构上无裁决,
   规则/bypass/地板/沙箱依旧完全生效**;
3. 审批重入(R5 硬化 + Task 14 窗口化):**新鲜 deny 是终局**,任何 bound
   决策不得翻案;bound 决策仅在 args_digest 一致 **且** policy_revision 等于
   当前 revision **且** window_seq 等于本调用声明窗口时有效(legacy item 缺
   revision/缺 window 键 = 作废,fail-closed)→ 按 allow/deny 陈述;
   不一致 → 作废,按新鲜决策处理(re-ask)——跨窗复用同 call_id+digest 不再
   继承 once 批准(R-T7-2 闭合);
4. ask → approval_request item(同 window+call_id+digest+revision 幂等,
   不重复写)→ transition(PAUSED) → emit ApprovalRequested → 返回 PAUSED;
5. deny → tool_result(DENIED, error_code ``permission_denied``);
6. allow → 执行时地板守卫 → 编译所需沙箱 → 写 tool_call。web 工具族
   (``WEB_TOOL_NAMES``)将窗口取消校验、家族预算准入与 tool_call 写入合为
   一次提交。超限返回 ``web_request_budget_exceeded``，不写 tool_call。
7. ``run_with_timeout``(移植旧 executor 超时/取消语义,任务全程被持有;
   透传 ``ToolExecContext(sandbox=spec, permissions=ctx.permissions,
   active_skill_ids=...)``——后者来自派发事务里的当前激活集合,供
   ``materialize_skill_asset`` 做执行侧激活态事实查询)→
   **finally: finalize_sandbox**
   (commit/清理;超时/取消路径也执行;finalize 异常归一 tool_error,不炸穿);
8. 占位符替换 + 超 ``max_model_output_bytes`` 的**写时外部化**(注入
   ``artifacts`` 时:全文进内容寻址 artifact,item 只留头部+指针+摘要;
   未注入则旧字节截断)→ tool_result item
   → emit ToolFinished。
   PostToolUse 在工具返回后、``_finalize`` 之前结算:结论只进
   ``metadata["post_tool_hook"]``,绝不改 status/content、绝不阻断。

沙箱编译/清理经注入进入 core(``SandboxCompiler``/``SandboxFinalizer`` 结构
签名,adapters 结构匹配;core 不 import adapters——praxis_core_purity)。
``compile_sandbox=None`` → 无沙箱直跑(单测路径;生产 composition 恒注入)。

item payload 约定(Task 10/13/14 消费,勿漂移):content 块为
``{"type": "text", "data": {"text": str}}``(镜像 ToolResult.text);
arguments/effects/targets 为普通 JSON(thaw_json)。``tool.run`` 返回的
``tool_call_id`` 是占位符 "pending"(praxis/tools 文档化约定),本管道在
落库与返回前替换为真实 call id。

已知限制(如实,移植自旧 executor 的注释):线程不可强杀——同步工具在
超时/取消后必须等待其自然完成,由 ``_drain_task`` 持有到底。
"""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, replace
from pathlib import Path
from sqlite3 import Connection
from typing import cast
from uuid import uuid4

from praxis.core import permission  # 唯一决策入口:经模块属性调用,测试 monkeypatch 此处
from praxis.core.budget import WEB_DISPATCH_ACCOUNTING, WEB_REQUEST_BUDGET_EXCEEDED, WEB_TOOL_NAMES, BudgetTracker
from praxis.core.checkpoints import checkpoint_payload
from praxis.core.compensation import settlement_outcome
from praxis.core.events import EventBus
from praxis.core.instructions import instruction_scopes, project_instructions
from praxis.core.locks import WorkspaceWriteLock
from praxis.core.statemachine import TurnStatus, transition
from praxis.core.tool_discovery import same_tool
from praxis.protocol.budget_facts import BROWSER_TOOL_NAMES
from praxis.protocol.events import ApprovalRequested, ToolFinished, ToolStarted
from praxis.protocol.floor import floor_reason, host_private_paths
from praxis.protocol.hooks import (
    HookEvent,
    HookOutcome,
    HookSetup,
    HookSpec,
    fold_hook_items,
    hook_invocation_id,
)
from praxis.protocol.items import Item, ItemKind
from praxis.protocol.json import JsonValue, thaw_json
from praxis.protocol.permission import APPROVAL_MODE_KEY, Decision, HookDecision, PermissionContext
from praxis.protocol.policy import resolve_policy
from praxis.protocol.sandbox import SandboxRefusal, SandboxSpec, ToolExecContext, sandbox_workspace_writable
from praxis.protocol.tools import (
    CancellationMode,
    InterruptBehavior,
    ResolvedUse,
    ResultStatus,
    Tool,
    ToolCall,
    ToolContentBlock,
    ToolEffect,
    ToolResult,
    ToolValidationError,
    args_digest,
)
from praxis.protocol.workspaces import CheckpointError, WorkspaceCheckpoint, WorkspaceCheckpoints
from praxis.store.approval_state import has_approval_steering_tx
from praxis.store.artifacts import ArtifactStore
from praxis.store.log import ItemEntry, Store, append_items_tx, tool_pending_requests_tx, tool_state_tx
from praxis.store.tool_state import (
    ToolState,
    read_active_skills_tx,
    read_preimages_tx,
    read_tool_cancel_seq_tx,
    read_tool_hook_tx,
)
from praxis.store.turns import Turn

PENDING_TOOL_CALL_ID = "pending"
_MAX_ERROR_MESSAGE_CHARS = 512
_MAX_SHARED_TOOL_CALLS = 10
_SHARED_EFFECTS = frozenset({ToolEffect.READ_WORKSPACE, ToolEffect.EXECUTE_PROCESS})
# 外部化时 item 里保留的头部片段上限(字节;按 UTF-8 边界切,见 _finalize)。
_ARTIFACT_HEAD_BYTES = 2_048

# 沙箱编译/清理的注入签名(core 内类型别名,adapters.sandbox 结构匹配;
# core 不 import adapters——compiler/finalizer 由 composition 经 ExecCtx/TurnDeps 注入)。
type SandboxCompiler = Callable[[PermissionContext, ResolvedUse, Path], SandboxSpec]
type SandboxFinalizer = Callable[[SandboxSpec, Path], None]


@dataclass(frozen=True)
class ExecCtx:
    """一次工具执行所需的全部环境:日志、总线、工作区、工具表、权限上下文、归属回合。

    compile_sandbox/finalize_sandbox 缺省 None = 无沙箱(单测路径);
    生产 composition 恒注入真实 compiler/finalizer。
    """

    store: Store
    bus: EventBus
    workspace: Path
    tools: Mapping[str, Tool]
    permissions: PermissionContext
    turn_id: str
    thread_id: str
    policy_revision: str
    compile_sandbox: SandboxCompiler | None = None
    finalize_sandbox: SandboxFinalizer | None = None
    # None = 不外部化(单测/裸管道):超限结果退回旧字节截断语义。
    artifacts: ArtifactStore | None = None
    # None = 不接 hook(单测/裸管道):行为与未接线前逐字不变。
    hooks: HookSetup | None = None
    # None = 无预算(单测/裸管道):16 处直构点默认值零改动。T3 透传持有面;
    # web/browser 维与 tool_call 在同一事务准入。
    budget: BudgetTracker | None = None
    authorize_dispatch: Callable[[Connection], None] | None = None
    refresh_permissions: Callable[[], PermissionContext] | None = None
    reconcile_workspace_writers: Callable[[int], bool] | None = None
    checkpoints: WorkspaceCheckpoints | None = None
    delivery_enabled: bool = False
    deferred: frozenset[str] = frozenset()


# ---------------------------------------------------------------------------
# 序列化与结果构造(§payload 约定)
# ---------------------------------------------------------------------------


def _bounded(message: str) -> str:
    return " ".join(message.split())[:_MAX_ERROR_MESSAGE_CHARS]


def _json_field(value: JsonValue) -> JsonValue:
    """thaw_json 的静态返回类型含 list(_MutableJsonValue),而 JsonValue 用 tuple 表达
    序列——thaw 产物随后只进 json.dumps,两者 JSON 等价,cast 是形式桥。"""
    return cast("JsonValue", thaw_json(value))


def _text_block(text: str) -> ToolContentBlock:
    return ToolContentBlock(type="text", data={"text": text})


def _serialize_content(result: ToolResult) -> tuple[dict[str, JsonValue], ...]:
    blocks: list[dict[str, JsonValue]] = []
    for block in result.content:
        entry: dict[str, JsonValue] = {"type": block.type, "data": _json_field(block.data)}
        blocks.append(entry)
    return tuple(blocks)


def _effect_names(use: ResolvedUse) -> tuple[str, ...]:
    return tuple(sorted(effect.value for effect in use.effects))


def _target_dicts(use: ResolvedUse) -> tuple[dict[str, JsonValue], ...]:
    entries: list[dict[str, JsonValue]] = []
    for target in use.targets:
        entry: dict[str, JsonValue] = {"kind": target.kind, "value": target.value}
        entries.append(entry)
    return tuple(entries)


def _error_result(
    call: ToolCall, *, status: ResultStatus, error_code: str, message: str
) -> ToolResult:
    bounded = _bounded(message)
    return ToolResult(
        tool_call_id=call.tool_call_id,
        tool_name=call.tool_name,
        content=(_text_block(f"{error_code}: {bounded}"),),
        status=status,
        is_error=True,
        error_code=error_code,
        error_message=bounded,
    )


def _byte_truncated(result: ToolResult, encoded: bytes, limit: int) -> ToolResult:
    """旧语义降级:保留 UTF-8 安全头部,重建单 text 块。"""
    cut = encoded[:limit].decode("utf-8", errors="ignore")
    return replace(result, content=(_text_block(cut),), truncated=True)


def _finalize(
    raw: ToolResult,
    *,
    call: ToolCall,
    tool: Tool,
    artifacts: ArtifactStore | None = None,
) -> ToolResult:
    """占位符替换 + 模型输出字节上限。

    超限且注入 ``artifacts`` 时**写时外部化**(设计 §5.7;D10):全文进
    内容寻址 artifact,item 只留头部片段 + 指针 + digest/字节数——全文只存一份
    (B22)。头部预算 ``min(_ARTIFACT_HEAD_BYTES, limit - 指针长度 - 1)`` 保证它
    严格短于全文(外部化条件即全文 > limit),因此完整正文绝不会随 item 落库。
    未注入 ``artifacts``(单测/裸管道)时保留旧字节截断语义;``put`` 抛 OSError
    (磁盘满/权限错)同样降级为截断,并标 ``artifact_unavailable=True``。
    """
    result = replace(raw, tool_call_id=call.tool_call_id, tool_name=call.tool_name)
    encoded = result.text.encode("utf-8")
    limit = tool.max_model_output_bytes
    if len(encoded) <= limit:
        return result
    if artifacts is None:
        return _byte_truncated(result, encoded, limit)

    try:
        digest = artifacts.put(encoded)
    except OSError:
        # 磁盘满/权限错:如实降级为字节截断并在 metadata 标不可用,
        # 绝不假装"已外部化"(否则模型拿到一个打不开的指针)。
        degraded = _byte_truncated(result, encoded, limit)
        degraded_metadata: dict[str, JsonValue] = dict(degraded.metadata)
        degraded_metadata["artifact_unavailable"] = True
        return replace(degraded, metadata=degraded_metadata)
    note = (
        f"\n[full output stored: artifact://{digest} "
        f"({len(encoded)} bytes); read with read_artifact]"
    )
    # 头部预算先扣掉指针本身,尽量守住 max_model_output_bytes;且恒 < 全文
    # (外部化条件 len(encoded) > limit ≥ 预算),全文不会随 item 落库。
    head_budget = min(_ARTIFACT_HEAD_BYTES, max(0, limit - len(note.encode("utf-8")) - 1))
    head = encoded[:head_budget].decode("utf-8", errors="ignore")
    metadata: dict[str, JsonValue] = dict(result.metadata)
    metadata["artifact_digest"] = digest
    metadata["artifact_bytes"] = len(encoded)
    return replace(
        result,
        content=(_text_block(f"{head}{note}"),),
        truncated=True,
        metadata=metadata,
    )


# ---------------------------------------------------------------------------
# item 写入(append-only;返回即所写)
# ---------------------------------------------------------------------------


def _call_entry(
    call: ToolCall, tool: Tool, use: ResolvedUse, args: Mapping[str, JsonValue], digest: str
) -> ItemEntry:
    payload: dict[str, JsonValue] = {
        "call_id": call.tool_call_id,
        "tool_name": tool.definition.name,
        "arguments": _json_field(args),
        "effects": _effect_names(use),
        "targets": _target_dicts(use),
        "args_digest": digest,
        "idempotent": tool.idempotent,
        "source": tool.source.value,
    }
    if call.window_seq is not None:
        payload["window_seq"] = call.window_seq
    return ItemEntry(kind=ItemKind.TOOL_CALL, payload=payload)


def tool_result_entry(
    result: ToolResult, *, web_dispatch: bool = False, window_seq: int | None = None,
    dispatch_item_id: str | None = None,
) -> ItemEntry:
    payload: dict[str, JsonValue] = {
        "call_id": result.tool_call_id,
        "tool_name": result.tool_name,
        "status": result.status.value,
        "content": _serialize_content(result),
        "is_error": result.is_error,
        "error_code": result.error_code,
        "error_message": result.error_message,
        "truncated": result.truncated,
        "metadata": _json_field(result.metadata),
    }
    if web_dispatch:
        payload[WEB_DISPATCH_ACCOUNTING] = True
    if window_seq is not None:
        payload["window_seq"] = window_seq
    if dispatch_item_id is not None:
        payload["dispatch_item_id"] = dispatch_item_id
    return ItemEntry(kind=ItemKind.TOOL_RESULT, payload=payload)


def _append_result_item(
    ctx: ExecCtx, result: ToolResult, *, window_seq: int | None = None, dispatch_item_id: str | None = None,
) -> None:
    entry = tool_result_entry(
        result, web_dispatch=ctx.budget is not None and result.tool_name in WEB_TOOL_NAMES,
        window_seq=window_seq, dispatch_item_id=dispatch_item_id,
    )
    ctx.store.append_items(ctx.thread_id, ctx.turn_id, [entry])


# ---------------------------------------------------------------------------
# hook 两执行点(设计 §5.14;3B 笔记 §4)
#
# 结算归位:core 写 started/settled item、协议层 fold 投影、adapters 只 spawn
# 进程。幂等身份 = ``hook_invocation_id(turn_id, event, name, digest)``:
# 审批重入时已 settled 的调用直接复用结论,**不重复 spawn**。
# ---------------------------------------------------------------------------

# PostToolUse 只观察:多个 hook 时在 metadata 里保留最严重的那条摘要。
_POST_SEVERITY: dict[str, int] = {
    "allowed": 0,
    "observed": 1,
    "unknown": 2,
    "unavailable": 3,
    "error": 4,
    "timeout": 5,
    "blocked": 6,
}


def _matching_hook_specs(
    hooks: HookSetup, event: HookEvent, tool_name: str, effects: frozenset[ToolEffect]
) -> tuple[HookSpec, ...]:
    """选择器语义:空 tool_names/effects = 该轴不筛选(与加载期约定一致)。"""
    effect_names = {effect.value for effect in effects}
    return tuple(
        spec
        for spec in hooks.specs
        if spec.event == event
        and (not spec.tool_names or tool_name in spec.tool_names)
        and (not spec.effects or not spec.effects.isdisjoint(effect_names))
    )


def _hook_request(
    ctx: ExecCtx,
    call: ToolCall,
    tool_name: str,
    use: ResolvedUse,
    args: Mapping[str, JsonValue],
    invocation_id: str,
    event: HookEvent,
) -> dict[str, JsonValue]:
    """HookRequest 的 JSON 兼容形状。

    R-T5-1:PostToolUse 有意**不含** ``source_item_id``——结果 item 在此刻尚未
    提交,旧实现的"源 item"在 praxis 结算序里不存在;T21 对照表钉住该差异。
    """
    return {
        "event": event,
        "invocation_id": invocation_id,
        "thread_id": ctx.thread_id,
        "turn_id": ctx.turn_id,
        "workspace": str(ctx.workspace.expanduser().resolve()),
        "tool_call_id": call.tool_call_id,
        "tool_name": tool_name,
        "arguments": _json_field(args),
        "effects": _effect_names(use),
        "input_revision": ctx.policy_revision,
    }


def _append_hook_item(
    ctx: ExecCtx,
    *,
    invocation_id: str,
    event: HookEvent,
    hook: str,
    phase: str,
    status: str | None = None,
    feedback: str = "",
    prepare: Callable[[Connection], None] | None = None,
) -> None:
    """started = 最小相位载荷;settled 携带结论(status/feedback)。"""
    payload: dict[str, JsonValue] = {
        "invocation_id": invocation_id,
        "event": event,
        "hook": hook,
        "phase": phase,
    }
    if status is not None:
        payload["status"] = status
        payload["feedback"] = feedback
    entry = ItemEntry(kind=ItemKind.HOOK_INVOCATION, payload=payload)
    if prepare is None:
        ctx.store.append_items(ctx.thread_id, ctx.turn_id, [entry])
        return

    def write(conn: Connection) -> None:
        prepare(conn)
        append_items_tx(conn, ctx.thread_id, ctx.turn_id, [entry])

    ctx.store.transact(write)


async def settle_hook(
    ctx: ExecCtx,
    hooks: HookSetup,
    spec: HookSpec,
    request: Mapping[str, JsonValue],
    invocation_id: str,
    items: Sequence[Item] | None = None,
    *,
    prepare_start: Callable[[Connection], None] | None = None,
) -> HookOutcome:
    """一次 hook 调用的幂等结算:已 settled ⇒ 复用(0 spawn),否则 spawn 并落账。

    外层 ``CancelledError``:先写 ``settled status="unknown"`` 再原样上抛——
    进程是否已产生副作用不可知,恢复面必须 fail-closed 而不是假装没发生。
    """
    folded = (
        fold_hook_items(items, invocation_id) if items is not None
        else ctx.store.snapshot(lambda conn: read_tool_hook_tx(conn, ctx.turn_id, invocation_id))
    )
    if folded is not None:
        return folded
    _append_hook_item(
        ctx,
        invocation_id=invocation_id,
        event=spec.event,
        hook=spec.name,
        phase="started",
        prepare=prepare_start,
    )
    try:
        outcome = await hooks.spawn(spec, request)
    except asyncio.CancelledError:
        _append_hook_item(
            ctx,
            invocation_id=invocation_id,
            event=spec.event,
            hook=spec.name,
            phase="settled",
            status="unknown",
            feedback="outer cancellation",
        )
        raise
    _append_hook_item(
        ctx,
        invocation_id=invocation_id,
        event=spec.event,
        hook=spec.name,
        phase="settled",
        status=outcome.status,
        feedback=outcome.feedback,
    )
    return outcome


async def _pre_hook_decisions(
    ctx: ExecCtx,
    hooks: HookSetup,
    call: ToolCall,
    tool: Tool,
    use: ResolvedUse,
    args: Mapping[str, JsonValue],
    digest: str,
) -> tuple[HookDecision, ...]:
    """PreToolUse 裁决映射:非 allowed 一律 deny;allowed 结构上无裁决。

    allow 不进入 ``PermissionContext.hook_decisions``——没有任何"hook 放行"
    可以豁免规则/bypass/地板/沙箱;hook 只能收紧。
    """
    decisions: list[HookDecision] = []
    for spec in _matching_hook_specs(hooks, "PreToolUse", tool.definition.name, use.effects):
        invocation_id = hook_invocation_id(ctx.turn_id, "PreToolUse", spec.name, digest)
        request = _hook_request(
            ctx, call, tool.definition.name, use, args, invocation_id, "PreToolUse"
        )
        outcome = await settle_hook(ctx, hooks, spec, request, invocation_id)
        if outcome.status != "allowed":
            decisions.append(
                HookDecision(
                    source=f"{spec.name}:{outcome.status}",
                    verdict="deny",
                    feedback=outcome.feedback,
                )
            )
    return tuple(decisions)


async def _apply_post_hooks(
    ctx: ExecCtx,
    hooks: HookSetup,
    call: ToolCall,
    tool: Tool,
    use: ResolvedUse,
    args: Mapping[str, JsonValue],
    digest: str,
    raw: ToolResult,
) -> ToolResult:
    """PostToolUse 只观察:结论进 metadata,绝不改 status/content,绝不阻断。"""
    summary: HookOutcome | None = None
    for spec in _matching_hook_specs(hooks, "PostToolUse", tool.definition.name, use.effects):
        invocation_id = hook_invocation_id(ctx.turn_id, "PostToolUse", spec.name, digest)
        request = _hook_request(
            ctx, call, tool.definition.name, use, args, invocation_id, "PostToolUse"
        )
        outcome = await settle_hook(ctx, hooks, spec, request, invocation_id)
        if summary is None or _POST_SEVERITY[outcome.status] > _POST_SEVERITY[summary.status]:
            summary = outcome
    if summary is None:
        return raw
    metadata: dict[str, JsonValue] = dict(raw.metadata)
    metadata["post_tool_hook"] = {
        "status": summary.status,
        "feedback": _bounded(summary.feedback),
    }
    return replace(raw, metadata=metadata)


# ---------------------------------------------------------------------------
# 审批重入(摘要绑定)
# ---------------------------------------------------------------------------


def _decision_reason(item: Item) -> str:
    reason = item.payload.get("reason")
    if isinstance(reason, str) and reason:
        return reason
    return f"approval_decision {item.payload.get('verdict')} bound to args digest"


def _bound_decision_valid(bound: Item, digest: str, policy_revision: str, window_seq: int | None) -> bool:
    """R5(b) + Task 14:digest / 批准时刻 policy_revision / 声明窗口三维绑定,缺一不可。

    revision 从 approval_decision item 读取(Session 落笔时 stamp);legacy item
    缺 revision → None != 当前 revision → 作废(fail-closed,重新 ask)。
    window_seq 同理:缺键 = 无效(即使调用处于 None 域),等值才放行。
    """
    return (
        bound.payload.get("args_digest") == digest
        and bound.payload.get("policy_revision") == policy_revision
        and "window_seq" in bound.payload
        and bound.payload["window_seq"] == window_seq
    )


def _execution_floor_reason(use: ResolvedUse) -> str:
    """R5(c) 执行时地板守卫:allow 之后、tool_call/dispatch 之前的最后一道地板。

    与 decide 第 4 步同一调用模式(protocol/floor.py 单一数据源,双候选):
    词法(floor_reason 内部 expanduser+abspath)与真实(non-strict resolve())
    任一命中即拒——symlink 不转移地板豁免。write 旗标 = WRITE_WORKSPACE 或
    DESTRUCTIVE ∈ effects。ask 规则 + 地板目标 → 批准 → 此处仍 deny:
    地板在任何入口都不可批准。"" = 全部通过。
    """
    write = ToolEffect.WRITE_WORKSPACE in use.effects or ToolEffect.DESTRUCTIVE in use.effects
    private_paths = host_private_paths()
    for target in use.targets:
        for value in target.policy_paths():
            candidates = [Path(value)]
            try:
                candidates.append(Path(value).expanduser().resolve())
            except (OSError, RuntimeError, ValueError):
                pass  # The lexical path still needs to be checked.
            for candidate in candidates:
                reason = floor_reason(candidate, write=write, private_paths=private_paths)
                if reason:
                    return reason
    return ""


def _pause_for_approval(
    ctx: ExecCtx,
    call: ToolCall,
    tool: Tool,
    use: ResolvedUse,
    args: Mapping[str, JsonValue],
    digest: str,
    *,
    decision: Decision,
    invalidated: bool = False,
) -> ToolResult:
    reviewable = decision.reviewable and (
        bool(use.network_domains) or (
            tool.definition.name in WEB_TOOL_NAMES and ToolEffect.NETWORK in use.effects
        )
    )
    targets = _target_dicts(use)

    def find_or_create_request(conn: Connection, turn: Turn) -> int:
        if ctx.authorize_dispatch is not None:
            ctx.authorize_dispatch(conn)
        if refusal := _cancelled_call(tool_state_tx(conn, ctx.turn_id, ctx.thread_id, call), call):
            raise _ToolDispatchCancelledError(refusal)
        requests = tool_pending_requests_tx(conn, turn.turn_id, turn.thread_id, call, digest, ctx.policy_revision)
        for item in requests:
            if (
                item.payload.get("tool_binding") == tool.approval_binding
                and item.payload.get("targets") == targets
                and item.payload.get("reviewable", False) == reviewable
                and item.payload.get(APPROVAL_MODE_KEY, ctx.permissions.mode) == ctx.permissions.mode
            ):
                return item.seq
        payload: dict[str, JsonValue] = {
            "call_id": call.tool_call_id,
            "tool_name": tool.definition.name,
            "arguments": _json_field(args),
            "effects": _effect_names(use),
            "targets": targets,
            "args_digest": digest,
            "policy_revision": ctx.policy_revision,
            "permission_reason": decision.reason,
            "reviewable": reviewable,
            APPROVAL_MODE_KEY: ctx.permissions.mode,
            "window_seq": call.window_seq,
        }
        if invalidated:
            payload["reason"] = "stale_revision"
        if tool.approval_binding is not None:
            payload["tool_binding"] = tool.approval_binding
        return append_items_tx(conn, turn.thread_id, turn.turn_id, [
            ItemEntry(kind=ItemKind.APPROVAL_REQUEST, payload=payload),
        ])[0].seq

    try:
        transition(
            ctx.store, ctx.bus, ctx.turn_id, TurnStatus.PAUSED,
            reason="approval_required", approval_request_seq=find_or_create_request,
        )
    except _ToolDispatchCancelledError as exc:
        return exc.result
    ctx.bus.emit(
        ApprovalRequested(
            turn_id=ctx.turn_id,
            call_id=call.tool_call_id,
            tool_name=tool.definition.name,
            args_digest=digest,
        )
    )
    return ToolResult(
        tool_call_id=call.tool_call_id,
        tool_name=tool.definition.name,
        status=ResultStatus.PAUSED,
    )


# ---------------------------------------------------------------------------
# cancel 检查点(T4:dispatch 前;幂等重入安全)
# ---------------------------------------------------------------------------


def _tool_state(ctx: ExecCtx, call: ToolCall) -> ToolState:
    return ctx.store.snapshot(lambda conn: tool_state_tx(conn, ctx.turn_id, ctx.thread_id, call))


def _cancel_refusal(ctx: ExecCtx, state: ToolState, call: ToolCall) -> ToolResult | None:
    return _cancelled_call(state, call)


def _cancelled_call(state: ToolState, call: ToolCall) -> ToolResult | None:
    declaration = state.declaration
    if declaration is None or declaration.window_seq >= state.cancel_seq:
        return None
    status, text = settlement_outcome(declaration.dispatch_item_id is not None, text_for="cancelled")
    return ToolResult(
        tool_call_id=call.tool_call_id,
        tool_name=call.tool_name,
        content=(_text_block(text),),
        status=status,
    )


@dataclass(frozen=True)
class _BatchAdmission:
    wait_for_earlier: Callable[[], Awaitable[None]]
    reconciliation_pending: Callable[[], bool]
    shared_dispatch: asyncio.Future[None]


class _ToolAwaitingReconciliationError(RuntimeError):
    """Dispatch was deferred while a preceding outcome is unresolved."""


def _supports_shared_execution(ctx: ExecCtx, tool: Tool, use: ResolvedUse) -> bool:
    if not tool.concurrency_safe or not use.effects <= _SHARED_EFFECTS:
        return False
    if tool.cancellation_mode is CancellationMode.REMOTE_BEST_EFFORT:
        return False
    if ToolEffect.EXECUTE_PROCESS in use.effects and not use.process_read_only:
        return False
    return ctx.hooks is None or not (
        _matching_hook_specs(ctx.hooks, "PreToolUse", tool.definition.name, use.effects)
        or _matching_hook_specs(ctx.hooks, "PostToolUse", tool.definition.name, use.effects)
    )


def reconciliation_safe(call: ToolCall, ctx: ExecCtx) -> bool:
    """Only replay declared local reads while a prior outcome is unresolved."""
    tool = ctx.tools.get(call.tool_name)
    if tool is None or not tool.idempotent:
        return False
    try:
        use = tool.resolve_use(tool.validate_input(call.arguments))
    except (ToolValidationError, ValueError, OSError, TypeError):
        return False
    return use.effects <= {ToolEffect.READ_WORKSPACE} and (
        ctx.hooks is None or not (
            _matching_hook_specs(ctx.hooks, "PreToolUse", call.tool_name, use.effects)
            or _matching_hook_specs(ctx.hooks, "PostToolUse", call.tool_name, use.effects)
        )
    )


async def execute_batch(
    calls: Iterable[ToolCall], ctx: ExecCtx, *, verify_authority: Callable[[], None],
    reconciliation_pending: bool = False,
) -> list[ToolResult]:
    """Admit in declaration order, keeping an exclusive barrier between shared groups."""
    tasks: list[asyncio.Task[ToolResult | None]] = []
    running: set[asyncio.Task[ToolResult | None]] = set()

    def observe(task: asyncio.Task[ToolResult | None]) -> ToolResult | None:
        nonlocal reconciliation_pending
        result = task.result()
        if result is not None and result.status is ResultStatus.OUTCOME_UNKNOWN:
            reconciliation_pending = True
        return result

    async def execute_one(call: ToolCall, admission: _BatchAdmission) -> ToolResult | None:
        try:
            return await execute(call, ctx, admission=admission)
        except _ToolAwaitingReconciliationError:
            return None

    owner = asyncio.current_task()
    assert owner is not None
    monitor: asyncio.Task[None] | None = None

    async def watch_cancel() -> None:
        # Local control also signals the owner immediately. This observes requests
        # written by another process while the owner is waiting or running tools.
        try:
            while True:
                await asyncio.sleep(0.05)
                if ctx.store.snapshot(lambda conn: read_tool_cancel_seq_tx(conn, ctx.turn_id)):
                    owner.cancel()
                    return
        except Exception:
            owner.cancel()
            raise

    async def wait_for_earlier() -> None:
        if running:
            await asyncio.wait(running)
            for task in running:
                observe(task)
            running.clear()
            verify_authority()

    try:
        for call in calls:
            if reconciliation_pending and not reconciliation_safe(call, ctx):
                continue
            if monitor is None:
                monitor = asyncio.create_task(watch_cancel())
            if len(running) == _MAX_SHARED_TOOL_CALLS:
                finished, running = await asyncio.wait(running, return_when=asyncio.FIRST_COMPLETED)
                for task in finished:
                    observe(task)
            verify_authority()
            shared_dispatch = asyncio.get_running_loop().create_future()
            admission = _BatchAdmission(wait_for_earlier, lambda: reconciliation_pending, shared_dispatch)
            task = asyncio.create_task(execute_one(call, admission))
            tasks.append(task)
            # Permission, budget and durable dispatch all precede the shared signal.
            # An exclusive or blocked call only advances the queue when it returns.
            await asyncio.wait((task, shared_dispatch), return_when=asyncio.FIRST_COMPLETED)
            if task.done():
                result = observe(task)
                if result is not None and result.status is ResultStatus.PAUSED:
                    break
            else:
                running.add(task)
        await wait_for_earlier()
        return [result for task in tasks if (result := task.result()) is not None]
    except BaseException:
        # Turn compensation must run only after all owned tool cleanup has stopped.
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            await _drain_task(asyncio.gather(*tasks, return_exceptions=True))
        raise
    finally:
        if monitor is not None:
            monitor.cancel()
            with suppress(asyncio.CancelledError):
                await _drain_task(monitor)


def _request_changed(
    ctx: ExecCtx, call: ToolCall, tool: Tool, use: ResolvedUse,
) -> ToolResult | None:
    basis = call.request_basis
    if basis is None:
        return None
    scopes = instruction_scopes(ctx.workspace, use)
    _, current = project_instructions(ctx.workspace, ctx.tools.get("read"), ctx.permissions, scopes)
    published = basis.get("instructions")
    seen = basis.get("through_seq")
    if (same_tool(basis, tool) and isinstance(published, Mapping)
            and {key: value for key, value in published.items() if key in scopes} == current
            and type(seen) is int and not ctx.store.snapshot(
                lambda conn: has_approval_steering_tx(conn, ctx.thread_id, ctx.turn_id, seen),
            )):
        return None
    status, _ = settlement_outcome(call.retry_of is not None, text_for="interrupted")
    result = ToolResult(
        call.tool_call_id, call.tool_name,
        (_text_block("Request changed. Review current instructions, input and tool definitions before retrying."),),
        status=status, metadata={"reason": "request_changed", "instruction_scopes": tuple(current)},
    )
    _append_result_item(
        ctx, result, window_seq=call.window_seq,
        dispatch_item_id=call.retry_of.item_id if call.retry_of else None,
    )
    return result


async def execute(
    call: ToolCall, ctx: ExecCtx, *, admission: _BatchAdmission | None = None,
) -> ToolResult:
    """Return a ToolResult, or propagate revoked turn authority before dispatch."""
    tool = ctx.tools.get(call.tool_name)
    if tool is None:
        result = _error_result(
            call, status=ResultStatus.ERROR, error_code="unknown_tool",
            message=f"unknown tool: {call.tool_name}",
        )
        _append_result_item(ctx, result, window_seq=call.window_seq)
        return result

    if call.request_basis is not None and call.tool_name in ctx.deferred:
        published = call.request_basis.get("published")
        if isinstance(published, Mapping) and call.tool_name not in published:
            result = _error_result(
                call, status=ResultStatus.ERROR, error_code="tool_not_loaded",
                message="Use discover_tools and wait for the definition in the next request before calling this tool.",
            )
            _append_result_item(ctx, result, window_seq=call.window_seq)
            return result

    try:
        args = tool.validate_input(call.arguments)
        use = tool.resolve_use(args)
    except (ToolValidationError, ValueError, OSError, TypeError) as exc:
        # resolve_use 的越界围栏(checked_path)同样归入 invalid_input:
        # 未形成 use 就不存在"已决策未执行"的中间态,直接落 result。
        # checked_path 对嵌入 NUL / ENAMETOOLONG 等畸形路径抛的是 ValueError/OSError;
        # 这里统一收口,否则单个畸形参数就能炸穿 turn(B10 家族)。
        # 非校验异常带类型名前缀:工具实现里的编码 bug 不伪装成用户输入错误。
        message = (
            f"{exc.path}: {exc.message}"
            if isinstance(exc, ToolValidationError)
            else f"{type(exc).__name__}: {_bounded(str(exc))}"
        )
        result = _error_result(
            call, status=ResultStatus.ERROR, error_code="invalid_input",
            message=message,
        )
        _append_result_item(ctx, result, window_seq=call.window_seq)
        return result

    shared = admission if admission is not None and _supports_shared_execution(ctx, tool, use) else None
    if admission is not None:
        if shared is None:
            await admission.wait_for_earlier()
        if admission.reconciliation_pending() and not reconciliation_safe(call, ctx):
            raise _ToolAwaitingReconciliationError

    digest = args_digest(args)
    state = _tool_state(ctx, call)

    # T4 cancel 检查点:先于 hook/decide/审批——取消中的 turn 不再启动新执行,
    # 也不写 approval_request/tool_call(收敛与清算归 turn 循环步边界)。
    refusal = _cancel_refusal(ctx, state, call)
    if refusal is not None:
        return refusal

    # 步序 2 的 hook 扩展:PreToolUse 在唯一 decide 之前结算;allow 不产生裁决,
    # 因此规则/bypass/地板/沙箱对该调用仍然完全有效(allow 丝毫不豁免)。
    try:
        ctx = _refresh_permissions(ctx)
    except (OSError, ValueError) as exc:
        return _record_error(ctx, call, "permission_denied", str(exc), status=ResultStatus.DENIED)
    if call.request_basis and permission.tool_visible(tool, ctx.permissions):
        if stale := _request_changed(ctx, call, tool, use):
            return stale
    bound, invalidation = _approval_state(ctx, call, tool, use, state)
    decisions: tuple[HookDecision, ...] | None = None
    if ctx.hooks is not None and invalidation is None:
        decisions = await _pre_hook_decisions(ctx, ctx.hooks, call, tool, use, args, digest)
    decision = _dispatch_decision(ctx, call, tool, use, digest, bound, invalidation, decisions)
    if not decision.is_allow:
        if decision.is_ask and shared is not None:
            await shared.wait_for_earlier()
            state = _tool_state(ctx, call)
            refusal = _cancel_refusal(ctx, state, call)
            if refusal is not None:
                return refusal
        return _record_refusal(ctx, call, tool, use, args, digest, decision, invalidation is not None)

    if not _workspace_writer(ctx, use):
        return await _dispatch(ctx, call, tool, use, args, digest, state, admission=shared)

    try:
        with WorkspaceWriteLock(ctx.workspace) as lock:
            while not lock.try_acquire():
                await asyncio.sleep(0.05)
                refusal = _cancel_refusal(ctx, _tool_state(ctx, call), call)
                if refusal is not None:
                    return refusal
            if ctx.reconcile_workspace_writers is not None:
                task = asyncio.create_task(asyncio.to_thread(ctx.reconcile_workspace_writers, lock.fd))
                try:
                    reconciled = await asyncio.shield(task)
                except asyncio.CancelledError:
                    await _drain_task(task)
                    raise
                if not reconciled:
                    raise OSError("could not confirm a prior workspace command has stopped")

            ctx, state, refusal = _check_owned_write(ctx, call, tool, use, args, digest, decisions)
            if refusal is not None:
                return refusal
            checkpoint: WorkspaceCheckpoint | None = None
            if ctx.checkpoints is not None:
                capture = asyncio.create_task(asyncio.to_thread(
                    ctx.checkpoints.snapshot, lock.fd, trigger="pre_write", origin_id=uuid4().hex,
                ))
                try:
                    checkpoint = await asyncio.shield(capture)
                except asyncio.CancelledError:
                    with suppress(CheckpointError, OSError):
                        await _drain_task(capture)
                    raise
                except (CheckpointError, OSError) as exc:
                    return _record_error(ctx, call, "checkpoint_unavailable", str(exc))
                # Policy and targets can change during the asynchronous Git capture.
                ctx, state, refusal = _check_owned_write(ctx, call, tool, use, args, digest, decisions)
                if refusal is not None:
                    return refusal
            return await _dispatch(ctx, call, tool, use, args, digest, state, write_fd=lock.fd, checkpoint=checkpoint)
    except OSError as exc:
        return _record_error(ctx, call, "workspace_write_unavailable", str(exc))


def _check_owned_write(
    ctx: ExecCtx, call: ToolCall, tool: Tool, use: ResolvedUse, args: Mapping[str, JsonValue],
    digest: str, decisions: tuple[HookDecision, ...] | None,
) -> tuple[ExecCtx, ToolState, ToolResult | None]:
    state = _tool_state(ctx, call)
    refusal = _cancel_refusal(ctx, state, call)
    if refusal is not None:
        return ctx, state, refusal
    try:
        ctx = _refresh_permissions(ctx)
    except (OSError, ValueError) as exc:
        return ctx, state, _record_error(ctx, call, "permission_denied", str(exc), status=ResultStatus.DENIED)
    try:
        fresh_use = tool.resolve_use(args)
    except (ToolValidationError, ValueError, OSError, TypeError, RuntimeError) as exc:
        return ctx, state, _record_error(ctx, call, "invalid_input", str(exc))
    if fresh_use != use:
        return ctx, state, _record_error(
            ctx, call, "permission_denied", "write target changed before dispatch", status=ResultStatus.DENIED,
        )
    bound, invalidation = _approval_state(ctx, call, tool, use, state)
    decision = _dispatch_decision(ctx, call, tool, use, digest, bound, invalidation, decisions)
    if not decision.is_allow:
        return ctx, state, _record_refusal(
            ctx, call, tool, use, args, digest, decision, invalidation is not None,
        )
    return ctx, state, None


def _refresh_permissions(ctx: ExecCtx) -> ExecCtx:
    if ctx.refresh_permissions is None:
        return ctx
    permissions = ctx.refresh_permissions()
    return replace(ctx, permissions=permissions, policy_revision=permissions.policy.revision)


def _potential_writer(ctx: ExecCtx, use: ResolvedUse) -> bool:
    return ToolEffect.WRITE_WORKSPACE in use.effects or (
        ctx.compile_sandbox is not None and ToolEffect.EXECUTE_PROCESS in use.effects
    )


def _workspace_writer(ctx: ExecCtx, use: ResolvedUse) -> bool:
    if ToolEffect.WRITE_WORKSPACE in use.effects:
        return True
    if not _potential_writer(ctx, use):
        return False
    root = ctx.workspace.resolve()
    private = host_private_paths()
    policies = tuple(
        resolve_policy(policy, root, private_paths=private)
        for policy in (ctx.permissions.policy, *ctx.permissions.ceilings, *ctx.permissions.policy_overlays())
    )
    return sandbox_workspace_writable(root, policies, use)


def _approval_state(
    ctx: ExecCtx, call: ToolCall, tool: Tool, use: ResolvedUse, state: ToolState,
) -> tuple[Item | None, str | None]:
    bound = state.approval
    if bound is not None and bound.payload.get("tool_binding") != tool.approval_binding:
        return bound, "approval invalidated by a tool revision"
    if state.approval_stale or (
        bound is not None and bound.payload.get("policy_revision") != ctx.policy_revision
    ):
        return bound, "approval invalidated by a policy revision"
    web = tool.definition.name in WEB_TOOL_NAMES and ToolEffect.NETWORK in use.effects
    automatic = bound is not None and bound.payload.get("source") == "model"
    if automatic and bound is not None:
        cursor = bound.payload.get("authorization_seq")
        if type(cursor) is not int or ctx.store.snapshot(
            lambda conn: has_approval_steering_tx(conn, ctx.thread_id, ctx.turn_id, cursor)
        ):
            return bound, "approval invalidated because user instructions changed"
    if bound is not None and (automatic or use.network_domains or (
        bound.payload.get("verdict") == "allow" and (web or _potential_writer(ctx, use))
    )):
        request = state.approval_request
        if request is None or request.kind != ItemKind.APPROVAL_REQUEST:
            if web or automatic or use.network_domains:
                return bound, "approval invalidated because the bound request is missing"
        elif request.payload.get("targets") != _target_dicts(use) or (
            automatic and request.payload.get("effects") != _effect_names(use)
        ):
            target_type = "network" if web or use.network_domains else "tool"
            return bound, f"approval invalidated because the {target_type} target changed"
    return bound, None


def _approved_web_targets(
    ctx: ExecCtx, call: ToolCall, tool: Tool, use: ResolvedUse, digest: str, state: ToolState,
) -> frozenset[str]:
    if tool.definition.name not in WEB_TOOL_NAMES or ToolEffect.NETWORK not in use.effects:
        return frozenset()
    bound, invalidation = _approval_state(ctx, call, tool, use, state)
    if (
        invalidation is None and bound is not None and bound.payload.get("verdict") == "allow"
        and _bound_decision_valid(bound, digest, ctx.policy_revision, call.window_seq)
    ):
        return frozenset(target.value for target in use.targets if target.kind == "url")
    return frozenset()


def _dispatch_decision(
    ctx: ExecCtx, call: ToolCall, tool: Tool, use: ResolvedUse, digest: str, bound: Item | None,
    invalidation: str | None, decisions: tuple[HookDecision, ...] | None,
) -> Decision:
    permissions = ctx.permissions if decisions is None else replace(ctx.permissions, hook_decisions=decisions)
    decision = permission.decide(tool, use, permissions)
    if decision.is_deny:
        return decision
    if invalidation is not None:
        return Decision.deny(invalidation) if ctx.permissions.mode == "never" else Decision.ask(invalidation)
    if bound is not None and _bound_decision_valid(bound, digest, ctx.policy_revision, call.window_seq):
        verdict = bound.payload.get("verdict")
        if bound.payload.get("source") == "model" and decision.is_ask and not decision.reviewable:
            return decision
        if verdict == "allow":
            return Decision.allow("approval_decision: args digest bound")
        if verdict == "deny":
            return Decision.deny(_decision_reason(bound))
    return decision


def _record_refusal(
    ctx: ExecCtx, call: ToolCall, tool: Tool, use: ResolvedUse, args: Mapping[str, JsonValue],
    digest: str, decision: Decision, invalidated: bool,
) -> ToolResult:
    if decision.is_ask:
        return _pause_for_approval(
            ctx, call, tool, use, args, digest, decision=decision, invalidated=invalidated,
        )
    return _record_error(ctx, call, "permission_denied", decision.reason, status=ResultStatus.DENIED)


def _record_error(
    ctx: ExecCtx, call: ToolCall, code: str, message: str, *, status: ResultStatus = ResultStatus.ERROR,
) -> ToolResult:
    result = _error_result(call, status=status, error_code=code, message=message)
    _append_result_item(ctx, result, window_seq=call.window_seq)
    return result



class _ApprovalAuthorizationChangedError(RuntimeError):
    """The authorization snapshot changed before dispatch."""


class _ToolDispatchCancelledError(RuntimeError):
    def __init__(self, result: ToolResult) -> None:
        self.result = result


async def _dispatch(
    ctx: ExecCtx, call: ToolCall, tool: Tool, use: ResolvedUse, args: Mapping[str, JsonValue],
    digest: str, state: ToolState, *, write_fd: int | None = None, checkpoint: WorkspaceCheckpoint | None = None,
    admission: _BatchAdmission | None = None,
) -> ToolResult:
    # R5(c):执行时地板守卫(含 bound-allow 重入)——命中即 DENIED,
    # 不写 tool_call item、不 dispatch。
    floor_hit = _execution_floor_reason(use)
    if floor_hit:
        result = _error_result(
            call, status=ResultStatus.DENIED, error_code="permission_denied",
            message=f"floor: {floor_hit}",
        )
        _append_result_item(ctx, result, window_seq=call.window_seq)
        return result

    # 沙箱编译先于 tool_call item:拒绝即结果(ERROR/sandbox_refused),未 dispatch。
    # 只对 EXECUTE_PROCESS 编译——read/write 进程内工具不消费沙箱(R9);
    # 不可用已在 decide 第 7 步 deny,此处 compile_sandbox=None 为单测路径。
    spec: SandboxSpec | None = None
    if use.network_domains and (ctx.compile_sandbox is None or ctx.finalize_sandbox is None):
        return _record_error(ctx, call, "sandbox_refused", "scoped process network requires a managed sandbox")
    if ctx.compile_sandbox is not None and ToolEffect.EXECUTE_PROCESS in use.effects:
        try:
            spec = ctx.compile_sandbox(ctx.permissions, use, ctx.workspace)
        except SandboxRefusal as exc:
            result = _error_result(
                call, status=ResultStatus.ERROR, error_code="sandbox_refused", message=exc.reason,
            )
            _append_result_item(ctx, result, window_seq=call.window_seq)
            return result

    finalize_failure: str | None = None
    handed_off = False

    def handoff_sandbox() -> None:
        nonlocal handed_off
        handed_off = True

    try:
        entry = _call_entry(call, tool, use, args, digest)
        intent = None
        if tool.prepare_write is not None and write_fd is not None:
            try:
                intent = tool.prepare_write(args, use, write_fd)
            except (OSError, ValueError) as exc:
                return _record_error(ctx, call, "write_conflict", str(exc))
        prior = call.retry_of
        if prior is not None:
            if (
                intent is None or intent != prior.payload.get("recovery")
                or digest != prior.payload.get("args_digest") or prior.turn_id != ctx.turn_id
                or prior.payload.get("source") != tool.source.value
                or prior.payload.get("tool_name") != call.tool_name
                or prior.payload.get("window_seq") != call.window_seq
                or prior.payload.get("call_id") != call.tool_call_id
                or state.declaration is None or state.declaration.dispatch_item_id != prior.item_id
            ):
                result = _error_result(
                    call, status=ResultStatus.OUTCOME_UNKNOWN, error_code="write_conflict",
                    message="original write conditions changed, verify the current file before continuing",
                )
                _append_result_item(ctx, result, window_seq=call.window_seq, dispatch_item_id=prior.item_id)
                return result
            entry = replace(entry, payload={**entry.payload, "retry_of": prior.item_id})
        if intent is not None:
            entry = replace(entry, payload={**entry.payload, "recovery": intent})
        entry = replace(entry, payload={**entry.payload, "workspace_writable": write_fd is not None})
        if checkpoint is not None:
            entry = replace(entry, payload={**entry.payload, "checkpoint": checkpoint_payload(checkpoint)})
        if ctx.refresh_permissions is not None and _refresh_permissions(ctx).permissions != ctx.permissions:
            return _record_error(
                ctx, call, "permission_denied", "permissions changed before dispatch", status=ResultStatus.DENIED,
            )
        # A hook, writer lease or checkpoint may have yielded since the initial check.
        if write_fd is not None or ctx.hooks is not None:
            if stale := _request_changed(ctx, call, tool, use):
                return stale
        active_skills: dict[str, str | None] = {}
        preimages: dict[str, tuple[str, int]] | None = None
        bound = state.approval

        def authorize(conn: Connection) -> None:
            nonlocal active_skills, preimages
            if ctx.authorize_dispatch is not None:
                ctx.authorize_dispatch(conn)
            current = tool_state_tx(conn, ctx.turn_id, ctx.thread_id, call)
            if refusal := _cancelled_call(current, call):
                raise _ToolDispatchCancelledError(refusal)
            if call.request_basis is not None:
                seen = call.request_basis.get("through_seq")
                if type(seen) is not int or has_approval_steering_tx(conn, ctx.thread_id, ctx.turn_id, seen):
                    raise _ApprovalAuthorizationChangedError
            if current.approval != bound or current.approval_stale != state.approval_stale:
                raise _ApprovalAuthorizationChangedError
            if bound is not None and bound.payload.get("source") == "model":
                cursor = bound.payload.get("authorization_seq")
                if type(cursor) is not int or has_approval_steering_tx(conn, ctx.thread_id, ctx.turn_id, cursor):
                    raise _ApprovalAuthorizationChangedError
            active_skills = read_active_skills_tx(conn, ctx.turn_id)
            if ctx.delivery_enabled or (
                tool.source == "builtin" and (tool.definition.name == "read" or intent is not None)
            ):
                preimages = read_preimages_tx(
                    conn, ctx.turn_id, tuple(target.value for target in use.targets if target.kind == "path"),
                )

        dispatch_item_id: str | None = None
        if ctx.budget is not None and tool.definition.name in WEB_TOOL_NAMES:
            dispatch_refusal: ToolResult | None = None

            def permitted(_current: Sequence[Item]) -> bool:
                nonlocal dispatch_refusal
                dispatch_refusal = _cancel_refusal(ctx, _tool_state(ctx, call), call)
                return dispatch_refusal is None

            web_admission = ctx.budget.commit_web_dispatch(
                entry, browser=ToolEffect.EXECUTE_PROCESS in use.effects or call.tool_name in BROWSER_TOOL_NAMES,
                window_seq=call.window_seq, permitted=permitted, authorize_dispatch=authorize,
            )
            if dispatch_refusal is not None:
                return dispatch_refusal
            if not web_admission.allowed:
                result = _error_result(
                    call, status=ResultStatus.ERROR, error_code=WEB_REQUEST_BUDGET_EXCEEDED,
                    message=(f"this turn's {web_admission.dimension} budget is exhausted"
                             if web_admission.dimension is not None else "web budget changed during admission"),
                )
                _append_result_item(ctx, result, window_seq=call.window_seq)
                return result
        else:
            def commit(conn: Connection) -> str:
                authorize(conn)
                return append_items_tx(conn, ctx.thread_id, ctx.turn_id, [entry])[0].item_id

            dispatch_item_id = ctx.store.transact(commit)
        ctx.bus.emit(
            ToolStarted(turn_id=ctx.turn_id, call_id=call.tool_call_id, tool_name=tool.definition.name)
        )
        def begin_write() -> None:
            # This commit precedes any filesystem effect of a conditional dispatch.
            if dispatch_item_id is None:
                raise RuntimeError("missing write dispatch")
            ctx.store.append_items(ctx.thread_id, ctx.turn_id, [
                ItemEntry(ItemKind.WRITE_STARTED, {"dispatch_item_id": dispatch_item_id}),
            ])

        def record_staged(version: tuple[int, ...]) -> None:
            ctx.store.append_items(ctx.thread_id, ctx.turn_id, [
                ItemEntry(ItemKind.WRITE_PREPARED, {"dispatch_item_id": dispatch_item_id, "version": version}),
            ])

        exec_context = ToolExecContext(
                write_intent=intent,
                record_staged=record_staged if intent is not None else None,
                begin_write=begin_write if intent is not None else None,
                sandbox=spec,
                permissions=ctx.permissions,
                active_skill_ids=frozenset(active_skills),
                active_skill_fingerprints=active_skills,
                workspace_write_fd=write_fd,
                resolved_use=use,
                dispatch_item_id=dispatch_item_id,
                turn_id=ctx.turn_id,
                workspace_preimages=preimages,
                process_checkpoint_id=checkpoint.checkpoint_id if checkpoint is not None else None,
                handoff_sandbox=(
                    handoff_sandbox if spec is not None and spec.backend == "seatbelt" else None
                ),
        )
        with permission.web_approval_scope(_approved_web_targets(ctx, call, tool, use, digest, state)):
            if admission is not None:
                admission.shared_dispatch.set_result(None)
            raw = await run_with_timeout(tool, args, exec_context)
    except _ToolDispatchCancelledError as exc:
        return exc.result
    except _ApprovalAuthorizationChangedError:
        if admission is not None:
            await admission.wait_for_earlier()
        current = _tool_state(ctx, call)
        refusal = _cancel_refusal(ctx, current, call)
        if refusal is not None:
            return refusal
        if stale := _request_changed(ctx, call, tool, use):
            return stale
        return _record_refusal(
            ctx, call, tool, use, args, digest,
            Decision.ask("approval invalidated because user instructions changed"), True,
        )
    finally:
        # commit/清理在超时/取消路径也执行;异常归一为 tool_error,绝不炸穿管道。
        if (not handed_off or use.network_domains) and spec is not None and ctx.finalize_sandbox is not None:
            try:
                ctx.finalize_sandbox(spec, ctx.workspace)
            except Exception as exc:  # noqa: BLE001 — finalize 异常一律归一
                finalize_failure = str(exc)
    if finalize_failure is not None:
        raw = _synthetic_result(
            tool, status=ResultStatus.ERROR, error_code="tool_error",
            message=f"sandbox finalize failed: {finalize_failure}",
        )
    # PostToolUse 在工具返回后、_finalize/result item 之前:只写观察摘要,
    # status/content 逐字不变,绝不阻断(旧 observed 语义)。
    if ctx.hooks is not None:
        raw = await _apply_post_hooks(
            ctx, ctx.hooks, call, tool, use, args, digest, raw
        )
    result = _finalize(raw, call=call, tool=tool, artifacts=ctx.artifacts)
    _append_result_item(ctx, result, window_seq=call.window_seq, dispatch_item_id=dispatch_item_id)
    ctx.bus.emit(
        ToolFinished(turn_id=ctx.turn_id, call_id=call.tool_call_id, status=result.status.value)
    )
    return result


# ---------------------------------------------------------------------------
# 超时与取消(旧 executor :1564-1657 语义移植;record/continuation/progress 分支删除)
# ---------------------------------------------------------------------------


def _synthetic_result(tool: Tool, *, status: ResultStatus, error_code: str, message: str) -> ToolResult:
    """管道自造结果(run_with_timeout 层面还没有 call_id):用占位符,execute 再替换。"""
    bounded = _bounded(message)
    return ToolResult(
        tool_call_id=PENDING_TOOL_CALL_ID,
        tool_name=tool.definition.name,
        content=(_text_block(f"{error_code}: {bounded}"),),
        status=status,
        is_error=True,
        error_code=error_code,
        error_message=bounded,
    )


async def _drain_task[T](task: asyncio.Future[T]) -> T:
    """Keep terminal work owned until it stops, including repeated cancellation.

    移植旧 executor 的核心持有循环:shield 让 owned 任务不受本任务取消波及;
    每次被取消都检查 owned 是否真已 cancelled——是则如实上抛,否则继续持有。
    这是"重复 cancel 不失控"的全部原因,不得简化。
    """
    while True:
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            if task.cancelled():
                raise


async def _call_runner(
    tool: Tool, arguments: Mapping[str, JsonValue], exec_ctx: ToolExecContext
) -> ToolResult:
    """调用 tool.run,把业务异常归一为 tool_error 结果(CancelledError 永远上抛)。"""
    try:
        if inspect.iscoroutinefunction(tool.run):
            # iscoroutinefunction 的 TypeGuard 把返回粗化为 Coroutine[..., Any],cast 归位。
            return cast("ToolResult", await tool.run(arguments, exec_ctx))
        # 同步工具:线程不可杀——worker task + shield,被取消时 drain 到线程真正结束。
        worker = asyncio.create_task(asyncio.to_thread(tool.run, arguments, exec_ctx))
        try:
            raw = await asyncio.shield(worker)
        except asyncio.CancelledError:
            raw = await _drain_task(worker)
        if isinstance(raw, Awaitable):
            return await raw
        return raw
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001 — 工具异常一律归一,绝不炸穿管道
        return _synthetic_result(tool, status=ResultStatus.ERROR, error_code="tool_error", message=str(exc))


async def run_with_timeout(
    tool: Tool, arguments: Mapping[str, JsonValue], exec_ctx: ToolExecContext
) -> ToolResult:
    """执行工具并实施 timeout_seconds / interrupt_behavior(唯一实现,execute 专用)。

    语义(逐条对齐旧 executor):
    - 正常完成 → 工具真实结果;
    - 超时 FINISH_CURRENT → drain 到工具真正结束,交付真实结果(如实等待);
    - 超时 CANCEL → task.cancel() + drain(持有),返回 TIMEOUT 结果;
    - 外部 CancelledError → 持有工具任务直到停止,再原样上抛——
      tool_result 由谁写、回合转什么状态,是回合循环(Task 13)的决定;
    - tool.run 抛异常 → ERROR/tool_error(在 _call_runner 归一)。
    """
    task = asyncio.create_task(_call_runner(tool, arguments, exec_ctx))
    try:
        done, _pending = await asyncio.wait({task}, timeout=tool.timeout_seconds)
        if task in done:
            return task.result()
        if tool.interrupt_behavior is InterruptBehavior.FINISH_CURRENT:
            # 线程/协程都杀不掉正在做的收尾:等它真正完成,交付真实结果。
            return await _drain_task(task)
        task.cancel()
        try:
            await _drain_task(task)
        except asyncio.CancelledError:
            pass
        return _synthetic_result(
            tool, status=ResultStatus.TIMEOUT, error_code="timeout",
            message=f"tool '{tool.definition.name}' exceeded {tool.timeout_seconds}s",
        )
    except asyncio.CancelledError:
        if tool.interrupt_behavior is not InterruptBehavior.FINISH_CURRENT:
            task.cancel()
        try:
            await _drain_task(task)
        except asyncio.CancelledError:
            pass
        raise
