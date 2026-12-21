"""子代理模型工具面五件套(Q4 裁决;设计 §5.13/§7.4;阶段4 T6)。

五件:``spawn_subagent`` / ``wait_subagent`` / ``send_to_subagent`` /
``cancel_subagent`` / ``integrate_child_workspace``。旧 ``task`` 同步壳
(spawn+wait 复制)按"不留双实现"不带走——同步语义用 spawn+wait 两步表达。

effects 裁决(不新增效果枚举值,YAGNI):
- 四件编排声明 ``{}``——纯编排,子的副作用各自过子 session 的管道审批;
  ``enable_subagents=True`` 时 composition 自动附加这四件的 **session 域
  ToolRule allow**(预算份额与子限额才是闸门;对照旧表钉为有意差异)。
  session 域 allow 只活在内存,绝不进 always 落盘。
- ``integrate_child_workspace`` 声明 ``DESTRUCTIVE + WRITE_WORKSPACE``
  (S5:破坏性副作用永不自动 allow,显式审批不可豁免);T8 实装
  inspect/apply/discard:inspect → {paths, diff_preview(≤200_000 截断旗标),
  sha 表}(大结果经管道 artifacts 写时外部化);apply → 子须终态 + preimage
  复检,conflicts 非空 → 双方字节保留 + ``integrate_conflict``;discard 幂等。

注入纪律(仿 EnvBuilder 先例):tools 不 import core——行为经
``protocol.agents.SubagentSurface`` 结构签名触达,composition 以 provider
闭包延迟绑定 ``SubagentManager``(manager 在 Session 之后构造,与 web
authorizer 的 session_holder 同先例)。

args 上限(旧 integrations/subagent.py:52-59 parity):task/context_summary
≤20_000;wait timeout ≤60(manager 钳位同值)。错误码面:``grant_exhausted``
(ChildGrantError)/``child_limit_reached``(ChildLimitError)/
``child_not_found``(未知 child 的 ValueError)/``child_still_active``
(ChildActiveError,integrate 三动作共用)/``integrate_conflict``(apply
preimage 不一致,双方字节保留);其余异常(如终态子再 cancel、read_only 子
integrate、provisioner 未接线)如实上抛,由管道唯一归一为 ``tool_error``
(消息自解释,不发明第二套码)。
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

from praxis.protocol.agents import (
    ChildActiveError,
    ChildGrantError,
    ChildLimitError,
    SurfaceProvider,
)
from praxis.protocol.budget import Limits, limits_payload
from praxis.protocol.floor import floor_reason, host_private_paths
from praxis.protocol.json import JsonValue
from praxis.protocol.policy import path_access
from praxis.protocol.sandbox import ToolExecContext
from praxis.protocol.tools import (
    CancellationMode,
    InterruptBehavior,
    ResolvedUse,
    ResultStatus,
    Tool,
    ToolContentBlock,
    ToolDefinition,
    ToolEffect,
    ToolResult,
    ToolTarget,
    json_schema_input,
)
from praxis.protocol.workspaces import DIFF_PREVIEW_LIMIT_BYTES, WorkspaceInspection, WorkspaceMode
from praxis.tools.builtins.delivery import file_change_payload
from praxis.tools.builtins.filesystem import PENDING_TOOL_CALL_ID
from praxis.tools.builtins.read_access import permission_sources

# 旧 subagent.py:52-59 parity:task/context_summary 的有界字符上限。
MAX_TASK_CHARS = 20_000
MAX_CONTEXT_SUMMARY_CHARS = 20_000
MAX_STEERING_CHARS = 20_000
# wait 的最长等待(manager 钳位同值);工具超时须覆盖它。
MAX_WAIT_TIMEOUT_SECONDS = 60.0

_SPAWN_NAME = "spawn_subagent"
_WAIT_NAME = "wait_subagent"
_SEND_NAME = "send_to_subagent"
_CANCEL_NAME = "cancel_subagent"
_INTEGRATE_NAME = "integrate_child_workspace"

# child_thread_id 是 uuid4().hex(32 字符);上限留余量但拒绝无界输入。
_MAX_CHILD_ID_CHARS = 64

_SPAWN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "task": {
            "type": "string",
            "minLength": 1,
            "maxLength": MAX_TASK_CHARS,
            "description": "Self-contained assignment. State the goal, owned files, interface and acceptance check.",
        },
        "context_summary": {
            "type": "string",
            "maxLength": MAX_CONTEXT_SUMMARY_CHARS,
            "description": (
                "Only the relevant authorized requirements, latest corrections, interfaces, and known facts. "
                "Quote exact constraints when needed. Omit unrelated history, credentials and private data."
            ),
        },
        "max_tokens": {
            "type": "integer",
            "minimum": 1,
            "description": (
                "Optional cumulative token ceiling. Normally omit: the parent budget already bounds "
                "the child. Each call needs room for its full input and the model's output reserve."
            ),
        },
        "max_cost_micros": {
            "type": "integer",
            "minimum": 1,
            "description": "Requested child monetary ceiling in integer micro-dollars.",
        },
        "max_steps": {
            "type": "integer",
            "minimum": 1,
            "description": "Requested child step ceiling (may only narrow the share).",
        },
        "workspace_mode": {
            "type": "string",
            "enum": ["read_only", "write"],
            "description": (
                "read_only (default) can inspect current files, including local edits, without writing. "
                "write starts from the committed Git snapshot only. Supply any necessary approved "
                "uncommitted interface details in context_summary or keep dependent work local."
            ),
        },
    },
    "required": ["task"],
    "additionalProperties": False,
}

_WAIT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "scope": {
            "type": "string", "enum": ["any"],
            "description": "Wait for a state change among this turn's running children. Use timeout=0 to list.",
        },
        "child_thread_id": {
            "type": "string",
            "minLength": 1,
            "maxLength": _MAX_CHILD_ID_CHARS,
            "description": "child_thread_id returned by spawn_subagent.",
        },
        "timeout": {
            "type": "number",
            "minimum": 0,
            "maximum": MAX_WAIT_TIMEOUT_SECONDS,
            "description": "Seconds to wait (0..60, default 10); expiry does not cancel the child.",
        },
    },
    "oneOf": [{"required": ["child_thread_id"]}, {"required": ["scope"]}],
    "additionalProperties": False,
}

_SEND_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "child_thread_id": {
            "type": "string",
            "minLength": 1,
            "maxLength": _MAX_CHILD_ID_CHARS,
            "description": "child_thread_id returned by spawn_subagent.",
        },
        "message": {
            "type": "string",
            "minLength": 1,
            "maxLength": MAX_STEERING_CHARS,
            "description": "Steering text the child reads at its next step boundary.",
        },
    },
    "required": ["child_thread_id", "message"],
    "additionalProperties": False,
}

_CANCEL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "child_thread_id": {
            "type": "string",
            "minLength": 1,
            "maxLength": _MAX_CHILD_ID_CHARS,
            "description": "child_thread_id returned by spawn_subagent.",
        },
    },
    "required": ["child_thread_id"],
    "additionalProperties": False,
}

_INTEGRATE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "child_thread_id": {
            "type": "string",
            "minLength": 1,
            "maxLength": _MAX_CHILD_ID_CHARS,
            "description": "child_thread_id of a write-mode subagent.",
        },
        "action": {
            "type": "string",
            "enum": ["inspect", "apply", "discard"],
            "description": "inspect the child diff, apply it to the parent, or discard the snapshot.",
        },
        "paths": {
            "type": "array",
            "items": {"type": "string", "minLength": 1, "maxLength": 4096},
            "minItems": 1,
            "maxItems": 1000,
            "description": "Relative paths for inspect or apply. Omit for all changes. Discard always removes all.",
        },
        "bundle_id": {
            "type": "string",
            "pattern": "^[0-9a-f]{64}$",
            "description": "ID returned by inspect for these child paths. Required for delivery apply.",
        },
    },
    "required": ["child_thread_id", "action"],
    "additionalProperties": False,
}

_validate_wait = json_schema_input(_WAIT_SCHEMA)
_validate_send = json_schema_input(_SEND_SCHEMA)
_validate_cancel = json_schema_input(_CANCEL_SCHEMA)
_validate_integrate = json_schema_input(_INTEGRATE_SCHEMA)


def _text_result(name: str, text: str, metadata: Mapping[str, JsonValue]) -> ToolResult:
    return ToolResult(
        tool_call_id=PENDING_TOOL_CALL_ID,
        tool_name=name,
        content=(ToolContentBlock(type="text", data={"text": text}),),
        status=ResultStatus.OK,
        metadata=metadata,
    )


def _error(name: str, code: str, message: str) -> ToolResult:
    """固定有界错误结果(与 skills 激活错误同形状);消息进模型可见文本。"""
    bounded = message[:512]
    return ToolResult(
        tool_call_id=PENDING_TOOL_CALL_ID,
        tool_name=name,
        content=(ToolContentBlock(type="text", data={"text": f"{code}: {bounded}"}),),
        status=ResultStatus.ERROR,
        is_error=True,
        error_code=code,
        error_message=bounded,
    )


def _child_id(arguments: Mapping[str, JsonValue]) -> str:
    raw = arguments.get("child_thread_id")
    return raw if isinstance(raw, str) else ""


def _requested_limits(arguments: Mapping[str, JsonValue]) -> Limits | None:
    """schema 已保证 integer≥1(bool 被 jsonschema integer 拒);缺键 = None。"""
    dims: dict[str, int] = {}
    for arg_name, dim in (("max_tokens", "tokens"), ("max_cost_micros", "cost_micros"), ("max_steps", "steps")):
        raw = arguments.get(arg_name)
        if isinstance(raw, int) and not isinstance(raw, bool):
            dims[dim] = raw
    return Limits(**dims) if dims else None


def _unknown_child(exc: ValueError) -> bool:
    """manager._ref_for 的未知 child 消息前缀(与终态拒绝的 ValueError 区分)。"""
    return str(exc).startswith("unknown child thread")


def _sha_display(digest: str | None) -> str:
    """sha 表展示口径:None = 基线/当前不存在;"" = 已存在但非普通文件。"""
    if digest is None:
        return "absent"
    if digest == "":
        return "non-regular"
    return digest


def create_agent_tools(
    surface_provider: SurfaceProvider,
    *,
    cost_limit_available: bool = True,
    record_bundle: Callable[[WorkspaceInspection, ToolExecContext], None] | None = None,
) -> tuple[Tool, ...]:
    """装配五件套(provider 延迟绑定 SubagentManager;composition 唯一调用点)。

    返回序稳定:spawn/wait/send/cancel/integrate(默认表尾追加,口径 15+5)。
    """

    async def spawn_run(arguments: Mapping[str, JsonValue], exec_ctx: ToolExecContext) -> ToolResult:
        surface = surface_provider()
        raw_task = arguments.get("task")
        task = raw_task if isinstance(raw_task, str) else ""
        raw_summary = arguments.get("context_summary")
        summary = raw_summary if isinstance(raw_summary, str) else ""
        raw_mode = arguments.get("workspace_mode", "read_only")
        mode = cast("WorkspaceMode", raw_mode if isinstance(raw_mode, str) else "read_only")
        try:
            handle = await surface.spawn(
                task,
                context_summary=summary,
                requested=_requested_limits(arguments),
                workspace_mode=mode,
            )
        except ChildGrantError as exc:
            return _error(_SPAWN_NAME, "grant_exhausted", str(exc))
        except ChildLimitError as exc:
            return _error(_SPAWN_NAME, "child_limit_reached", str(exc))
        grant = limits_payload(handle.grant)
        return _text_result(
            _SPAWN_NAME,
            f"spawned subagent {handle.child_thread_id} "
            f"(workspace_mode={handle.workspace_mode}, workspace={handle.workspace})\n"
            f"grant: {json.dumps(grant, sort_keys=True)}\n"
            "Terminal results are reported to this turn. Use wait_subagent for status or the full conclusion.",
            {
                "child_thread_id": handle.child_thread_id,
                "child_root_turn_id": handle.child_root_turn_id,
                "allocation_id": handle.allocation_id,
                "workspace": str(handle.workspace),
                "workspace_mode": handle.workspace_mode,
                "grant": grant,
            },
        )

    async def wait_run(arguments: Mapping[str, JsonValue], exec_ctx: ToolExecContext) -> ToolResult:
        surface = surface_provider()
        child_id = _child_id(arguments)
        raw_timeout = arguments.get("timeout", 10.0)
        timeout = float(raw_timeout) if isinstance(raw_timeout, (int, float)) else 10.0
        if arguments.get("scope") == "any":
            children = await surface.wait_any(timeout=timeout)
            rows: tuple[JsonValue, ...] = tuple({
                "child_thread_id": child.child_thread_id, "child_root_turn_id": child.child_root_turn_id,
                "state": child.state,
            } for child in children)
            return _text_result(_WAIT_NAME, json.dumps(rows), {"children": rows})
        try:
            status = await surface.wait(child_id, timeout=timeout)
        except ValueError as exc:
            return _error(_WAIT_NAME, "child_not_found", str(exc))
        approvals: tuple[JsonValue, ...] = tuple(
            {
                "call_id": summary.call_id,
                "tool_name": summary.tool_name,
                "args_digest": summary.args_digest,
                "effects": tuple(summary.effects),
            }
            for summary in status.pending_approvals
        )
        text = f"subagent {child_id} state={status.state} turn={status.child_root_turn_id} reason={status.reason}"
        if status.conclusion:
            text += f"\n{status.conclusion}"
        if status.unknown_calls:
            text += f"\nUnresolved calls (do not replay): {', '.join(status.unknown_calls)}"
        if approvals:
            text += (
                f"\npending approvals: {len(approvals)} "
                "(a human must resume the child session directly; this tool never approves)"
            )
        return _text_result(
            _WAIT_NAME,
            text,
            {
                "child_thread_id": child_id,
                "state": status.state,
                "child_root_turn_id": status.child_root_turn_id,
                "reason": status.reason,
                "conclusion": status.conclusion,
                "pending_approvals": approvals,
                "unknown_calls": tuple(status.unknown_calls),
                "steps_used": status.steps_used,
                "cost_used": status.cost_used,
                "workspace": status.workspace,
            },
        )

    async def send_run(arguments: Mapping[str, JsonValue], exec_ctx: ToolExecContext) -> ToolResult:
        surface = surface_provider()
        child_id = _child_id(arguments)
        raw_message = arguments.get("message")
        message = raw_message if isinstance(raw_message, str) else ""
        try:
            await surface.send(child_id, message)
        except ValueError as exc:
            return _error(_SEND_NAME, "child_not_found" if _unknown_child(exc) else "child_inactive", str(exc))
        return _text_result(
            _SEND_NAME,
            f"steering queued for subagent {child_id} (read at its next step boundary)",
            {"child_thread_id": child_id},
        )

    async def cancel_run(arguments: Mapping[str, JsonValue], exec_ctx: ToolExecContext) -> ToolResult:
        surface = surface_provider()
        child_id = _child_id(arguments)
        try:
            convergence = surface.request_cancel(child_id)
        except ValueError as exc:
            if _unknown_child(exc):
                return _error(_CANCEL_NAME, "child_not_found", str(exc))
            raise  # 终态拒绝等:如实上抛,管道唯一归一 tool_error
        return _text_result(
            _CANCEL_NAME,
            f"cancel {convergence} for subagent {child_id}",
            {"child_thread_id": child_id, "convergence": convergence},
        )

    async def integrate_run(arguments: Mapping[str, JsonValue], exec_ctx: ToolExecContext) -> ToolResult:
        """T8 交付管道:inspect/apply/discard 经 SubagentSurface 触达 provisioner。

        审批/落库/外部化全在唯一管道(execute)——本函数只做动作分派与
        结果形状;DESTRUCTIVE 显式审批由 decide 强制(S5),此处绝不豁免。
        """
        surface = surface_provider()
        child_id = _child_id(arguments)
        raw_action = arguments.get("action")
        action = raw_action if isinstance(raw_action, str) else ""
        raw_paths = arguments.get("paths")
        # 管道 args 经 freeze_json:序列是 tuple(非 list),两态都认。
        paths: Sequence[str] | None = (
            tuple(entry for entry in raw_paths if isinstance(entry, str))
            if isinstance(raw_paths, (list, tuple))
            else None
        )
        readable: Callable[[Path], bool] | None = None
        writable: Callable[[Path], bool] | None = None
        permissions = exec_ctx.permissions
        if action in ("inspect", "apply") and permissions is not None:
            parent = Path(permissions.workspace)
            private_paths = host_private_paths()
            sources = permission_sources(permissions, parent, private_paths=private_paths)

            def read_allowed(relative: Path) -> bool:
                # The bytes live in the child snapshot. The provisioner resolves child
                # links itself and separately checks the live destination on apply.
                target = parent / relative
                return not floor_reason(target, write=False, private_paths=private_paths) and all(
                    path_access(source, target, resolve_links=False) for source in sources
                )

            def write_allowed(target: Path) -> bool:
                return all(path_access(source, target, write=True) for source in sources)

            readable, writable = read_allowed, write_allowed
        try:
            if action == "inspect":
                inspection = (
                    surface.integrate_inspect(child_id, paths=paths) if readable is None
                    else surface.integrate_inspect(child_id, paths=paths, read_allowed=readable)
                )
                if record_bundle is not None and exec_ctx.workspace_preimages is not None and inspection.paths:
                    record_bundle(inspection, exec_ctx)
                lines = [
                    f"workspace inspection for subagent {child_id}: "
                    f"{len(inspection.paths)} changed path(s), "
                    f"diff {inspection.diff_bytes} byte(s)",
                    "paths (preimage -> postimage sha256):",
                ]
                if inspection.bundle_id is not None:
                    lines.insert(1, f"bundle ID: {inspection.bundle_id}")
                if inspection.bundle_artifact is not None:
                    lines.insert(2, f"bundle artifact: {inspection.bundle_artifact}")
                if inspection.base_commit is not None:
                    lines.insert(1, f"base commit: {inspection.base_commit}")
                if inspection.parent_conflicts:
                    lines.insert(-1, "Parent preimage conflicts (apply rechecks): "
                                 + json.dumps(inspection.parent_conflicts, ensure_ascii=False))
                for path in inspection.paths:
                    pre = inspection.preimages.get(path)
                    post = inspection.postimages.get(path)
                    lines.append(
                        f"  {path}  {_sha_display(pre)} -> {_sha_display(post)}"
                    )
                # M1:symlink 指向披露给审批人(untracked symlink 不进 diff 预览)。
                for path, target in sorted(inspection.symlink_targets.items()):
                    lines.append(f"  symlink {path} -> {target}")
                flag = (
                    f"truncated at {DIFF_PREVIEW_LIMIT_BYTES} bytes"
                    if inspection.diff_truncated
                    else "complete"
                )
                lines.append(f"diff preview ({flag}):")
                lines.append(inspection.diff_preview)
                return _text_result(
                    _INTEGRATE_NAME,
                    "\n".join(lines),
                    {
                        "child_thread_id": child_id,
                        "action": "inspect",
                        "paths": inspection.paths,
                        "preimages": dict(inspection.preimages),
                        "postimages": dict(inspection.postimages),
                        "diff_preview": inspection.diff_preview,
                        "diff_truncated": inspection.diff_truncated,
                        "diff_bytes": inspection.diff_bytes,
                        "symlink_targets": dict(inspection.symlink_targets),
                        "base_commit": inspection.base_commit,
                        "parent_conflicts": inspection.parent_conflicts,
                        "entry_ids": dict(inspection.entry_ids),
                        "bundle_id": inspection.bundle_id,
                        "bundle_artifact": inspection.bundle_artifact,
                    },
                )
            if action == "apply":
                bundle_id = arguments.get("bundle_id")
                if not isinstance(bundle_id, str):
                    bundle_id = None
                if exec_ctx.workspace_preimages is not None and bundle_id is None:
                    return _error(_INTEGRATE_NAME, "bundle_preview_required", "inspect the selected child paths first")
                if permissions is None and bundle_id is None and exec_ctx.workspace_write_fd is None:
                    result = surface.integrate_apply(child_id, paths=paths)
                else:
                    result = surface.integrate_apply(
                        child_id, paths=paths, bundle_id=bundle_id, workspace_fd=exec_ctx.workspace_write_fd,
                        read_allowed=readable, write_allowed=writable,
                    )
                metadata: dict[str, JsonValue] = {
                    "child_thread_id": child_id,
                    "action": "apply",
                    "applied": tuple(result.applied),
                    "conflicts": tuple(result.conflicts),
                    "bundle_id": result.bundle_id,
                    "bundle_artifact": result.bundle_artifact,
                    "retained": dict(result.retained),
                    "file_changes": tuple(file_change_payload(change) for change in result.file_changes),
                }
                if result.conflicts:
                    listed = ", ".join(result.conflicts[:8])
                    message = (
                        f"preimage conflict on {len(result.conflicts)} path(s); "
                        f"{len(result.applied)} path(s) applied, conflicting versions preserved: {listed}"
                    )
                    bounded = message[:512]
                    return ToolResult(
                        tool_call_id=PENDING_TOOL_CALL_ID,
                        tool_name=_INTEGRATE_NAME,
                        content=(ToolContentBlock(type="text", data={"text": (
                            f"integrate_conflict: {bounded}\n"
                            f"Applied paths: {json.dumps(result.applied)}\n"
                            f"Retained versions: {json.dumps(dict(result.retained))}\n"
                            "Review the parent and preserved child diff. Inspect remaining paths separately "
                            "before retrying. Keep the child until conflicts are resolved."
                        )}),),
                        status=ResultStatus.ERROR,
                        is_error=True,
                        error_code="integrate_conflict",
                        error_message=bounded,
                        metadata=metadata,
                    )
                return _text_result(
                    _INTEGRATE_NAME,
                    f"applied {len(result.applied)} path(s) from subagent {child_id} "
                    "into the parent workspace:\n" + "\n".join(f"  {path}" for path in result.applied),
                    metadata,
                )
            if paths is not None or "bundle_id" in arguments:
                return _error(_INTEGRATE_NAME, "invalid_discard_scope",
                              "discard removes the entire child workspace and accepts no paths or bundle_id")
            surface.integrate_discard(child_id)
            return _text_result(
                _INTEGRATE_NAME,
                f"discarded workspace snapshot of subagent {child_id} "
                "(idempotent: repeating discard is a no-op)",
                # Only the isolated checkout was removed. No source files
                # in the parent need attribution for a subsequent Git preview.
                {"child_thread_id": child_id, "action": "discard", "coverage": "exact", "file_changes": ()},
            )
        except ChildActiveError as exc:
            return _error(_INTEGRATE_NAME, "child_still_active", str(exc))
        except ValueError as exc:
            if _unknown_child(exc):
                return _error(_INTEGRATE_NAME, "child_not_found", str(exc))
            raise  # read_only 子/坏路径等:如实上抛,管道唯一归一 tool_error

    def orchestration_use(arguments: Mapping[str, JsonValue]) -> ResolvedUse:
        target = "scope:any" if arguments.get("scope") == "any" else _child_id(arguments)
        return ResolvedUse(frozenset(), (ToolTarget(kind="subagent", value=target),))

    def integrate_use(arguments: Mapping[str, JsonValue]) -> ResolvedUse:
        effects = (
            frozenset({ToolEffect.READ_WORKSPACE}) if arguments.get("action") == "inspect"
            else frozenset({ToolEffect.DESTRUCTIVE, ToolEffect.WRITE_WORKSPACE})
        )
        return ResolvedUse(
            effects,
            (ToolTarget(kind="subagent", value=_child_id(arguments)),),
        )

    # Build the advertised contract and validator from the same session-local fields.
    spawn_properties = dict(_SPAWN_SCHEMA["properties"])
    if not cost_limit_available:
        del spawn_properties["max_cost_micros"]
    spawn_schema = {**_SPAWN_SCHEMA, "properties": spawn_properties}
    spawn = Tool(
        definition=ToolDefinition(
            name=_SPAWN_NAME,
            description=(
                "Proactively delegate independent work in parallel. Returns child_thread_id immediately. "
                "Implementation worker (write): assign a component behind an agreed interface while you build "
                "the caller, or assign contract tests while you implement. Investigator (read_only): answer a "
                "specific question in the current tree while you work elsewhere. Keep simple work local. "
                "Children start with only your task and context_summary. Specify ownership, constraints, "
                "interfaces, tests and the requested result. Relay later changes with send_to_subagent. "
                "The child runs in its own thread with a budget "
                "share carved from this turn's remaining budget (at most half per dimension); "
                "it cannot spend beyond that share. Use wait_subagent to collect its conclusion. "
                "workspace_mode read_only (default) shares this workspace with writes vetoed; "
                "write starts in a separate Git worktree at the parent commit, excluding dirty parent edits. "
                "Review write results with integrate_child_workspace, resolve overlaps and test the combined changes."
            ),
            input_schema=spawn_schema,
        ),
        validate_input=json_schema_input(spawn_schema, normalize_integers=True),
        run=spawn_run,
        static_effects=frozenset(),
        resolve_use=lambda arguments: ResolvedUse(frozenset(), ()),
        idempotent=False,
        concurrency_safe=False,
        cancellation_mode=CancellationMode.COOPERATIVE,
        interrupt_behavior=InterruptBehavior.CANCEL,
        timeout_seconds=60.0,
        max_model_output_bytes=64_000,
    )
    wait = Tool(
        definition=ToolDefinition(
            name=_WAIT_NAME,
            description=(
                "Use scope=any to wait for the next worker change and list this turn's workers, "
                "or scope=any with timeout=0 to list immediately. Alternatively give child_thread_id "
                "to wait up to timeout seconds (0..60, default 10) for one subagent to finish and "
                "return its state, conclusion, and pending approvals. Expiry does NOT cancel "
                "the child; it keeps running. paused/interrupted children need a human to "
                "resume their own session; this tool never approves on their behalf."
            ),
            input_schema=_WAIT_SCHEMA,
        ),
        validate_input=_validate_wait,
        run=wait_run,
        static_effects=frozenset(),
        resolve_use=orchestration_use,
        idempotent=True,
        concurrency_safe=True,
        cancellation_mode=CancellationMode.COOPERATIVE,
        interrupt_behavior=InterruptBehavior.CANCEL,
        timeout_seconds=65.0,
        max_model_output_bytes=64_000,
    )
    send = Tool(
        definition=ToolDefinition(
            name=_SEND_NAME,
            description=(
                "Append a steering message to a subagent's thread; the child reads it at its "
                "next step boundary. Does not interrupt the child's current step."
            ),
            input_schema=_SEND_SCHEMA,
        ),
        validate_input=_validate_send,
        run=send_run,
        static_effects=frozenset(),
        resolve_use=orchestration_use,
        idempotent=False,
        concurrency_safe=False,
        cancellation_mode=CancellationMode.COOPERATIVE,
        interrupt_behavior=InterruptBehavior.CANCEL,
        timeout_seconds=10.0,
        max_model_output_bytes=4_000,
    )
    cancel = Tool(
        definition=ToolDefinition(
            name=_CANCEL_NAME,
            description=(
                "Request cancellation of a subagent. Returns the convergence path: signalled "
                "(in-process driver injected) or queued (item appended; the child executor "
                "converges at its step boundary). Terminal children cannot be cancelled."
            ),
            input_schema=_CANCEL_SCHEMA,
        ),
        validate_input=_validate_cancel,
        run=cancel_run,
        static_effects=frozenset(),
        resolve_use=orchestration_use,
        idempotent=True,
        concurrency_safe=False,
        cancellation_mode=CancellationMode.COOPERATIVE,
        interrupt_behavior=InterruptBehavior.CANCEL,
        timeout_seconds=10.0,
        max_model_output_bytes=4_000,
    )
    integrate = Tool(
        definition=ToolDefinition(
            name=_INTEGRATE_NAME,
            description=(
                "Inspect, apply, or discard a write-mode subagent's workspace changes. "
                "The child must be terminal (completed/failed/cancelled). inspect returns "
                "the allocation base, paths, hashes, parent_conflicts, bounded diff and bundle_id. Inspect all paths "
                "first. For a subset, inspect again with paths. Apply with the same paths and bundle_id. "
                "Preflight conflicts write nothing. On integrate_conflict check applied, conflicts and retained "
                "before retrying. Verify the combined parent changes after the last apply. "
                "Discard removes the entire child worktree, including unapplied edits. It is idempotent. "
                "Approval follows policy for inspect. Apply and discard are destructive."
            ),
            input_schema=_INTEGRATE_SCHEMA,
        ),
        validate_input=_validate_integrate,
        run=integrate_run,
        static_effects=frozenset({ToolEffect.READ_WORKSPACE, ToolEffect.DESTRUCTIVE, ToolEffect.WRITE_WORKSPACE}),
        resolve_use=integrate_use,
        idempotent=False,
        concurrency_safe=False,
        cancellation_mode=CancellationMode.COOPERATIVE,
        interrupt_behavior=InterruptBehavior.CANCEL,
        timeout_seconds=60.0,
        max_model_output_bytes=256_000,
    )
    return (spawn, wait, send, cancel, integrate)
