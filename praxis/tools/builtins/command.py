"""bash 内置工具(移植旧 agent_runtime shell.py:653-840 的子进程/进程组语义,修正 EOF)。

执行算法(brief Step 3,修正 asyncio 的 EOF 语义):
1. ``[*sandbox.argv_prefix, "/bin/bash", "-lc", command]``,cwd=workspace,
   stdout/stderr 管道,``start_new_session=True``(独立进程组,超时才能整组回收);
   子进程环境由 ``child_env`` 唯一构造(R-T16-2:固定 PATH、HOME/TMPDIR 指向
   沙箱可写 scratch、不继承任何宿主环境变量——凭据不可见)。run 只允许经
   管道调用:管道对 EXECUTE_PROCESS 恒编译沙箱(后端不可用已在 decide 第 7 步
   deny);``exec_ctx.sandbox=None`` 为单测路径直跑。trusted-local 等不可沙箱化
   策略在编译期 SandboxRefusal → 管道转 sandbox_refused 结果(R9 fail-closed);
2. 读管道任务与主进程监视并发启动——边跑边读,大输出不会把管道灌满造成死锁;
3. 主进程退出的判据是 ``proc.returncode``(子进程回收事件),**不是** ``proc.wait()``:
   CPython 的 ``wait()`` 把"进程退出"与"所有管道 EOF"混为一谈,后台孙进程持写端
   时 wait() 会拖到孙进程自然退出——这正是 B20 形态要修正的点;
4. ``wait_for`` 主进程退出;超时 → SIGTERM 整组 → 5s 宽限 → SIGKILL 整组;
5. 主进程退出后,每个管道只再给 0.5s 收尾读取(读到多少算多少);若 wait() 仍未完成,
   整组 SIGTERM(组已空则跳过宽限)→ SIGKILL → 2s 短探;仍等不到 EOF
   (setsid 逃逸到组外的孙进程持管道 fd)→ 取消挂起任务直接返回——逃逸进程
   Phase 1 不追杀(manage_command 清理是 Phase 3),subprocess transport 由引用
   消亡时(GC,循环尚存活)惰性关闭。
6. 每路输出缓冲有硬上限(``MAX_STREAM_BUFFER_BYTES``,对齐旧
   ``_MAX_STREAM_BYTES=16_000``):超限字节继续读但丢弃——不能停止读取,否则管道
   灌满反而阻塞子进程;超限计入 truncated。
7. 非零退出码不是 is_error(命令确实执行了),exit_code 放 metadata。

取消(MANAGED_PROCESS/CANCEL):run() 的**所有** await 阶段共用一个
CancelledError 出口——SIGTERM 整组 → 有界退出宽限 → SIGKILL 整组(宽限期间被
二次 cancel 立即升级 KILL)→ 取消并回收三个任务 → 透传 CancelledError。
不用 ``call_later`` 延迟致命信号:事件循环可能先于定时器关闭。

给出 ``yield_time_seconds`` 时由独立 worker 承接命令、沙箱临时目录与有界日志。
窗口内退出直接返回终态。仍运行时返回 ``state="running"`` 与 ``session_id``，
后续进程可从同一工作区调用 ``manage_command`` 读取、等待或取消。
前台和后台共用 ``process.CommandExecution`` 的退出、排空与整组信号原语。

ToolResult 占位符约定同 filesystem.py:``tool_call_id="pending"``,管道替换。
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, cast

from praxis.protocol.json import JsonValue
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
    normalize_process_network_domain,
)
from praxis.tools.builtins.child_env import child_env, scratch_dir_for
from praxis.tools.builtins.filesystem import PENDING_TOOL_CALL_ID
from praxis.tools.builtins.process import CommandExecution as CommandExecution
from praxis.tools.builtins.process import CommandOutcome

if TYPE_CHECKING:
    from praxis.tools.builtins.command_sessions import CommandSessionHandle, CommandSessions

_DEFAULT_TIMEOUT_SECONDS = 120.0
_MAX_TIMEOUT_SECONDS = 600.0
_MAX_YIELD_SECONDS = 60.0
_MAX_OUTPUT_BYTES = 30_000


class CommandSessionError(RuntimeError):
    """后台命令会话的公开失败口径(``code`` 进 ``tool_result.error_code``)。

    定义在 command.py 而非 command_sessions.py,是为了让 command_sessions
    单向依赖执行器模块:bash 只需捕获本异常,不存在循环 import。
    """

    def __init__(self, code: str, message: str, *, session_id: str | None = None) -> None:
        self.code = code
        self.message = message
        self.session_id = session_id
        super().__init__(message)


def _terminal_result(
    *,
    stdout: str,
    stderr: str,
    truncated: bool,
    timed_out: bool,
    exit_code: int | None,
    pid: int,
    pgid: int,
    redactions: tuple[str, ...] = (),
) -> ToolResult:
    """把命令终态投影成 bash 的 ToolResult(foreground 与 yield 窗口内退出共用)。"""
    text = stdout if not stderr else (f"{stdout}\n{stderr}" if stdout else stderr)
    for value in redactions:
        text = text.replace(value, "[redacted]")
    encoded = text.encode("utf-8")
    if len(encoded) > _MAX_OUTPUT_BYTES:
        text = encoded[:_MAX_OUTPUT_BYTES].decode("utf-8", errors="ignore")
        truncated = True
    error_message = (
        "command timed out and its process group was terminated" if timed_out else None
    )
    return ToolResult(
        tool_call_id=PENDING_TOOL_CALL_ID,
        tool_name="bash",
        content=(ToolContentBlock(type="text", data={"text": text}),),
        status=ResultStatus.TIMEOUT if timed_out else ResultStatus.OK,
        is_error=timed_out,
        error_code="timeout" if timed_out else None,
        error_message=error_message,
        truncated=truncated,
        metadata={
            "exit_code": exit_code,
            "timed_out": timed_out,
            "pid": pid,
            "pgid": pgid,
            # R-T15-10:终态词汇与 CommandSessionView.status 统一,不再另说 "exited"。
            "state": "completed",
        },
    )


def _error_result(*, code: str, message: str, session_id: str | None = None) -> ToolResult:
    return ToolResult(
        tool_call_id=PENDING_TOOL_CALL_ID,
        tool_name="bash",
        content=(ToolContentBlock(type="text", data={"text": f"{code}: {message}"}),),
        status=ResultStatus.ERROR,
        is_error=True,
        error_code=code,
        error_message=message,
        metadata={"session_id": session_id} if session_id is not None else {},
    )


ISOLATED_COMMAND_HELP = (
    " Delivery mode runs offline in an isolated copy without .git. Command edits stay in a candidate bundle. "
    "Use native file tools for workspace edits and preview_changes for the actual Git delivery."
)


def isolated_process_workspace(context: ToolExecContext) -> Path:
    """Select the candidate given to this already-approved dispatch."""
    if (
        context.sandbox is None or context.resolved_use is None or not context.resolved_use.process_isolated
        or context.process_workspace is None or context.process_checkpoint_id is None
    ):
        raise CommandSessionError("command_session_unavailable", "isolated command workspace was not prepared")
    return context.process_workspace


async def start_isolated_command(
    sessions: CommandSessions | None, context: ToolExecContext, *,
    argv: Sequence[str], cwd: Path, env: Mapping[str, str], timeout: float, wait: float | None = None,
) -> CommandSessionHandle:
    candidate = isolated_process_workspace(context)
    spec = context.sandbox
    assert spec is not None
    if sessions is None or context.dispatch_item_id is None:
        raise CommandSessionError("command_session_unavailable", "isolated command has no durable session owner")
    try:
        return await sessions.start(
            argv, env=env, timeout_seconds=timeout,
            yield_time_seconds=wait if wait is not None else timeout + 15,
            sandbox_scratch=spec.scratch_dir, handoff=context.handoff_sandbox,
            dispatch_item_id=context.dispatch_item_id, execution_workspace=candidate, cwd=cwd,
            process_checkpoint_id=context.process_checkpoint_id,
        )
    except asyncio.CancelledError:
        with suppress(CommandSessionError):
            await sessions.cancel("cmd_" + context.dispatch_item_id)
        raise


def create_bash_tool(
    workspace: Path, *, sessions: CommandSessions | None = None, isolated: bool = False,
) -> Tool:
    effects = frozenset(
        {ToolEffect.EXECUTE_PROCESS, ToolEffect.WRITE_WORKSPACE} if isolated else {ToolEffect.EXECUTE_PROCESS}
    )
    network_schema: dict[str, JsonValue] = {
        "type": "array",
        "items": {"type": "string"},
        "minItems": 1,
        "maxItems": 16,
        "description": (
            "Exact public DNS names needed by this foreground command. Omit for offline execution. "
            "Only HTTP(S) via the scoped proxy is available. Do not use with yield_time_seconds."
        ),
    }
    network_property = {} if isolated else {"network_domains": network_schema}
    validate_input = json_schema_input(
        {
            "type": "object",
            "properties": {
                **network_property,
                "command": {"type": "string", "minLength": 1},
                "timeout_seconds": {
                    "type": "number",
                    "minimum": 1,
                    "maximum": _MAX_TIMEOUT_SECONDS,
                },
                "yield_time_seconds": {
                    "type": "number",
                    "exclusiveMinimum": 0,
                    "maximum": _MAX_YIELD_SECONDS,
                },
            },
            "required": ("command",),
            "additionalProperties": False,
        }
    )

    async def spawn(argv: Sequence[str], env: Mapping[str, str] | None) -> CommandExecution:
        return await CommandExecution.spawn(argv=argv, cwd=workspace, env=env)

    def terminal_handle_result(handle: CommandSessionHandle) -> ToolResult:
        return _terminal_result(
            stdout=handle.stdout, stderr=handle.stderr, truncated=handle.truncated,
            timed_out=handle.timed_out, exit_code=handle.exit_code, pid=handle.pid, pgid=handle.pgid,
        )

    def recover_result(dispatch_item_id: str) -> ToolResult | None:
        handle = sessions.retained_result(dispatch_item_id) if sessions is not None else None
        if handle is None:
            return None
        result = terminal_handle_result(handle)
        return replace(result, metadata={
            **result.metadata, "recovered_from_worker": True, "session_id": handle.session_id,
        })

    async def run(
        arguments: Mapping[str, JsonValue],
        exec_ctx: ToolExecContext,
    ) -> ToolResult:
        args = validate_input(arguments)
        command = cast("str", args["command"])
        timeout = cast("float", args.get("timeout_seconds", _DEFAULT_TIMEOUT_SECONDS))
        yield_seconds = cast("float | None", args.get("yield_time_seconds"))
        # 沙箱接线(Task 7):argv_prefix 拼在真实命令之前(sandbox-exec -p profile)。
        # R-T16-2:子进程环境一律由 child_env 构造(固定 PATH、HOME/TMPDIR 指向
        # scratch、宿主变量与凭据不透传);sandbox=None 为单测路径直跑,用同一份
        # 最小环境(进程私有临时目录作 scratch),不存在透传 os.environ 的第二条路径。
        spec = exec_ctx.sandbox
        prefix = spec.argv_prefix if spec is not None else ()
        try:
            execution_workspace = isolated_process_workspace(exec_ctx) if isolated else workspace
        except CommandSessionError as exc:
            return _error_result(code=exc.code, message=exc.message)
        env = child_env(scratch_dir_for(spec), execution_workspace)
        if spec is not None:
            env.update(spec.network_env)
        argv = (*prefix, "/bin/bash", "-lc", command)

        # 持久 worker 先登记进程组，再释放命令。
        if yield_seconds is not None or isolated:
            # M6:没有 owner 时 yield 不可能兑现(会静默退化成前台阻塞),fail loud。
            if sessions is None:
                return _error_result(
                    code="command_session_unavailable",
                    message=(
                        "background command sessions are unavailable: this bash tool was "
                        "built without a CommandSessions owner"
                    ),
                )
            try:
                if isolated:
                    handle = await start_isolated_command(
                        sessions, exec_ctx, argv=argv, cwd=execution_workspace, env=env,
                        timeout=timeout, wait=yield_seconds,
                    )
                else:
                    assert yield_seconds is not None
                    handle = await sessions.start(
                        argv, env=env, timeout_seconds=timeout, yield_time_seconds=yield_seconds,
                        sandbox_scratch=spec.scratch_dir if spec and exec_ctx.handoff_sandbox else None,
                        handoff=exec_ctx.handoff_sandbox,
                        workspace_write_fd=exec_ctx.workspace_write_fd,
                        dispatch_item_id=exec_ctx.dispatch_item_id,
                    )
            except CommandSessionError as exc:
                error = _error_result(code=exc.code, message=exc.message, session_id=exc.session_id)
                return (
                    replace(error, status=ResultStatus.OUTCOME_UNKNOWN)
                    if isolated and exc.code == "command_outcome_unknown" else error
                )
            if handle.status != "running":
                if handle.status == "lost":
                    error = _error_result(
                        code="command_session_lost",
                        message=f"command session {handle.session_id} lost its process before completion",
                        session_id=handle.session_id if isolated else None,
                    )
                    return replace(error, status=ResultStatus.OUTCOME_UNKNOWN) if isolated else error
                if isolated and handle.status == "cancelled":
                    return replace(_error_result(
                        code="command_cancelled", message="isolated command was cancelled",
                        session_id=handle.session_id,
                    ), status=ResultStatus.CANCELLED)
                result = terminal_handle_result(handle)
                if exec_ctx.dispatch_item_id is not None:
                    return replace(result, metadata={**result.metadata, "session_id": handle.session_id})
                return result
            return ToolResult(
                tool_call_id=PENDING_TOOL_CALL_ID,
                tool_name="bash",
                content=(
                    ToolContentBlock(
                        type="text",
                        data={
                            "text": (
                                f"command is running in background session {handle.session_id} "
                                f"(pid {handle.pid}); use manage_command with this session_id "
                                "to read, check status, wait, or cancel it"
                            )
                        },
                    ),
                ),
                status=ResultStatus.OK,
                metadata={
                    "session_id": handle.session_id,
                    "pid": handle.pid,
                    "pgid": handle.pgid,
                    "state": "running",
                },
            )

        async def wait(execution: CommandExecution) -> CommandOutcome:
            try:
                return await execution.wait_terminal(timeout)
            except asyncio.CancelledError:
                await execution.cancel()
                raise

        if sessions is not None and spec is not None and exec_ctx.workspace_write_fd is not None:
            async with sessions.register_foreground(
                argv, cwd=workspace, env=env, scratch=spec.scratch_dir,
                workspace_write_fd=exec_ctx.workspace_write_fd,
                handoff=exec_ctx.handoff_sandbox,
            ) as owned:
                execution = await CommandExecution.attach(owned.process, kill_group=owned.signal)
                outcome = await wait(execution)
        else:
            execution = await spawn(argv, env)
            outcome = await wait(execution)
        return _terminal_result(
            stdout=outcome.stdout,
            stderr=outcome.stderr,
            truncated=outcome.truncated,
            timed_out=outcome.timed_out,
            exit_code=outcome.exit_code,
            pid=execution.pid,
            pgid=execution.pid,
            redactions=spec.network_redactions if spec is not None else (),
        )

    def resolve_use(arguments: Mapping[str, JsonValue]) -> ResolvedUse:
        domains = tuple(
            normalize_process_network_domain(host)
            for host in cast("tuple[str, ...]", arguments.get("network_domains", ()))
        )
        if domains and (isolated or arguments.get("yield_time_seconds") is not None):
            raise ValueError("network_domains is only available to a foreground command without handoff")
        return ResolvedUse(
            effects=effects | {ToolEffect.NETWORK} if domains else effects,
            targets=(
                ToolTarget(kind="path", value=str(workspace.resolve())),
                *(ToolTarget(kind="network_domain", value=host) for host in sorted(set(domains))),
            ),
            process_isolated=isolated,
            network_domains=domains,
        )

    return Tool(
        definition=ToolDefinition(
            name="bash",
            description=(
                "Run a shell command with /bin/bash -lc in the workspace; "
                "returns combined stdout/stderr and exit_code. Commands run under the "
                "OS sandbox compiled from the permission policy; policies that cannot "
                "be sandboxed (e.g. trusted-local with write grants) refuse execution "
                "with sandbox_refused — use the read/write tools for file edits instead. "
                "The subprocess receives only a minimal environment: host environment "
                "variables and credentials are not visible to it. Commands run offline by default. "
                + ("" if isolated else (
                    "Use network_domains to ask for exact destinations before running a foreground command. "
                ))
                + "Set yield_time_seconds to return while a long command keeps running in "
                "the background; the result then carries a session_id for manage_command."
                + (ISOLATED_COMMAND_HELP if isolated else "")
            ),
            input_schema={
                "type": "object",
                "properties": {
                    **network_property,
                    "command": {"type": "string", "description": "Shell command text."},
                    "timeout_seconds": {
                        "type": "number",
                        "description": (
                            f"Wall-clock timeout, 1..{_MAX_TIMEOUT_SECONDS:.0f} "
                            f"(default {_DEFAULT_TIMEOUT_SECONDS:.0f}); the whole process "
                            "group is killed on timeout."
                        ),
                    },
                    "yield_time_seconds": {
                        "type": "number",
                        "description": (
                            f"Return after this many seconds if the command is still running "
                            f"(0 < x <= {_MAX_YIELD_SECONDS:.0f}); the command continues in a "
                            "background session addressable with manage_command. Omit for the "
                            "synchronous behavior."
                        ),
                    },
                },
                "required": ("command",),
                "additionalProperties": False,
            },
        ),
        validate_input=validate_input,
        run=run,
        static_effects=effects if isolated else effects | {ToolEffect.NETWORK},
        resolve_use=resolve_use,
        idempotent=False,
        concurrency_safe=False,
        cancellation_mode=CancellationMode.MANAGED_PROCESS,
        interrupt_behavior=InterruptBehavior.CANCEL,
        timeout_seconds=625 if isolated else 605,
        max_model_output_bytes=_MAX_OUTPUT_BYTES,
        recover_result=recover_result if sessions is not None else None,
    )
