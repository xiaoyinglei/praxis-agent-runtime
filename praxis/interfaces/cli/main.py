"""Praxis 最小 CLI(设计 §5.12;findings C1/C7/C8 形态预防)。

硬契约(import-linter praxis_cli_via_sdk):本包只 import praxis.interfaces.sdk,
core/store 一律经 sdk re-export(R14)触达,装配一律 sdk.open_session。

退出码统一(C7/C8):``0 完成 / 1 失败 / 2 暂停或中断 / 3 用法错误 / 130 取消``。
click 原生 UsageError 默认退出码 2,由 _UsageExit3Group 在参数解析与子命令分派
两个入口拦截重映射为 3——console 入口与 typer.testing.CliRunner 共用
``get_command(app)`` 构造的同一个 Group 类,两条路径行为一致。

chat(C1):每 turn 一个错误边界,任何 Exception 显示后回到输入态,永不退出会话。
"""

from __future__ import annotations

import asyncio
import sys
import threading
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from functools import partial
from pathlib import Path
from sqlite3 import DatabaseError
from typing import Any, Literal, NoReturn, cast
from uuid import uuid4

import click
import typer
from typer.core import TyperGroup

from praxis.interfaces.chat import Chat, ExitChat, parse_resolutions
from praxis.interfaces.cli.agent_cli import app as agent_app
from praxis.interfaces.cli.channels_cli import app as channels_app
from praxis.interfaces.cli.delivery_cli import checkpoint_app, delivery_app, echo_verification
from praxis.interfaces.cli.host_cli import app as host_app
from praxis.interfaces.cli.host_cli import print_queued, require_running_host
from praxis.interfaces.cli.mcp_cli import app as mcp_app
from praxis.interfaces.cli.memory_cli import app as memory_app
from praxis.interfaces.cli.models_cli import app as models_app
from praxis.interfaces.cli.plugin_cli import app as plugin_app
from praxis.interfaces.cli.render import render_item
from praxis.interfaces.cli.web_cli import app as web_app
from praxis.interfaces.host_process import HostPaths
from praxis.interfaces.sdk import (
    PERMISSION_MODES,
    UNLIMITED,
    ChannelForbiddenError,
    CompletionPolicy,
    ConversationBusy,
    HostJobs,
    Limits,
    McpBundle,
    ModelResponse,
    PermissionMode,
    PermissionNotice,
    PermissionPolicy,
    ResumeNotConfirmed,
    ScriptedAdapter,
    Session,
    TurnResult,
    TurnStatus,
    channel_resume_ceiling,
    connect_mcp_servers,
    load_scripted_responses,
    open_reader,
    open_session,
    open_session_controls,
    resolve_declared_policy,
    resolve_mcp_config_path,
    resolve_resume_location,
)
from praxis.interfaces.sdk import scripted_response_from_entry as _scripted_entry  # noqa: F401
from praxis.interfaces.tui.app import run_terminal

EXIT_COMPLETED = 0
EXIT_FAILED = 1
EXIT_PAUSED = 2
EXIT_USAGE = 3
EXIT_CANCELLED = 130

_DEFAULT_THREAD = "default"

_WORKSPACE_OPT = typer.Option(None, "--workspace", help="Workspace directory (default: cwd).")
_MODEL_OPT = typer.Option(
    None,
    "--model",
    help="Registered model id (else the default; PRAXIS_MODEL_ID is the unregistered escape hatch).",
)
_BACKGROUND_OPT = typer.Option(False, "--background", help="Queue work for the detached worker.")
_DELIVERY_OPT = typer.Option(False, "--enable-delivery", help="Record file edits for local delivery.")
_COMPLETION_OPT = typer.Option(None, "--completion-policy", help="Path to a versioned completion policy JSON file.")
_SCRIPTED_OPT = typer.Option(None, "--scripted", help="Scripted responses JSON path (offline/acceptance).")
_THREAD_OPT = typer.Option(None, "--thread", help='Thread id (default: "default"; R15 stable across commands).')
_CONFIRM_OPT = typer.Option(False, "--confirm", help="Resume an interrupted turn (human guard, §5.2).")
_ALLOW_OPT = typer.Option([], "--allow", help="Approve this pending approval call id (repeatable).")
_DENY_OPT = typer.Option([], "--deny", help="Deny this pending approval call id (repeatable).")
_RESOLVE_OPT = typer.Option([], "--resolve", help="Use ID=ACTION shown by status TURN_ID.")
_RECONCILE_OPT = typer.Option([], "--reconcile", help="Reconcile outcome-unknown call: CALL_ID=ok|failed.")
_AFTER_SEQ_OPT = typer.Option(0, "--after-seq", help="Only render items with seq greater than this.")
_TURN_ARG = typer.Argument(None, help="Turn id (omit: list the thread's turns).")
# Task 8 策略入口(R6-6):--policy 覆盖 .praxis/permissions.json 声明;
# --mode 正交于策略(C5:bypass 永不进策略、永不落盘)。
_POLICY_OPT = typer.Option(
    None, "--policy", help="PermissionPolicy JSON file (overrides .praxis/permissions.json)."
)
_MODE_OPT = typer.Option(
    None,
    "--mode",
    click_type=click.Choice(PERMISSION_MODES),
    help="Approval mode override; orthogonal to policy rules, never persisted.",
)
# 阶段4 T3:预算树 root limits(约定预算,耗尽 → PAUSED 可补预算续跑;
_MAX_TOKENS_OPT = typer.Option(
    None, "--max-tokens", help="Budget cap on total tokens; exhaustion pauses (resume --extend-tokens)."
)
_MAX_COST_MICROS_OPT = typer.Option(
    None,
    "--max-cost-micros",
    help="Budget cap on cost in micros; needs model pricing, else pauses pricing_unavailable.",
)
_MAX_STEPS_OPT = typer.Option(
    None, "--max-steps", help="Optional tool round budget. No default step limit. Resume with --extend-steps."
)
_EXTEND_TOKENS_OPT = typer.Option(
    None, "--extend-tokens", help="Add tokens to the turn's budget and resume (budget_extension item)."
)
_EXTEND_COST_MICROS_OPT = typer.Option(
    None, "--extend-cost-micros", help="Add cost micros to the turn's budget and resume (budget_extension item)."
)
_EXTEND_STEPS_OPT = typer.Option(
    None, "--extend-steps", help="Add tool rounds to the turn's budget and resume (budget_extension item)."
)
# T15(T3 minor⑩):web/browser 维出路旗标补齐(与 _BUDGET_EXTEND_FLAGS 同源)。
_EXTEND_WEB_REQUESTS_OPT = typer.Option(
    None, "--extend-web-requests", help="Add web requests to the turn's budget and resume (budget_extension item)."
)
_EXTEND_BROWSER_REQUESTS_OPT = typer.Option(
    None,
    "--extend-browser-requests",
    help="Add browser renders to the turn's budget and resume (budget_extension item).",
)
# 阶段4 T13:memory 开关与 composition 参数一致(默认 False = 历史路径零扰动)。
_TOOL_MODE_OPT = typer.Option(
    "auto", "--tool-mode", click_type=click.Choice(["auto", "full"]),
    help="Discover optional tools on demand (auto) or publish all allowed definitions (full).",
)
_ENABLE_MEMORY_OPT = typer.Option(
    False,
    "--enable-memory",
    help="Enable workspace memory (background extraction driver + read_memory tool).",
)
# R-FINAL-C1:resume 的库路由出口——write 子从自身工作区 resume 时指向父库
# (同库纪律;缺省按 workspace/.praxis/praxis.sqlite 推导)。子装配身份经
# resume_turn_id 从 binding 重建,--db-path 只解决"库在哪"的发现面。
_DB_PATH_OPT = typer.Option(
    None,
    "--db-path",
    readable=False,
    help="Session database file (resume a child from its own workspace: point at the parent db).",
)
# R-T3-6:耗尽维 → 对应补预算旗标(CLI 文案点名出路;steps 死路关闭)。
# T15(T3 minor⑩):web_requests/browser_requests 补齐——五维全覆盖。
_BUDGET_EXTEND_FLAGS: Mapping[str, str] = {
    "tokens": "--extend-tokens",
    "cost_micros": "--extend-cost-micros",
    "steps": "--extend-steps",
    "web_requests": "--extend-web-requests",
    "browser_requests": "--extend-browser-requests",
}


# ---------------------------------------------------------------------------
# typer app:C8 用法错误 → 退出码 3
# ---------------------------------------------------------------------------


def _fail_usage(exc: click.UsageError) -> NoReturn:
    exc.show()
    raise SystemExit(EXIT_USAGE)


def _fail_runtime(message: str) -> NoReturn:
    typer.echo(f"error: {message}", err=True)
    raise typer.Exit(EXIT_FAILED) from None


class _UsageExit3Group(TyperGroup):
    """UsageError(含 BadParameter/缺参/未知命令)统一重映射为退出码 3。"""

    def make_context(
        self,
        info_name: str | None,
        args: list[str],
        parent: click.Context | None = None,
        **extra: Any,
    ) -> click.Context:
        try:
            return super().make_context(info_name, args, parent, **extra)
        except click.UsageError as exc:
            _fail_usage(exc)

    def invoke(self, ctx: click.Context) -> Any:
        try:
            return super().invoke(ctx)
        except click.UsageError as exc:
            _fail_usage(exc)
        except (DatabaseError, OSError) as exc:
            _fail_runtime(str(exc))


app = typer.Typer(
    cls=_UsageExit3Group,
    name="agent",
    help=(
        "Praxis workspace agent "
        "(run/chat/resume/host/cancel/status/log/steer/verify/models/web/mcp/memory/agent)."
    ),
    add_completion=False,
    no_args_is_help=True,
)
app.add_typer(models_app, name="models")
app.add_typer(web_app, name="web")
app.add_typer(mcp_app, name="mcp")
app.add_typer(plugin_app, name="plugin")
app.add_typer(memory_app, name="memory")
app.add_typer(agent_app, name="agent")
app.add_typer(host_app, name="host")
app.add_typer(channels_app, name="channels")
app.add_typer(checkpoint_app, name="checkpoint")
app.add_typer(delivery_app, name="delivery")


# ---------------------------------------------------------------------------
# 装配与会话打开(全部经 sdk;每命令 <60 行)
# ---------------------------------------------------------------------------


def _resolve_workspace(workspace: Path | None) -> Path:
    return Path(workspace) if workspace is not None else Path.cwd()


def _database_path(workspace: Path, db_path: Path | None) -> Path:
    return db_path if db_path is not None else workspace / ".praxis" / "praxis.sqlite"


def _fail_database(workspace: Path, db_path: Path | None, exc: DatabaseError | OSError) -> NoReturn:
    _fail_runtime(f"session database {_database_path(workspace, db_path)}: {exc}")


def _load_scripted(path: Path) -> list[ModelResponse]:
    try:
        return load_scripted_responses(path)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from None


def _resolve_thread(thread: str | None) -> str:
    """R15:省略 --thread 一律落稳定线程 "default"——跨调用可发现(log/status 找得到),
    也供阶段16 真实模型 smoke 检查;--thread 显式覆盖保持线程隔离语义。"""
    return thread if thread is not None else _DEFAULT_THREAD


def _nonneg_flag(value: int | None, flag: str) -> int | None:
    """预算旗标边界拒绝:负值不是限额(预算只增不减),BadParameter → 退出码 3。"""
    if value is not None and value < 0:
        raise typer.BadParameter(f"{flag} must be >= 0, got {value}")
    return value


def _budget_from_flags(max_tokens: int | None, max_cost_micros: int | None, max_steps: int | None) -> Limits:
    """run --max-* → root limits;全缺省 = UNLIMITED(历史路径零扰动)。"""
    return Limits(
        tokens=_nonneg_flag(max_tokens, "--max-tokens"),
        cost_micros=_nonneg_flag(max_cost_micros, "--max-cost-micros"),
        steps=_nonneg_flag(max_steps, "--max-steps"),
    )


def _extend_from_flags(
    extend_tokens: int | None,
    extend_cost_micros: int | None,
    extend_steps: int | None,
    extend_web_requests: int | None = None,
    extend_browser_requests: int | None = None,
) -> dict[str, int]:
    """resume --extend-* → Limits 维度增量映射;空映射 = 不补预算。"""
    extend: dict[str, int] = {}
    tokens = _nonneg_flag(extend_tokens, "--extend-tokens")
    if tokens is not None:
        extend["tokens"] = tokens
    cost = _nonneg_flag(extend_cost_micros, "--extend-cost-micros")
    if cost is not None:
        extend["cost_micros"] = cost
    steps = _nonneg_flag(extend_steps, "--extend-steps")
    if steps is not None:
        extend["steps"] = steps
    web = _nonneg_flag(extend_web_requests, "--extend-web-requests")
    if web is not None:
        extend["web_requests"] = web
    browser = _nonneg_flag(extend_browser_requests, "--extend-browser-requests")
    if browser is not None:
        extend["browser_requests"] = browser
    return extend


def _load_policy_file(path: Path) -> PermissionPolicy:
    """--policy JSON → PermissionPolicy;坏文件/坏 JSON → BadParameter(退出码 3,边界拒绝)。"""
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise typer.BadParameter(f"--policy file not found: {path}") from None
    except (OSError, UnicodeDecodeError) as exc:
        raise typer.BadParameter(f"cannot read policy file {path}: {exc}") from None
    try:
        return PermissionPolicy.model_validate_json(raw)
    except ValueError as exc:  # pydantic strict 冻结模型:ValidationError ⊂ ValueError
        raise typer.BadParameter(f"invalid PermissionPolicy JSON {path}: {exc}") from None


def _completion_policy(path: Path | None) -> CompletionPolicy | None:
    if path is None:
        return None
    try:
        return CompletionPolicy.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(f"invalid completion policy {path}: {exc}") from None


def _open_session_guarded(
    workspace: Path,
    adapter: Any,
    *,
    model: str | None = None,
    policy: PermissionPolicy | None,
    mode: PermissionMode | None,
    thread_id: str,
    extra_tools: Sequence[Any] = (),
    integrations: Sequence[Any] = (),
    budget: Limits = UNLIMITED,
    enable_memory: bool = False,
    db_path: Path | None = None,
    resume_turn_id: str | None = None,
    enable_delivery: bool = False,
    tool_mode: str = "auto",
    completion_policy: CompletionPolicy | None = None,
) -> Session:
    """R12:open_session 的 ValueError(损坏的既有状态,如 .praxis/permissions.json
    无法解析)是运行时失败 → 干净错误消息 + EXIT_FAILED(1),绝不裸 traceback(C4)。
    KeyError 来自模型注册表(未注册/无默认),属于显式配置选择错误 → EXIT_USAGE(3)。
    用法错误(--policy/--scripted 坏参)在此之前已以 BadParameter 抛出,保持退出码 3。"""
    try:
        return open_session(
            workspace,
            adapter,
            model=model,
            policy=policy,
            mode=mode,
            thread_id=thread_id,
            extra_tools=extra_tools,
            integrations=integrations,
            budget=budget,
            enable_memory=enable_memory,
            db_path=db_path,
            resume_turn_id=resume_turn_id,
            enable_delivery=enable_delivery, tool_mode=tool_mode,
            completion_policy=completion_policy,
        )
    except KeyError as exc:
        message = exc.args[0] if exc.args else str(exc)
        typer.echo(f"error: {message}", err=True)
        raise typer.Exit(EXIT_USAGE) from None
    except DatabaseError as exc:
        _fail_database(workspace, db_path, exc)
    except ValueError as exc:
        _fail_runtime(str(exc))


def _open_from_options(
    workspace: Path | None,
    model: str | None,
    scripted: Path | None,
    thread: str | None,
    policy: Path | None = None,
    mode: str | None = None,
    budget: Limits = UNLIMITED,
    enable_memory: bool = False,
    db_path: Path | None = None,
    resume_turn_id: str | None = None,
    enable_delivery: bool = False,
    tool_mode: str = "auto",
    completion_policy: CompletionPolicy | None = None,
) -> Session:
    # Task 8:policy/mode 经 sdk 透传给 composition(来源序在 composition 执行;
    # mode 与 policy 正交,C5——这里不折叠、不改写)。
    resolved_policy = _load_policy_file(Path(policy)) if policy is not None else None
    resolved_mode = cast("PermissionMode | None", mode)
    if scripted is not None:
        adapter: Any = ScriptedAdapter(_load_scripted(Path(scripted)))
        return _open_session_guarded(
            _resolve_workspace(workspace),
            adapter,
            policy=resolved_policy,
            mode=resolved_mode,
            thread_id=_resolve_thread(thread),
            budget=budget,
            enable_memory=enable_memory,
            db_path=db_path,
            resume_turn_id=resume_turn_id,
            enable_delivery=enable_delivery, tool_mode=tool_mode,
            completion_policy=completion_policy,
        )
    # R-T6-2:CLI 不再直接构造 provider adapter;模型解析与唯一分派都在
    # composition(_adapter_and_spec_from_registry → _adapter_for)。
    return _open_session_guarded(
        _resolve_workspace(workspace),
        None,
        model=model,
        policy=resolved_policy,
        mode=resolved_mode,
        thread_id=_resolve_thread(thread),
        budget=budget,
        enable_memory=enable_memory,
        db_path=db_path,
        resume_turn_id=resume_turn_id,
        enable_delivery=enable_delivery, tool_mode=tool_mode,
        completion_policy=completion_policy,
    )


def _open_controls(
    workspace: Path | None, thread: str | None, *, db_path: Path | None = None,
    policy: Path | None = None, mode: PermissionMode | None = None,
) -> Session:
    try:
        return open_session_controls(
            _resolve_workspace(workspace), thread_id=_resolve_thread(thread), db_path=db_path,
            policy=_load_policy_file(policy) if policy is not None else None,
            mode=mode,
        )
    except DatabaseError as exc:
        _fail_database(_resolve_workspace(workspace), db_path, exc)
    except (OSError, ValueError) as exc:
        _fail_runtime(str(exc))


# ---------------------------------------------------------------------------
# 结果打印与退出码(C7)
# ---------------------------------------------------------------------------


def _echo_notices(notices: tuple[PermissionNotice, ...]) -> None:
    """权限更新披露的单行渲染(D9 等);空元组零输出,退出码不变。"""
    for notice in notices:
        typer.echo(f"notice: {notice.text}")


def _echo_budget_hint(result: TurnResult) -> None:
    """budget_exhausted 暂停的一行文案(T3/R-T3-6):按耗尽维点名对应出路旗标。

    现场结果和重开后的 status 都按耗尽维度展示对应旗标。旧记录缺少维度时列全五项。
    其余暂停原因(approval_required/outcome_unknown)沿用既有渲染,零变化。
    """
    if result.reason == "budget_contention":
        typer.echo(f"  Shared budget changed. Retry with agent resume {result.turn_id}.")
        return
    if result.reason != "budget_exhausted":
        return
    flag = _BUDGET_EXTEND_FLAGS.get(result.budget_dimension or "")
    if flag is not None:
        typer.echo(f"  budget exhausted ({result.budget_dimension}): agent resume {result.turn_id} {flag} N")
    else:
        typer.echo(
            f"  budget exhausted: agent resume {result.turn_id} "
            "--extend-tokens N / --extend-cost-micros N / --extend-steps N / "
            "--extend-web-requests N / --extend-browser-requests N"
        )


def _echo_resolutions(result: TurnResult) -> None:
    typer.echo(f"  outcome unknown calls: {', '.join(result.unknown_calls)}")
    if not result.pending_resolutions:
        typer.echo("  resume with --reconcile CALL_ID=ok|failed (side effects are never auto-replayed)")
    for item in result.pending_resolutions:
        typer.echo(f"  {item.tool_name} {item.call_id} window={item.window_seq} {item.state} {item.path or ''}")
        if not item.actions:
            typer.echo("    inspect the original workspace, no safe automatic action")
        for action in item.actions:
            typer.echo(f"    --resolve {item.resolution_id}={action}")


def _echo_children(result: TurnResult) -> None:
    for child in result.children_summary:
        line = f"  subagent {child.child_thread_id} turn={child.child_root_turn_id} state={child.state}"
        if child.integration:
            line += f" integration={child.integration}"
        if child.state in ("paused", "interrupted"):
            line += " (inspect this child with agent status before resuming it separately)"
        elif child.state in ("failed", "cancelled"):
            line += " (child did not complete)"
        elif child.state == "done" and child.integration in ("partial", "unreviewed", "reviewed"):
            line += " (full application unconfirmed; check remaining changes and manual merges)"
        typer.echo(line)


def _report_turn(result: TurnResult) -> int:
    """turn 终态 → 打印 + 统一退出码:0 完成 / 1 失败或取消 / 2 暂停待输入。

    权限披露(如 NetworkRule 授权的 D9 联动)在终态之前打印:它是更新生效
    的事实,不是 turn 结局的一部分,绝不改变退出码。
    """
    _echo_notices(result.notices)
    _echo_children(result)
    echo_verification(result)
    status = result.status
    if status is TurnStatus.COMPLETED:
        if result.output:
            typer.echo(result.output)
        return EXIT_COMPLETED
    if status is TurnStatus.CANCELLED:
        typer.echo("cancelled")
        return EXIT_CANCELLED
    if status is TurnStatus.FAILED:
        if result.output:
            typer.echo(result.output)
        typer.echo(f"turn failed: {result.reason or 'unknown reason'}", err=True)
        return EXIT_FAILED
    if status is TurnStatus.INTERRUPTED:
        typer.echo(f"turn {result.turn_id} interrupted ({result.reason or 'executor stopped'})", err=True)
        typer.echo(f"  resume: agent resume {result.turn_id} --confirm", err=True)
        return EXIT_PAUSED
    if status is TurnStatus.PAUSED:
        typer.echo(f"turn {result.turn_id} paused ({result.reason or 'needs input'})")
        for approval in result.pending_approvals:
            effects = ",".join(approval.effects) or "-"
            typer.echo(
                f"  approval request: call {approval.call_id} tool={approval.tool_name} "
                f"request_seq={approval.request_seq} digest={approval.args_digest[:12]} effects={effects}"
            )
            typer.echo(f"  resume: agent resume {result.turn_id} --allow {approval.call_id}  (or --deny)")
        if result.unknown_calls:
            _echo_resolutions(result)

        _echo_budget_hint(result)
        return EXIT_PAUSED
    typer.echo(f"unexpected turn status: {status.value}", err=True)
    return EXIT_FAILED


def _fmt_time(timestamp: float) -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(timestamp))


def _print_turn_ref(session: Session, result: TurnResult) -> None:
    """R15:run/resume 打印可复制的 turn/thread 参照行(`agent resume <turn_id>` 的入据)。"""
    typer.echo(f"turn: {result.turn_id} (thread: {session.thread_id})")


# ---------------------------------------------------------------------------
# MCP 单 loop 装配(Q9)
# ---------------------------------------------------------------------------


def _mcp_configured(workspace: Path) -> bool:
    """是否存在 MCP 配置;配置损坏时返回 True,让 connect 路径给出干净错误。

    无配置时走**逐字不变的**既有同步装配路径(空 bundle 不引入任何行为变化;
    既有 CLI 测试不因 T19 改写)。显式路径/信任门错误属于运行时失败,交给
    ``_connect_bundle`` 统一打印并退出 1。
    """
    try:
        return resolve_mcp_config_path(workspace) is not None
    except ValueError:
        return True


def _policy_snapshot(workspace: Path, policy: Path | None) -> PermissionPolicy:
    """Load the trusted declaration used to authorize the initial MCP connection."""
    explicit = _load_policy_file(Path(policy)) if policy is not None else None
    try:
        return resolve_declared_policy(workspace, explicit)
    except ValueError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(EXIT_FAILED) from None


def _adapter_for_options(model: str | None, scripted: Path | None) -> Any:
    if scripted is not None:
        return ScriptedAdapter(_load_scripted(Path(scripted)))
    return None


async def _connect_bundle(
    workspace: Path, policy: PermissionPolicy, *, ceiling: PermissionPolicy | None = None,
    authorize_discovery: Callable[[], None] | None = None,
) -> McpBundle:
    try:
        if ceiling is None:
            return await connect_mcp_servers(workspace, policy=policy)
        return await connect_mcp_servers(
            workspace, policy=policy, ceilings=(ceiling,), authorize_discovery=authorize_discovery,
        )
    except (OSError, ValueError) as exc:
        typer.echo(f"error: {exc}", err=True)
        if "MCP configuration must name an absolute file outside the workspace" in str(exc):
            typer.echo("Open a project directory or pass --workspace /path/to/project. "
                       "MCP configuration must remain outside that project.", err=True)
        raise typer.Exit(EXIT_FAILED) from None


def _report_mcp_statuses(bundle: McpBundle) -> None:
    """把跳过/不可用诊断如实打到 stderr(绝不静默吞掉一个 server)。"""
    for status in bundle.statuses:
        if status.diagnostic_code is None:
            continue
        typer.echo(
            f"warning: mcp server {status.server_name} ({status.diagnostic_code}): "
            f"{status.diagnostic_message}",
            err=True,
        )


def _open_mcp_session(
    workspace: Path,
    bundle: McpBundle,
    *,
    model: str | None,
    scripted: Path | None,
    policy: PermissionPolicy | None,
    mode: str | None,
    thread: str | None,
    budget: Limits = UNLIMITED,
    enable_memory: bool = False,
    db_path: Path | None = None,
    resume_turn_id: str | None = None,
    enable_delivery: bool = False,
    tool_mode: str = "auto",
    completion_policy: CompletionPolicy | None = None,
) -> Session:
    return _open_session_guarded(
        workspace,
        _adapter_for_options(model, scripted),
        model=model,
        policy=policy,
        mode=cast("PermissionMode | None", mode),
        thread_id=_resolve_thread(thread),
        extra_tools=bundle.tools,
        integrations=(bundle,),
        budget=budget,
        enable_memory=enable_memory,
        db_path=db_path,
        resume_turn_id=resume_turn_id,
        enable_delivery=enable_delivery, tool_mode=tool_mode,
        completion_policy=completion_policy,
    )


async def _close_foreground[T](session: Session, result: T) -> T:
    if isinstance(result, TurnResult) and any(c.state == "running" for c in result.children_summary):
        if result.reason == "approval_required":
            typer.echo(f"turn {result.turn_id} pending approval, waiting up to 60s for active subagents", err=True)
        return cast(T, await session.close_foreground(result))
    await session.aclose()
    return result


async def _close_after[T](session: Session, action: Awaitable[T]) -> T:
    try:
        result = await action
    except BaseException:
        await session.aclose()
        raise
    return await _close_foreground(session, result)


# ---------------------------------------------------------------------------
# run / resume
# ---------------------------------------------------------------------------


@app.command()
def run(
    prompt: str,
    workspace: Path | None = _WORKSPACE_OPT,
    model: str | None = _MODEL_OPT,
    scripted: Path | None = _SCRIPTED_OPT,
    thread: str | None = _THREAD_OPT,
    policy: Path | None = _POLICY_OPT,
    mode: str | None = _MODE_OPT,
    max_tokens: int | None = _MAX_TOKENS_OPT,
    max_cost_micros: int | None = _MAX_COST_MICROS_OPT,
    max_steps: int | None = _MAX_STEPS_OPT,
    enable_memory: bool = _ENABLE_MEMORY_OPT,
    background: bool = _BACKGROUND_OPT,
    db_path: Path | None = _DB_PATH_OPT,
    enable_delivery: bool = _DELIVERY_OPT,
    tool_mode: str = _TOOL_MODE_OPT,
    completion_policy: Path | None = _COMPLETION_OPT,
) -> None:
    """一次性 turn:提交 prompt,打印结果,按 turn 终态决定退出码。

    --max-tokens、--max-cost-micros 和 --max-steps 设置预算树的根限额。
    未设置步数预算时不限制轮数。使用 resume --extend-steps 增加步数后继续。
    """
    budget = _budget_from_flags(max_tokens, max_cost_micros, max_steps)
    completion = _completion_policy(completion_policy)
    root = _resolve_workspace(workspace)
    if background:
        options = (model, scripted, policy, mode, max_tokens, max_cost_micros, max_steps, completion)
        if any(value is not None for value in options) or enable_memory or enable_delivery or tool_mode != "auto":
            raise typer.BadParameter("Background run uses worker configuration and workspace policy.")
        db_path = HostPaths.resolve(root, db_path).db
        require_running_host(root, db_path)
        controls = _open_controls(root, thread, db_path=db_path)
        try:
            print_queued(HostJobs(controls).enqueue_start(uuid4().hex, prompt))
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from None
        finally:
            controls.close()
        return
    if not _mcp_configured(root):
        # 无 MCP:既有同步装配路径逐字保留(T19 零行为变化)。
        session = _open_from_options(
            workspace, model, scripted, thread, policy, mode, budget, enable_memory, db_path,
            enable_delivery=enable_delivery, tool_mode=tool_mode,
            completion_policy=completion,
        )
        try:
            result = asyncio.run(_close_after(session, session.submit(prompt)))
        except ConversationBusy as exc:
            typer.echo(f"busy: {exc}", err=True)
            raise typer.Exit(EXIT_FAILED) from None
        _print_turn_ref(session, result)
        raise typer.Exit(_report_turn(result))
    raise typer.Exit(
        asyncio.run(
            _run_with_mcp(
                root,
                prompt,
                model=model,
                scripted=scripted,
                thread=thread,
                policy=policy,
                mode=mode,
                budget=budget,
                enable_memory=enable_memory,
                db_path=db_path,
                enable_delivery=enable_delivery, tool_mode=tool_mode,
                completion_policy=completion,
            )
        )
    )


async def _run_with_mcp(
    root: Path,
    prompt: str,
    *,
    model: str | None,
    scripted: Path | None,
    thread: str | None,
    policy: Path | None,
    mode: str | None,
    budget: Limits = UNLIMITED,
    enable_memory: bool = False,
    db_path: Path | None = None,
    enable_delivery: bool = False,
    tool_mode: str = "auto",
    completion_policy: CompletionPolicy | None = None,
) -> int:
    """Q9:connect → open_session → submit → ``finally`` aclose 都在同一 loop。

    MCP owner task 活在连接它的 loop 里;``asyncio.run`` 之外再 close 会让
    进程组逃逸。``session.aclose`` 先 integrations 后 store,bundle aclose
    幂等(与 Session.close 双触达无害)。
    """
    snapshot = _policy_snapshot(root, policy)
    bundle = await _connect_bundle(root, snapshot)
    _report_mcp_statuses(bundle)
    session: Session | None = None
    result: TurnResult | None = None
    try:
        session = _open_mcp_session(
            root,
            bundle,
            model=model,
            scripted=scripted,
            policy=snapshot if policy is not None else None,
            mode=mode,
            thread=thread,
            budget=budget,
            enable_memory=enable_memory,
            db_path=db_path,
            enable_delivery=enable_delivery, tool_mode=tool_mode,
            completion_policy=completion_policy,
        )
        try:
            result = await session.submit(prompt)
        except ConversationBusy as exc:
            typer.echo(f"busy: {exc}", err=True)
            return EXIT_FAILED
    finally:
        if session is not None:
            result = await _close_foreground(session, result)
        else:
            await bundle.aclose()
    if result is None or session is None:
        return EXIT_FAILED
    _print_turn_ref(session, result)
    return _report_turn(result)


def _parse_approval(allow: list[str], deny: list[str]) -> dict[str, Literal["allow", "deny"]]:
    verdicts: dict[str, Literal["allow", "deny"]] = {}
    for call_id in allow:
        verdicts[call_id] = "allow"
    for call_id in deny:
        if call_id in verdicts:
            raise typer.BadParameter(f"call {call_id!r} given both --allow and --deny")
        verdicts[call_id] = "deny"
    return verdicts


def _parse_reconcile(specs: list[str]) -> dict[str, Literal["ok", "failed"]]:
    outcomes: dict[str, Literal["ok", "failed"]] = {}
    for spec in specs:
        call_id, sep, outcome = spec.partition("=")
        if not sep or not call_id or outcome not in ("ok", "failed"):
            raise typer.BadParameter(f"--reconcile expects CALL_ID=ok|failed, got {spec!r}")
        if call_id in outcomes:
            raise typer.BadParameter(f"duplicate --reconcile for call {call_id!r}")
        outcomes[call_id] = cast("Literal['ok', 'failed']", outcome)
    return outcomes


def _last_resumable_turn(workspace: Path, thread: str, db_path: Path | None) -> str:
    path = _database_path(workspace, db_path)
    missing = f"no paused or interrupted Turn in thread {thread!r}; inspect it with praxis status"
    try:
        path.stat()
    except FileNotFoundError:
        raise typer.BadParameter(missing) from None
    except OSError as exc:
        _fail_database(workspace, db_path, exc)
    try:
        session = open_session_controls(workspace, thread_id=thread, db_path=path, read_only=True)
        try:
            candidates = [
                turn
                for status in (TurnStatus.PAUSED, TurnStatus.INTERRUPTED)
                for turn in session.recent_turns(limit=1, status=status)
            ]
        finally:
            session.close()
    except (DatabaseError, OSError) as exc:
        _fail_database(workspace, db_path, exc)
    except ValueError as exc:
        _fail_runtime(str(exc))
    if not candidates:
        raise typer.BadParameter(missing)
    return max(candidates, key=lambda turn: (turn.created_at, turn.turn_id)).turn_id


@app.command()
def resume(
    turn_id: str | None = typer.Argument(None, help="Turn ID to resume."),
    last: bool = typer.Option(False, "--last", help="Resume the newest paused or interrupted Turn in this thread."),
    workspace: Path | None = _WORKSPACE_OPT,
    model: str | None = _MODEL_OPT,
    scripted: Path | None = _SCRIPTED_OPT,
    thread: str | None = _THREAD_OPT,
    policy: Path | None = _POLICY_OPT,
    mode: str | None = _MODE_OPT,
    confirm: bool = _CONFIRM_OPT,
    allow: list[str] = _ALLOW_OPT,
    deny: list[str] = _DENY_OPT,
    reconcile: list[str] = _RECONCILE_OPT,
    resolve: list[str] = _RESOLVE_OPT,
    extend_tokens: int | None = _EXTEND_TOKENS_OPT,
    extend_cost_micros: int | None = _EXTEND_COST_MICROS_OPT,
    extend_steps: int | None = _EXTEND_STEPS_OPT,
    extend_web_requests: int | None = _EXTEND_WEB_REQUESTS_OPT,
    extend_browser_requests: int | None = _EXTEND_BROWSER_REQUESTS_OPT,
    enable_memory: bool = _ENABLE_MEMORY_OPT,
    db_path: Path | None = _DB_PATH_OPT,
    background: bool = _BACKGROUND_OPT,
) -> None:
    """续跑 paused/interrupted turn:--confirm 人工确认,--allow/--deny 审批,--reconcile 对账。

    --extend-tokens/--extend-cost-micros/--extend-steps/--extend-web-requests/
    --extend-browser-requests 补预算(budget_extension item)后走同一续跑路径:
    budget_exhausted 的 PAUSED 无需审批即可续跑(T3;耗尽维与出路旗标由文案
    点名,R-T3-6;web/browser 旗标 T15 补齐)。

    子 turn 直面续跑(R-FINAL-C1):子装配身份(read_only 写否决/always 隔离/
    worktree 工具根/父库路由)从 turn binding 经 resume_turn_id 自动重建——
    read_only 子批准后续跑写仍被拒。write 子从自身工作区 resume 须 --db-path
    指向父库(同库纪律);从父工作区 resume 则缺省推导即可。--enable-memory
    与 run 同口径(root turn 的启用态亦从 binding 持久重建,R-FINAL-I2)。
    """
    if last == (turn_id is not None):
        raise typer.BadParameter("choose a Turn ID or --last")
    approval_map = _parse_approval(allow, deny)
    reconcile_map = _parse_reconcile(reconcile)
    try:
        resolutions = parse_resolutions(resolve)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from None
    extend_map = _extend_from_flags(
        extend_tokens, extend_cost_micros, extend_steps, extend_web_requests, extend_browser_requests
    )
    root = _resolve_workspace(workspace)
    if turn_id is None:
        thread = _resolve_thread(thread)
        turn_id = _last_resumable_turn(root, thread, db_path)
    try:
        location = resolve_resume_location(
            root, turn_id, db_path=db_path, thread_id=thread,
        )
    except (DatabaseError, OSError) as exc:
        _fail_database(root, db_path, exc)
    except ValueError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(EXIT_USAGE) from None
    root, thread, db_path = location.workspace, location.thread_id, location.db_path
    if background:
        if any(value is not None for value in (model, scripted, policy, mode)) or enable_memory:
            raise typer.BadParameter("Background resume uses worker configuration and workspace policy.")
        if approval_map:
            raise typer.BadParameter("Record background approval with agent approve and its request sequence.")
        db_path = HostPaths.resolve(root, db_path).db
        require_running_host(root, db_path)
        controls = _open_controls(root, thread, db_path=db_path)
        try:
            status_seq = controls.status_seq(turn_id)
            if status_seq is None:
                raise ValueError("turn has no resumable status")
            ready = next((work for work in controls.ready_approvals() if work.turn_id == turn_id), None)
            job = HostJobs(controls).enqueue_resume(
                uuid4().hex, turn_id, status_seq=status_seq, confirm=confirm,
                reconcile=reconcile_map, extend=extend_map, resolutions=resolutions,
                approval_request_seq=ready.request_seq
                if ready and not any((reconcile_map, resolutions, extend_map)) else None,
            )
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from None
        finally:
            controls.close()
        print_queued(job)
        return
    if location.operator_tool is not None or not _mcp_configured(root):
        if location.operator_tool is not None:
            if model is not None or scripted is not None or enable_memory:
                raise typer.BadParameter("An operator turn resumes without model or memory options.")
            session = _open_controls(root, thread, db_path=db_path, policy=policy, mode=cast(PermissionMode, mode))
        else:
            session = _open_from_options(
                root, model, scripted, thread, policy, mode,
                enable_memory=enable_memory, db_path=db_path, resume_turn_id=turn_id,
            )
        try:
            result = asyncio.run(_close_after(session, session.resume(
                turn_id, confirm=confirm, approval=approval_map or None,
                resolutions=resolutions or None, reconcile=reconcile_map or None, extend=extend_map or None,
            )))
        except (ChannelForbiddenError, ResumeNotConfirmed, ValueError) as exc:
            typer.echo(f"error: {exc}", err=True)
            raise typer.Exit(EXIT_USAGE) from None
        except ConversationBusy as exc:
            typer.echo(f"busy: {exc}", err=True)
            raise typer.Exit(EXIT_FAILED) from None
        _print_turn_ref(session, result)
        raise typer.Exit(_report_turn(result))
    raise typer.Exit(
        asyncio.run(
            _resume_with_mcp(
                root,
                turn_id,
                confirm=confirm,
                approval=approval_map or None,
                resolutions=resolutions or None, reconcile=reconcile_map or None,
                extend=extend_map or None,
                model=model,
                scripted=scripted,
                thread=thread,
                policy=policy,
                mode=mode,
                enable_memory=enable_memory,
                db_path=db_path,
            )
        )
    )


async def _resume_with_mcp(
    root: Path,
    turn_id: str,
    *,
    confirm: bool,
    approval: Mapping[str, Literal["allow", "deny"]] | None,
    reconcile: Mapping[str, Literal["ok", "failed"]] | None,
    resolutions: Mapping[str, str] | None,
    extend: Mapping[str, int] | None = None,
    model: str | None,
    scripted: Path | None,
    thread: str | None,
    policy: Path | None,
    mode: str | None,
    enable_memory: bool = False,
    db_path: Path | None = None,
) -> int:
    """与 ``_run_with_mcp`` 同一条单 loop 纪律(connect → resume → aclose)。"""
    snapshot = _policy_snapshot(root, policy)
    try:
        database = db_path or (root / ".praxis" / "praxis.sqlite")
        ceiling = channel_resume_ceiling(root, database, turn_id)
    except ChannelForbiddenError as exc:
        typer.echo(f"error: {exc}", err=True)
        return EXIT_USAGE
    def authorize_discovery() -> None:
        channel_resume_ceiling(root, database, turn_id)

    try:
        bundle = await _connect_bundle(
            root, snapshot, ceiling=ceiling, authorize_discovery=authorize_discovery if ceiling is not None else None,
        )
    except ChannelForbiddenError as exc:
        typer.echo(f"error: {exc}", err=True)
        return EXIT_USAGE
    _report_mcp_statuses(bundle)
    session: Session | None = None
    result: TurnResult | None = None
    try:
        session = _open_mcp_session(
            root,
            bundle,
            model=model,
            scripted=scripted,
            policy=snapshot if policy is not None else None,
            mode=mode,
            thread=thread,
            enable_memory=enable_memory,
            db_path=db_path,
            resume_turn_id=turn_id,
        )
        try:
            result = await session.resume(
                turn_id, confirm=confirm, approval=approval, reconcile=reconcile, resolutions=resolutions, extend=extend
            )
        except (ChannelForbiddenError, ResumeNotConfirmed, ValueError) as exc:
            typer.echo(f"error: {exc}", err=True)
            return EXIT_USAGE
        except ConversationBusy as exc:
            typer.echo(f"busy: {exc}", err=True)
            return EXIT_FAILED
    finally:
        if session is not None:
            result = await _close_foreground(session, result)
        else:
            await bundle.aclose()
    if result is None or session is None:
        return EXIT_FAILED
    _print_turn_ref(session, result)
    return _report_turn(result)


# ---------------------------------------------------------------------------
# chat(C1 错误边界 + slash 注册表分派)
# ---------------------------------------------------------------------------


def _read_answer(prompt_text: str) -> str | None:
    """input() 一行;EOF/Ctrl+C → None(调用方决定退出路径)。"""
    try:
        return input(prompt_text)
    except (EOFError, KeyboardInterrupt):
        return None


def _parse_verdict(answer: str, choices: Mapping[str, str]) -> str | None:
    """一行回答 → verdict(大小写/首尾空白不敏感);不匹配返回 None。"""
    return choices.get(answer.strip().lower())


_VERDICTS_YES_NO: Mapping[str, str] = {"y": "allow", "yes": "allow", "n": "deny", "no": "deny"}
_VERDICTS_OUTCOME: Mapping[str, str] = {"ok": "ok", "failed": "failed"}


def _resolve_future(future: asyncio.Future[str | None], value: str | None) -> None:
    """loop 线程内的 future 结算;已被取消/已结算时静默忽略。"""
    if not future.done():
        future.set_result(value)


async def _read_answer_async(prompt_text: str) -> str | None:
    """R-T19-2:daemon 线程读 stdin,**不占默认 executor**。

    ``asyncio.to_thread`` 的 worker 会阻塞在 ``input()`` 上,而首次 Ctrl+C
    之后 ``Runner.close()`` 会 join 默认 executor 的工作线程 ⇒ 进程挂住。
    专起 daemon 线程并用 ``call_soon_threadsafe`` 结算 future:第一次 Ctrl+C
    取消 ``await`` 即可干净返回,阻塞中的 daemon 线程随进程退出(它可能仍
    握着终端提示符;这是本方案已知的提示符回显角落,不阻塞退出)。

    同一机制服务全部 REPL 提问:主提示 ``> ``、审批 y/n 与对账 ok/failed
    (见 ``_ask_verdict_async``)。EOF/Ctrl+C 一律结算 ``None``。
    """
    loop = asyncio.get_running_loop()
    future: asyncio.Future[str | None] = loop.create_future()

    def read() -> None:
        try:
            value = _read_answer(prompt_text)
        except BaseException:  # noqa: BLE001 — T20:吊销 tty 的 OSError 等异常
            # daemon 线程无法把异常带出:若 future 不结算,``await`` 会永久挂起。
            # 一律以 None 哨兵结算(_chat_loop_async 把 None 当 EOF 退出),异常
            # 类型不进入控制流。
            value = None
        try:
            loop.call_soon_threadsafe(_resolve_future, future, value)
        except RuntimeError:
            return  # loop 已关闭:线程随进程退出

    threading.Thread(target=read, name="praxis-chat-input", daemon=True).start()
    return await future


async def _ask_verdict_async(question: str, choices: Mapping[str, str]) -> str | None:
    """R-T19-2 同族:审批/对账提示经 daemon 读,**不占默认 executor**。

    审批提示曾把 ``_ask_verdict`` 丢进默认 executor:turn PAUSED 后 Ctrl+C 取消
    ``await``,``asyncio.run`` 收尾仍会 join 默认 executor 里阻塞在 ``input()``
    的 worker ⇒ 与主 REPL 同一挂死。此函数逐次提问走 ``_read_answer_async``,
    语义与同步 ``_ask_verdict`` 一致:EOF/Ctrl+C 时 daemon 线程结算 ``None`` →
    返回 ``None``(调用方输出 ``cancelled`` 并返回,不 resume)。
    """
    while True:
        answer = await _read_answer_async(question)
        if answer is None:
            return None
        verdict = _parse_verdict(answer, choices)
        if verdict is not None:
            return verdict
        typer.echo(f"please answer one of: {', '.join(choices)}")


async def _chat_result_async(session: Session, result: TurnResult, chat: Chat | None = None) -> None:
    """Resolve a paused Turn through the line interface."""
    conversation = chat or Chat(session)
    while _report_turn(result) == EXIT_PAUSED:
        turn_id = result.turn_id
        if result.pending_approvals:
            summary = result.pending_approvals[0]
            verdict = await _ask_verdict_async(
                f"allow {summary.tool_name} (call {summary.call_id}, digest {summary.args_digest[:12]})? [y/n] ",
                _VERDICTS_YES_NO,
            )
            if verdict is None:
                typer.echo("cancelled")
                return
            new_result = await conversation.respond_to_approval(
                turn_id, summary.request_seq, cast("Literal['allow', 'deny']", verdict),
            )
        elif result.pending_resolutions:
            choices = {}
            for item in result.pending_resolutions:
                if not item.actions:
                    _echo_resolutions(result)
                    return
                choice = await _ask_verdict_async(
                    f"{item.tool_name} {item.call_id} window={item.window_seq} {item.path or ''} "
                    f"[{'/'.join(item.actions)}] ", {action: action for action in item.actions},
                )
                if choice is None:
                    return
                choices[item.resolution_id] = choice
            new_result = await conversation.perform(partial(conversation.resume, turn_id, resolutions=choices))
        elif result.unknown_calls:
            reconcile: dict[str, Literal["ok", "failed"]] = {}
            for call_id in result.unknown_calls:
                outcome = await _ask_verdict_async(
                    f"call {call_id} side effect already happened? [ok/failed] ", _VERDICTS_OUTCOME,
                )
                if outcome is None:
                    typer.echo("cancelled")
                    return
                reconcile[call_id] = cast("Literal['ok', 'failed']", outcome)
            new_result = await conversation.perform(partial(conversation.resume, turn_id, reconcile=reconcile))
        else:
            return
        if not isinstance(new_result, TurnResult):
            if new_result:
                typer.echo(new_result)
            return
        result = new_result


async def _serve_chat(
    session: Session, *, background: bool = False, db_path: Path | None = None,
    policy: PermissionPolicy | None = None, mcp_bundle: McpBundle | None = None,
    model: str | None = None, ui: str = "classic",
) -> None:
    def open_resume(turn_id: str) -> Session:
        adapter = session.adapter
        bundle = conversation.capabilities.bundle
        return open_session(
            session.workspace, adapter if isinstance(adapter, ScriptedAdapter) else None, model=model,
            policy=policy, mode=session.permissions.mode, thread_id=session.thread_id,
            extra_tools=bundle.tools if bundle is not None else (), db_path=db_path, resume_turn_id=turn_id,
        )

    conversation = Chat(
        session, background=background, db_path=db_path, open_resume=open_resume, mcp_bundle=mcp_bundle, policy=policy,
    )
    if sys.stdin.isatty() and sys.stdout.isatty():
        classic_ui = ui != "panes"
        await run_terminal(
            conversation, partial(render_item, tool_details=classic_ui), use_classic=classic_ui,
        )
        return
    typer.echo(f"praxis chat — thread {session.thread_id} — /help for commands, /exit to leave")
    while (line := await _read_answer_async("> ")) is not None:
        text = line.strip()
        if not text:
            continue
        try:
            result = await conversation.dispatch(text)
        except ExitChat:
            return
        if isinstance(result, TurnResult):
            await _chat_result_async(session, result, conversation)
        elif result:
            typer.echo(result)


async def _chat_with_mcp(
    root: Path,
    *,
    model: str | None,
    scripted: Path | None,
    thread: str | None,
    policy: Path | None,
    mode: str | None,
    enable_memory: bool = False,
    tool_mode: str = "auto",
    completion_policy: CompletionPolicy | None = None,
    db_path: Path | None = None,
    ui: str = "classic",
) -> int:
    """Q9:整个 REPL 活在一个 ``asyncio.run`` 里(MCP owner task 不跨 loop)。"""
    snapshot = _policy_snapshot(root, policy)
    bundle = await _connect_bundle(root, snapshot)
    _report_mcp_statuses(bundle)
    session: Session | None = None
    try:
        session = _open_mcp_session(
            root,
            bundle,
            model=model,
            scripted=scripted,
            policy=snapshot if policy is not None else None,
            mode=mode,
            thread=thread,
            enable_memory=enable_memory, tool_mode=tool_mode,
            completion_policy=completion_policy,
            db_path=db_path,
        )
        await _serve_chat(
            session, db_path=db_path, policy=snapshot if policy is not None else None,
            mcp_bundle=bundle, model=model, ui=ui,
        )
        return EXIT_COMPLETED
    finally:
        if session is not None:
            await session.aclose()
        else:
            await bundle.aclose()


@app.command()
def chat(
    workspace: Path | None = _WORKSPACE_OPT,
    model: str | None = _MODEL_OPT,
    scripted: Path | None = _SCRIPTED_OPT,
    thread: str | None = _THREAD_OPT,
    policy: Path | None = _POLICY_OPT,
    mode: str | None = _MODE_OPT,
    enable_memory: bool = _ENABLE_MEMORY_OPT,
    tool_mode: str = _TOOL_MODE_OPT,
    completion_policy: Path | None = _COMPLETION_OPT,
    background: bool = _BACKGROUND_OPT,
    db_path: Path | None = _DB_PATH_OPT,
    ui: str = typer.Option(
        "classic", "--ui", click_type=click.Choice(["classic", "fullscreen", "panes"]),
        help="Terminal presentation. fullscreen is an alias for classic.",
    ),
) -> None:
    """交互式 REPL:每 turn 错误边界(C1);/help /status /exit 查表分派。"""
    root = _resolve_workspace(workspace)
    completion = _completion_policy(completion_policy)
    if background:
        if (any(value is not None for value in (model, scripted, policy, mode, completion))
                or enable_memory or tool_mode != "auto"):
            raise typer.BadParameter("Background chat uses worker configuration and workspace policy.")
        db_path = HostPaths.resolve(root, db_path).db
        require_running_host(root, db_path)
        session = _open_controls(root, thread, db_path=db_path)
        asyncio.run(_close_after(session, _serve_chat(session, background=True, db_path=db_path, ui=ui)))
        return
    if not _mcp_configured(root):
        session = _open_from_options(
            workspace, model, scripted, thread, policy, mode, enable_memory=enable_memory, tool_mode=tool_mode,
            completion_policy=completion, db_path=db_path,
        )
        asyncio.run(_close_after(session, _serve_chat(
            session, db_path=db_path, policy=_load_policy_file(policy) if policy is not None else None,
            model=model, ui=ui,
        )))
        return
    raise typer.Exit(
        asyncio.run(
            _chat_with_mcp(
                root,
                model=model,
                scripted=scripted,
                thread=thread,
                policy=policy,
                mode=mode,
                enable_memory=enable_memory, tool_mode=tool_mode,
                completion_policy=completion, db_path=db_path, ui=ui,
            )
        )
    )


# ---------------------------------------------------------------------------
# 只读与旁路命令
# ---------------------------------------------------------------------------


@app.command()
def status(
    turn_id: str | None = _TURN_ARG,
    workspace: Path | None = _WORKSPACE_OPT,
    thread: str | None = _THREAD_OPT,
    after_seq: int | None = typer.Option(None, "--after-seq", min=0, help="Replay items after this cursor."),
    db_path: Path | None = _DB_PATH_OPT,
) -> None:
    """带 turn_id 打印 turn 详情;省略则打印本 thread 的 turn 表(id/status/updated)。"""
    if turn_id is not None:
        try:
            location = resolve_resume_location(
                _resolve_workspace(workspace), turn_id, db_path=db_path, thread_id=thread,
            )
        except ValueError as exc:
            typer.echo(f"error: {exc}", err=True)
            raise typer.Exit(EXIT_USAGE) from None
        workspace, thread, db_path = location.workspace, location.thread_id, location.db_path
    session = _open_controls(workspace, thread, db_path=db_path)
    try:
        if after_seq is None:
            session.recover_interrupted()
        if after_seq is not None:
            for item in session.read_items_after(session.thread_id, after_seq):
                if turn_id is None or item.turn_id == turn_id:
                    typer.echo(render_item(item))
            return
        if turn_id is None:
            turns = session.turns()
            if not turns:
                typer.echo("no turns")
                return
            typer.echo(f"thread {session.thread_id}:")
            for turn in turns:
                typer.echo(f"  {turn.turn_id}  {turn.status:<12} {_fmt_time(turn.updated_at)}")
            return
        try:
            turn = session.status(turn_id)
        except ValueError as exc:
            typer.echo(f"error: {exc}", err=True)
            raise typer.Exit(EXIT_USAGE) from None
        result = session.result(turn_id, compare_workspace=True)
        typer.echo(f"turn {turn.turn_id}")
        typer.echo(f"  thread:  {turn.thread_id}")
        typer.echo(f"  status:  {turn.status}")
        _echo_children(result)
        echo_verification(result)
        if result.verification == "passed":
            comparison = result.workspace_matches_verification
            if comparison is None:
                typer.echo("  workspace comparison unavailable")
            else:
                label = "matches" if comparison else "differs from"
                typer.echo(f"  workspace {label} checked version")
        typer.echo(f"  updated: {_fmt_time(turn.updated_at)}")
        if result.reason:
            typer.echo(f"  reason:  {result.reason}")
        if result.output:
            typer.echo(f"  output:  {result.output}")
        for approval in result.pending_approvals:
            typer.echo(
                f"  pending approval: call {approval.call_id} tool={approval.tool_name} "
                f"request_seq={approval.request_seq}"
            )
        if result.unknown_calls:
            _echo_resolutions(result)
        _echo_notices(result.notices)
        if turn.status == TurnStatus.PAUSED:
            _echo_budget_hint(result)
    finally:
        session.close()


@app.command()
def log(
    workspace: Path | None = _WORKSPACE_OPT,
    thread: str | None = _THREAD_OPT,
    after_seq: int = _AFTER_SEQ_OPT,
    db_path: Path | None = _DB_PATH_OPT,
    markdown: str | None = typer.Option(None, "--markdown", metavar="TURN_ID",
                                       help="Export this Turn's public journal as Markdown on stdout."),
) -> None:
    """打印本 thread 的 item 日志(seq > after_seq 升序);fail-open 渲染(B1)。"""
    if markdown:
        if thread or after_seq:
            raise typer.BadParameter("--markdown takes one complete Turn, without a thread or cursor")
        try:
            with open_reader(_resolve_workspace(workspace), db_path=db_path) as reader:
                typer.echo(reader.markdown(markdown), nl=False)
        except (ValueError, OSError, DatabaseError) as exc:
            raise typer.BadParameter(str(exc)) from None
        return
    session = _open_controls(workspace, thread, db_path=db_path)
    try:
        items = session.items(after_seq=after_seq)
        if not items:
            typer.echo("(no items)")
            return
        for item in items:
            typer.echo(render_item(item))
    finally:
        session.close()


@app.command()
def steer(
    text: str,
    expected_turn_id: str = typer.Option(..., "--expected-turn-id", help="Id of the currently active turn."),
    workspace: Path | None = _WORKSPACE_OPT,
    thread: str | None = _THREAD_OPT,
    db_path: Path | None = _DB_PATH_OPT,
) -> None:
    """Append steering for the exact turn to read at its next step boundary."""
    session = _open_controls(workspace, thread, db_path=db_path)
    try:
        session.steer(text, expected_turn_id=expected_turn_id)
        typer.echo("ok: steering appended")
    except ValueError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(EXIT_USAGE) from None
    finally:
        session.close()


@app.command()
def approve(
    turn_id: str,
    request_seq: int = typer.Argument(..., min=1),
    verdict: str = typer.Argument(..., help="allow or deny"),
    workspace: Path | None = _WORKSPACE_OPT,
    thread: str | None = _THREAD_OPT,
    db_path: Path | None = _DB_PATH_OPT,
    policy: Path | None = _POLICY_OPT,
) -> None:
    """Record a decision for a paused request without starting execution."""
    if verdict not in ("allow", "deny"):
        raise typer.BadParameter("approval verdict must be allow or deny")
    try:
        location = resolve_resume_location(
            _resolve_workspace(workspace), turn_id, db_path=db_path, thread_id=thread,
        )
    except ValueError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(EXIT_USAGE) from None
    session = _open_controls(location.workspace, location.thread_id, db_path=location.db_path, policy=policy)
    try:
        seq = session.record_approval(turn_id, request_seq, cast("Literal['allow', 'deny']", verdict))
        typer.echo(f"ok: approval recorded at seq {seq}")
    except ValueError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(EXIT_USAGE) from None
    finally:
        session.close()


@app.command()
def cancel(
    turn_id: str,
    workspace: Path | None = _WORKSPACE_OPT,
    thread: str | None = _THREAD_OPT,
    db_path: Path | None = _DB_PATH_OPT,
) -> None:
    """Cancel a Turn through its durable execution record."""
    try:
        location = resolve_resume_location(_resolve_workspace(workspace), turn_id, db_path=db_path, thread_id=thread)
        session = _open_controls(location.workspace, location.thread_id, db_path=location.db_path)
        try:
            typer.echo(f"ok: cancel {session.request_cancel(turn_id)}")
        finally:
            session.close()
    except ValueError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(EXIT_USAGE) from None


@app.command()
def verify(
    workspace: Path | None = _WORKSPACE_OPT,
    db_path: Path | None = _DB_PATH_OPT,
) -> None:
    """离线只读校验 store(seq 连续/payload JSON/status 合法/tool_call 配对),永不修复。"""
    root = _resolve_workspace(workspace)
    path = _database_path(root, db_path).resolve()
    typer.echo(f"database: {path}")
    try:
        with open_reader(root, db_path=path) as reader:
            report = reader.verify()
    except (DatabaseError, OSError) as exc:
        _fail_database(root, path, exc)
    typer.echo(f"checked {report.checked_items} item(s)")
    if report.ok:
        typer.echo("ok")
        raise typer.Exit(EXIT_COMPLETED)
    for problem in report.problems:
        typer.echo(f"problem: {problem}")
    raise typer.Exit(EXIT_FAILED)
