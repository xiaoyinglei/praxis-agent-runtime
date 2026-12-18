"""Praxis recovery:sweep 扫描与 classify_pending 待决工具调用分类(设计 §5.8)。

本文件是 praxis/ 中 ``transition(..., TurnStatus.INTERRUPTED, ...)`` 唯一合法
调用点(CI 硬规则 5 强制):interrupted 只能由 recovery 写入——人为中断走
pause/cancel,进程死亡走 sweep。

sweep(执行锁粒度 = thread,§5.1):
    遍历本库所有 status="running" 的 turn,先**试取**该 thread 的执行锁——
    - ThreadBusy:另一进程正在执行,跳过,绝不误伤活 turn;
    - 取得到:flock 随进程死亡由内核自动释放,取到即原主已死 →
      transition(INTERRUPTED, reason="executor_process_died"),
      turn_status item 由 write_status 自动携带 last_seq(打断瞬间日志里
      已存在的最后一条 seq),recovery 续跑据此决定从哪读。
    任何打开本库的进程都可触发(如 composition 启动时);自身全程只借锁判定
    生死,标记完立即释放锁。

classify_pending:resume 前的纯函数分类器(Task 9/14 消费),无副作用——
把最后一条 model_response 里尚未拿到 tool_result 的调用,按"是否已写下
tool_call item"(可能已有副作用)与"工具是否幂等"(能否安全重放)标注。
结果配对判据与投影共用 ``core.context.pair_tool_results``:调用身份是
"最后一条 model_response 的声明窗口",不是裸 call_id——同 turn 跨轮复用
call_id 时,第一轮的结果绝不能把第二轮尚未执行的同 id 调用判为已解决
(R-T7-1,否则 resume 静默丢掉一次调用)。

sweep_orphan_command_jobs:打开会话时清扫宿主私有目录中的命令和 hook 登记。
新登记以 PID 和内核启动身份识别 owner，以 PGID、SID 和存活组成员的启动身份
复核进程组。owner 存活时保留，组长先退出时可经已登记的组成员验证归属。
标记无历史启动身份的旧格式沿用 PGID 和命令行前缀的既有判据。探测、信号经
composition 注入，单条清扫错误留给下次打开。清扫不补行为结果，也不重放 hook。

"""

from __future__ import annotations

import errno
import json
import logging
import os
import re
import signal
import stat
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from sqlite3 import Connection
from typing import TYPE_CHECKING, Literal

from praxis.core.agents import cascade_for_tx
from praxis.core.budget import close_model_claims
from praxis.core.compensation import close_unresolved
from praxis.core.context import pair_tool_results
from praxis.core.execution import resolve_execution_location
from praxis.core.locks import ThreadBusy, thread_execution_lock
from praxis.core.statemachine import IllegalTransition, TurnStatus, transition
from praxis.process_identity import process_group_has_live_members
from praxis.protocol.floor import command_job_roots, legacy_command_jobs_dir
from praxis.protocol.items import Item, ItemKind
from praxis.protocol.json import JsonValue
from praxis.protocol.models import ModelToolCall
from praxis.protocol.sandbox import ProcessSignaler
from praxis.store.log import append_items_tx, read_turn_items_tx, turn_has_item_tx
from praxis.store.turns import Turn, get_turn, list_turns

if TYPE_CHECKING:
    from praxis.core.events import EventBus
    from praxis.protocol.tools import Tool
    from praxis.store.log import Store

logger = logging.getLogger(__name__)


def mark_interrupted(
    store: Store, bus: EventBus, turn_id: str, reason: str,
    *, prepare: Callable[[Connection, Turn], None] | None = None,
) -> Turn:
    """Release a Turn's execution epoch while keeping its work and receipts open."""
    def settle(conn: Connection, turn: Turn) -> None:
        if prepare is not None:
            prepare(conn, turn)
        claims = close_model_claims(read_turn_items_tx(conn, turn_id))
        if claims:
            append_items_tx(conn, turn.thread_id, turn_id, claims)

    return transition(store, bus, turn_id, TurnStatus.INTERRUPTED, reason=reason, prepare=settle)


class _OrphanCancelledError(RuntimeError):
    """The operator's cancellation reached the ledger before recovery."""


def _check_orphan_cancellation(conn: Connection, turn: Turn) -> None:
    if turn_has_item_tx(conn, turn.turn_id, ItemKind.CANCEL_REQUEST):
        raise _OrphanCancelledError


def _settle_cancelled_orphan(conn: Connection, turn: Turn) -> None:
    items = read_turn_items_tx(conn, turn.turn_id)
    entries, _ = close_unresolved(items, {}, text_for="cancelled")
    entries.extend(close_model_claims(items))
    if entries:
        append_items_tx(conn, turn.thread_id, turn.turn_id, entries)
    cascade_for_tx(conn, turn.thread_id, turn.turn_id)


def sweep(store: Store, bus: EventBus, workspace: Path) -> list[str]:
    """清扫:running 且执行锁空闲(原主已死)的 turn → interrupted。

    返回被标记的 turn_id 列表(按 list_turns 的 created_at 顺序)。
    保留 workspace 参数供既有入口使用；执行位置由每条 turn 的持久身份解析。
    单条 turn 的任何失败绝不中断整次清扫:sweep 是 recovery 入口,
    漏扫其余 dead turn 的代价远大于跳过一条。

    失去执行者的子 Turn 各自按执行锁恢复。
    """
    marked: list[str] = []
    for turn in list_turns(store, status=TurnStatus.RUNNING.value):
        try:
            location = resolve_execution_location(store, turn)
            with thread_execution_lock(location.workspace, location.thread_id):
                current = get_turn(store, turn.turn_id)
                if current is None or current.status != TurnStatus.RUNNING.value:
                    continue
                try:
                    mark_interrupted(
                        store, bus, turn.turn_id, "executor_process_died", prepare=_check_orphan_cancellation,
                    )
                except _OrphanCancelledError:
                    transition(
                        store, bus, turn.turn_id, TurnStatus.CANCELLED,
                        reason="cancelled_by_user", prepare=_settle_cancelled_orphan,
                    )
                    continue
        except ThreadBusy:
            continue
        except (OSError, ValueError) as exc:
            logger.warning("cannot sweep turn %s: %s", turn.turn_id, exc)
            continue
        except IllegalTransition:
            # R6 竞态:快照与取锁之间,该 turn 已被活执行者合法改写(如 completed)
            # ——不再是 dead,跳过并继续清扫其余。执行锁保证这不是"执行中":
            # 活执行者改写状态全程持锁,能取到锁就说明它已经交还了该 thread。
            continue
        marked.append(turn.turn_id)
    return marked


# ---------------------------------------------------------------------------
# 后台命令会话的崩溃遗留清扫(Task 15;B20/D13)
# ---------------------------------------------------------------------------

_ORPHAN_PROBE_TIMEOUT_SECONDS = 5.0
_ORPHAN_TERM_GRACE_SECONDS = 1.0
_MARKER_SUFFIX = ".json"
_MARKER_MAX_BYTES = 4096
_SESSION_ID_PATTERN = re.compile(r"cmd_[0-9a-f]{32}")


@dataclass(frozen=True, slots=True)
class OrphanSummary:
    """一个 marker 的清扫结局(other_host/killed/stale/corrupt/untouchable)。"""

    session_id: str
    pid: int | None
    state: Literal["other_host", "killed", "stale", "corrupt", "untouchable"]
    detail: str = ""
    age_seconds: float | None = None
    writer_inactive: bool = False


def _probe_process(pid: int) -> tuple[int, str] | None:
    """``ps -p <pid> -o pgid=,args=`` 实测;进程不存在 → None;ps 自身失败抛 OSError。

    返回 ``(pgid, args)``。不吞 ps 的失败:调用方必须把"探不到"和"进程死了"
    区分开——前者不能当 stale 删 marker。
    """
    completed = subprocess.run(
        ["ps", "-p", str(pid), "-o", "pgid=,args="],
        capture_output=True,
        text=True,
        timeout=_ORPHAN_PROBE_TIMEOUT_SECONDS,
        check=False,
    )
    if completed.returncode != 0:
        return None
    line = completed.stdout.strip()
    if not line:
        return None
    parts = line.split(maxsplit=1)
    if len(parts) != 2:
        return None
    try:
        observed_pgid = int(parts[0])
    except ValueError:
        return None
    return observed_pgid, parts[1]


def _host_alive(pid: int) -> bool:
    """宿主存活门(R-T15-6):不确定时按"活着"处理——宁可不清,绝不误杀。"""
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        return True
    return True


def _command_matches(command_prefix: str, observed: str) -> bool:
    """命令行匹配:折叠空白后,实测 args 以空格边界包含记录的命令前缀。

    命令是 ``bash --noprofile --norc -c <command>`` 的最后一个 argv 元素(sandbox-exec 也保留完整
    argv),简单命令被 bash tail-exec 后 ps 的 args 直接就是命令文本。用
    "空格边界包含"而不是裸子串,避免 ``true`` 命中 ``/usr/bin/true`` 之类误杀;
    pgid 一致仍是第一道守卫(PID 复用防线,Review Focus 5)。
    """
    expected = " ".join(command_prefix.split())
    if not expected:
        return False
    return f" {expected}" in f" {' '.join(observed.split())}"


def _read_marker(path: Path) -> dict[str, JsonValue] | None:
    """读 marker(拒 symlink、校验属主/权限/普通文件);任何畸形返回 None(→ corrupt)。

    与 ``adapters/config/credentials.py`` 的私密文件纪律对齐(R-T15-9):
    ``O_NOFOLLOW``、``S_ISREG``、uid 必须是当前用户、组/其他无权限、
    ``st_nlink == 1``、有界大小(不把磁盘/攻击者的任意大文件读进内存)。
    I/O 故障交给清扫入口保留登记，供下一次重试。
    """
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            return None
        raise
    try:
        handle = os.fdopen(descriptor, "rb")
    except OSError:
        os.close(descriptor)
        raise
    with handle:
        metadata = os.fstat(handle.fileno())
        if (
            not stat.S_ISREG(metadata.st_mode)
            or metadata.st_uid != os.getuid()
            or metadata.st_mode & 0o077
            or metadata.st_nlink != 1
            or metadata.st_size > _MARKER_MAX_BYTES
        ):
            return None
        contents = handle.read(_MARKER_MAX_BYTES + 1)
    if len(contents) > _MARKER_MAX_BYTES:
        return None
    try:
        raw = json.loads(contents)
    except ValueError:
        return None
    if not isinstance(raw, dict):
        return None
    owned = type(raw.get("version")) is int and raw["version"] == 1
    fields = ("session_id", "host_pid", "created_at")
    if not all(field in raw for field in fields):
        return None
    if not isinstance(raw["session_id"], str):
        return None
    pattern = re.compile(r"(?:cmd|hook)_[0-9a-f]{32}") if owned else _SESSION_ID_PATTERN
    if not pattern.fullmatch(raw["session_id"]) or raw["session_id"] != path.stem:
        return None
    if type(raw["host_pid"]) is not int or raw["host_pid"] <= 0:
        return None
    if owned:
        kind = "hook" if path.stem.startswith("hook_") else "command"
        if raw.get("kind") != kind:
            return None
        owner = raw.get("owner_birth")
        if not isinstance(owner, str) or not owner:
            return None
        if kind == "command":
            scope = raw.get("scope")
            if not isinstance(scope, str) or not re.fullmatch(r"[0-9a-f]{64}", scope):
                return None
        phase = raw.get("phase")
        if phase == "prepared" and kind == "command":
            pass
        elif phase == "registered":
            for field in ("pid", "pgid", "anchor_pid"):
                identity = raw.get(field)
                if type(identity) is not int or identity <= 0:
                    return None
            if raw["pid"] != raw["pgid"] or raw["anchor_pid"] == raw["pid"]:
                return None
            birth = raw.get("anchor_birth")
            if not isinstance(birth, str) or not birth:
                return None
        else:
            return None
    else:
        for field in ("pid", "pgid"):
            identity = raw.get(field)
            if type(identity) is not int or identity <= 0:
                return None
        if not isinstance(raw.get("command_prefix"), str):
            return None
    if isinstance(raw["created_at"], bool) or not isinstance(raw["created_at"], (int, float)):
        return None
    return raw


def _unlink_marker(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


type _CommandClaim = Callable[[Path, str], AbstractContextManager[Callable[[], None] | None]]


def _reap_owned_record(
    marker: Path, record: Mapping[str, JsonValue], age: float,
    *,
    signal_owned: ProcessSignaler,
    group_identity: Callable[[int, int, str], bool | None],
    reclaim_scratch: Callable[[object], bool] | None,
    mark_unissued: Callable[[], None] | None = None,
) -> OrphanSummary:
    session_id = marker.stem
    pid = None
    state: Literal["stale", "killed"] = "stale"
    if record["phase"] == "registered":
        pid = int(record["pid"])  # type: ignore[arg-type]
        pgid = int(record["pgid"])  # type: ignore[arg-type]
        anchor = int(record["anchor_pid"])  # type: ignore[arg-type]
        birth = str(record["anchor_birth"])
        match = group_identity(anchor, pgid, birth)
        if match is None:
            return OrphanSummary(session_id, pid, "untouchable", "could not verify process group", age)
        # A vanished anchor cannot release a command's workspace ownership if
        # other group members could still be writing. A mismatched hook owns no
        # workspace lock and cannot authorize a signal.
        verify_exit = match or (record["kind"] == "command" and record.get("workspace_write") is not False)
        if match:
            signal_owned(pgid, signal.SIGTERM)
            time.sleep(_ORPHAN_TERM_GRACE_SECONDS)
            match = group_identity(anchor, pgid, birth)
            if match is True:
                signal_owned(pgid, signal.SIGKILL)
            state = "killed"

        if verify_exit:
            deadline = time.monotonic() + _ORPHAN_TERM_GRACE_SECONDS
            while process_group_has_live_members(pgid) is not False:
                if time.monotonic() >= deadline:
                    return OrphanSummary(session_id, pid, "untouchable", "could not verify group termination", age)
                time.sleep(0.02)
    scratch = record.get("scratch")
    if scratch is not None and (reclaim_scratch is None or not reclaim_scratch(scratch)):
        return OrphanSummary(
            session_id, pid, "untouchable", "could not reclaim sandbox scratch", age, writer_inactive=True,
        )
    if mark_unissued is not None:
        mark_unissued()
    _unlink_marker(marker)
    return OrphanSummary(session_id, pid, state, "owned process record retired", age)


def _sweep_one_marker(
    marker: Path, now: float, kill_group: ProcessSignaler,
    owner_identity: Callable[[int, str], bool] | None,
    group_identity: Callable[[int, int, str], bool | None] | None,
    command_claim: _CommandClaim | None,
    reclaim_scratch: Callable[[object], bool] | None,
    registered_signal: ProcessSignaler | None,
    *, workspace_scope: str | None = None,
) -> OrphanSummary:
    session_id = marker.stem
    try:
        record = _read_marker(marker)
    except FileNotFoundError:
        return OrphanSummary(session_id, None, "stale", "marker already retired")
    if record is None:
        if workspace_scope is not None or marker.stem.startswith("cmd_") and any(
            marker.parent.glob(f"*/{marker.stem}/run.lock")
        ):
            return OrphanSummary(session_id, None, "untouchable", "worker marker unreadable")
        _unlink_marker(marker)
        return OrphanSummary(session_id, None, "corrupt", "malformed marker removed")
    if workspace_scope is not None:
        if record.get("scope") != workspace_scope:
            return OrphanSummary(session_id, None, "untouchable", "worker marker has the wrong workspace")
        if record.get("workspace_write") is False:
            return OrphanSummary(session_id, None, "stale", "read-only command does not own a write lock")
    host_pid = int(record["host_pid"])  # type: ignore[arg-type]
    created_at = float(record["created_at"])  # type: ignore[arg-type]
    age = max(0.0, now - created_at)

    if type(record.get("version")) is int and record["version"] == 1:
        if owner_identity is None or group_identity is None:
            return OrphanSummary(session_id, None, "untouchable", "identity probe unavailable", age)
        signal_owned = registered_signal if registered_signal is not None else kill_group
        if record["kind"] == "command":
            if command_claim is None:
                return OrphanSummary(session_id, None, "untouchable", "worker ownership probe unavailable", age)
            scope = str(record["scope"])
            with command_claim(marker, scope) as mark_unissued:
                if mark_unissued is None:
                    return OrphanSummary(session_id, None, "other_host", "worker still holds its run lock", age)
                try:
                    current = _read_marker(marker)
                except FileNotFoundError:
                    return OrphanSummary(session_id, None, "stale", "marker already retired", age)
                if current is None:
                    return OrphanSummary(session_id, None, "untouchable", "worker marker unreadable", age)
                if current.get("version") != 1 or current.get("kind") != "command" or current.get("scope") != scope:
                    return OrphanSummary(session_id, None, "untouchable", "worker marker scope changed", age)
                return _reap_owned_record(
                    marker, current, age, signal_owned=signal_owned, group_identity=group_identity,
                    reclaim_scratch=reclaim_scratch, mark_unissued=mark_unissued,
                )
        if owner_identity(host_pid, str(record["owner_birth"])):
            return OrphanSummary(session_id, None, "other_host", "registered owner may be alive", age)
        return _reap_owned_record(
            marker, record, age, signal_owned=signal_owned, group_identity=group_identity,
            reclaim_scratch=reclaim_scratch,
        )

    pid = int(record["pid"])  # type: ignore[arg-type]
    pgid = int(record["pgid"])  # type: ignore[arg-type]
    prefix = str(record["command_prefix"])
    # R-T15-6:宿主仍活着(含本进程)⇒ 这是另一个活会话的登记,不动不删。
    # 设计 §5.11 明支持 CLI 与 TUI/host 多进程共存,清扫不得拆别人的台。
    if _host_alive(host_pid):
        return OrphanSummary(
            session_id, pid, "other_host", f"host process {host_pid} is alive", age
        )

    try:
        probe = _probe_process(pid)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        # marker 保留:下次清扫可重试,丢失登记会让活进程永久脱管。
        return OrphanSummary(session_id, pid, "untouchable", f"probe failed: {exc}", age)
    if probe is None:
        _unlink_marker(marker)
        return OrphanSummary(session_id, pid, "stale", "process is gone", age)
    observed_pgid, args = probe
    if observed_pgid != pgid or not _command_matches(prefix, args):
        # PID 已复用(或命令不符):绝不向陌生进程组发信号(Review Focus 5)。
        _unlink_marker(marker)
        return OrphanSummary(
            session_id, pid, "stale", "pid reused or command line mismatch", age
        )

    try:
        kill_group(pgid, signal.SIGTERM)
        time.sleep(_ORPHAN_TERM_GRACE_SECONDS)
        kill_group(pgid, signal.SIGKILL)
    except (OSError, ValueError) as exc:
        return OrphanSummary(session_id, pid, "untouchable", f"signal failed: {exc}", age)
    _unlink_marker(marker)
    return OrphanSummary(session_id, pid, "killed", "process group terminated", age)


def sweep_orphan_command_jobs(
    jobs_dir: Path | None = None,
    *,
    now: float | None = None,
    kill_group: ProcessSignaler,
    owner_identity: Callable[[int, str], bool] | None = None,
    group_identity: Callable[[int, int, str], bool | None] | None = None,
    command_claim: _CommandClaim | None = None,
    reclaim_scratch: Callable[[object], bool] | None = None,
    registered_signal: ProcessSignaler | None = None,
    workspace_scopes: tuple[str, str] | None = None,
    writer_route: tuple[Path, str] | None = None,
) -> tuple[OrphanSummary, ...]:
    """清扫后台命令会话的崩溃遗留 marker(见模块 docstring;**绝不抛**)。

    ``kill_group`` 由 composition 注入真 ``tools.builtins.process.signal_group``
    (R-T15-7):core 不 import tools,protocol 只提供纯类型别名。
    ``now`` 只影响 summary 的 ``age_seconds``(默认 ``time.time()``),不改变
    清扫判定:marker 存在即登记,年龄不是安全条件(有宿主存活门 + pid/pgid/
    命令行守卫)。
    """
    directories = (Path(jobs_dir),) if jobs_dir is not None else command_job_roots()
    markers: list[tuple[Path, str | None]] = []
    if writer_route is not None:
        markers.append(writer_route)
    legacy_dir = legacy_command_jobs_dir()
    for directory in directories:
        workspace_scope = None
        if workspace_scopes is not None:
            stable_scope, legacy_scope = workspace_scopes
            workspace_scope = legacy_scope if directory == legacy_dir else stable_scope
        try:
            if workspace_scope is None:
                markers.extend((marker, None) for marker in sorted(directory.glob(f"*{_MARKER_SUFFIX}")))
            else:
                scope_dir = directory / workspace_scope
                if not stat.S_ISDIR(scope_dir.lstat().st_mode):
                    raise OSError("unsafe command scope")
                for job in sorted(scope_dir.iterdir()):
                    if not job.name.startswith("cmd_"):
                        continue
                    marker = directory / f"{job.name}{_MARKER_SUFFIX}"
                    try:
                        marker.lstat()
                    except FileNotFoundError:
                        continue
                    markers.append((marker, workspace_scope))
        except FileNotFoundError:
            continue
        except OSError:
            if workspace_scope is not None:
                return (OrphanSummary(workspace_scope, None, "untouchable", "cannot read workspace jobs"),)
    clock = time.time() if now is None else now
    summaries: list[OrphanSummary] = []
    for marker, workspace_scope in dict.fromkeys(markers):
        try:
            summaries.append(_sweep_one_marker(
                marker, clock, kill_group, owner_identity, group_identity,
                command_claim, reclaim_scratch, registered_signal,
                workspace_scope=workspace_scope,
            ))
        except Exception as exc:  # noqa: BLE001 — 关键路径:单条意外绝不中断清扫
            summaries.append(
                OrphanSummary(marker.stem, None, "untouchable", f"unexpected: {exc}")
            )
    return tuple(summaries)


@dataclass(frozen=True, slots=True)
class PendingCall:
    """一条已发出但未拿到 tool_result 的工具调用。

    - started:日志里已有对应 tool_call item —— 副作用可能已经发生;
    - idempotent:tools 表给出的重放安全性(未知工具一律按 False)。
    resume 决策矩阵(§5.9):未 started 的幂等调用可直接重放;
    已 started 或非幂等的必须人工确认后才能重试。
    """

    call: ModelToolCall
    started: bool
    idempotent: bool


def classify_pending(items: Sequence[Item], tools: Mapping[str, Tool]) -> list[PendingCall]:
    """从 items(一个 turn 的完整日志)提取最后一条 model_response 的待决调用。

    规则:
    - 只看**最后**一条 model_response(seq 最大)——更早轮次的调用已被模型
      自己接管;
    - 结果判据走 ``pair_tool_results`` 的声明窗口:只有配给**本条**
      model_response 的 tool_result 才算已解决。同 turn 跨轮复用 call_id 时,
      更早轮次的结果属于更早的声明窗口,不得吞掉本轮的调用(R-T7-1);
    - started = 存在**本条声明之后**(seq 更大)的同 call_id tool_call item
      ——更早轮次同 id 的 tool_call 不是本窗口的 dispatch;
    - idempotent = tools[name].idempotent,未知工具按 False;
    - 读路径零校验(B1):结构不符的条目静默跳过,绝不抛异常。
    """
    last_response: Item | None = None
    for item in items:
        if item.kind == ItemKind.MODEL_RESPONSE and (
            last_response is None or item.seq >= last_response.seq
        ):
            last_response = item

    if last_response is None:
        return []
    raw_calls = last_response.payload.get("tool_calls")
    if not isinstance(raw_calls, (list, tuple)):
        return []

    paired, _orphans = pair_tool_results(items)
    started_call_ids: set[str] = set()
    for item in items:
        if item.kind != ItemKind.TOOL_CALL or item.seq <= last_response.seq:
            continue
        call_id = item.payload.get("call_id")
        if isinstance(call_id, str) and item.turn_id == last_response.turn_id:
            started_call_ids.add(call_id)

    pending: list[PendingCall] = []
    for entry in raw_calls:
        if not isinstance(entry, Mapping):
            continue
        call_id = entry.get("call_id")
        name = entry.get("name")
        if not isinstance(call_id, str) or not isinstance(name, str):
            continue
        if (last_response.turn_id, last_response.seq, call_id) in paired:
            continue  # 本窗口已有结果(更早窗口的结果不算)
        raw_arguments = entry.get("arguments")
        arguments: Mapping[str, JsonValue] = raw_arguments if isinstance(raw_arguments, Mapping) else {}
        tool = tools.get(name)
        pending.append(
            PendingCall(
                call=ModelToolCall(call_id=call_id, name=name, arguments=arguments),
                started=call_id in started_call_ids,
                idempotent=tool.idempotent if tool is not None else False,
            )
        )
    return pending
