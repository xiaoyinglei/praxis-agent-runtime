"""子进程组纪律:内置工具共用的公开原语(R-T11-1)。

``bash``(command.py)与 ``search_text``(search.py)都需要同一套纪律:
``start_new_session=True`` 让子进程成为独立进程组组长 → 取消/超时时对**整组**
SIGTERM → 有界宽限 → SIGKILL 整组 → 收尾读取。信号发送、主进程退出判据与
管道排空逻辑只在这里实现一次;消费者只组合这些原语,不得另写 os.killpg。

原语边界(刻意保持最小):
- ``signal_group``:整组发信号,只吞 ProcessLookupError/PermissionError。
  这是全仓库唯一一份 ``os.killpg`` 实现;core 的孤儿清扫不 import tools,
  而是由 composition 把本函数作为 ``ProcessSignaler`` 注入(R-T15-7);
- ``await_main_exit``:等主进程回收事件(returncode),不等管道 EOF——
  CPython 的 ``Process.wait()`` 把"进程退出"与"所有管道 EOF"混为一谈,
  后台孙进程持写端时会拖到孙进程自然退出(B20);
- ``drain_stream``:持续读到 EOF,保留固定前缀和滚动后缀,超限后继续排空
  (停止读取会让管道灌满、阻塞子进程)。

``CommandExecution`` 为前台与 durable worker 共用主进程退出、排空与取消路径。
``registered_process`` 为 worker 与 hook 共用：先记录宿主和组成员的内核身份，
再释放命令。组成员在主进程先退出时继续证明进程组归属。
"""

from __future__ import annotations

import asyncio
import contextlib
import fcntl
import json
import os
import shutil
import signal
import stat
import sys
import tempfile
import time
from collections.abc import AsyncIterator, Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO

from praxis.process_identity import (
    in_process_group,
    probe_process_group,
    process_birth_identity,
    process_group_has_live_members,
)

if TYPE_CHECKING:
    from praxis.protocol.sandbox import ProcessSignaler

TRUSTED_PYTHON = str(Path(sys.executable).resolve())

_TERM_GRACE_SECONDS = 5.0
_POST_KILL_WAIT_SECONDS = 2.0
_DRAIN_DEADLINE_SECONDS = 0.5
MAX_STREAM_BUFFER_BYTES = 16_000


def sandbox_python_executable() -> str:
    """Use the canonical bin directory and preserve the venv interpreter symlink."""
    executable = Path(sys.executable)
    return str(executable.parent.resolve() / executable.name)


def signal_group(pgid: int, sig: signal.Signals, *, strict: bool = False) -> bool:
    """向整个进程组发信号。

    ``start_new_session=True`` ⇒ 子进程组 id == 主进程 pid;整组收发信号。
    返回"组内可能仍有活体":False 仅当 ESRCH(组已空,持管道者必在组外)。
    EPERM 视为仍有活体(信号未送达不是"组为空"的证据)。
    """
    try:
        os.killpg(pgid, sig)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        if strict:
            raise
        return True


def signal_registered_group(pgid: int, sig: signal.Signals) -> bool:
    return signal_group(pgid, sig, strict=True)


async def await_main_exit(proc: asyncio.subprocess.Process, timeout: float | None) -> int:
    """等主进程"退出"这一事件(returncode 由子进程回收线程置位),不等管道 EOF。"""

    async def poll() -> int:
        while proc.returncode is None:
            await asyncio.sleep(0.02)
        return proc.returncode

    return await asyncio.wait_for(poll(), timeout)


_OMISSION = b"\n... output truncated; preserved head and tail ...\n"


def bounded_preview(data: bytes, limit: int) -> bytes:
    """Keep complete UTF-8 characters on both sides of an explicit omission."""
    if len(data) <= limit:
        return data
    available = limit - len(_OMISSION)
    head = available // 2
    prefix = data[:head].decode("utf-8", "ignore").encode()
    suffix = data[-(available - head):].decode("utf-8", "ignore").encode()
    return prefix + _OMISSION + suffix


class _StreamBuffer:
    """Bounded head and rolling tail as in Codex unified_exec/head_tail_buffer.rs.

    The durable log is a distinct, append-only prefix. Its byte positions never
    move when the preview drops older bytes in the middle.
    """

    def __init__(self) -> None:
        self.data = bytearray()
        self.truncated = False

    def append(self, chunk: bytes) -> None:
        self.data.extend(chunk)
        if len(self.data) > MAX_STREAM_BUFFER_BYTES:
            self.truncated = True
            # Keep one extra byte so bounded_preview can detect the omission.
            head = MAX_STREAM_BUFFER_BYTES // 2
            del self.data[head:-(MAX_STREAM_BUFFER_BYTES + 1 - head)]

    def preview(self) -> bytes:
        return bounded_preview(bytes(self.data), MAX_STREAM_BUFFER_BYTES)


async def drain_stream(
    stream: asyncio.StreamReader,
    buffer: _StreamBuffer,
    *,
    log: BinaryIO | None = None,
    on_truncate: Callable[[], None] | None = None,
) -> None:
    """Always drain both pipes, even after reaching the retention limit."""
    while chunk := await stream.read(65536):
        was_truncated = buffer.truncated
        if log is not None and not was_truncated:
            log.write(chunk[:MAX_STREAM_BUFFER_BYTES - len(buffer.data)])
        buffer.append(chunk)
        if not was_truncated and buffer.truncated and on_truncate is not None:
            on_truncate()


@dataclass(frozen=True, slots=True)
class CommandOutcome:
    """一次命令执行的终态快照(文本已解码,truncated 含缓冲与总输出两层截断)。"""

    stdout: str
    stderr: str
    truncated: bool
    timed_out: bool
    exit_code: int | None


async def finish_drain(task: asyncio.Task[None]) -> None:
    """Bound the wait for EOF from descendants, but always surface a failed log write."""
    try:
        if not task.done():
            await asyncio.wait({task}, timeout=_DRAIN_DEADLINE_SECONDS)
        if task.done():
            if not task.cancelled():
                task.result()
            return
    except asyncio.CancelledError:
        task.cancel()
        raise
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task


async def _reap_main_exit(proc: asyncio.subprocess.Process, kill_group: ProcessSignaler) -> None:
    """超时收敛:SIGTERM 整组 → 5s 宽限 → SIGKILL 整组 → 等主进程回收。"""
    kill_group(proc.pid, signal.SIGTERM)
    try:
        await await_main_exit(proc, _TERM_GRACE_SECONDS)
    except TimeoutError:
        kill_group(proc.pid, signal.SIGKILL)
        await await_main_exit(proc, _POST_KILL_WAIT_SECONDS)


async def _abandon_wait(wait_task: asyncio.Task[int]) -> None:
    """EOF 被组外逃逸进程绑架(Finding 1):run() 不陪孙进程寿命。

    取消挂起的 wait 任务即返回;transport 在 proc 引用消亡时(GC)关闭——
    此时事件循环仍在运行,关闭路径干净。setsid 逃逸的进程本身 Phase 1 不追杀。
    """
    wait_task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await wait_task


async def _converge_pipes(
    proc: asyncio.subprocess.Process, wait_task: asyncio.Task[int], kill_group: ProcessSignaler,
) -> None:
    """主进程已退出但 wait() 未完成:有进程还持着管道写端。

    先 SIGTERM 整组(组内残留随信号退出、管道 EOF);组已空(ESRCH,持管道者
    必为 setsid 逃逸的组外进程)则跳过 TERM 宽限,只做 2s 短探;短探落空
    → 放弃等待(逃逸孙进程 Phase 1 不追杀)。
    """
    signaled = kill_group(proc.pid, signal.SIGTERM)
    killed = False
    window = _TERM_GRACE_SECONDS if signaled else _POST_KILL_WAIT_SECONDS
    while True:
        try:
            await asyncio.wait_for(asyncio.shield(wait_task), window)
            return
        except TimeoutError:
            pass
        if signaled and not killed:
            killed = True
            kill_group(proc.pid, signal.SIGKILL)
            window = _POST_KILL_WAIT_SECONDS
            continue
        await _abandon_wait(wait_task)
        return


class CommandExecution:
    """一次子进程执行的唯一驱动(foreground bash 与后台会话共用)。

    spawn 之后的三个阶段:
    - ``wait_terminal(timeout)``:等主进程退出/超时收敛,收尾读取,返回终态;
    - ``cancel()``:任何阶段取消的统一收敛(Finding 3),不留悬空任务/孤儿进程组;
    - ``stdout_bytes``/``stderr_bytes``:有界首尾预览(≤``MAX_STREAM_BUFFER_BYTES``/路)。
    所有进程组信号都经 process.py 原语,本类不直接发送组信号。
    """

    def __init__(
        self,
        proc: asyncio.subprocess.Process,
        out_buf: _StreamBuffer,
        err_buf: _StreamBuffer,
        tasks: tuple[asyncio.Task[Any], ...],
        wait_task: asyncio.Task[int],
        kill_group: ProcessSignaler,
    ) -> None:
        self.proc = proc
        self._kill_group = kill_group
        self._out_buf = out_buf
        self._err_buf = err_buf
        self._tasks = tasks
        self._wait_task = wait_task
        self._out_task = tasks[0]
        self._err_task = tasks[1]

    @classmethod
    async def spawn(
        cls,
        *,
        argv: Sequence[str],
        cwd: Path,
        env: Mapping[str, str] | None,
    ) -> CommandExecution:
        """起进程并建立读管道;spawn 半路失败时自行收尸(M2)。

        ``create_subprocess_exec`` 成功后任何一步抛出(管道不变量、create_task
        失败)都**不能**留下无主进程组:整组 SIGKILL → 取消已建任务 → 有界
        回收主进程,再把异常透传。调用方(``CommandSessions.start``)此时还没有
        任何句柄,这里必须是唯一的收尸点。
        """
        proc = await asyncio.create_subprocess_exec(
            *argv,
            cwd=str(cwd),
            env=env,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
        return await cls.attach(proc)

    @classmethod
    async def attach(
        cls,
        proc: asyncio.subprocess.Process,
        *,
        kill_group: ProcessSignaler = signal_group,
        logs: tuple[BinaryIO, BinaryIO] | None = None,
        on_truncate: Callable[[], None] | None = None,
    ) -> CommandExecution:
        """Drain a process already admitted by a registered launch."""
        tasks: list[asyncio.Task[Any]] = []
        try:
            if proc.stdout is None or proc.stderr is None:
                raise RuntimeError("bash process pipes were not created")
            out_buf = _StreamBuffer()
            err_buf = _StreamBuffer()
            for index, (stream, buffer) in enumerate(((proc.stdout, out_buf), (proc.stderr, err_buf))):
                tasks.append(asyncio.create_task(drain_stream(
                    stream, buffer, log=logs[index] if logs is not None else None, on_truncate=on_truncate,
                )))
            tasks.append(asyncio.create_task(proc.wait()))
        except BaseException:
            kill_group(proc.pid, signal.SIGKILL)
            for task in tasks:
                task.cancel()
            for task in tasks:
                with contextlib.suppress(BaseException):
                    await task
            try:
                await await_main_exit(proc, _POST_KILL_WAIT_SECONDS)
            except TimeoutError:
                pass
            raise
        out_task, err_task, wait_task = tasks
        return cls(
            proc,
            out_buf,
            err_buf,
            (out_task, err_task, wait_task),
            wait_task,
            kill_group,
        )

    @property
    def pid(self) -> int:
        return self.proc.pid

    @property
    def truncated(self) -> bool:
        return self._out_buf.truncated or self._err_buf.truncated

    def stdout_bytes(self) -> bytes:
        return self._out_buf.preview()

    def stderr_bytes(self) -> bytes:
        return self._err_buf.preview()

    async def wait_terminal(self, timeout: float) -> CommandOutcome:
        """等到主进程退出(超时则整组收敛),再把管道读到可读边界。"""
        timed_out = False
        try:
            await await_main_exit(self.proc, timeout)
        except TimeoutError:
            timed_out = True
            await _reap_main_exit(self.proc, self._kill_group)
        await finish_drain(self._out_task)
        await finish_drain(self._err_task)
        if not self._wait_task.done():
            await _converge_pipes(self.proc, self._wait_task, self._kill_group)
        return CommandOutcome(
            stdout=self.stdout_bytes().decode("utf-8", errors="replace"),
            stderr=self.stderr_bytes().decode("utf-8", errors="replace"),
            truncated=self.truncated,
            timed_out=timed_out,
            exit_code=self.proc.returncode,
        )

    async def cancel(self) -> None:
        """任何阶段被取消的统一收敛:TERM 整组 → 有界宽限 → KILL 整组 → 回收任务。"""
        killed = False
        try:
            self._kill_group(self.proc.pid, signal.SIGTERM)
            try:
                await await_main_exit(self.proc, _TERM_GRACE_SECONDS)
            except TimeoutError:
                pass
            self._kill_group(self.proc.pid, signal.SIGKILL)
            killed = True
            try:
                await await_main_exit(self.proc, _POST_KILL_WAIT_SECONDS)
            except TimeoutError:
                pass
        except asyncio.CancelledError:
            if not killed:
                self._kill_group(self.proc.pid, signal.SIGKILL)
            raise
        finally:
            for task in self._tasks:
                task.cancel()
            for task in self._tasks:
                with contextlib.suppress(BaseException):
                    await task


def private_directory(path: Path, *, create: bool = True) -> Path:
    if create:
        path.mkdir(mode=0o700, exist_ok=True)
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise OSError("unsafe private process directory")
    return path


def private_file(path: Path, flags: int, *, dir_fd: int | None = None) -> int:
    fd = os.open(path, flags | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, 0o600, dir_fd=dir_fd)
    info = os.fstat(fd)
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077 or info.st_nlink != 1:
        os.close(fd)
        raise OSError("unsafe private process file")
    return fd


def read_job_record(path: Path, *, dir_fd: int | None = None) -> dict[str, Any]:
    with os.fdopen(private_file(path, os.O_RDONLY, dir_fd=dir_fd), "rb") as stream:
        data = stream.read(8193)
    if len(data) > 8192:
        raise ValueError("process record is too large")
    record = json.loads(data)
    if not isinstance(record, dict):
        raise ValueError("invalid process record")
    return record


def write_job_record(path: Path, record: Mapping[str, object]) -> None:
    temporary = path.with_name("." + path.name + "." + os.urandom(8).hex())
    try:
        fd = private_file(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
        with os.fdopen(fd, "w") as stream:
            json.dump(record, stream, allow_nan=False, separators=(",", ":"))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)


def try_job_lock(path: Path, *, create: bool = True) -> BinaryIO | None:
    """Keep the stable lock inode and give the worker the same open description."""
    flags = os.O_RDWR | os.O_CREAT if create else os.O_RDWR
    stream = os.fdopen(private_file(path, flags), "r+b")
    try:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        stream.close()
        return None
    except BaseException:
        stream.close()
        raise
    return stream


def scratch_identity(path: str | None) -> dict[str, object] | None:
    if path is None:
        return None
    candidate = Path(path).resolve(strict=True)
    info = candidate.lstat()
    if not candidate.name.startswith("praxis-scratch-") or not stat.S_ISDIR(info.st_mode):
        raise OSError("invalid dedicated sandbox scratch")
    if info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise OSError("unsafe dedicated sandbox scratch")
    return {"path": str(candidate), "device": info.st_dev, "inode": info.st_ino}


def reclaim_scratch(identity: object) -> bool:
    """Retire only the exact dedicated directory transferred to this job."""
    if identity is None:
        return True
    if not isinstance(identity, Mapping):
        return False
    path = identity.get("path")
    if not isinstance(path, str):
        return False
    candidate = Path(path)
    if not candidate.is_absolute() or not candidate.name.startswith("praxis-scratch-"):
        return False
    dev, inode = identity.get("device"), identity.get("inode")
    if type(dev) is not int or type(inode) is not int:
        return False
    try:
        info = candidate.lstat()
        if not stat.S_ISDIR(info.st_mode) or (info.st_dev, info.st_ino) != (dev, inode):
            return False  # Keep the durable record if its directory has moved or changed.
        if info.st_uid != os.getuid():
            return False
        shutil.rmtree(candidate)
    except OSError:
        return False
    return True


def mark_command_observed(job: Path) -> None:
    observed = job / "observed.json"
    if not observed.exists():
        write_job_record(observed, {})


def mark_unissued_command(job: Path) -> None:
    if not (job / "started.json").exists():
        mark_command_observed(job)


@contextlib.contextmanager
def command_recovery_claim(marker: Path, scope: str) -> Iterator[Callable[[], None] | None]:
    """Hold the worker's own lock through the entire reconciliation."""
    root = private_directory(marker.parent, create=False)
    workspace = private_directory(root / scope, create=False)
    job = private_directory(workspace / marker.stem, create=False)
    held = try_job_lock(job / "run.lock", create=False)
    if held is None:
        yield None
        return
    with held:
        yield lambda: mark_unissued_command(job)


# This isolated bootstrap cannot import workspace code. The main process execs
# the original argv so its exit remains the real exit. The group anchor closes
# stdio and remains alive if the main process exits before its descendants.
_GROUP_BOOTSTRAP = """
import json, os, signal, sys
request, launch, retain, ready = map(int, sys.argv[1:])
with os.fdopen(request, 'rb') as source:
    argv = json.load(source)
if os.fork() == 0:
    os.close(launch)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    for fd in (0, 1, 2):
        os.close(fd)
    os.write(ready, str(os.getpid()).encode('ascii'))
    os.close(ready)
    if os.read(retain, 1) != b'1':
        os._exit(125)
    os.close(retain)
    while True:
        signal.pause()
os.close(retain)
os.close(ready)
if os.read(launch, 1) != b'1':
    os._exit(125)
os.close(launch)
for name in ('SIGPIPE', 'SIGXFZ', 'SIGXFSZ'):
    number = getattr(signal, name, None)
    if number is not None:
        signal.signal(number, signal.SIG_DFL)
try:
    os.execv(argv[0], argv)
except OSError:
    os._exit(127)
"""


@dataclass(frozen=True, slots=True)
class RegisteredProcess:
    process: asyncio.subprocess.Process
    anchor: int
    birth: str

    def signal(self, pgid: int, sig: signal.Signals) -> bool:
        if pgid != self.process.pid or not in_process_group(self.anchor, pgid, self.birth):
            return False
        return signal_registered_group(pgid, sig)


@contextlib.asynccontextmanager
async def registered_process(
    argv: Sequence[str],
    *,
    cwd: Path,
    env: Mapping[str, str],
    marker: Path,
    kind: str,
    stdin: int,
    stderr: int,
    before_release: Callable[[int], None] | None = None,
    before_retire: Callable[[], None] | None = None,
    retained: Mapping[str, object] | None = None,
) -> AsyncIterator[RegisteredProcess]:
    """Commit a verifiable owner and group record before the command can exec."""
    owner = process_birth_identity(os.getpid())
    if owner is None:
        raise OSError("process owner identity is unavailable")
    private_directory(marker.parent)
    with tempfile.TemporaryFile() as request, contextlib.ExitStack() as pipes:
        request.write(json.dumps(list(argv)).encode("utf-8"))
        request.seek(0)
        launch_r, launch_w = _registered_pipe(pipes)
        retain_r, retain_w = _registered_pipe(pipes)
        ready_r, ready_w = _registered_pipe(pipes)
        os.set_blocking(ready_r.fileno(), False)
        pass_fds = tuple(stream.fileno() for stream in (request, launch_r, retain_r, ready_w))
        proc = await asyncio.create_subprocess_exec(
            TRUSTED_PYTHON, "-I", "-S", "-B", "-c", _GROUP_BOOTSTRAP, *map(str, pass_fds),
            cwd=str(cwd), env=env, stdin=stdin, stdout=asyncio.subprocess.PIPE, stderr=stderr,
            start_new_session=True, pass_fds=pass_fds,
        )
        launch_r.close()
        retain_r.close()
        ready_w.close()
        owned = None
        anchor_retained = False
        try:
            async with asyncio.timeout(5):
                while True:
                    try:
                        message = ready_r.read(32)
                        if message is None:
                            raise BlockingIOError
                        anchor_pid = int(message)
                    except BlockingIOError:
                        await asyncio.sleep(0.02)
                    else:
                        break
            birth = process_birth_identity(anchor_pid)
            if birth is None or not in_process_group(anchor_pid, proc.pid, birth):
                raise OSError("process group registration failed")
            owned = RegisteredProcess(proc, anchor_pid, birth)
            write_job_record(marker, {
                **(retained or {}),
                "version": 1, "session_id": marker.stem, "kind": kind, "phase": "registered",
                "host_pid": os.getpid(), "owner_birth": owner, "pid": proc.pid, "pgid": proc.pid,
                "anchor_pid": anchor_pid, "anchor_birth": birth, "created_at": time.time(),
            })
            if before_release is not None:
                before_release(proc.pid)
            retain_w.write(b"1")
            anchor_retained = True
            launch_w.write(b"1")
            yield owned
        finally:
            launch_w.close()
            retain_w.close()
            if owned is not None and anchor_retained:
                if probe_process_group(owned.anchor, proc.pid, owned.birth) is True:
                    signal_registered_group(proc.pid, signal.SIGKILL)
            if proc.returncode is None:
                with contextlib.suppress(TimeoutError):
                    await await_main_exit(proc, _POST_KILL_WAIT_SECONDS)
            group_stopped = not anchor_retained
            if anchor_retained:
                deadline = time.monotonic() + _POST_KILL_WAIT_SECONDS
                while not (group_stopped := process_group_has_live_members(proc.pid) is False):
                    if time.monotonic() >= deadline:
                        break
                    await asyncio.sleep(0.02)
            if (
                owned is not None and group_stopped and proc.returncode is not None
                and reclaim_scratch((retained or {}).get("scratch"))
            ):
                if before_retire is not None:
                    before_retire()
                marker.unlink(missing_ok=True)


def _registered_pipe(stack: contextlib.ExitStack) -> tuple[BinaryIO, BinaryIO]:
    rfd, wfd = os.pipe()
    return (
        stack.enter_context(os.fdopen(rfd, "rb", buffering=0)),
        stack.enter_context(os.fdopen(wfd, "wb", buffering=0)),
    )
