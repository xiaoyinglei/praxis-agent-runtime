"""Praxis thread 粒度执行锁(设计 §5.1/§5.8)。

锁粒度 = thread:执行 turn 的进程持有该 thread 的 lockfile
``workspace/.praxis/locks/<thread_id>.lock``,经 flock 持有至 with 退出/进程退出。
steering/审批/confirm 都只是向日志 append item,不取执行锁(§5.8)——
取锁的只有"正在执行该 thread 的那一个进程"。

关键性质(kill -9 验收的根基):flock 由内核挂靠在文件打开描述上,
进程退出——无论正常、异常还是被 SIGKILL——都会自动释放,不存在残留锁。
recovery.sweep 的"试取锁判生死"完全建立在这点上:取不到 = 有活的执行者;
取到 = 原主已死。因此这里**绝不阻塞等待**(LOCK_NB):会等的锁无法区分两者。
"""

from __future__ import annotations

import fcntl
import os
from contextlib import ExitStack, suppress
from pathlib import Path
from types import TracebackType

from praxis.core.execution import ExecutionIdentityError


class ThreadBusy(RuntimeError):  # noqa: N818 — 设计 §5.8/§5.1 钉死的名字
    """该 thread 的执行锁正被另一进程持有(thread 正在被执行)。"""


def validate_thread_id(thread_id: str) -> None:
    """thread_id 直接拼成 lockfile 名:路径语义的 id 必须在碰文件系统前整体拒绝。

    生产 thread_id 是 uuid hex,但 SDK(Task 14)接受外部传入——"../x" 之类
    会把 lockfile 写到 .praxis/locks/ 之外,破坏"锁目录 = 本库全部执行锁"的
    不变量。规则:非空、不含 '/' 或 '\\'、不含 '..' 路径成分。
    """
    if not thread_id:
        raise ValueError("thread_id must be non-empty")
    if "\x00" in thread_id:
        raise ValueError(f"thread_id must not contain NUL bytes: {thread_id!r}")
    if "/" in thread_id or "\\" in thread_id:
        raise ValueError(f"thread_id must not contain path separators: {thread_id!r}")
    if ".." in Path(thread_id).parts:
        raise ValueError(f"thread_id must not contain '..' components: {thread_id!r}")


class ThreadExecutionLock:
    """An acquired flock that can be handed to a driver without opening it again."""

    def __init__(
        self, workspace: Path, thread_id: str, *, create_workspace: bool = False,
        expected_root: os.stat_result | None = None,
    ) -> None:
        validate_thread_id(thread_id)
        if create_workspace:
            workspace.mkdir(parents=True, exist_ok=True)
        self._workspace = workspace.absolute()
        self._thread_id = thread_id
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        with ExitStack() as directories:
            parent = os.open(self._workspace, flags)
            directories.callback(os.close, parent)
            self._root = os.fstat(parent)
            if expected_root is not None and not os.path.samestat(self._root, expected_root):
                raise ExecutionIdentityError("workspace changed before acquiring the execution lock")
            for name in (".praxis", "locks"):
                with suppress(FileExistsError):
                    os.mkdir(name, dir_fd=parent)
                parent = os.open(name, flags, dir_fd=parent)
                directories.callback(os.close, parent)
            lock_name = f"{thread_id}.lock"
            flags = os.O_RDWR | os.O_NOFOLLOW
            try:
                fd = os.open(lock_name, flags | os.O_CREAT | os.O_EXCL, 0o644, dir_fd=parent)
            except (FileExistsError, FileNotFoundError):
                # Concurrent first claims may race at creation. Open only an existing lock.
                fd = os.open(lock_name, flags, dir_fd=parent)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if not os.path.samestat(self._root, self._workspace.stat(follow_symlinks=False)):
                    raise ExecutionIdentityError("workspace root changed during execution claim")
            except BlockingIOError as exc:
                raise ThreadBusy(f"thread {thread_id!r} is executing in another process") from exc
        except BaseException:
            os.close(fd)
            raise
        self._fd: int | None = fd

    def check(self, workspace: Path, thread_id: str) -> None:
        if (
            self._fd is None or (self._workspace, self._thread_id) != (workspace.absolute(), thread_id)
            or not os.path.samestat(self._root, self._workspace.stat(follow_symlinks=False))
        ):
            raise ValueError(f"execution lock does not own thread {thread_id!r} in {workspace}")

    def close(self) -> None:
        fd = self._fd
        if fd is not None:
            self._fd = None
            # Closing the sole descriptor releases the kernel flock.
            os.close(fd)

    def __enter__(self) -> ThreadExecutionLock:
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        self.close()


def thread_execution_lock(
    workspace: Path, thread_id: str, *, create_workspace: bool = False, expected_root: os.stat_result | None = None,
) -> ThreadExecutionLock:
    """Acquire a nonblocking exclusive flock, raising ThreadBusy if occupied."""
    return ThreadExecutionLock(workspace, thread_id, create_workspace=create_workspace, expected_root=expected_root)



class WorkspaceWriteLock:
    """Serialize writers by canonical workspace inode across controller processes.

    The worker can inherit this open description. Release ownership by closing
    the local descriptor so a detached worker retains the same flock.
    """

    def __init__(self, workspace: Path) -> None:
        self._workspace = workspace.resolve()
        self.fd = os.open(self._workspace, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)

    def try_acquire(self) -> bool:
        try:
            fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        expected, current = os.fstat(self.fd), self._workspace.stat(follow_symlinks=False)
        if (expected.st_dev, expected.st_ino) != (current.st_dev, current.st_ino):
            raise OSError("workspace root changed while waiting for write ownership")
        return True

    def __enter__(self) -> WorkspaceWriteLock:
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None,
    ) -> None:
        os.close(self.fd)
