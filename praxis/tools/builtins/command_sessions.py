"""Cross-process command management through a worker-owned job journal."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import os
import re
import secrets
import shutil
import subprocess
import tempfile
import threading
import time
from collections.abc import AsyncIterator, Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

from praxis.process_identity import in_process_group, process_birth_identity
from praxis.protocol.floor import command_jobs_dir, ensure_host_state_dir, legacy_command_jobs_dir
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
)
from praxis.tools.builtins.command import CommandSessionError
from praxis.tools.builtins.command_worker import WORKER_BOOTSTRAP, freeze_worker
from praxis.tools.builtins.filesystem import PENDING_TOOL_CALL_ID
from praxis.tools.builtins.paths import atomic_write_bytes
from praxis.tools.builtins.process import (
    MAX_STREAM_BUFFER_BYTES,
    TRUSTED_PYTHON,
    RegisteredProcess,
    mark_command_observed,
    private_directory,
    private_file,
    read_job_record,
    reclaim_scratch,
    registered_process,
    scratch_identity,
    try_job_lock,
    write_job_record,
)

SessionStatus = Literal["running", "completed", "cancelled", "lost"]

_WRITER_ROUTE_NAME = Path("workspace-writer.json")

_MAX_RUNNING = 1
_MAX_RETAINED = 32
_MAX_READ_BYTES = 64_000
_SESSION_ID_PATTERN = re.compile(r"cmd_[0-9a-f]{32}")
_CHECKPOINT_ID_PATTERN = re.compile(r"[0-9a-f]{40}")
_CANDIDATE_RECORD = "candidate.json"

__all__ = [
    "CommandLogChunk",
    "CommandSessionError",
    "CommandSessionHandle",
    "CommandSessionView",
    "CommandSessions",
    "create_manage_command_tool",
]


@dataclass(frozen=True, slots=True)
class CommandSessionView:
    """一次会话查询的不可变快照(stdout_head/stderr_head 是缓冲头,不是增量)。"""

    session_id: str
    pid: int
    pgid: int
    status: SessionStatus
    exit_code: int | None
    stdout_head: str
    stderr_head: str
    truncated: bool


@dataclass(frozen=True, slots=True)
class CommandSessionHandle:
    """``start`` 的返回:窗口内退出时带终态输出,否则 ``status="running"``。"""

    session_id: str
    pid: int
    pgid: int
    status: SessionStatus
    exit_code: int | None
    stdout: str
    stderr: str
    truncated: bool
    timed_out: bool


@dataclass(frozen=True, slots=True)
class CommandLogChunk:
    """``read`` 的持久日志保留段的字节窗口。"""

    data: str
    next_offset: int
    end_offset: int
    truncated: bool


def _decode(data: bytes) -> str:
    return data.decode("utf-8", errors="replace")


class CommandSessions:
    """Resolve worker-owned command state in the current workspace."""

    def __init__(
        self,
        workspace: Path,
        *,
        clock: Callable[[], float] = time.monotonic,
        jobs_dir: Path | None = None,
        dispatch_db_path: Path | None = None,
        dispatch_result: Callable[[Path, tuple[int, int], str], Mapping[str, JsonValue] | None] | None = None,
    ) -> None:
        self.workspace = Path(workspace).resolve()
        self._clock = clock
        self._jobs_dir = Path(jobs_dir) if jobs_dir is not None else command_jobs_dir()
        self._closed = False
        self._external_jobs = jobs_dir is None
        self._dispatch_result = dispatch_result
        self._dispatch_source: dict[str, object] = {}
        if dispatch_db_path is not None:
            database = dispatch_db_path.resolve(strict=True)
            identity = database.stat(follow_symlinks=False)
            self._dispatch_source = {"database": str(database), "device": identity.st_dev, "inode": identity.st_ino}

    def workspace_scope(self, *, legacy: bool = False) -> str:
        metadata = self.workspace.stat()
        identity = f"{metadata.st_dev}\0{metadata.st_ino}"
        if legacy:
            identity = f"{self.workspace}\0{identity}"
        return hashlib.sha256(identity.encode()).hexdigest()

    def _scope(self, directory: Path, *, create: bool = True, legacy: bool = False) -> Path:
        if self._external_jobs and directory.resolve().is_relative_to(self.workspace):
            raise OSError("private command directory is inside the workspace")
        root = private_directory(directory, create=create)
        return private_directory(root / self.workspace_scope(legacy=legacy), create=create)

    def _write_scope(self) -> Path:
        if self._external_jobs:
            ensure_host_state_dir()
        return self._scope(self._jobs_dir, legacy=self._jobs_dir == legacy_command_jobs_dir())

    def _verify_workspace_write_fd(self, descriptor: int) -> None:
        held, current = os.fstat(descriptor), self.workspace.stat(follow_symlinks=False)
        if (held.st_dev, held.st_ino) != (current.st_dev, current.st_ino):
            raise OSError("command workspace changed after acquiring write ownership")

    @contextlib.contextmanager
    def _writer_route_parent(self, workspace_write_fd: int) -> Iterator[int]:
        self._verify_workspace_write_fd(workspace_write_fd)
        parent = os.open(
            ".praxis", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=workspace_write_fd,
        )
        try:
            yield parent
        finally:
            os.close(parent)

    def workspace_writer_route(self, workspace_write_fd: int) -> tuple[Path, str] | None:
        """Read the writer route or retire a copied route with no remaining job evidence."""
        with self._writer_route_parent(workspace_write_fd) as parent:
            try:
                record = read_job_record(_WRITER_ROUTE_NAME, dir_fd=parent)
            except FileNotFoundError:
                return None
            marker, scope = record.get("marker"), record.get("scope")
            if not isinstance(marker, str) or not isinstance(scope, str):
                raise OSError("invalid workspace writer route")
            path = Path(marker)
            if (
                not path.is_absolute() or ".." in path.parts or path.suffix != ".json"
                or not _SESSION_ID_PATTERN.fullmatch(path.stem) or re.fullmatch(r"[a-f0-9]{64}", scope) is None
            ):
                raise OSError("invalid workspace writer route")
            if scope in (self.workspace_scope(), self.workspace_scope(legacy=True)):
                return path, scope

            # A copied checkout may carry another inode's route. Never recover
            # or signal that writer from here. Retire the pointer only after
            # both of its job records are absent.
            for evidence in (path, path.parent / scope / path.stem):
                try:
                    evidence.lstat()
                except FileNotFoundError:
                    continue
                raise OSError("invalid workspace writer route")
            os.unlink(_WRITER_ROUTE_NAME, dir_fd=parent)
            os.fsync(parent)
            return None

    def _remember_workspace_writer(self, descriptor: int, marker: Path, scope: str) -> None:
        path = self.workspace / ".praxis" / _WRITER_ROUTE_NAME
        record = json.dumps({"marker": str(marker.resolve()), "scope": scope}).encode()
        with self._writer_route_parent(descriptor) as parent:
            atomic_write_bytes(path, record, dir_fd=parent)
            os.fsync(parent)

    def clear_workspace_writer_route(self, workspace_write_fd: int) -> None:
        with self._writer_route_parent(workspace_write_fd) as parent, contextlib.suppress(FileNotFoundError):
            os.unlink(_WRITER_ROUTE_NAME, dir_fd=parent)

    @contextlib.asynccontextmanager
    async def register_foreground(
        self,
        argv: Sequence[str],
        *,
        cwd: Path,
        env: Mapping[str, str],
        scratch: str,
        workspace_write_fd: int,
        handoff: Callable[[], None] | None = None,
    ) -> AsyncIterator[RegisteredProcess]:
        """Register a writable foreground group before it can run user code."""
        self._verify_workspace_write_fd(workspace_write_fd)
        scope = self._write_scope()
        job = scope / ("cmd_" + secrets.token_hex(16))
        job.mkdir(mode=0o700)
        marker = self._jobs_dir / f"{job.name}.json"

        def handoff_scratch(_pgid: int) -> None:
            if handoff is not None:
                handoff()

        with contextlib.ExitStack() as ownership:
            try:
                lock = try_job_lock(job / "run.lock")
                if lock is None:
                    raise OSError("new foreground command lock is already held")
                ownership.enter_context(lock)
                # Foreground calls have no detached result to collect. The lock
                # keeps the job live before and after the marker exists.
                mark_command_observed(job)
                self._remember_workspace_writer(workspace_write_fd, marker, scope.name)
                async with registered_process(
                    argv, cwd=cwd, env=env, marker=marker, kind="command",
                    stdin=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE,
                    before_release=handoff_scratch,
                    retained={"scope": scope.name, "scratch": scratch_identity(scratch), "workspace_write": True},
                ) as owned:
                    yield owned
            finally:
                if not marker.exists():
                    shutil.rmtree(job, ignore_errors=True)

    async def start(
        self,
        argv: Sequence[str],
        *,
        env: Mapping[str, str],
        timeout_seconds: float,
        yield_time_seconds: float,
        sandbox_scratch: str | None = None,
        handoff: Callable[[], None] | None = None,
        workspace_write_fd: int | None = None,
        dispatch_item_id: str | None = None,
        cwd: Path | None = None,
        execution_workspace: Path | None = None,
        process_checkpoint_id: str | None = None,
    ) -> CommandSessionHandle:
        if self._closed:
            raise CommandSessionError("command_session_unavailable", "command sessions are closed")
        try:
            if workspace_write_fd is not None:
                self._verify_workspace_write_fd(workspace_write_fd)
            candidate_record: dict[str, object] | None = None
            working_root = self.workspace
            if execution_workspace is not None:
                scratch = scratch_identity(sandbox_scratch)
                if (
                    scratch is None or handoff is None or dispatch_item_id is None
                    or process_checkpoint_id is None or _CHECKPOINT_ID_PATTERN.fullmatch(process_checkpoint_id) is None
                ):
                    raise ValueError("isolated command requires owned scratch and a durable checkpoint and dispatch")
                working_root = private_directory(execution_workspace.resolve(strict=True), create=False)
                scratch_root = Path(cast("str", scratch["path"]))
                if (
                    working_root == scratch_root or not working_root.is_relative_to(scratch_root)
                    or working_root.is_relative_to(self.workspace)
                    or self.workspace.is_relative_to(working_root)
                ):
                    raise ValueError("isolated command workspace is outside owned scratch")
                identity = working_root.stat(follow_symlinks=False)
                candidate_record = {
                    "workspace": str(working_root), "device": identity.st_dev, "inode": identity.st_ino,
                    "scratch": scratch, "checkpoint_id": process_checkpoint_id,
                }
            effective_cwd = working_root if cwd is None else cwd.resolve(strict=True)
            if not effective_cwd.is_dir() or not effective_cwd.is_relative_to(working_root):
                raise ValueError("command working directory is outside the execution workspace")
            scope = self._write_scope()
            active = try_job_lock(scope / "active.lock")
            if active is None:
                raise CommandSessionError(
                    "command_session_busy", "a command is already running; use manage_command to wait or cancel it",
                )
            with active:
                session_id = "cmd_" + (
                    dispatch_item_id if dispatch_item_id is not None else secrets.token_hex(16)
                )
                if not _SESSION_ID_PATTERN.fullmatch(session_id):
                    raise ValueError("invalid command dispatch identity")
                job = scope / session_id
                if os.path.lexists(job):
                    raise ValueError("command dispatch identity already has a job")
                self._evict(scope)
                job.mkdir(mode=0o700)
                marker = self._jobs_dir / f"{job.name}.json"
                try:
                    bundle = freeze_worker(self._jobs_dir)
                    metadata = effective_cwd.stat()
                    host_birth = process_birth_identity(os.getpid())
                    if host_birth is None:
                        raise OSError("command controller process identity is unavailable")
                    retained = {
                        "scope": scope.name,
                        "scratch": None if candidate_record is not None else scratch_identity(sandbox_scratch),
                        "workspace_write": candidate_record is None and (
                            workspace_write_fd is not None or sandbox_scratch is None
                        ),
                    }
                    request = {
                        "workspace_identity": [metadata.st_dev, metadata.st_ino],
                        "argv": list(argv), "env": dict(env), "cwd": str(effective_cwd),
                        "timeout_seconds": timeout_seconds, "retained": retained,
                    }
                    job_lock = try_job_lock(job / "run.lock")
                    if job_lock is None:
                        raise OSError("new command job lock is already held")
                    with job_lock, tempfile.TemporaryFile() as payload:
                        if dispatch_item_id is not None:
                            write_job_record(
                                job / "dispatch.json",
                                {"dispatch_item_id": dispatch_item_id, **self._dispatch_source},
                            )
                        if candidate_record is not None:
                            write_job_record(job / _CANDIDATE_RECORD, candidate_record)
                        write_job_record(marker, {
                            **retained, "version": 1, "kind": "command", "phase": "prepared",
                            "session_id": job.name, "created_at": time.time(),
                            "host_pid": os.getpid(), "owner_birth": host_birth,
                        })
                        payload.write(json.dumps(request, allow_nan=False).encode("utf-8"))
                        payload.seek(0)
                        pass_fds: tuple[int, ...] = (payload.fileno(), active.fileno(), job_lock.fileno())
                        if workspace_write_fd is not None and candidate_record is None:
                            self._remember_workspace_writer(workspace_write_fd, marker, scope.name)
                            pass_fds = (*pass_fds, workspace_write_fd)
                        worker = subprocess.Popen(
                            [TRUSTED_PYTHON, "-I", "-S", "-B", "-c", WORKER_BOOTSTRAP, str(bundle),
                             str(job), *map(str, pass_fds)],
                            cwd="/", env={"PATH": os.defpath},
                            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            start_new_session=True, pass_fds=pass_fds,
                        )
                except (OSError, ValueError):
                    marker.unlink(missing_ok=True)
                    shutil.rmtree(job)
                    raise
                if handoff is not None:
                    handoff()
        except (OSError, ValueError) as exc:
            raise CommandSessionError(
                "command_session_unavailable", "could not prepare a private command worker",
            ) from exc

        threading.Thread(target=worker.wait, daemon=True).start()
        startup_deadline = self._clock() + 10
        while True:
            if (job / "started.json").exists() or (job / "result.json").exists():
                break
            if worker.poll() is not None or self._clock() >= startup_deadline:
                unknown = CommandSessionError(
                    "command_outcome_unknown",
                    "could not confirm command startup; use manage_command with the recorded session_id",
                    session_id=job.name,
                )
                try:
                    self._request_cancel(job)
                    # The worker commits readiness before its final cancellation check.
                    # Without a receipt after durable cancel, it cannot pass the exec gate.
                    issued = (job / "started.json").exists()
                    if not issued:
                        mark_command_observed(job)
                except (CommandSessionError, OSError) as exc:
                    raise unknown from exc
                if issued:
                    raise unknown
                raise CommandSessionError(
                    "command_session_unavailable", "command worker did not become ready",
                    session_id=job.name if dispatch_item_id is not None else None,
                )
            await asyncio.sleep(0.02)
        deadline = self._clock() + yield_time_seconds
        status = self._snapshot(job, output=False)
        while status.status == "running" and self._clock() < deadline:
            await asyncio.sleep(min(0.02, max(0, deadline - self._clock())))
            status = self._snapshot(job, output=False)
        status = self._snapshot(job)
        persisted = self._record(job / "result.json")
        outcome = CommandSessionHandle(
            session_id=job.name, pid=status.pid, pgid=status.pgid, status=status.status, exit_code=status.exit_code,
            stdout=status.stdout_head, stderr=status.stderr_head, truncated=status.truncated,
            timed_out=bool(persisted.get("timed_out")) if persisted is not None else False,
        )
        self._observe(job, status)
        return outcome

    def _candidate_receipt(self, job: Path) -> dict[str, Any] | None:
        record = self._record(job / _CANDIDATE_RECORD)
        if record is None or (job.parent.parent / f"{job.name}.json").exists():
            return None
        if self._record(job / "dispatch.json") != {
            "dispatch_item_id": job.name.removeprefix("cmd_"), **self._dispatch_source,
        } or self._snapshot(job, output=False).status not in ("completed", "cancelled"):
            return None
        return record

    def retained_candidate(self, session_id: str) -> tuple[Path, str, tuple[int, int]] | None:
        """Return the terminal candidate's path, baseline and durable directory identity."""
        record = self._candidate_receipt(self._job(session_id))
        if record is None or record.get("retiring") is True:
            return None
        unavailable = CommandSessionError("command_candidate_unavailable", "cannot prove command candidate ownership")
        text, checkpoint = record.get("workspace"), record.get("checkpoint_id")
        scratch = record.get("scratch")
        if (
            not isinstance(text, str) or not isinstance(checkpoint, str)
            or _CHECKPOINT_ID_PATTERN.fullmatch(checkpoint) is None or not isinstance(scratch, dict)
            or not isinstance(scratch.get("path"), str)
        ):
            raise unavailable
        root, scratch_root = Path(text), Path(scratch["path"])
        try:
            owned_path = (
                root.is_absolute() and root != scratch_root and root.is_relative_to(scratch_root)
                and not root.is_relative_to(self.workspace) and scratch_root.is_absolute()
                and scratch == scratch_identity(str(scratch_root)) and root == root.resolve(strict=True)
            )
            info = private_directory(root, create=False).stat(follow_symlinks=False) if owned_path else None
        except (OSError, RuntimeError, ValueError) as exc:
            raise unavailable from exc
        if info is None or (info.st_dev, info.st_ino) != (record.get("device"), record.get("inode")):
            raise unavailable
        return root, checkpoint, (info.st_dev, info.st_ino)

    def retained_workspace(self, session_id: str) -> Path | None:
        """Read the terminal candidate, or report if its recorded identity cannot be proved."""
        candidate = self.retained_candidate(session_id)
        return None if candidate is None else candidate[0]

    def retained_checkpoint_id(self, session_id: str) -> str | None:
        candidate = self.retained_candidate(session_id)
        return None if candidate is None else candidate[1]

    def release_workspace(self, session_id: str) -> None:
        """Discard an already-collected copy while preserving the command receipt."""
        job = self._job(session_id)
        lock = try_job_lock(job / "candidate.lock")
        if lock is None:
            raise CommandSessionError("command_session_busy", "candidate cleanup is already in progress")
        with lock:
            receipt = self._candidate_receipt(job)
            if receipt is None:
                if (job / _CANDIDATE_RECORD).exists():
                    raise CommandSessionError("command_session_lost", "cannot prove candidate cleanup ownership")
                return
            scratch = receipt.get("scratch")
            if not isinstance(scratch, dict) or not isinstance(scratch.get("path"), str):
                raise CommandSessionError("command_session_lost", "could not reclaim the isolated command scratch")
            if receipt.get("retiring") is not True:
                if self.retained_candidate(session_id) is None:
                    raise CommandSessionError("command_session_lost", "cannot prove candidate cleanup ownership")
                write_job_record(job / _CANDIDATE_RECORD, {**receipt, "retiring": True})
            if os.path.lexists(scratch["path"]) and not reclaim_scratch(scratch):
                raise CommandSessionError("command_session_lost", "could not reclaim the isolated command scratch")
            (job / _CANDIDATE_RECORD).unlink()

    def retained_result(self, dispatch_item_id: str) -> CommandSessionHandle | None:
        """Read a worker's terminal receipt for exactly one committed dispatch."""
        try:
            job = self._job("cmd_" + dispatch_item_id)
            lock = try_job_lock(job / "run.lock", create=False)
            if lock is None:
                return None
            with lock:
                dispatch = self._record(job / "dispatch.json")
                if dispatch != {
                    "dispatch_item_id": dispatch_item_id, **self._dispatch_source,
                }:
                    return None
                started = self._record(job / "started.json") or {}
                result = self._record(job / "result.json") or {}
                pid = started.get("pid")
                timed_out = result.get("timed_out")
                if (
                    result.get("status") != "completed" or type(pid) is not int or pid <= 0
                    or type(result.get("pid")) is not int or result["pid"] != pid
                    or type(timed_out) is not bool or type(result.get("truncated")) is not bool
                    or (type(result.get("exit_code")) is not int and not timed_out)
                ):
                    return None
                view = self._snapshot(job)
                return CommandSessionHandle(
                    session_id=job.name, pid=view.pid, pgid=view.pgid, status=view.status,
                    exit_code=view.exit_code, stdout=view.stdout_head, stderr=view.stderr_head,
                    truncated=view.truncated, timed_out=timed_out,
                )
        except (CommandSessionError, OSError):
            return None

    def get(self, session_id: str, *, output: bool = True) -> CommandSessionView:
        job = self._job(session_id)
        view = self._snapshot(job, output=output)
        self._observe(job, view)
        return view

    async def wait(self, session_id: str, seconds: float) -> CommandSessionView:
        job = self._job(session_id)
        deadline = self._clock() + max(0, seconds)
        view = self._snapshot(job, output=False)
        while view.status == "running" and self._clock() < deadline:
            await asyncio.sleep(min(0.05, max(0, deadline - self._clock())))
            view = self._snapshot(job, output=False)
        return self.get(session_id)

    async def cancel(self, session_id: str) -> CommandSessionView:
        job = self._job(session_id)
        view = self._snapshot(job)
        prepared = (
            (job.parent.parent / f"{job.name}.json").exists() and self._record(job / "result.json") is None
        )
        if view.status == "running" or prepared:
            self._request_cancel(job)
            view = await self.wait(session_id, 12)
        self._observe(job, view)
        return view

    def read(
        self,
        session_id: str,
        *,
        stream: Literal["stdout", "stderr"],
        offset: int,
        max_bytes: int,
    ) -> CommandLogChunk:
        if stream not in {"stdout", "stderr"}:
            raise ValueError("stream must be 'stdout' or 'stderr'")
        if offset < 0 or not 1 <= max_bytes <= _MAX_READ_BYTES:
            raise ValueError(f"invalid read range: offset={offset}, max_bytes={max_bytes}")
        job = self._job(session_id)
        data, end = self._read_log(job, stream, offset, max_bytes)
        view = self._snapshot(job, output=False)
        self._observe(job, view)
        return CommandLogChunk(_decode(data), offset + len(data), end, view.truncated)

    async def aclose(self) -> None:
        """Close this controller. Committed workers retain their own lifetime."""
        self._closed = True

    @staticmethod
    def _record(path: Path) -> dict[str, Any] | None:
        try:
            return read_job_record(path)
        except FileNotFoundError:
            return None
        except (OSError, ValueError) as exc:
            raise CommandSessionError("command_session_lost", "invalid persisted command state") from exc

    @staticmethod
    def _request_cancel(job: Path) -> None:
        try:
            write_job_record(job / "cancel.json", {})
        except OSError as exc:
            raise CommandSessionError("command_session_unavailable", "could not record command cancellation") from exc

    def _job(self, session_id: str) -> Path:
        if _SESSION_ID_PATTERN.fullmatch(session_id):
            legacy_dir = legacy_command_jobs_dir()
            roots = dict.fromkeys((self._jobs_dir, legacy_dir)) if self._external_jobs else (self._jobs_dir,)
            for directory in roots:
                try:
                    scope = self._scope(directory, create=False, legacy=directory == legacy_dir)
                    return private_directory(scope / session_id, create=False)
                except FileNotFoundError:
                    if (directory / f"{session_id}.json").exists():
                        raise CommandSessionError(
                            "command_session_lost", f"command {session_id!r} has no durable state",
                        ) from None
                except OSError as exc:
                    raise CommandSessionError(
                        "command_session_unavailable", "could not open private command state",
                    ) from exc
        raise CommandSessionError("command_session_not_found", f"unknown command session: {session_id!r}")

    @staticmethod
    def _read_log(job: Path, stream: str, offset: int, maximum: int) -> tuple[bytes, int]:
        try:
            with os.fdopen(private_file(job / f"{stream}.log", os.O_RDONLY), "rb") as log:
                end = min(os.fstat(log.fileno()).st_size, MAX_STREAM_BUFFER_BYTES)
                log.seek(min(offset, end))
                return log.read(max(0, min(maximum, end - offset))), end
        except FileNotFoundError:
            return b"", 0
        except OSError as exc:
            raise CommandSessionError("command_session_lost", "could not open private command output") from exc

    def _snapshot(self, job: Path, *, output: bool = True) -> CommandSessionView:
        started = self._record(job / "started.json") or {}
        pid = started.get("pid", 0)
        result = self._record(job / "result.json")
        if result is None:
            worker_pid = started.get("worker_pid")
            birth = started.get("worker_birth")
            running = (
                type(worker_pid) is int and worker_pid > 0 and isinstance(birth, str)
                and in_process_group(worker_pid, worker_pid, birth)
            )
            if not running:
                result = self._record(job / "result.json")
        else:
            running = False
        if type(pid) is not int or pid < 0:
            raise CommandSessionError("command_session_lost", "invalid persisted command identity")
        status: SessionStatus = "running" if running else "lost"
        exit_code = None
        truncated = (job / "truncated.json").exists()
        if result is not None:
            state = result.get("status")
            if result.get("pid", pid) != pid or state not in ("completed", "cancelled", "lost"):
                raise CommandSessionError("command_session_lost", "invalid persisted command outcome")
            status = cast("SessionStatus", state)
            exit_code = result.get("exit_code")
            if exit_code is not None and type(exit_code) is not int:
                raise CommandSessionError("command_session_lost", "invalid persisted command exit code")
            truncated = result.get("truncated") is True
        out = err = b""
        if output:
            out, _ = self._read_log(job, "stdout", 0, MAX_STREAM_BUFFER_BYTES)
            err, _ = self._read_log(job, "stderr", 0, MAX_STREAM_BUFFER_BYTES)
        return CommandSessionView(job.name, pid, pid, status, exit_code, _decode(out), _decode(err), truncated)

    @staticmethod
    def _observe(job: Path, view: CommandSessionView) -> None:
        if view.status != "running":
            try:
                mark_command_observed(job)
            except FileNotFoundError:
                pass  # A concurrent controller may have retired an already-observed result.

    def _eviction_observed(self, job: Path) -> bool:
        observed = (job / "observed.json").is_file()
        dispatch = self._record(job / "dispatch.json")
        if dispatch is None:
            return observed
        if self._dispatch_result is None:
            return False
        dispatch_id = dispatch.get("dispatch_item_id")
        database, device, inode = dispatch.get("database"), dispatch.get("device"), dispatch.get("inode")
        if (
            not isinstance(dispatch_id, str) or "cmd_" + dispatch_id != job.name
            or not isinstance(database, str) or not Path(database).is_absolute()
            or type(device) is not int or type(inode) is not int
        ):
            return False
        receipt = self._dispatch_result(Path(database), (device, inode), dispatch_id)
        if receipt is None:
            return False
        metadata = receipt.get("metadata")
        if not isinstance(metadata, Mapping):
            return False
        if metadata.get("reconciled") is True:
            # Eviction already holds run.lock and verified the process marker
            # is gone. An observed job can be retired on an exact manual receipt.
            return observed and receipt.get("status") in (ResultStatus.OK, ResultStatus.ERROR)
        if metadata.get("session_id") != job.name:
            return False

        started = self._record(job / "started.json")
        if started is None:
            return observed and receipt.get("error_code") == "command_session_unavailable"
        pid = started.get("pid")
        if type(pid) is not int or pid <= 0 or metadata.get("pid") != pid or metadata.get("pgid") != pid:
            return False
        if metadata.get("state") == "running":
            # Submitting a handle closes the dispatch window; terminal output
            # still belongs to the user until collected through manage_command.
            return observed and receipt.get("status") == ResultStatus.OK
        worker = self._record(job / "result.json")
        if worker is None or worker.get("status") not in ("completed", "cancelled") or worker.get("pid") != pid:
            return False
        timed_out = worker.get("timed_out")
        expected_status = ResultStatus.OK
        if timed_out is True:
            expected_status = ResultStatus.TIMEOUT
        elif receipt.get("tool_name") == "run_python" and worker.get("exit_code") != 0:
            expected_status = ResultStatus.ERROR
        return (
            type(timed_out) is bool and metadata.get("timed_out") is timed_out
            and metadata.get("state") == "completed" and metadata.get("exit_code") == worker.get("exit_code")
            and receipt.get("status") == expected_status
        )

    def _evict(self, scope: Path) -> None:
        jobs = []
        for path in scope.glob("cmd_*"):
            if _SESSION_ID_PATTERN.fullmatch(path.name):
                with contextlib.suppress(FileNotFoundError):
                    jobs.append((path.lstat().st_mtime_ns, path))
        if len(jobs) < _MAX_RETAINED:
            return
        for _, path in sorted(jobs):
            marker = scope.parent / f"{path.name}.json"
            if marker.exists():
                continue
            with contextlib.suppress(FileNotFoundError):
                lock = try_job_lock(path / "run.lock", create=False)
                if lock is not None:
                    with lock:
                        try:
                            if (
                                marker.exists() or os.path.lexists(path / _CANDIDATE_RECORD)
                                or not self._eviction_observed(path)
                            ):
                                continue
                        except CommandSessionError:
                            continue
                        shutil.rmtree(path)
                        return
        raise CommandSessionError(
            "command_session_capacity",
            f"retain at most {_MAX_RETAINED} collected terminal sessions; "
            "collect an outstanding terminal result before starting more",
        )


def _error_result(code: str, message: str) -> ToolResult:
    return ToolResult(
        tool_call_id=PENDING_TOOL_CALL_ID,
        tool_name="manage_command",
        content=(ToolContentBlock(type="text", data={"text": f"{code}: {message}"}),),
        status=ResultStatus.ERROR,
        is_error=True,
        error_code=code,
        error_message=message,
    )


def _view_result(view: CommandSessionView) -> ToolResult:
    text = view.stdout_head
    if view.stderr_head:
        text = f"{text}\n{view.stderr_head}" if text else view.stderr_head
    if not text:
        text = f"command session {view.session_id} is {view.status}"
    return ToolResult(
        tool_call_id=PENDING_TOOL_CALL_ID,
        tool_name="manage_command",
        content=(ToolContentBlock(type="text", data={"text": text}),),
        status=ResultStatus.OK,
        metadata={
            "session_id": view.session_id,
            "pid": view.pid,
            "pgid": view.pgid,
            "status": view.status,
            "exit_code": view.exit_code,
            "truncated": view.truncated,
        },
    )


def _read_result(view: CommandSessionView, chunk: CommandLogChunk) -> ToolResult:
    """action=read 的结果:文本是本次字节窗口,metadata 带续读游标。"""
    text = chunk.data or (
        f"no data at offset {chunk.next_offset} "
        f"(end_offset={chunk.end_offset}, stream truncated={chunk.truncated})"
    )
    return ToolResult(
        tool_call_id=PENDING_TOOL_CALL_ID,
        tool_name="manage_command",
        content=(ToolContentBlock(type="text", data={"text": text}),),
        status=ResultStatus.OK,
        metadata={
            "session_id": view.session_id,
            "pid": view.pid,
            "pgid": view.pgid,
            "status": view.status,
            "exit_code": view.exit_code,
            "truncated": chunk.truncated,
            "next_offset": chunk.next_offset,
            "end_offset": chunk.end_offset,
        },
    )


def create_manage_command_tool(sessions: CommandSessions) -> Tool:
    validate_input = json_schema_input(
        {
            "type": "object",
            "properties": {
                "session_id": {"type": "string", "minLength": 1, "maxLength": 100},
                "action": {
                    "type": "string",
                    "enum": ("status", "wait", "cancel", "read"),
                    "default": "wait",
                },
                "wait_seconds": {
                    "type": "number",
                    "minimum": 0,
                    "maximum": 60,
                    "default": 10,
                },
                "stream": {"type": "string", "enum": ("stdout", "stderr"), "default": "stdout"},
                "offset": {"type": "integer", "minimum": 0, "default": 0},
                "max_bytes": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": _MAX_READ_BYTES,
                    "default": 16_000,
                },
            },
            "required": ("session_id",),
            "additionalProperties": False,
        },
        normalize_integers=True,
    )

    async def run(
        arguments: Mapping[str, JsonValue],
        exec_ctx: ToolExecContext,
    ) -> ToolResult:
        args = validate_input(arguments)
        session_id = cast("str", args["session_id"])
        action = cast("str", args.get("action", "wait"))
        wait_seconds = cast("float", args.get("wait_seconds", 10.0))
        try:
            if action == "status":
                view = sessions.get(session_id)
            elif action == "cancel":
                view = await sessions.cancel(session_id)
            elif action == "read":
                stream = cast("Literal['stdout', 'stderr']", args.get("stream", "stdout"))
                chunk = sessions.read(
                    session_id,
                    stream=stream,
                    offset=cast("int", args.get("offset", 0)),
                    max_bytes=cast("int", args.get("max_bytes", 16_000)),
                )
                view = sessions.get(session_id, output=False)
                if view.status == "lost":
                    return _error_result(
                        "command_session_lost",
                        f"command session {session_id!r} lost its process before completion",
                    )
                return _read_result(view, chunk)
            else:
                view = await sessions.wait(session_id, wait_seconds)
        except CommandSessionError as exc:
            return _error_result(exc.code, exc.message)
        if view.status == "lost":
            return _error_result(
                "command_session_lost",
                f"command session {session_id!r} lost its process before completion",
            )
        return _view_result(view)

    def resolve_use(arguments: Mapping[str, JsonValue]) -> ResolvedUse:
        return ResolvedUse(
            effects=frozenset({ToolEffect.READ_WORKSPACE}),
            targets=(ToolTarget(kind="path", value=str(sessions.workspace.resolve())),),
        )

    return Tool(
        definition=ToolDefinition(
            name="manage_command",
            description=(
                "Manage a background command session started by bash with "
                "yield_time_seconds. action=status returns immediately; wait returns after "
                "the command completes or wait_seconds, and an expired wait leaves it "
                "running; cancel terminates and reaps its process group; read returns a "
                "bounded byte window of retained stdout/stderr. The session ID remains usable "
                "from later processes in the same workspace. Management uses the original command's access."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "session_id": {
                        "type": "string",
                        "description": "Session id returned by bash (cmd_<32 hex>).",
                    },
                    "action": {
                        "type": "string",
                        "enum": ("status", "wait", "cancel", "read"),
                        "default": "wait",
                        "description": (
                            "Query immediately, wait for completion, cancel, or read a log "
                            "window. Default wait."
                        ),
                    },
                    "wait_seconds": {
                        "type": "number",
                        "minimum": 0,
                        "maximum": 60,
                        "default": 10,
                        "description": "Response wait for action=wait, 0..60 (default 10).",
                    },
                    "stream": {
                        "type": "string",
                        "enum": ("stdout", "stderr"),
                        "default": "stdout",
                        "description": "Log stream for action=read.",
                    },
                    "offset": {
                        "type": "integer",
                        "minimum": 0,
                        "default": 0,
                        "description": "Byte offset in the retained log, for action=read.",
                    },
                    "max_bytes": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": _MAX_READ_BYTES,
                        "default": 16_000,
                        "description": (
                            "Maximum bytes returned by action=read, 1..64000 (default 16000)."
                        ),
                    },
                },
                "required": ("session_id",),
                "additionalProperties": False,
            },
        ),
        validate_input=validate_input,
        run=run,
        static_effects=frozenset({ToolEffect.READ_WORKSPACE}),
        resolve_use=resolve_use,
        idempotent=False,
        concurrency_safe=False,
        cancellation_mode=CancellationMode.MANAGED_PROCESS,
        interrupt_behavior=InterruptBehavior.CANCEL,
        timeout_seconds=65,
        max_model_output_bytes=150_000,
    )
