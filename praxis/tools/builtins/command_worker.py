"""Private, detached supervisor for a single previously authorized command."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

from praxis.process_identity import process_birth_identity
from praxis.tools.builtins.process import (
    CommandExecution,
    CommandOutcome,
    mark_unissued_command,
    private_directory,
    private_file,
    read_job_record,
    reclaim_scratch,
    registered_process,
    write_job_record,
)

_WORKER_SOURCE = Path(__file__).resolve().parents[3]
_WORKER_FILES = tuple(
    (relative, (_WORKER_SOURCE / relative).read_bytes())
    for relative in (
        "praxis/process_identity.py",
        "praxis/tools/builtins/process.py",
        "praxis/tools/builtins/command_worker.py",
    )
)

WORKER_BOOTSTRAP = (
    "import sys; sys.path.insert(0, sys.argv[1]); "
    "from praxis.tools.builtins.command_worker import main; main(*sys.argv[2:])"
)


class _StartupCancelledError(RuntimeError):
    pass


def freeze_worker(root: Path) -> Path:
    """Stage only the standard-library worker closure outside the editable workspace."""
    digest = hashlib.sha256()
    for relative, content in _WORKER_FILES:
        digest.update(relative.encode() + b"\0" + content)
    bundle = root / f"worker-{digest.hexdigest()}"
    if bundle.exists():
        return private_directory(bundle)
    temporary = Path(tempfile.mkdtemp(prefix=".worker-", dir=root))
    try:
        for relative, content in _WORKER_FILES:
            target = temporary / relative
            target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            with os.fdopen(private_file(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL), "wb") as stream:
                stream.write(content)
        try:
            temporary.rename(bundle)
        except OSError:
            private_directory(bundle)
    finally:
        shutil.rmtree(temporary, ignore_errors=True)
    return bundle


def _publish_preview(job: Path, execution: CommandExecution) -> None:
    """Keep the running byte logs stable for readers holding offsets."""
    for stream, data in (("stdout", execution.stdout_bytes()), ("stderr", execution.stderr_bytes())):
        fd = private_file(job / f"{stream}.preview.log", os.O_WRONLY | os.O_CREAT | os.O_EXCL)
        with os.fdopen(fd, "wb") as preview:
            preview.write(data)
            preview.flush()
            os.fsync(preview.fileno())


class _CommandWorker:
    """Supervise one authorized job. Only fixed diagnostic labels leave the worker."""

    def __init__(self, job: Path) -> None:
        self.job = job
        self.marker = job.parent.parent / f"{job.name}.json"
        self.stage = "validate"

    def lost(self, error: Exception) -> dict[str, object]:
        categories = (PermissionError, FileNotFoundError, TimeoutError, OSError, ValueError, RuntimeError)
        category = next((cls.__name__ for cls in categories if isinstance(error, cls)), "Exception")
        return {
            "status": "lost",
            "exit_code": None,
            "timed_out": False,
            "truncated": False,
            "failure_stage": self.stage,
            "error_type": category,
        }

    def _started(self, pgid: int) -> None:
        birth = process_birth_identity(os.getpid())
        if birth is None:
            raise OSError("worker identity unavailable")
        write_job_record(
            self.job / "started.json",
            {
                "pid": pgid,
                "worker_pid": os.getpid(),
                "worker_birth": birth,
            },
        )
        if (self.job / "cancel.json").exists():
            raise _StartupCancelledError

    def _truncated(self) -> None:
        if not (self.job / "truncated.json").exists():
            write_job_record(self.job / "truncated.json", {})

    async def _wait(self, execution: CommandExecution, timeout: float) -> CommandOutcome | None:
        self.stage = "wait_terminal"
        task = asyncio.create_task(execution.wait_terminal(timeout))
        settled = False
        try:
            while not task.done() and not (self.job / "cancel.json").exists():
                await asyncio.wait({task}, timeout=0.05)
            if task.done():
                outcome = task.result()
                settled = True
                return outcome
            self.stage = "cancel"
        finally:
            if not settled:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                await execution.cancel()
        if execution.proc.returncode is None:
            raise OSError("cancelled command could not be reaped")
        return None

    async def run(self, request: dict[str, object]) -> dict[str, object]:
        argv, env, cwd = request["argv"], request["env"], request["cwd"]
        timeout, retained = request["timeout_seconds"], request["retained"]
        if not isinstance(retained, dict) or not isinstance(timeout, (float, int)):
            raise ValueError("invalid worker ownership or timeout")
        if not isinstance(argv, list) or not isinstance(env, dict) or not isinstance(cwd, str):
            raise ValueError("invalid worker request")
        metadata = Path(cwd).stat()
        if request["workspace_identity"] != [metadata.st_dev, metadata.st_ino]:
            raise ValueError("command workspace identity changed")

        self.stage = "open_logs"
        with contextlib.ExitStack() as stack:
            logs = []
            for name in ("stdout", "stderr"):
                fd = private_file(self.job / f"{name}.log", os.O_WRONLY | os.O_CREAT | os.O_EXCL)
                logs.append(stack.enter_context(os.fdopen(fd, "wb", buffering=0)))
            stdout, stderr = logs
            self.stage = "register"
            async with registered_process(
                argv,
                cwd=Path(cwd),
                env=env,
                marker=self.marker,
                kind="command",
                stdin=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.PIPE,
                before_release=self._started,
                before_retire=lambda: mark_unissued_command(self.job),
                retained=retained,
            ) as owned:
                self.stage = "attach"
                execution = await CommandExecution.attach(
                    owned.process,
                    kill_group=owned.signal,
                    logs=(stdout, stderr),
                    on_truncate=self._truncated,
                )
                outcome = await self._wait(execution, timeout)
                if outcome is not None and outcome.truncated:
                    self.stage = "preview"
                    _publish_preview(self.job, execution)
                self.stage = "flush_logs"
                for log in logs:
                    os.fsync(log.fileno())
                self.stage = "retire"
        if self.marker.exists():
            raise OSError("process group retirement unconfirmed")
        return {
            "pid": owned.process.pid,
            "status": "completed" if outcome is not None else "cancelled",
            "exit_code": outcome.exit_code if outcome is not None else None,
            "timed_out": outcome.timed_out if outcome is not None else False,
            "truncated": execution.truncated,
        }


def main(path: str, request_fd: str, active_fd: str, job_fd: str, write_fd: str | None = None) -> None:
    """Consume the one-shot FD. A missing result is unknown and is never replayed."""
    os.umask(0o077)
    job = Path(path)
    with contextlib.ExitStack() as ownership:
        for descriptor in (active_fd, job_fd, write_fd):
            if descriptor is not None:
                fd = int(descriptor)
                ownership.callback(os.close, fd)
                os.set_inheritable(fd, False)
        with os.fdopen(int(request_fd), "rb") as source:
            request = json.load(source)
        private_directory(job.parent.parent)
        private_directory(job.parent)
        private_directory(job)
        if (job / "started.json").exists() or (job / "result.json").exists():
            return
        worker = _CommandWorker(job)
        marker = worker.marker
        try:
            result = asyncio.run(worker.run(request))
        except _StartupCancelledError:
            result = {"status": "cancelled", "exit_code": None, "timed_out": False, "truncated": False}
        except Exception as error:
            result = worker.lost(error)
        finally:
            # A prepared job never reached command registration. Registered
            # cleanup is owned by the same context that verifies and reaps the group.
            with contextlib.suppress(FileNotFoundError):
                record = read_job_record(marker)
                if record.get("phase") == "prepared" and reclaim_scratch(record.get("scratch")):
                    mark_unissued_command(job)
                    marker.unlink(missing_ok=True)
        write_job_record(job / "result.json", result)
