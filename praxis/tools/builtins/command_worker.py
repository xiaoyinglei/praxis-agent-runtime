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


async def _execute(job: Path, request: dict[str, object]) -> dict[str, object]:
    marker = job.parent.parent / f"{job.name}.json"
    birth = process_birth_identity(os.getpid())
    if birth is None:
        raise OSError("worker identity unavailable")

    def started(pgid: int) -> None:
        write_job_record(job / "started.json", {
            "pid": pgid, "worker_pid": os.getpid(), "worker_birth": birth,
        })
        if (job / "cancel.json").exists():
            raise _StartupCancelledError

    def truncated() -> None:
        if not (job / "truncated.json").exists():
            write_job_record(job / "truncated.json", {})

    argv = request["argv"]
    env = request["env"]
    cwd = request["cwd"]
    timeout = request["timeout_seconds"]
    workspace_identity = request["workspace_identity"]
    retained = request["retained"]
    if not isinstance(retained, dict):
        raise ValueError("invalid worker ownership")
    if not isinstance(argv, list) or not isinstance(env, dict) or not isinstance(cwd, str):
        raise ValueError("invalid worker request")
    metadata = Path(cwd).stat()
    if workspace_identity != [metadata.st_dev, metadata.st_ino]:
        raise ValueError("command workspace identity changed")
    if not isinstance(timeout, (float, int)):
        raise ValueError("invalid worker timeout")
    pid: int | None = None
    with contextlib.ExitStack() as stack:
        stdout = stack.enter_context(os.fdopen(
            private_file(job / "stdout.log", os.O_WRONLY | os.O_CREAT | os.O_EXCL), "wb", buffering=0,
        ))
        stderr = stack.enter_context(os.fdopen(
            private_file(job / "stderr.log", os.O_WRONLY | os.O_CREAT | os.O_EXCL), "wb", buffering=0,
        ))
        async with registered_process(
            argv, cwd=Path(cwd), env=env, marker=marker, kind="command",
            stdin=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE,
            before_release=started, before_retire=lambda: mark_unissued_command(job), retained=retained,
        ) as owned:
            pid = owned.process.pid
            execution = await CommandExecution.attach(
                owned.process, kill_group=owned.signal, logs=(stdout, stderr), on_truncate=truncated,
            )
            task = asyncio.create_task(execution.wait_terminal(timeout))
            try:
                while not task.done():
                    if (job / "cancel.json").exists():
                        task.cancel()
                        await asyncio.gather(task, return_exceptions=True)
                        await execution.cancel()
                        if owned.process.returncode is None:
                            raise OSError("cancelled command could not be reaped")
                        return {
                            "pid": pid, "status": "cancelled", "exit_code": None,
                            "timed_out": False, "truncated": execution.truncated,
                        }
                    await asyncio.wait({task}, timeout=0.05)
                outcome = task.result()
                if outcome.truncated:
                    # Publish terminal previews before result.json. Leave the
                    # running byte logs untouched for clients holding offsets.
                    for stream, data in (("stdout", execution.stdout_bytes()), ("stderr", execution.stderr_bytes())):
                        path = job / f"{stream}.preview.log"
                        fd = private_file(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
                        with os.fdopen(fd, "wb") as preview:
                            preview.write(data)
                            preview.flush()
                            os.fsync(preview.fileno())
            except BaseException:
                await execution.cancel()
                raise
            finally:
                for log in (stdout, stderr):
                    os.fsync(log.fileno())
    return {
        "pid": pid, "status": "completed", "exit_code": outcome.exit_code,
        "timed_out": outcome.timed_out, "truncated": outcome.truncated,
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
        marker = job.parent.parent / f"{job.name}.json"
        try:
            result = asyncio.run(_execute(job, request))
        except _StartupCancelledError:
            result = {"status": "cancelled", "exit_code": None, "timed_out": False, "truncated": False}
        except Exception:
            result = {"status": "lost", "exit_code": None, "timed_out": False, "truncated": False}
        finally:
            # A prepared job never reached command registration. Registered
            # cleanup is owned by the same context that verifies and reaps the group.
            with contextlib.suppress(FileNotFoundError):
                record = read_job_record(marker)
                if record.get("phase") == "prepared" and reclaim_scratch(record.get("scratch")):
                    mark_unissued_command(job)
                    marker.unlink(missing_ok=True)
        write_job_record(job / "result.json", result)
