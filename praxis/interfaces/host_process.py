"""POSIX process lifecycle for the worker of a canonical session database."""

from __future__ import annotations

import fcntl
import json
import os
import selectors
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Literal
from uuid import UUID, uuid4

from praxis.process_identity import process_birth_identity

_START_TIMEOUT = 10.0
_STOP_TIMEOUT = 12.0


@dataclass(frozen=True, slots=True)
class HostRecord:
    generation: str
    pid: int
    process_identity: str
    started_at: float
    heartbeat_at: float
    state: Literal["running", "stopping", "stopped", "error"] = "running"
    exited_at: float | None = None
    exit_code: int | None = None
    error_code: str | None = None


@dataclass(frozen=True, slots=True)
class HostPaths:
    db: Path

    @classmethod
    def resolve(cls, workspace: Path, db_path: Path | None) -> HostPaths:
        return cls((db_path if db_path is not None else workspace / ".praxis" / "praxis.sqlite").resolve())

    def path(self, suffix: str) -> Path:
        return self.db.with_name(f"{self.db.name}.host.{suffix}")

    def stop_request(self, generation: str) -> Path:
        return self.path(f"stop.{UUID(generation).hex}")

    def try_lock(self) -> int | None:
        fd = os.open(self.path("lock"), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            return None
        except BaseException:
            os.close(fd)
            raise
        return fd

    def locked(self) -> bool:
        if not self.path("lock").exists():
            return False
        fd = self.try_lock()
        if fd is None:
            return True
        os.close(fd)
        return False

    def owns(self, generation: str) -> bool:
        try:
            return self.path("lock").read_text(encoding="ascii") == generation and self.locked()
        except (OSError, UnicodeError):
            return False

    def write(self, record: HostRecord) -> None:
        atomic_text(self.path("json"), json.dumps(asdict(record)))

    def read(self) -> HostRecord | None:
        try:
            record = HostRecord(**json.loads(self.path("json").read_text(encoding="utf-8")))
            if (
                type(record.pid) is int and record.pid > 1 and UUID(record.generation).hex == record.generation
                and isinstance(record.process_identity, str) and record.process_identity
                and record.state in ("running", "stopping", "stopped", "error")
            ):
                return record
        except (OSError, ValueError, TypeError, AttributeError):
            pass
        return None


def atomic_text(path: Path, text: str) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as output:
            output.write(text)
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def process_identity(pid: int) -> str | None:
    """Read a live session leader's kernel birth identity."""
    try:
        if os.getpgid(pid) == pid and os.getsid(pid) == pid:
            return process_birth_identity(pid)
    except OSError:
        pass
    return None


def host_status(paths: HostPaths) -> dict[str, object]:
    locked = paths.locked()
    record = paths.read()
    if record is None:
        return {"state": "starting" if locked else "stopped", "generation": None, "pid": None}
    if locked:
        if (
            record.state in ("running", "stopping")
            and record.process_identity == process_identity(record.pid)
            and paths.owns(record.generation)
        ):
            if paths.stop_request(record.generation).exists():
                record = replace(record, state="stopping")
            return asdict(record)
        return {"state": "starting", "generation": None, "pid": None}
    if record.state in ("running", "stopping"):
        return {**asdict(record), "state": "dead", "error_code": "worker_exited_without_status"}
    return asdict(record)


def launch_host(
    paths: HostPaths, workspace: Path, *, model: str | None, scripted: Path | None, scripted_delay: float,
    enable_memory: bool = False, tool_mode: str = "auto",
) -> dict[str, object]:
    args = [sys.executable, "-B", "-m", "praxis.interfaces.host", "--workspace", str(workspace.resolve()),
            "--db-path", str(paths.db), "--generation", uuid4().hex, "--tool-mode", tool_mode]
    if model is not None:
        args.extend(("--model", model))
    if scripted is not None:
        args.extend(("--scripted", str(scripted.resolve()), "--scripted-delay", str(scripted_delay)))
    if enable_memory:
        args.append("--enable-memory")
    read_fd, write_fd = os.pipe()
    try:
        try:
            proc = subprocess.Popen(
                [*args, "--ready-fd", str(write_fd)], start_new_session=True, pass_fds=(write_fd,),
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
        finally:
            os.close(write_fd)
        with selectors.DefaultSelector() as selector:
            selector.register(read_fd, selectors.EVENT_READ)
            if not selector.select(_START_TIMEOUT):
                return {"outcome": "error", "error_code": "startup_timeout"}
        try:
            response = json.loads(os.read(read_fd, 8192))
            if response["outcome"] in ("ready", "already-running", "error"):
                if response["outcome"] != "ready":
                    proc.wait(timeout=2)
                return dict(response)
        except (ValueError, KeyError, TypeError, subprocess.TimeoutExpired):
            pass
        return {"outcome": "error", "error_code": "startup_handshake_failed", "exit_code": proc.poll()}
    finally:
        os.close(read_fd)


def stop_host(paths: HostPaths) -> dict[str, object]:
    status = host_status(paths)
    if status["state"] not in ("running", "stopping"):
        return status
    generation = str(status["generation"])
    # The request names a generation. A replacement process cannot consume it.
    atomic_text(paths.stop_request(generation), generation)
    deadline = time.monotonic() + _STOP_TIMEOUT
    while time.monotonic() < deadline:
        status = host_status(paths)
        if status["generation"] == generation and status["state"] not in ("running", "stopping", "starting"):
            return status
        if status["generation"] not in (None, generation):
            return {**status, "error_code": "generation_changed"}
        time.sleep(0.05)
    return {**status, "error_code": "stop_timeout"}
