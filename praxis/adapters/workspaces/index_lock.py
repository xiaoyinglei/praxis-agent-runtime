"""Hold Git's standard index lock until its controller and ref transaction exit."""

from __future__ import annotations

import os
import select
import signal
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path

if __name__ != "__main__":
    from praxis.protocol.delivery import DeliveryConflictError, DeliveryError

_TIMEOUT = 5


@dataclass(frozen=True, slots=True)
class IndexLock:
    device: int
    inode: int
    keepalive_fd: int


@contextmanager
def hold_index_lock(index: Path) -> Iterator[IndexLock]:
    """Acquire a new lock without modifying the index or claiming a foreign lock.

    The ref subprocess inherits the keeper pipe. If the controller dies after
    dispatch, the guard still waits for Git to finish before removing the lock.
    """
    directory = os.open(index.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        guard = subprocess.Popen(
            [sys.executable, "-I", "-S", "-B", str(Path(__file__).resolve()), str(directory), index.name + ".lock"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            pass_fds=(directory,), start_new_session=True,
        )
        stdin, stdout = guard.stdin, guard.stdout
        assert stdin is not None and stdout is not None
        try:
            if not select.select([stdout], [], [], _TIMEOUT)[0]:
                raise DeliveryError("timed out acquiring the real Git index lock")
            greeting = stdout.readline(128)
            if greeting == b"busy\n":
                raise DeliveryConflictError("the real Git index is locked by another operation")
            parts = greeting.split()
            if len(parts) != 3 or parts[0] != b"ready" or not all(value.isdigit() for value in parts[1:]):
                raise DeliveryError("cannot acquire the real Git index lock")
            yield IndexLock(int(parts[1]), int(parts[2]), stdin.fileno())
        finally:
            stdin.close()
            stdout.close()
            try:
                guard.wait(timeout=_TIMEOUT)
            except subprocess.TimeoutExpired as exc:
                # The ref worker can still own the pipe. Keep the guard alive
                # until that process exits rather than dropping a live Git lock.
                raise DeliveryError("the Git index lock is still held by its guard") from exc
    finally:
        os.close(directory)


def _guard(directory: int, name: str) -> int:
    # SIGINT/SIGTERM can reach an explicit worker PID. Reserve cleanup for EOF,
    # which accounts for both callers that may still be publishing the ref.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    try:
        lock = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=directory)
    except FileExistsError:
        sys.stdout.write("busy\n")
        sys.stdout.flush()
        return 1
    try:
        owned = os.fstat(lock)
        sys.stdout.write(f"ready {owned.st_dev} {owned.st_ino}\n")
        sys.stdout.flush()
        while os.read(sys.stdin.fileno(), 4096):
            pass
    finally:
        try:
            with suppress(FileNotFoundError):
                named = os.stat(name, dir_fd=directory, follow_symlinks=False)
                if os.path.samestat(owned, named):
                    os.unlink(name, dir_fd=directory)
        finally:
            os.close(lock)
    return 0


if __name__ == "__main__":
    raise SystemExit(_guard(int(sys.argv[1]), sys.argv[2]))
