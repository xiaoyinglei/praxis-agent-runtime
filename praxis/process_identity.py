"""Kernel process creation identity, independent of the process command line."""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path


class _DarwinProcessInfo(ctypes.Structure):
    # proc_bsdinfo from <sys/proc_info.h>. Only status and creation time are read.
    _fields_ = [
        ("flags", ctypes.c_uint32),
        ("status", ctypes.c_uint32),
        ("identity_fields", ctypes.c_uint32 * 10),
        ("names", ctypes.c_char * 48),
        ("tty_fields", ctypes.c_uint32 * 6),
        ("started_seconds", ctypes.c_uint64),
        ("started_microseconds", ctypes.c_uint64),
    ]


def _birth_status(pid: int) -> tuple[str, bool] | None:
    try:
        if sys.platform == "darwin":
            pbsd = _DarwinProcessInfo()
            info = ctypes.CDLL("/usr/lib/libproc.dylib").proc_pidinfo
            info.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_int)
            info.restype = ctypes.c_int
            # PROC_PIDTBSDINFO=3, SZOMB=5.
            if info(pid, 3, 0, ctypes.byref(pbsd), ctypes.sizeof(pbsd)) == ctypes.sizeof(pbsd):
                return f"{pbsd.started_seconds}.{pbsd.started_microseconds:06}", pbsd.status != 5
        elif sys.platform.startswith("linux"):
            stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
            fields = stat.rsplit(")", 1)[1].split()
            return fields[19], fields[0] not in ("Z", "X")  # starttime, field 22
    except (OSError, IndexError, UnicodeError):
        pass
    return None


def process_birth_identity(pid: int) -> str | None:
    """Read the kernel birth identity of a living process."""
    status = _birth_status(pid)
    return status[0] if status is not None and status[1] else None


def may_own_process(pid: int, birth: str) -> bool:
    """Treat an unavailable birth probe conservatively, but exclude known zombies."""
    status = _birth_status(pid)
    if status is not None:
        return status == (birth, True)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        pass
    return True


def probe_process_group(pid: int, pgid: int, birth: str) -> bool | None:
    """Distinguish a stale group member from an inconclusive identity probe."""
    try:
        if os.getpgid(pid) != pgid or os.getsid(pid) != pgid:
            return False
    except ProcessLookupError:
        return False
    except OSError:
        # Darwin can reject getsid() for a zombie even while its birth is readable.
        status = _birth_status(pid)
        return False if status is not None and status != (birth, True) else None
    status = _birth_status(pid)
    if status is not None:
        return status == (birth, True)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        pass
    return None


def in_process_group(pid: int, pgid: int, birth: str) -> bool:
    """Verify a live member of a group whose session ID is its group ID."""
    return probe_process_group(pid, pgid, birth) is True



def process_group_has_live_members(pgid: int) -> bool | None:
    """Probe group liveness without authorizing any signal; uncertainty remains explicit."""
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        return None
    if sys.platform == "darwin":
        return _darwin_group_has_live_members(pgid)
    if sys.platform.startswith("linux"):
        return _linux_group_has_live_members(pgid)
    return None


def _darwin_group_has_live_members(pgid: int) -> bool | None:
    try:
        list_pids = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True).proc_listpids
        list_pids.argtypes = (ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_int)
        list_pids.restype = ctypes.c_int
        # PROC_PGRP_ONLY=2. A full buffer cannot prove absence.
        pids = (ctypes.c_int * 8192)()
        ctypes.set_errno(0)
        size = list_pids(2, pgid, ctypes.byref(pids), ctypes.sizeof(pids))
        if size < 0 or (size == 0 and ctypes.get_errno()) or size >= ctypes.sizeof(pids):
            return None
        for pid in pids[:size // ctypes.sizeof(ctypes.c_int)]:
            status = _birth_status(pid)
            if status is not None:
                if status[1]:
                    return True
                continue
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                continue
            except OSError:
                return None
            return None
        return False
    except (OSError, AttributeError):
        return None


def _linux_group_has_live_members(pgid: int) -> bool | None:
    try:
        for candidate in Path("/proc").iterdir():
            if not candidate.name.isdecimal():
                continue
            try:
                raw = (candidate / "stat").read_text(encoding="utf-8")
            except FileNotFoundError:
                continue
            fields = raw.rsplit(")", 1)[1].split()
            if int(fields[2]) == pgid and fields[0] not in ("Z", "X"):
                return True
        return False
    except (OSError, IndexError, ValueError):
        return None
