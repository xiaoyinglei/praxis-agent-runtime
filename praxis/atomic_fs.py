"""Native exclusive rename for held directories."""

from __future__ import annotations

import ctypes
import errno
import os
import sys


def write_names(operation: str) -> tuple[str, str]:
    """Dispatch UUID is already durable before creating either of these two entries."""
    if len(operation) != 32 or any(c not in "0123456789abcdef" for c in operation):
        raise ValueError("invalid write operation")
    return ".praxis-write-" + operation, ".praxis-write-old-" + operation


def file_version(info: os.stat_result) -> tuple[int, ...]:
    # Rename changes ctime. All other fields must survive a move across names.
    return (info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns, info.st_nlink, info.st_ctime_ns)


def rename_noreplace(src_fd: int, src: str, dst_fd: int, dst: str) -> None:
    """Move an entry between held directories with kernel-enforced exclusion."""
    library = ctypes.CDLL(None, use_errno=True)
    if sys.platform == "darwin" and hasattr(library, "renameatx_np"):
        rename, flags = library.renameatx_np, 0x4  # RENAME_EXCL
    elif sys.platform.startswith("linux") and hasattr(library, "renameat2"):
        rename, flags = library.renameat2, 1  # RENAME_NOREPLACE
    else:
        raise OSError(errno.ENOTSUP, "atomic non-replacing installation is unavailable")
    rename.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
    rename.restype = ctypes.c_int
    if rename(src_fd, os.fsencode(src), dst_fd, os.fsencode(dst), flags):
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), dst)
