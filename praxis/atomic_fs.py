"""Native exclusive rename for held directories."""

from __future__ import annotations

import ctypes
import errno
import os
import sys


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
