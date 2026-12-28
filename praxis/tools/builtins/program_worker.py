"""Standalone isolated interpreter. Install the OS policy before reading any client bytes."""

import ast
import ctypes
import io
import json
import os
import resource
import socket
import sys
from typing import Any


def restrict() -> None:
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_CPU, (4, 5))
    if sys.platform == "darwin":
        library = ctypes.CDLL("/usr/lib/libsandbox.dylib")
        if library.sandbox_init(b"(version 1)(deny default)", 0, None) != 0:
            raise RuntimeError("seatbelt unavailable")
    elif sys.platform == "linux":
        resource.setrlimit(resource.RLIMIT_AS, (192 << 20, 192 << 20))
        lib = ctypes.CDLL("libseccomp.so.2")
        lib.seccomp_init.restype = ctypes.c_void_p
        ctx = ctypes.c_void_p(lib.seccomp_init(0x50001))
        if not ctx:
            raise RuntimeError("seccomp unavailable")
        syscalls = (
            b"read write close exit exit_group brk mmap munmap mremap madvise mprotect futex "
            b"rt_sigreturn rt_sigaction rt_sigprocmask clock_gettime getrandom fstat"
        )
        for name in syscalls.split():
            number = lib.seccomp_syscall_resolve_name(name)
            if number < 0 or lib.seccomp_rule_add(ctx, 0x7FFF0000, number, 0) != 0:
                raise RuntimeError("incomplete seccomp policy")
        if lib.seccomp_load(ctx) != 0:
            raise RuntimeError("seccomp unavailable")
    else:
        raise RuntimeError("unsupported OS")
    try:
        os.open("/dev/null", os.O_RDONLY)
    except PermissionError:
        return
    raise RuntimeError("filesystem probe failed")


class ToolFailure(Exception):  # noqa: N818 - public program API
    def __init__(self, result: dict[str, Any]) -> None:
        self.result = result
        self.error = result["error"]
        self.output = result.get("output")
        super().__init__(self.error["message"])


def send(frame: object) -> None:
    print(json.dumps(frame, ensure_ascii=False, allow_nan=False), file=sys.__stdout__, flush=True)


async def inspect_data_file(**arguments: object) -> Any:
    send({"input": arguments})
    reply = json.loads(sys.stdin.readline())
    if "error" in reply:
        raise ToolFailure(reply)
    return reply["output"]


def main() -> None:
    restrict()
    send({"ready": True})
    code = json.loads(sys.stdin.readline())
    sys.stdout = io.StringIO()
    sys.argv = ["<program>"]
    try:
        namespace = {"inspect_data_file": inspect_data_file, "ToolFailure": ToolFailure, "socket": socket}
        compiled = compile(code, "<program>", "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
        result = eval(compiled, namespace)
        if result is not None:
            try:
                result.send(None)
            except StopIteration:
                pass
            else:
                raise ValueError("unsupported suspension")
        send({"output": sys.stdout.getvalue()})
    except BaseException as exc:
        send({"failure": type(exc).__name__ + ": " + str(exc)[:512], "output": sys.stdout.getvalue()})


if __name__ == "__main__":
    main()
