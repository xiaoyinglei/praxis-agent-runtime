"""An opt-in, isolated Python process with one bounded, untrusted IPC channel."""

from __future__ import annotations

import asyncio
import ctypes
import hashlib
import json
import sys
from collections.abc import Mapping
from contextlib import suppress
from pathlib import Path

from praxis.protocol.json import JsonValue, canonical_json, freeze_json
from praxis.protocol.messages import ToolError
from praxis.protocol.sandbox import ToolExecContext
from praxis.protocol.tools import (
    CancellationMode,
    InterruptBehavior,
    ResolvedUse,
    Tool,
    ToolDefinition,
    ToolEffect,
    ToolReturn,
    json_schema_input,
)

_SCHEMA: dict[str, JsonValue] = {
    "type": "object",
    "properties": {"code": {"type": "string", "minLength": 1, "maxLength": 16000}},
    "required": ("code",),
    "additionalProperties": False,
}


async def _watch_memory(process: asyncio.subprocess.Process) -> None:
    """Darwin has no hard address-space limit. Bound resident memory from the parent."""
    # <sys/proc_info.h>: PROC_PIDTASKINFO, field 2 of struct proc_taskinfo.
    proc_pidinfo = ctypes.CDLL("/usr/lib/libproc.dylib").proc_pidinfo
    info = (ctypes.c_uint64 * 12)()
    size = ctypes.sizeof(info)
    while process.returncode is None:
        if proc_pidinfo(process.pid, 4, 0, info, size) != size or info[1] > 192 << 20:
            with suppress(ProcessLookupError):
                process.kill()
            return
        await asyncio.sleep(0.02)


async def _run(arguments: Mapping[str, JsonValue], ctx: ToolExecContext) -> ToolReturn:
    if ctx.program_call is None:
        raise PermissionError("No program grant")
    worker = Path(__file__).with_name("program_worker.py")
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-I",
        "-B",
        "-S",
        str(worker.resolve()),
        cwd="/",
        env={},
        close_fds=True,
        start_new_session=True,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
        limit=512000,
    )
    assert proc.stdin and proc.stdout
    reader, writer = proc.stdout, proc.stdin
    monitor = asyncio.create_task(_watch_memory(proc)) if sys.platform == "darwin" else None

    async def send(value: object) -> None:
        writer.write(canonical_json(value).encode() + b"\n")
        await writer.drain()

    try:
        if await reader.readline() != b'{"ready": true}\n':
            raise PermissionError("OS isolation unavailable")
        if monitor is not None and monitor.done():
            monitor.result()
            raise PermissionError("program resource monitor unavailable")
        await send(arguments["code"])
        transferred = 0
        for count in range(33):
            line = await reader.readline()
            if not line:
                raise ValueError("isolated program stopped")
            frame = json.loads(line)
            if not isinstance(frame, dict):
                raise ValueError("invalid program frame")
            if set(frame) == {"input"} and isinstance(frame["input"], dict):
                if len(line) > 32768 or transferred >= 2_000_000 or count == 32:
                    raise ValueError("program call budget exhausted")
                inputs = freeze_json(frame["input"], path="program.input")
                if not isinstance(inputs, Mapping):
                    raise ValueError("expected JSON object")
                reply = await ctx.program_call("inspect_data_file", inputs)
                transferred += len(canonical_json(reply).encode())
                if transferred > 2_000_000:
                    raise ValueError("program response budget exhausted")
                await send(reply)
                continue
            if set(frame) not in ({"output"}, {"output", "failure"}) or not isinstance(frame["output"], str):
                raise ValueError("unauthorized program frame")
            failure = frame.get("failure")
            if "failure" in frame and (not isinstance(failure, str) or not failure):
                raise ValueError("invalid program failure")
            return ToolReturn(
                output=frame["output"], error=ToolError("program_error", str(failure)[:512]) if failure else None
            )
        raise ValueError("program limit")
    finally:
        if monitor:
            monitor.cancel()
        writer.close()
        if proc.returncode is None:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
        # Discard any untrusted bytes after termination, including overlong frames.
        while await reader.read(65536):
            pass
        await proc.wait()
        if monitor:
            with suppress(asyncio.CancelledError):
                await monitor


def program_tool(version: str) -> Tool:
    versions = {"inspect_data_file": version}
    config: dict[str, JsonValue] = {"workspace": "none", "network": False, "tool_versions": versions}
    effects = frozenset({ToolEffect.EXECUTE_PROCESS})
    return Tool(
        definition=ToolDefinition(
            "code_execution",
            "Run isolated Python with no filesystem or network. Use await inspect_data_file(path=...) "
            "for authorized workspace data. Print the answer. ToolFailure.result holds error and partial output. "
            "Up to 32 calls, 5 CPU seconds.",
            _SCHEMA,
        ),
        validate_input=json_schema_input(_SCHEMA),
        run=_run,
        static_effects=effects,
        resolve_use=lambda _: ResolvedUse(effects, (), process_read_only=True, process_isolated=True),
        idempotent=False,
        concurrency_safe=False,
        cancellation_mode=CancellationMode.MANAGED_PROCESS,
        interrupt_behavior=InterruptBehavior.CANCEL,
        timeout_seconds=90,
        max_model_output_bytes=64000,
        approval_binding=hashlib.sha256(canonical_json(config).encode()).hexdigest(),
        config_snapshot=config,
        program_versions=versions,
    )
