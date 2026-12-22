"""read_artifact 内置工具(设计 §5.7;D10)。

超限工具结果被写时外部化到 ``<workspace>/.praxis/artifacts``;``.praxis`` 是
地板条目(read/write/bash 均不可达),所以模型回读**必须**走这个显式工具——
不给 path target 开口子。

目标形状是 ``ToolTarget(kind="artifact", value=digest)``:kind 非 ``"path"``,
因此不参与地板/路径裁决;工具本身也只按 digest 取,无任何路径成分。

错误码:``invalid_input``(digest 形状/参数)、``artifact_not_found``、
``artifact_integrity``(读后 sha256 不符)。一切畸形输入都返回结果,不抛穿管道。
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping
from typing import cast

from praxis.protocol.artifacts import ArtifactIntegrityError, ArtifactReader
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
    ToolValidationError,
    json_schema_input,
)
from praxis.tools.builtins.filesystem import complete_text_page
from praxis.tools.builtins.results import PENDING_TOOL_CALL_ID

_DEFAULT_MAX_BYTES = 65_536
# 必须严格小于本工具 max_model_output_bytes(200_000):否则取满一页会被管道
# 再次外部化,模型要的一页变成又一张指针。
_MAX_BYTES_LIMIT = 196_608
_TOOL_NAME = "read_artifact"


def _text(text: str) -> ToolContentBlock:
    return ToolContentBlock(type="text", data={"text": text})


def _error(error_code: str, message: str) -> ToolResult:
    return ToolResult(
        tool_call_id=PENDING_TOOL_CALL_ID,
        tool_name=_TOOL_NAME,
        content=(_text(f"{error_code}: {message}"),),
        status=ResultStatus.ERROR,
        is_error=True,
        error_code=error_code,
        error_message=message,
    )


def create_read_artifact_tool(
    store: ArtifactReader, *,
    find_original: Callable[[str, str], tuple[str | None, int | None, bytes] | None] | None = None,
) -> Tool:
    """Read an artifact or locate an original receipt in this Turn's compacted archive."""
    properties: dict[str, JsonValue] = {
        "digest": {
            "type": "string", "pattern": "^[0-9a-f]{64}$",
            "description": "64-character lowercase SHA-256 from an artifact pointer.",
        },
        "offset": {"type": "integer", "minimum": 0, "description": "Byte offset (default 0)."},
        "max_bytes": {
            "type": "integer", "minimum": 1, "maximum": _MAX_BYTES_LIMIT,
            "description": f"Byte budget (default {_DEFAULT_MAX_BYTES}). May exceed by up to 3 bytes for UTF-8.",
        },
    }
    schema: dict[str, JsonValue] = {
        "type": "object", "properties": properties, "required": ("digest",), "additionalProperties": False,
    }
    if find_original is not None:
        properties["find"] = {
            "type": "string", "minLength": 1, "maxLength": 1024,
            "description": "Find by seq:N or exact archived argument, not output text. Use receipts: for the "
                           "newest IDs, task.md for requirements and current plan, history: for the Turn journal, "
                           "event:N for original user or assistant text. For older matches use before:N "
                           "followed by a space and the same query. Prefix literal arguments that collide "
                           "with special queries with arg: (e.g. arg:task.md for a file).",
        }
        schema.pop("required")
        schema["oneOf"] = ({"required": ("digest",)}, {"required": ("find",)})
    validate_input = json_schema_input(schema, normalize_integers=True)

    async def run(
        arguments: Mapping[str, JsonValue], exec_ctx: ToolExecContext  # 进程内工具:不消费沙箱
    ) -> ToolResult:
        try:
            args = validate_input(arguments)
        except ToolValidationError as exc:
            return _error("invalid_input", f"{exc.path}: {exc.message}")
        source_seq = None
        data: bytes | None
        offset = cast("int", args.get("offset", 0))
        max_bytes = cast("int", args.get("max_bytes", _DEFAULT_MAX_BYTES))
        try:
            if isinstance(query := args.get("find"), str) and find_original is not None:
                if exec_ctx.turn_id is None:
                    return _error("invalid_input", "evidence lookup requires a Turn")
                match = await asyncio.to_thread(find_original, exec_ctx.turn_id, query)
                if match is None:
                    return _error("artifact_not_found", "no compacted tool receipt matches this query")
                digest, source_seq, data = match
            else:
                digest = cast("str", args["digest"])
                data = store.get(digest)
        except ArtifactIntegrityError as exc:
            return _error("artifact_integrity", str(exc))
        except ValueError as exc:
            return _error("invalid_input", str(exc))
        if data is None:
            return _error("artifact_not_found", f"no artifact for digest {digest}")
        page = complete_text_page(data[offset : offset + max_bytes + 3], max_bytes)
        consumed = len(page)
        has_more = offset + consumed < len(data)
        text = page.decode("utf-8", errors="replace")
        return ToolResult(
            tool_call_id=PENDING_TOOL_CALL_ID,
            tool_name=_TOOL_NAME,
            content=(_text(text),),
            status=ResultStatus.OK,
            truncated=has_more,
            metadata={
                **({"digest": digest} if digest is not None else {}),
                **({"journal_page": True} if digest is None and source_seq is None else {}),
                "offset": offset,
                "size_bytes": len(data),
                "next_offset": offset + consumed if has_more else None,
                "truncated": has_more,
                **({"source_seq": source_seq} if source_seq is not None else {}),
            },
        )

    def resolve_use(arguments: Mapping[str, JsonValue]) -> ResolvedUse:
        value = arguments.get("digest")
        # 管道在 resolve_use 之前已校验;这里的兜底只为直接调用不产生空 target。
        digest = value if isinstance(value, str) and value else "compacted-evidence"
        return ResolvedUse(
            effects=frozenset({ToolEffect.READ_WORKSPACE}),
            targets=(ToolTarget(kind="artifact", value=digest),),
        )

    return Tool(
        definition=ToolDefinition(
            name=_TOOL_NAME,
            description=(
                "Read a stored tool-output artifact by digest in byte pages. "
                "Use find with the exact filename or other complete tool argument to retrieve "
                "a matching original receipt from this Turn's compacted evidence index."
                if find_original is not None
                else "Read a stored tool-output artifact by digest in byte pages."
            ),
            input_schema=schema,
        ),
        validate_input=validate_input,
        run=run,
        static_effects=frozenset({ToolEffect.READ_WORKSPACE}),
        resolve_use=resolve_use,
        idempotent=True,
        concurrency_safe=True,
        cancellation_mode=CancellationMode.COOPERATIVE,
        interrupt_behavior=InterruptBehavior.CANCEL,
        timeout_seconds=10,
        max_model_output_bytes=200_000,
    )
