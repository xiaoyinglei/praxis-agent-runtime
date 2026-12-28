"""Map MCP content into public output. Only the adapter creates local evidence."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from pydantic import AnyUrl

from praxis.protocol.json import JsonValue, freeze_json
from praxis.protocol.messages import ToolError
from praxis.protocol.tools import ToolReturn


@dataclass(frozen=True, slots=True)
class _Block:
    type: str
    data: Mapping[str, JsonValue]


_ERROR_MESSAGE_LIMIT = 512
_FALLBACK_ERROR_MESSAGE = "MCP tool reported an error"


def normalize_mcp_output(
    raw: object,
    *,
    server_name: str,
    tool_name: str,
) -> ToolReturn:
    blocks: list[_Block] = []
    content = _field(raw, "content", default=())
    if isinstance(content, Sequence) and not isinstance(content, (str, bytes)):
        for item in content:
            block = _content_block(item)
            if block is not None:
                blocks.append(block)

    structured = _field(raw, "structuredContent", "structured_content", default=None)
    metadata: dict[str, JsonValue] = {
        "mcp_server": server_name,
        "mcp_tool": tool_name,
    }
    if structured is not None:
        structured = freeze_json(structured, path="structuredContent")

    is_error = bool(_field(raw, "isError", "is_error", default=False))
    error_text = next(
        (
            str(block.data.get("text", ""))
            for block in blocks
            if block.type == "text" and block.data.get("text")
        ),
        _FALLBACK_ERROR_MESSAGE,
    )
    output: JsonValue = "\n".join(str(b.data["text"]) for b in blocks if b.type == "text")
    if any(b.type != "text" or set(b.data) != {"text"} for b in blocks) or structured is not None and blocks:
        output = {"content": tuple({"type": b.type, "data": b.data} for b in blocks)}
        if structured is not None:
            output["structured"] = structured
    elif not blocks:
        output = structured
    return ToolReturn(
        output=output,
        error=ToolError("mcp_tool_error", error_text[:_ERROR_MESSAGE_LIMIT]) if is_error else None,
        evidence=metadata,
    )


def _content_block(raw: object) -> _Block | None:
    block_type = _field(raw, "type", default="")
    if block_type == "text":
        text = _field(raw, "text", default="")
        if isinstance(text, str):
            return _Block(type="text", data={"text": text})
    if block_type == "image":
        data = _field(raw, "data", default="")
        media_type = _field(raw, "mimeType", "mime_type", default="")
        if isinstance(data, str):
            payload: dict[str, JsonValue] = {"data": data}
            if isinstance(media_type, str) and media_type:
                payload["mime_type"] = media_type
            return _Block(type="image", data=payload)
    if block_type == "resource":
        resource = _field(raw, "resource", default={})
        uri = _field(raw, "uri", default=None)
        if uri is None:
            uri = _field(resource, "uri", default="")
        text = _field(resource, "text", default=None)
        if isinstance(text, str):
            return _Block(
                type="text",
                data={
                    "text": text,
                    "resource_uri": str(uri),
                    "truncated": False,
                },
            )
        if isinstance(uri, (str, AnyUrl)):
            return _Block(type="resource", data={"uri": str(uri)})
    return None


def _field(raw: object, *names: str, default: object) -> object:
    for name in names:
        if isinstance(raw, Mapping) and name in raw:
            return raw[name]
        if hasattr(raw, name):
            return getattr(raw, name)
    return default


__all__ = ["normalize_mcp_output"]