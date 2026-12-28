"""Construct text results before the pipeline binds the dispatch ID."""

from collections.abc import Mapping
from typing import Any

from praxis.protocol.tools import ExecutionError, ResultStatus, ToolReturn


def text_result(
    tool_name: str,
    *,
    content: str,
    status: ResultStatus,
    metadata: Mapping[str, Any],
    truncated: bool = False,
    error_code: str | None = None,
) -> ToolReturn:
    if status != ResultStatus.OK:
        return ToolReturn(error=ExecutionError(error_code or status.value, content, status), evidence=metadata)
    output: dict[str, Any] = {"text": content}
    for key in (
        "size_bytes",
        "start_line",
        "end_line",
        "next_start_line",
        "line_exceeds_budget",
        "next_offset",
        "entry_count",
        "next_cursor",
        "bytes_written",
    ):
        if key in metadata and metadata[key] is not None:
            output[key] = metadata[key]
    if tool_name != "write":
        output["truncated"] = truncated
    return ToolReturn(output=output, evidence=metadata)
