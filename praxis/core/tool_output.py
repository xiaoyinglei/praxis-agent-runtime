"""Project durable tool receipts for inference, including replay and compaction.

The journal is an audit boundary. Never serialize arbitrary receipt metadata,
process identifiers, preimages, worker stderr or extension-specific fields.
Like Codex's command response header, the observation precedes the raw output.
"""

from __future__ import annotations

import json
from collections.abc import Mapping

from praxis.protocol.json import JsonValue

# Only public scalar observations. Tool text stays byte-for-byte intact below the header.
_FIELDS = {
    "bash": ("state", "exit_code", "timed_out", "session_id"),
    "manage_command": ("status", "exit_code", "timed_out", "session_id", "next_offset", "end_offset"),
    "read": ("size_bytes", "start_line", "end_line", "line_exceeds_budget", "next_start_line", "next_offset"),
    "list_files": ("entry_count", "next_cursor"),
    "search_text": ("total_matches", "skipped_denied", "next_offset", "source_truncated"),
    "read_artifact": ("digest", "size_bytes", "offset", "next_offset", "source_seq"),
    "inspect_data_file": ("next_row", "next_column", "next_sheet_offset"),
    "web_search": ("result_count",),
    "web_fetch": ("start_line", "end_line", "line_count", "source_truncated", "budget_stopped", "rendered"),
}


def _scalar(value: JsonValue) -> str:
    if isinstance(value, str) and value.isidentifier():
        return value
    return json.dumps(value, ensure_ascii=False)


def observation_header(payload: Mapping[str, JsonValue]) -> str:
    """Build the model view without changing the persisted result or artifact bytes."""
    name = payload.get("tool_name")
    metadata = payload.get("metadata")
    meta = metadata if isinstance(metadata, Mapping) else {}
    facts: dict[str, JsonValue] = {}
    status = payload.get("status")
    error = payload.get("error_code")
    if isinstance(name, str) and isinstance(status, str) and status != "ok":
        facts["tool_status"] = status
    if isinstance(error, str) and error:
        facts["error_code"] = error[:160]
    if payload.get("truncated") is True or meta.get("truncated") is True:
        facts["truncated"] = True
    if meta.get("artifact_unavailable") is True:
        facts["artifact_unavailable"] = True

    if isinstance(name, str):
        for key in _FIELDS.get(name, ()):
            value = meta.get(key)
            if isinstance(value, (str, int)) and (not isinstance(value, str) or len(value) <= 4096):
                facts[key] = value
    # A complete, unpaged text read is already its own observation.
    if name == "read" and not facts.keys() - {"size_bytes"}:
        return ""
    if name == "web_fetch" and meta.get("truncated") is True and type(end := meta.get("end_line")) is int:
        facts["next_start_line"] = end + 1
    if name == "apply_patch" and status == "error":
        applied = meta.get("applied_files")
        if isinstance(applied, (list, tuple)):
            facts["already_applied_count"] = len(applied)
        if meta.get("move_incomplete") is True:
            facts["move_incomplete"] = True
    # Older elision markers already embed the process outcome for direct history readers.
    if payload.get("elided") and type(meta.get("exit_code")) is int:
        facts.pop("exit_code", None)
        facts.pop("timed_out", None)
    return " ".join(f"{key}={_scalar(value)}" for key, value in facts.items())


def render_tool_observation(payload: Mapping[str, JsonValue], body: str) -> str:
    header = observation_header(payload)
    message = payload.get("error_message")
    if isinstance(message, str) and message and not body.strip():
        body = message[:1024]
    return f"[{header}]\n{body}" if header else body
