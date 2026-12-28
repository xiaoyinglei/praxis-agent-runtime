"""Project durable tool receipts for inference, including replay and compaction.

The journal is an audit boundary. Never serialize arbitrary receipt metadata,
process identifiers, preimages, worker stderr or extension-specific fields.
Like Codex's command response header, the observation precedes the raw output.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping

from praxis.protocol.json import JsonValue


def artifact_notice(digest: str, size: int) -> str:
    """Stable storage pointer. Availability of the reader is a request-time fact."""
    return f"\n[full output stored: artifact://{digest} ({size} bytes)]"


def artifact_guidance(metadata: Mapping[str, JsonValue], body: str, available: bool) -> str:
    digest, size = metadata.get("artifact_digest"), metadata.get("artifact_bytes")
    if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest) or type(size) is not int or size < 0:
        return body
    notice = artifact_notice(digest, size)
    body = body.removesuffix(notice)
    hint = "Use read_artifact with this digest." if available else "Full output unavailable in this request."
    return f"{body}{notice}\n[{hint}]"


def observation_header(payload: Mapping[str, JsonValue]) -> str:
    """Compact public scalar fields only, independent of the tool registry."""
    fields = []
    error = payload.get("error")
    if isinstance(error, Mapping):
        fields.append(f"error={error.get('code')}")
    output = payload.get("output")
    if isinstance(output, Mapping):
        for key, value in output.items():
            if len(fields) >= 12:
                break
            if key.isidentifier() and len(key) <= 40 and isinstance(value, (bool, int, float)):
                fields.append(f"{key}={json.dumps(value)}")
    return " ".join(fields)


def render_tool_observation(
    payload: Mapping[str, JsonValue],
    body: str,
    *,
    can_read_artifacts: bool = True,
) -> str:
    error = payload.get("error")
    if isinstance(error, Mapping):
        message = str(error.get("message", ""))
        body = f"[{error.get('code')}] {message}" + (f"\n{body}" if "output" in payload else "")
    if isinstance(evidence := payload.get("evidence"), Mapping):
        body = artifact_guidance(evidence, body, can_read_artifacts)
    return body
