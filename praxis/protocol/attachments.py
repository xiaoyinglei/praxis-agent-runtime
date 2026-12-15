"""Size-bounded user attachments carried as UTF-8 model input."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from pathlib import PurePath
from typing import cast

from praxis.protocol.json import JsonValue

ATTACHMENTS_KEY = "attachments"
CHAT_DRAFT_KIND = "chat_draft"
DRAFT_REVISION_KEY = "draft_revision"
MAX_ATTACHMENTS = 4
MAX_ATTACHMENT_BYTES = 64 * 1024
MAX_ATTACHMENT_TOTAL_BYTES = 128 * 1024

_MEDIA_BY_SUFFIX = {
    ".txt": "text/plain",
    ".md": "text/markdown",
    ".csv": "text/csv",
    ".tsv": "text/tab-separated-values",
    ".json": "application/json",
    # Desktop imports carry extracted text under the original filename.
    ".xlsx": "text/tab-separated-values",
    ".xlsm": "text/tab-separated-values",
    ".docx": "text/plain",
    ".pdf": "text/plain",
    **dict.fromkeys((".png", ".jpg", ".jpeg", ".heic", ".heif", ".webp", ".tiff", ".tif"), "text/plain"),
}
_DIGEST = re.compile(r"[0-9a-f]{64}")
_FIELDS = frozenset({"digest", "name", "media_type", "size"})


def _media_type(name: str) -> str:
    if not isinstance(name, str) or not name or name in {".", ".."} or name != name.strip():
        raise ValueError("attachment requires a filename")
    try:
        encoded = name.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError("attachment requires a valid UTF-8 filename") from exc
    if len(encoded) > 240 or "/" in name or "\\" in name or any(byte < 32 or byte == 127 for byte in encoded):
        raise ValueError("attachment filename must be a basename of at most 240 UTF-8 bytes")
    media = _MEDIA_BY_SUFFIX.get(PurePath(name).suffix.lower())
    if media is None:
        formats = ", ".join(_MEDIA_BY_SUFFIX)
        raise ValueError(f"unsupported attachment type for {name!r}. Supported filenames: {formats}")
    return media


@dataclass(frozen=True, slots=True)
class AttachmentRef:
    digest: str
    name: str
    media_type: str
    size: int

    def __post_init__(self) -> None:
        if not isinstance(self.digest, str) or _DIGEST.fullmatch(self.digest) is None:
            raise ValueError("invalid attachment SHA-256 digest")
        if self.media_type != _media_type(self.name):
            raise ValueError("attachment media type does not match its filename")
        if type(self.size) is not int or not 0 <= self.size <= MAX_ATTACHMENT_BYTES:
            raise ValueError("each attachment must be at most 64 KiB")

    def payload(self) -> dict[str, JsonValue]:
        return {"digest": self.digest, "name": self.name, "media_type": self.media_type, "size": self.size}


@dataclass(frozen=True, slots=True)
class ChatDraft:
    text: str
    attachments: tuple[AttachmentRef, ...]
    revision: int
    turn_id: str | None = None
    turn_status: str | None = None
    skill: str | None = None
    share_browser: bool = False

    @property
    def editable(self) -> bool:
        return self.turn_status in (None, "failed", "cancelled")


def draft_job_key(thread_id: str, revision: int) -> str:
    return f"host:draft:{thread_id}:{revision}"


def _decode(data: bytes) -> str:
    try:
        decoded = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("attachment must contain valid UTF-8 text") from exc
    if any((ord(char) < 32 and char not in "\t\n\r") or ord(char) == 127 for char in decoded):
        raise ValueError("attachment must contain valid UTF-8 text without binary control characters")
    return decoded


def attachment_ref(name: str, data: bytes) -> AttachmentRef:
    """Validate selected text bytes before recording their immutable reference."""
    if not isinstance(data, bytes):
        raise ValueError("attachment data must be bytes")
    if len(data) > MAX_ATTACHMENT_BYTES:
        raise ValueError("each attachment must be at most 64 KiB")
    media_type = _media_type(name)
    _decode(data)
    return AttachmentRef(sha256(data).hexdigest(), name, media_type, len(data))


def validate_attachments(attachments: Sequence[AttachmentRef]) -> tuple[AttachmentRef, ...]:
    if len(attachments) > MAX_ATTACHMENTS:
        raise ValueError("at most 4 attachments are supported per submission")
    refs = tuple(attachments)
    if any(not isinstance(ref, AttachmentRef) for ref in refs):
        raise ValueError("expected attachment references")
    if sum(ref.size for ref in refs) > MAX_ATTACHMENT_TOTAL_BYTES:
        raise ValueError("attachments must total at most 128 KiB per submission")
    return refs


def read_attachments(raw: object) -> tuple[AttachmentRef, ...]:
    """Decode a persisted list without silently accepting a partial submission."""
    if not isinstance(raw, (tuple, list)):
        raise ValueError("expected a list of attachment references")
    if len(raw) > MAX_ATTACHMENTS:
        raise ValueError("at most 4 attachments are supported per submission")
    refs: list[AttachmentRef] = []
    for value in raw:
        if not isinstance(value, Mapping) or value.keys() != _FIELDS:
            raise ValueError("invalid attachment reference")
        refs.append(AttachmentRef(
            cast(str, value["digest"]), cast(str, value["name"]), cast(str, value["media_type"]),
            cast(int, value["size"]),
        ))
    return validate_attachments(refs)


def attachment_text(ref: AttachmentRef, data: bytes) -> str:
    """Render verified bytes in the user message with their content-addressed identity."""
    if len(data) != ref.size or sha256(data).hexdigest() != ref.digest:
        raise ValueError(f"attachment bytes do not match the recorded size and digest for {ref.name!r}")
    name = json.dumps(ref.name, ensure_ascii=False)
    return f"Attachment {name} ({ref.media_type}, sha256 {ref.digest})\n{_decode(data)}"
