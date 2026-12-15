"""Attachment format, size bounds, and offline artifact retention."""

from __future__ import annotations

import os
from hashlib import sha256
from pathlib import Path

import pytest

from praxis.protocol.attachments import attachment_ref, attachment_text, read_attachments, validate_attachments
from praxis.protocol.items import Item, ItemKind
from praxis.protocol.json import JsonValue, freeze_json
from praxis.store.artifacts import ArtifactStore


def test_offline_gc_preserves_user_and_draft_attachments(tmp_path: Path) -> None:
    storage = ArtifactStore(tmp_path)
    submitted = storage.put(b"committed")
    unsent = storage.put(b"draft")
    unused = storage.put(b"abandoned")
    for digest in (submitted, unsent, unused):
        os.utime(tmp_path / digest[:2] / digest, (1.0, 1.0))

    def refs(digest: str, size: int) -> dict[str, JsonValue]:
        return {"attachments": (
            {"digest": digest, "name": "notes.txt", "media_type": "text/plain", "size": size},
            "invalid sibling reference",
            {"digest": "../outside"},
        )}

    items = [
        Item("input1", "thread-1", "turn-1", 1, ItemKind.USER_MESSAGE, refs(submitted, 9), 1.0),
        Item("draft1", "thread-2", None, 1, "chat_draft", refs(unsent, 5), 1.0),
    ]

    retained = ArtifactStore.referenced_by(items)
    assert retained == {submitted, unsent}
    assert storage.gc(retained, now=10_000) == 1
    assert storage.get(submitted) == b"committed"
    assert storage.get(unsent) == b"draft"
    assert storage.get(unused) is None


def test_bounded_artifact_reads_refuse_oversize_and_symlinks(tmp_path: Path) -> None:
    storage = ArtifactStore(tmp_path / "artifacts")
    data = b"example artifact"
    digest = storage.put(data)
    assert storage.get(digest, max_bytes=len(data)) == data
    assert storage.get(digest, max_bytes=len(data) - 1) is None
    assert storage.get(digest) == data

    target = tmp_path / "target"
    target.write_bytes(data)
    path = tmp_path / "artifacts" / digest[:2] / digest
    path.unlink()
    path.symlink_to(target)
    assert storage.get(digest, max_bytes=len(data)) is None


def test_attachment_round_trip_preserves_exact_data_identity() -> None:
    data = "列,值\n一,二\n".encode()
    reference = attachment_ref("表格.CSV", data)
    assert reference.digest == sha256(data).hexdigest()
    assert reference.name == "表格.CSV"
    assert reference.media_type == "text/csv"
    assert reference.size == len(data)
    persisted = freeze_json((reference.payload(),), path="$.attachments")
    assert read_attachments(persisted) == (reference,)
    rendered = attachment_text(reference, data)
    assert reference.name in rendered and reference.digest in rendered
    assert rendered.endswith(data.decode())


@pytest.mark.parametrize(("name", "data", "message"), [
    ("scan.pdf", b"%PDF-1.7\n%\xff", "valid UTF-8"),
    ("sheet.xlsx", b"PK\x03\x04", "binary control"),
    ("image.png", b"\x89PNG", "valid UTF-8"),
    ("plain.txt", b"\xff", "valid UTF-8"),
    ("binary.txt", b"main\x00tail", "valid UTF-8"),
    ("../outside.txt", b"x", "filename"),
    ("drive\\fake.txt", b"x", "filename"),
    ("newline\n.txt", b"x", "filename"),
    ("unsupported.log", b"x", "unsupported attachment type.*Supported filenames"),
])
def test_attachment_rejects_unsupported_inputs(name: str, data: bytes, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        attachment_ref(name, data)


@pytest.mark.parametrize(("name", "media"), [
    ("scan.pdf", "text/plain"), ("draft.docx", "text/plain"), ("photo.PNG", "text/plain"),
    ("book.xlsx", "text/tab-separated-values"), ("book.xlsm", "text/tab-separated-values"),
])
def test_extracted_text_preserves_original_filename(name: str, media: str) -> None:
    data = "列\t值\n一\t二".encode()
    reference = attachment_ref(name, data)
    assert (reference.name, reference.media_type) == (name, media)
    assert read_attachments([reference.payload()]) == (reference,)
    assert attachment_text(reference, data).endswith(data.decode())


def test_attachment_limits_and_untrusted_receipts() -> None:
    limit = 64 * 1024
    with pytest.raises(ValueError, match="64 KiB"):
        attachment_ref("large.txt", b"1" * (limit + 1))
    boundary = attachment_ref("largest.txt", b"1" * limit)
    assert validate_attachments([boundary, boundary]) == (boundary, boundary)
    with pytest.raises(ValueError, match="128 KiB"):
        validate_attachments([boundary, boundary, boundary])
    small = attachment_ref("small.txt", b"abc")
    with pytest.raises(ValueError, match="4 attachments"):
        validate_attachments([small] * 5)
    with pytest.raises(ValueError, match="digest"):
        attachment_text(small, b"new")
    for payload in (
        {**small.payload(), "size": True},
        {**small.payload(), "digest": "g" * 64},
        {**small.payload(), "media_type": "image/png"},
        {**small.payload(), "private_path": "./small.txt"},
    ):
        with pytest.raises(ValueError):
            read_attachments([payload])
