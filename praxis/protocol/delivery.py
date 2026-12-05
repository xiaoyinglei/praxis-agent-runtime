"""Versioned local Git delivery declarations and evidence."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Mapping
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

from praxis.protocol.json import JsonValue

type FileImage = tuple[str, int]
_SHA256 = re.compile(r"[a-f0-9]{64}")

type DeliveryMode = Literal["100644", "100755", "120000"]
COMMIT_CHANGES_TOOL = "commit_changes"
PREVIEW_CHANGES_TOOL = "preview_changes"
VERIFY_CHANGES_TOOL = "verify_changes"
MAX_VERIFICATION_CHECK_NAME = 120
INSPECT_BUNDLE_TOOL = "inspect_workspace_bundle"
APPLY_BUNDLE_TOOL = "apply_workspace_bundle"


def file_image(value: object) -> FileImage | None:
    if not isinstance(value, Mapping):
        return None
    digest, mode = value.get("sha256"), value.get("mode")
    if isinstance(digest, str) and _SHA256.fullmatch(digest) and type(mode) is int and 0 <= mode <= 0o7777:
        return digest, mode
    return None


def file_changes(metadata: Mapping[str, JsonValue]) -> Iterator[tuple[str, FileImage | None, FileImage | None]]:
    facts = metadata.get("file_changes")
    if not isinstance(facts, tuple):
        return
    for fact in facts:
        if not isinstance(fact, Mapping) or not isinstance(path := fact.get("path"), str):
            continue
        before, after = fact.get("before"), fact.get("after")
        before_image, after_image = file_image(before), file_image(after)
        if (before is None or before_image is not None) and (after is None or after_image is not None):
            yield path, before_image, after_image


class DeliveryError(RuntimeError):
    """Local delivery evidence could not be read or persisted."""


class DeliveryUnavailableError(DeliveryError):
    """The workspace has no usable Git repository and HEAD."""


class DeliveryConflictError(DeliveryError):
    """The proposed operation or its approved preview is stale or unsafe."""


@dataclass(frozen=True, slots=True)
class DeliveryFileVersion:
    sha256: str
    mode: DeliveryMode


@dataclass(frozen=True, slots=True)
class DeliveryChange:
    path: str
    before: DeliveryFileVersion | None
    after: DeliveryFileVersion | None


@dataclass(frozen=True, slots=True)
class DeliveryCandidate:
    """File facts and ref ownership supplied by the trusted execution history."""

    source_turn_id: str
    changes: tuple[DeliveryChange, ...]
    branch_name: str
    message: str
    owned_tip: str | None = None


@dataclass(frozen=True, slots=True)
class DeliveryConflict:
    path: str
    reason: str


@dataclass(frozen=True, slots=True)
class DeliveryPreview:
    preview_id: str
    source_turn_id: str
    workspace: str
    repository_id: str
    base_sha: str
    index_digest: str
    target_ref: str
    expected_old_ref: str | None
    tree: str | None
    message: str
    changed_paths: tuple[str, ...]
    diff_excerpt: str
    diff_sha256: str | None
    conflicts: tuple[DeliveryConflict, ...]


@dataclass(frozen=True, slots=True)
class DeliveryCommitIntent:
    preview: DeliveryPreview
    commit_sha: str


@dataclass(frozen=True, slots=True)
class DeliveryCommitResult:
    intent: DeliveryCommitIntent
    status: Literal["committed", "conflict", "unknown"]
    observed_ref: str | None = None
    reason: str | None = None


class LocalDelivery(Protocol):
    def preview(self, candidate: DeliveryCandidate) -> DeliveryPreview: ...

    def materialize(self, preview: DeliveryPreview, *, scratch: Path | None = None) -> AbstractContextManager[Path]: ...

    def commit(
        self, workspace_fd: int, candidate: DeliveryCandidate, expected_preview_id: str, *,
        record_intent: Callable[[DeliveryCommitIntent], None],
    ) -> DeliveryCommitResult: ...

    def reconcile(self, intent: DeliveryCommitIntent) -> DeliveryCommitResult: ...
