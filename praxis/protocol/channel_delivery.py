"""Exact targets for local publication approval and read-only CI observation."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Literal, Protocol, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from praxis.protocol.channels import DeliveryOutcome, Source

SHA_PATTERN = r"^[0-9a-f]{40}$"
PublicationKind = Literal["push", "open_pr", "review_reply"]
PREVIEW_PUBLICATION_TOOL = "preview_publication"
OPEN_PULL_REQUEST_TOOL = "open_pull_request"
PUSH_DELIVERY_TOOL = "push_delivery"
REPLY_TO_REVIEW_TOOL = "reply_to_review"
CheckState = Literal["pending", "pass", "fail", "cancel", "skipping"]


class ChannelAudience(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    source_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,256}$")
    destination: str = Field(min_length=1, max_length=600)
    principal: str = Field(pattern=r"^[A-Za-z0-9_-]{1,256}$")


class ReviewRequest(ChannelAudience):
    receipt_id: str = Field(pattern=r"^[a-f0-9]{64}$")
    head_sha: str = Field(pattern=SHA_PATTERN)


class ReviewAnchor(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    receipt_id: str = Field(pattern=r"^[a-f0-9]{64}$")
    repository: str
    pull_request: int = Field(strict=True, ge=1)
    comment_id: int = Field(strict=True, ge=1)
    path: str = Field(min_length=1, max_length=4096)
    original_sha: str = Field(pattern=SHA_PATTERN)
    original_line: int = Field(strict=True, ge=1)
    base_sha: str = Field(pattern=SHA_PATTERN)
    head_sha: str = Field(pattern=SHA_PATTERN)
    line: int = Field(strict=True, ge=1)


class ReviewObservation(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    receipt_id: str
    repository: str
    pull_request: int
    comment_id: int
    body: str | None
    path: str | None
    original_sha: str | None
    original_line: int | None
    observed_head_sha: str | None
    status: Literal["anchored", "stale", "ambiguous"]
    anchor: ReviewAnchor | None = None


class ReviewPositionResolver(Protocol):
    def __call__(
        self, workspace: Path, *, base_sha: str, head_sha: str, path: str, old_sha: str, line: int,
    ) -> int | None: ...


class GitTarget(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    repository: str = Field(pattern=r"^[A-Za-z0-9_-]+/[A-Za-z0-9_.-]+$")
    remote: str
    branch: str = Field(min_length=1, max_length=256)
    head_sha: str = Field(pattern=SHA_PATTERN)


class PublicationRequest(ChannelAudience):
    kind: PublicationKind
    base: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_][A-Za-z0-9._/-]{0,255}$")
    title: str | None = Field(default=None, min_length=1, max_length=256)
    body: str | None = Field(default=None, min_length=1, max_length=24_000)
    comment_id: int | None = Field(default=None, strict=True, ge=1, lt=10**19)
    review_receipt_id: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    ttl_seconds: int = Field(default=300, strict=True, ge=1, le=900)

    @model_validator(mode="after")
    def exact_scope(self) -> Self:
        values = (self.base, self.title, self.body, self.comment_id)
        if self.kind == "push":
            valid = all(value is None for value in values)
        elif self.kind == "open_pr":
            valid = (
                self.base is not None and self.comment_id is None
                and bool(self.title and self.title.strip() and self.body and self.body.strip())
            )
        else:
            valid = self.base is None and self.title is None and bool(self.body and self.body.strip())
            valid = valid and self.comment_id is not None
        if not valid or self.review_receipt_id is not None and self.kind != "review_reply":
            raise ValueError("invalid publication scope")
        for value in values:
            if isinstance(value, str):
                value.encode("utf-8")
        return self


class PublicationIntent(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    operation_id: str = Field(pattern=r"^[a-f0-9]{64}$")
    workspace: str
    thread_id: str
    source_revision: int
    actor: str
    policy_revision: str
    expires_at: float
    request: PublicationRequest
    target: GitTarget
    target_version: Literal[1, 2] = 1
    repository_id: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    preview_id: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    review_anchor: ReviewAnchor | None = None

    @model_validator(mode="after")
    def exact_review(self) -> Self:
        managed = self.target_version == 2
        if managed != (self.repository_id is not None) or managed != (self.preview_id is not None):
            raise ValueError("invalid publication preview or repository identity")
        anchor = self.review_anchor
        required = managed and self.request.kind == "review_reply"
        if required != (anchor is not None):
            raise ValueError("invalid publication review anchor")
        if anchor is not None and (
            anchor.receipt_id != self.request.review_receipt_id or anchor.comment_id != self.request.comment_id
            or anchor.pull_request != self.pull_request
            or anchor.repository.casefold() != self.target.repository.casefold()
            or anchor.head_sha != self.target.head_sha
        ):
            raise ValueError("publication review anchor differs from its target")
        return self

    @property
    def pull_request(self) -> int:
        return int(self.request.destination.rsplit(":", 1)[-1])


class CIRequest(ChannelAudience):
    head_sha: str = Field(pattern=SHA_PATTERN)
    checks: tuple[str, ...] = Field(min_length=1, max_length=32)
    max_polls: int = Field(default=5, strict=True, ge=1, le=20)
    ttl_seconds: int = Field(default=300, strict=True, ge=1, le=900)

    @model_validator(mode="after")
    def check_identity(self) -> Self:
        if len(set(self.checks)) != len(self.checks) or any(
            not name.partition(":")[0].isascii()
            or not name.partition(":")[0].isdecimal()
            or not name.partition(":")[2].strip()
            or len(name) > 256
            or any(ord(char) < 32 or ord(char) == 127 for char in name)
            for name in self.checks
        ):
            raise ValueError("checks require distinct GitHub app IDs and check names")
        return self


class CICheck(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    identity: str
    run_id: int = Field(strict=True, ge=1)
    state: CheckState
    reset: bool = False


class CISnapshot(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    head_sha: str = Field(pattern=SHA_PATTERN)
    checks: tuple[CICheck, ...] = ()


def check_state(status: object, conclusion: object) -> CheckState:
    if status != "completed":
        return "pending"
    if conclusion == "success":
        return "pass"
    if conclusion in ("failure", "timed_out", "action_required", "startup_failure", "stale"):
        return "fail"
    return "cancel" if conclusion == "cancelled" else "skipping"


class CIProvider(Protocol):
    async def poll_ci(
        self, source: Source, destination: str, head_sha: str, *,
        authorize: Callable[[], Awaitable[None]],
    ) -> CISnapshot: ...


class PublicationProvider(Protocol):
    async def publish(
        self, source: Source, intent: PublicationIntent, *,
        authorize: Callable[[bool], Awaitable[None]],
    ) -> DeliveryOutcome: ...

    async def reconcile_publication(
        self, source: Source, intent: PublicationIntent, *,
        authorize: Callable[[bool], Awaitable[None]],
    ) -> DeliveryOutcome: ...
