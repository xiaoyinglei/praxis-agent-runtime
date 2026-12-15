"""Durable host request identity and the bounded admission payloads."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, PositiveInt, RootModel

type HostJobState = Literal["queued", "accepted", "finished", "rejected"]
type HostOperation = Literal["start", "resume"]


@dataclass(frozen=True, slots=True)
class HostJob:
    job_id: int
    request_key: str
    operation: HostOperation
    thread_id: str
    workspace: str
    turn_id: str | None
    state: HostJobState
    rejection: str | None


class HostJobConflictError(ValueError):
    """This request key already denotes a different input."""


class HostJobInvalidError(ValueError):
    """This request does not name eligible host work."""


class DraftStart(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    draft_revision: PositiveInt


class StartInput(RootModel[str | DraftStart]):
    model_config = ConfigDict(strict=True)


class ResumeInput(BaseModel):
    """User resume facts. Grants and runtime configuration live outside this payload."""

    model_config = ConfigDict(strict=True, extra="forbid")

    status_seq: PositiveInt
    confirm: bool = False
    approval_request_seq: PositiveInt | None = None
    reconcile: dict[str, Literal["ok", "failed"]]
    resolutions: dict[str, str] = Field(default_factory=dict)
    extend: dict[str, int]
