"""Trusted, versioned completion requirements frozen into a Turn binding."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from praxis.protocol.channel_delivery import ChannelAudience, CIRequest
from praxis.protocol.delivery import MAX_VERIFICATION_CHECK_NAME
from praxis.protocol.json import JsonValue, canonical_json

COMPLETION_POLICY_KEY = "completion_policy"
COMPLETION_RETRY_REASONS = frozenset({"completion_waiting", "completion_blocked"})
_CI_DESTINATION = r"^github:[A-Za-z0-9_-]+/[A-Za-z0-9_.-]+:[1-9][0-9]{0,18}$"


class CompletionPublication(ChannelAudience):
    model_config = ConfigDict(strict=True)

    destination: str = Field(pattern=_CI_DESTINATION, max_length=600)
    kind: Literal["push", "open_pr"]


class CompletionCI(ChannelAudience):
    model_config = ConfigDict(strict=True)

    destination: str = Field(pattern=_CI_DESTINATION, max_length=600)
    checks: tuple[str, ...] = Field(min_length=1, max_length=32)

    @model_validator(mode="after")
    def valid_checks(self) -> Self:
        self.request("0" * 40)
        return self

    def request(self, head_sha: str) -> CIRequest:
        return CIRequest(
            source_id=self.source_id, destination=self.destination, principal=self.principal,
            checks=self.checks, head_sha=head_sha,
        )


class CompletionPolicy(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True, hide_input_in_errors=True)

    version: Literal[1] = 1
    local_checks: tuple[str, ...] = Field(default=(), max_length=32)
    integrate_write_children: bool = False
    commit_branch: str | None = Field(default=None, pattern=r"^praxis/.+$", max_length=240)
    publication: CompletionPublication | None = None
    ci: CompletionCI | None = None

    @field_validator("version", mode="before")
    @classmethod
    def integer_version(cls, value: object) -> object:
        if type(value) is not int:
            raise ValueError("completion policy version must be an integer")
        return value

    @field_validator("local_checks")
    @classmethod
    def valid_local_checks(cls, checks: tuple[str, ...]) -> tuple[str, ...]:
        if len(set(checks)) != len(checks) or any(
            not 0 < len(check) <= MAX_VERIFICATION_CHECK_NAME or check.strip() != check
            or any(ord(char) < 32 or ord(char) == 127 for char in check)
            for check in checks
        ):
            raise ValueError("local checks require distinct, nonempty configuration names")
        return checks

    @field_validator("commit_branch")
    @classmethod
    def valid_branch(cls, branch: str | None) -> str | None:
        if branch is not None and (
            any(not part or part.startswith(".") or part.endswith(".lock") for part in branch.split("/"))
            or branch.endswith(".") or ".." in branch or "@{" in branch
            or any(ord(char) <= 32 or ord(char) == 127 or char in "~^:?*[\\" for char in branch)
        ):
            raise ValueError("invalid managed Git branch")
        return branch

    @model_validator(mode="after")
    def require_commit_for_remote_evidence(self) -> Self:
        if self.commit_branch is None and (self.publication is not None or self.ci is not None):
            raise ValueError("publication and CI completion requirements need a managed commit branch")
        return self


def completion_from_binding(binding: Mapping[str, JsonValue]) -> CompletionPolicy | None:
    if COMPLETION_POLICY_KEY not in binding:
        return None
    return CompletionPolicy.model_validate_json(canonical_json(binding[COMPLETION_POLICY_KEY]))
