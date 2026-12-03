"""Provider envelopes and locally declared channel authority."""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Literal, Protocol, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from praxis.protocol.policy import PermissionPolicy

_IDENTIFIER = re.compile(r"[A-Za-z0-9_-]{1,256}\Z")
_ENV = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,127}\Z")
_REPOSITORY = re.compile(r"[A-Za-z0-9_-]+/[A-Za-z0-9_.-]+\Z")
ProviderKind = Literal["github", "feishu"]
ChannelOperation = Literal["input", "steer", "status", "evidence", "notify", "push", "open_pr", "review_reply"]
IngressOperation = Literal["input", "steer", "status", "respond", "cancel", "evidence"]
CHANNEL_INPUT_KEY = "channel_input_id"
OutboxState = Literal["queued", "sending", "uncertain", "sent", "failed", "revoked"]
DeliveryStatus = Literal["sent", "unsent", "uncertain", "failed", "revoked"]
NotificationKind = Literal["permission_notice", "turn_status"]


@dataclass(frozen=True, slots=True)
class DeliveryOutcome:
    status: DeliveryStatus
    reason: str | None = None
    remote_id: str | None = None
    retry_after: float | None = None
    # Only the provider can establish that a definite non-delivery is safe to repeat.
    safe_retry: bool = False
    # An authorizer can persist "sending" and still deny before handing back the wire.
    definitely_unsent: bool = False


class OutboxProvider(Protocol):
    async def send(
        self, source: Source, destination: str, text: str, operation_id: str, *,
        authorize: Callable[[], Awaitable[None]],
    ) -> DeliveryOutcome: ...

    async def reconcile(
        self, source: Source, destination: str, text: str, operation_id: str, *,
        authorize: Callable[[], Awaitable[None]],
    ) -> DeliveryOutcome: ...


def notification_body(text: str, operation_id: str) -> str:
    """The exact native GitHub payload also used for reconciliation and self echoes."""
    return f"{text}\n\n<!-- praxis-delivery:{operation_id} -->"


class Source(BaseModel):
    """Local provider configuration. Secrets are references, never serialized values."""

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)
    source_id: str
    kind: ProviderKind
    repository: str | None = None
    chats: tuple[str, ...] = ()
    app_id: str | None = None
    bot_open_id: str | None = None
    webhook_secret_env: str | None = None
    outbound_token_env: str | None = None
    outbound_principal: str | None = None
    app_secret_env: str | None = None
    encrypt_key_env: str | None = None
    verification_token_env: str | None = None
    enabled: bool = True
    max_body_bytes: int = Field(default=1024 * 1024, ge=1, le=8 * 1024 * 1024)
    max_response_bytes: int = Field(default=1024 * 1024, ge=1, le=8 * 1024 * 1024)
    timeout_seconds: float = Field(default=10, gt=0, le=60, allow_inf_nan=False)
    max_clock_skew_seconds: int = Field(default=300, ge=1, le=3600)

    @field_validator("source_id", "app_id", "bot_open_id", "outbound_principal")
    @classmethod
    def identifiers(cls, value: str | None) -> str | None:
        if value is not None and not _IDENTIFIER.fullmatch(value):
            raise ValueError("invalid provider identifier")
        return value

    @field_validator(
        "webhook_secret_env", "outbound_token_env", "app_secret_env", "encrypt_key_env", "verification_token_env"
    )
    @classmethod
    def references(cls, value: str | None) -> str | None:
        if value is not None and not _ENV.fullmatch(value):
            raise ValueError("credentials require environment references")
        return value

    @model_validator(mode="after")
    def configuration(self) -> Self:
        if self.kind == "github":
            if (
                not self.repository
                or not _REPOSITORY.fullmatch(self.repository)
                or ".." in self.repository
                or not self.webhook_secret_env
            ):
                raise ValueError("GitHub repository and webhook reference required")
            if any((self.app_id, self.chats, self.app_secret_env, self.encrypt_key_env, self.verification_token_env)):
                raise ValueError("Feishu fields on GitHub source")
            if self.outbound_principal is not None and not self.outbound_principal.isdecimal():
                raise ValueError("GitHub outbound principal requires a numeric ID")
        else:
            if not self.app_id or not self.encrypt_key_env or not self.verification_token_env or not self.chats:
                raise ValueError("Feishu app, chats and authentication references required")
            if any(not _IDENTIFIER.fullmatch(chat) for chat in self.chats):
                raise ValueError("invalid Feishu chat identifier")
            if self.repository or self.webhook_secret_env or self.outbound_token_env:
                raise ValueError("GitHub fields on Feishu source")
        return self


class Envelope(BaseModel):
    """Authenticated content only; canonical runtime resolves all authority and binding."""

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)
    source_id: str
    event_id: str
    digest: str
    native_id: str = ""
    principal: str
    principal_kind: Literal["user", "bot"] = "user"
    conversation_id: str
    destination: str
    operation: IngressOperation = "input"
    text: str = ""
    request_id: str | None = None
    action: str | None = None
    attachments: tuple[str, ...] = ()
    evidence: dict[str, Any] = Field(default_factory=dict)


class ChannelGrant(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    principal: str = Field(pattern=r"^[A-Za-z0-9_-]{1,256}$")
    operations: frozenset[ChannelOperation] = Field(min_length=1)


class ChannelRoute(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    destination: str = Field(max_length=600)
    thread_id: str = Field(min_length=1, max_length=256)
    grants: tuple[ChannelGrant, ...] = Field(min_length=1, max_length=256)

    @model_validator(mode="after")
    def unique_principals(self) -> Self:
        if len({grant.principal for grant in self.grants}) != len(self.grants):
            raise ValueError("duplicate channel principal")
        return self

    def allows(self, principal: str, operation: str) -> bool:
        return any(grant.principal == principal and operation in grant.operations for grant in self.grants)


class ChannelRegistration(BaseModel):
    """One atomic revision governs a provider, audience, grants, and execution ceiling."""

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    source: Source
    routes: tuple[ChannelRoute, ...] = Field(min_length=1, max_length=128)
    ceiling: PermissionPolicy

    @model_validator(mode="after")
    def valid_routes(self) -> Self:
        seen: set[str] = set()
        for route in self.routes:
            if self.source.kind == "github":
                prefix = f"github:{self.source.repository}:"
                valid = route.destination.startswith(prefix) and bool(
                    re.fullmatch(r"[1-9][0-9]{0,18}", route.destination[len(prefix):])
                )
            else:
                parts = route.destination.split(":")
                valid = (len(parts) == 3 and parts[0] == "feishu" and parts[1] in self.source.chats
                         and bool(_IDENTIFIER.fullmatch(parts[2])))
            if not valid or route.destination in seen:
                raise ValueError("invalid or duplicate channel destination")
            seen.add(route.destination)
        return self

    def route(self, destination: str, principal: str, operation: str) -> ChannelRoute | None:
        return next(
            (route for route in self.routes if route.destination == destination and route.allows(principal, operation)),
            None,
        )


class ChannelForbiddenError(PermissionError):
    """Public ingress errors carry no thread or provider details."""

    def __init__(self) -> None:
        super().__init__("channel_authority_unavailable")


class ChannelConflictError(ValueError):
    def __init__(self) -> None:
        super().__init__("channel_delivery_conflict")


class ProviderError(ValueError):
    """Sanitized diagnostic; never includes request bodies or credentials."""

    def __init__(
        self, reason: str, *, uncertain: bool = False, retryable: bool = False, retry_after: float | None = None
    ) -> None:
        super().__init__(reason)
        self.reason, self.uncertain, self.retryable = reason, uncertain, retryable
        self.retry_after = retry_after
