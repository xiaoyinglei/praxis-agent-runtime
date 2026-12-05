"""Authenticate raw GitHub and Feishu webhook envelopes before runtime admission."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import math
import os
import re
import time
from collections.abc import Awaitable, Callable, Mapping
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any
from urllib.parse import quote, urlencode
from uuid import NAMESPACE_URL, uuid5

import httpx
from cryptography.hazmat.primitives import padding
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from pydantic import ValidationError

from praxis.adapters.channels.git_publication import GitPublication
from praxis.protocol.channel_delivery import SHA_PATTERN, CICheck, CISnapshot, PublicationIntent, check_state
from praxis.protocol.channels import (
    ChannelForbiddenError,
    DeliveryOutcome,
    Envelope,
    IngressOperation,
    ProviderError,
    Source,
    notification_body,
)

_IDENTIFIER = re.compile(r"[A-Za-z0-9_-]{1,256}\Z")


def _secret(reference: str | None) -> str:
    value = os.environ.get(reference or "")
    if not value:
        raise ProviderError("credential_unconfigured")
    return value


def _object(value: object) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ProviderError("invalid")
    return value


def _pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ProviderError("invalid")
        result[key] = value
    return result


def _load(raw: bytes) -> Any:
    try:
        return json.loads(raw, object_pairs_hook=_pairs, parse_constant=lambda _: (_ for _ in ()).throw(ValueError()))
    except (ValueError, UnicodeError, RecursionError):
        raise ProviderError("invalid") from None


def _text(value: object, *, empty: bool = False) -> str:
    if not isinstance(value, str) or (not value and not empty) or len(value) > 100000 or "\x00" in value:
        raise ProviderError("invalid")
    value.encode()  # Reject malformed escaped surrogates before persistence.
    return value


def _identifier(value: object) -> str:
    value = _text(value)
    if not _IDENTIFIER.fullmatch(value):
        raise ProviderError("invalid")
    return value


def _number(value: object) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ProviderError("invalid")
    return value


def _digest(payload: Mapping[str, Any], kind: str) -> str:
    return hashlib.sha256(
        json.dumps(
            {"event": kind, "payload": payload},
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
    ).hexdigest()


def parse_command(text: str) -> tuple[IngressOperation, str, str | None, str | None]:
    """Only exact, unquoted command bodies grant a *requested* operation, never authority.

    `/respond REQUEST ACTION` may have continuation text. Ordinary text, code,
    quoted commands and malformed command bodies remain plain coding input.
    """
    if text in {"/status", "/cancel"}:
        return ("status" if text == "/status" else "cancel"), "", None, None
    match = re.fullmatch(r"/respond ([A-Za-z0-9_-]{1,256}) ([A-Za-z0-9_-]{1,64})(?:\n([\s\S]*))?", text)
    if match:
        return "respond", match[3] or "", match[1], match[2]
    steer = re.fullmatch(r"/steer ([A-Za-z0-9_-]{1,256}) ([\s\S]+)", text)
    if steer:
        return "steer", steer[2], steer[1], None
    if text.startswith("/input "):
        return "input", text[7:], None, None
    return "input", text, None, None


def _github(source: Source, headers: Mapping[str, str], raw: bytes) -> Envelope | None:
    expected = "sha256=" + hmac.new(_secret(source.webhook_secret_env).encode(), raw, "sha256").hexdigest()
    if not hmac.compare_digest(expected.encode(), headers.get("x-hub-signature-256", "").encode()):
        raise ProviderError("unauthenticated")
    event_id = _identifier(headers.get("x-github-delivery"))
    payload = _object(_load(raw))
    repository = _text(_object(payload.get("repository")).get("full_name"))
    if repository.casefold() != (source.repository or "").casefold():
        raise ProviderError("forbidden")
    sender = _object(payload.get("sender"))
    if sender.get("type") not in {"User", "Bot"}:
        return None
    principal = str(_number(sender.get("id")))
    event, action = headers.get("x-github-event", ""), payload.get("action")
    digest: str | None = None
    evidence: dict[str, Any] = {"provider": "github", "repository": source.repository, "event": event, "action": action}
    content: dict[str, Any]
    evidence_only = sender["type"] == "Bot"
    if event == "issue_comment" and action == "created":
        issue, content = _object(payload.get("issue")), _object(payload.get("comment"))
        number = _number(issue.get("number"))
        text = _text(content.get("body"), empty=True)
        if _object(content.get("user")).get("id") != sender["id"]:
            raise ProviderError("forbidden")
        native_id = f"{event}:{_number(content.get('id'))}:{action}"
    elif event in {"issues", "pull_request"} and action == "opened":
        content = _object(payload.get("issue" if event == "issues" else "pull_request"))
        number = _number(content.get("number"))
        text = _text(content.get("title", ""), empty=True) + "\n" + _text(content.get("body") or "", empty=True)
        native_id = f"{event}:{_number(content.get('id'))}:{action}"
    elif event in {"pull_request_review", "pull_request_review_comment"} and action in {
        "submitted",
        "created",
        "dismissed",
    }:
        pull = _object(payload.get("pull_request"))
        number = _number(pull.get("number"))
        content = _object(payload.get("review" if event == "pull_request_review" else "comment"))
        text = _text(content.get("body") or "", empty=True)
        evidence_only = True
        native_id = f"{event}:{_number(content.get('id'))}:{action}"
        evidence.update(
            head_sha=_object(pull.get("head")).get("sha"),
            base_sha=_object(pull.get("base", {})).get("sha"),
            review_id=str(content["id"]),
            reviewer_id=str(_object(content.get("user", {})).get("id", principal)),
            submitted_at=content.get("submitted_at"),
            commit_id=content.get("commit_id"),
            in_reply_to_id=content.get("in_reply_to_id"),
            path=content.get("path"),
            line=content.get("line"),
            side=content.get("side"),
            original_line=content.get("original_line"),
            original_commit_id=content.get("original_commit_id"),
            body=text,
            state=content.get("state"),
        )
    elif event in {"check_run", "check_suite", "workflow_run"}:
        content = _object(payload.get(event))
        pulls = content.get("pull_requests")
        if not isinstance(pulls, list) or len(pulls) != 1:
            return None
        number = _number(_object(pulls[0]).get("number"))
        native_id = f"{event}:{_number(content.get('id'))}:{_text(action)}"
        evidence_only, text = True, ""
        evidence.update(
            head_sha=_text(content.get("head_sha")),
            check_id=str(content["id"]),
            check_identity=f"{content.get('app', {}).get('id')}:{content.get('name')}",
            name=content.get("name"),
            status=content.get("status"),
            conclusion=content.get("conclusion"),
        )
    elif event == "pull_request" and action in {"synchronize", "closed", "reopened"}:
        content = _object(payload.get("pull_request"))
        number = _number(content.get("number"))
        native_id = f"{event}:{_number(content.get('id'))}:{action}:{_text(_object(content.get('head')).get('sha'))}"
        if action == "synchronize":
            digest = _digest(payload, event)
            native_id += f":{digest}"
        evidence_only, text = True, ""
        evidence.update(
            head_sha=content["head"]["sha"], base_sha=_object(content.get("base", {})).get("sha"),
            before_sha=payload.get("before"), merged=content.get("merged"),
        )
    else:
        return None
    evidence["pull_request"] = number
    destination = f"github:{source.repository}:{number}"
    operation, text, request_id, requested_action = (
        ("evidence", text, None, None) if evidence_only else parse_command(text)
    )
    return Envelope(
        source_id=source.source_id,
        event_id=event_id,
        digest=digest or _digest(payload, event),
        native_id=native_id,
        principal=principal,
        principal_kind="bot" if sender["type"] == "Bot" else "user",
        conversation_id=destination,
        destination=destination,
        operation="evidence" if evidence_only else operation,
        text=text,
        request_id=None if evidence_only else request_id,
        action=None if evidence_only else requested_action,
        evidence=evidence if evidence_only else {},
    )


def _decrypt(source: Source, payload: dict[str, Any]) -> dict[str, Any]:
    if "encrypt" not in payload:
        return payload
    try:
        encoded = base64.b64decode(_text(payload["encrypt"]), validate=True)
        if len(encoded) < 32 or len(encoded) % 16:
            raise ValueError
        cipher = Cipher(
            algorithms.AES(hashlib.sha256(_secret(source.encrypt_key_env).encode()).digest()), modes.CBC(encoded[:16])
        ).decryptor()
        padded = cipher.update(encoded[16:]) + cipher.finalize()
        unpadder = padding.PKCS7(128).unpadder()
        return _object(_load(unpadder.update(padded) + unpadder.finalize()))
    except (ValueError, ProviderError):
        raise ProviderError("unauthenticated") from None


def _feishu(source: Source, headers: Mapping[str, str], raw: bytes, now: float) -> Envelope | dict[str, str] | None:
    timestamp, nonce = headers.get("x-lark-request-timestamp", ""), headers.get("x-lark-request-nonce", "")
    # Setup challenges are side-effect free. The provider may send them unsigned;
    # permit ONLY token-authenticated url_verification, never event execution.
    signed = bool(headers.get("x-lark-signature"))
    if signed:
        try:
            if not nonce or len(nonce) > 256 or abs(now - int(timestamp)) > source.max_clock_skew_seconds:
                raise ValueError
        except ValueError:
            raise ProviderError("unauthenticated") from None
        expected = hashlib.sha256(
            timestamp.encode() + nonce.encode() + _secret(source.encrypt_key_env).encode() + raw
        ).hexdigest()
        if not hmac.compare_digest(expected.encode(), headers["x-lark-signature"].encode()):
            raise ProviderError("unauthenticated")
    payload = _decrypt(source, _object(_load(raw)))
    header = _object(payload.get("header", {}))
    challenge = payload.get("type") == "url_verification"
    token = payload.get("token") if challenge else header.get("token")
    expected_token = _secret(source.verification_token_env).encode()
    if not isinstance(token, str) or not hmac.compare_digest(expected_token, token.encode()):
        raise ProviderError("unauthenticated")
    if challenge:
        return {"challenge": _text(payload.get("challenge"))}
    if not signed or header.get("app_id") != source.app_id:
        raise ProviderError("unauthenticated")
    if header.get("event_type") != "im.message.receive_v1":
        return None
    event = _object(payload.get("event"))
    sender, message = _object(event.get("sender")), _object(event.get("message"))
    if sender.get("sender_type") != "user":
        return None
    principal = _identifier(_object(sender.get("sender_id")).get("open_id"))
    if principal == source.bot_open_id:
        return None
    chat, message_id = _identifier(message.get("chat_id")), _identifier(message.get("message_id"))
    if chat not in source.chats:
        raise ProviderError("forbidden")
    content = _object(_load(_text(message.get("content")).encode()))
    attachments: tuple[str, ...] = ()
    if message.get("message_type") == "text":
        text = _text(content.get("text"), empty=True)
    elif message.get("message_type") in {"file", "image"}:
        kind = message["message_type"]
        attachments = (f"feishu:{kind}:{_identifier(content.get(kind + '_key'))}",)
        text = ""
    else:
        return None
    root = _identifier(message["root_id"]) if message.get("root_id") else message_id
    destination = f"feishu:{chat}:{root}"
    operation, text, request_id, action = parse_command(text)
    return Envelope(
        source_id=source.source_id,
        event_id=_identifier(header.get("event_id")),
        digest=_digest({"app_id": source.app_id, "event": event}, "im.message.receive_v1"),
        native_id=message_id,
        principal=principal,
        conversation_id=destination,
        destination=destination,
        operation=operation,
        text=text,
        request_id=request_id,
        action=action,
        attachments=attachments,
    )


def parse_event(
    source: Source, headers: Mapping[str, str], raw: bytes, *, now: float | None = None
) -> Envelope | dict[str, str] | None:
    """Bounded authentication/parsing; host must apply persistent replay and authorization checks."""
    if not source.enabled:
        raise ProviderError("source_disabled")
    if len(raw) > source.max_body_bytes:
        raise ProviderError("body_too_large")
    timestamp = time.time() if now is None else now
    if not math.isfinite(timestamp):
        raise ProviderError("invalid")
    normalized = {key.lower(): value for key, value in headers.items()}
    try:
        if source.kind == "github":
            return _github(source, normalized, raw)
        return _feishu(source, normalized, raw, timestamp)
    except (AttributeError, KeyError, TypeError, UnicodeError, ValueError, RecursionError) as exc:
        if isinstance(exc, ProviderError):
            raise
        raise ProviderError("invalid") from None


def _retry_after(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        seconds = float(value)
    except ValueError:
        try:
            seconds = (parsedate_to_datetime(value) - datetime.now(UTC)).total_seconds()
        except (ValueError, TypeError, OverflowError):
            return None
    return max(0.0, seconds) if math.isfinite(seconds) else None


class ProviderClient:
    """One native attempt. Durable retry and reconciliation belong to the outbox."""

    def __init__(
        self, *, transport: httpx.AsyncBaseTransport | None = None, git: GitPublication | None = None,
    ) -> None:
        self._transport = transport
        self._git = git

    @staticmethod
    def _destination(source: Source, destination: str) -> str:
        if not source.enabled:
            raise ProviderError("source_disabled")
        if source.kind == "github":
            prefix = f"github:{source.repository}:"
            issue = destination.removeprefix(prefix)
            if not destination.startswith(prefix) or not re.fullmatch(r"[1-9][0-9]{0,18}", issue):
                raise ProviderError("invalid_destination")
            return f"https://api.github.com/repos/{source.repository}/issues/{issue}/comments"
        parts = destination.split(":")
        if len(parts) != 3 or parts[0] != "feishu" or parts[1] not in source.chats:
            raise ProviderError("invalid_destination")
        root = _identifier(parts[2])
        return f"https://open.feishu.cn/open-apis/im/v1/messages/{root}/reply"

    @staticmethod
    def _github_headers(source: Source) -> dict[str, str]:
        return {
            "Authorization": "Bearer " + ProviderClient._bearer(_secret(source.outbound_token_env)),
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }

    @staticmethod
    def _bearer(value: object) -> str:
        if (
            not isinstance(value, str) or not value or len(value) > 4096
            or any(not 33 <= ord(char) <= 126 for char in value)
        ):
            raise ProviderError("credential_rejected")
        return value

    def _client(self, source: Source) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            transport=self._transport, trust_env=False, follow_redirects=False,
            timeout=httpx.Timeout(source.timeout_seconds),
        )

    async def _verified_github_headers(self, client: httpx.AsyncClient, source: Source) -> dict[str, str]:
        if not source.outbound_principal:
            raise ProviderError("outbound_identity_required")
        headers = self._github_headers(source)
        actor = _object(await self._request(client, source, "GET", "https://api.github.com/user", headers=headers))
        if str(actor.get("id")) != source.outbound_principal:
            raise ProviderError("outbound_identity_mismatch")
        return headers

    @staticmethod
    async def _request(
        client: httpx.AsyncClient, source: Source, method: str, url: str, *,
        headers: Mapping[str, str] | None = None, data: dict[str, Any] | None = None, dispatch: bool = False,
    ) -> Any:
        try:
            async with client.stream(method, url, headers=headers, json=data) as response:
                status = response.status_code
                if status == 429:
                    raise ProviderError(
                        "rate_limited", retryable=True, retry_after=_retry_after(response.headers.get("Retry-After")),
                    )
                if status == 408 or status >= 500 or 300 <= status < 400:
                    raise ProviderError("remote_outcome_unknown", uncertain=dispatch, retryable=not dispatch)
                if not 200 <= status < 300:
                    raise ProviderError("remote_rejected")
                content = bytearray()
                async for chunk in response.aiter_bytes():
                    if len(content) + len(chunk) > source.max_response_bytes:
                        raise ProviderError("response_too_large", uncertain=dispatch)
                    content.extend(chunk)
                try:
                    return _load(bytes(content))
                except ProviderError:
                    raise ProviderError("invalid_remote_response", uncertain=dispatch) from None
        except (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout):
            raise ProviderError("connection_unavailable", retryable=True) from None
        except httpx.HTTPError:
            raise ProviderError("transport_outcome_unknown", uncertain=dispatch, retryable=not dispatch) from None

    async def send(
        self, source: Source, destination: str, text: str, operation_id: str, *,
        authorize: Callable[[], Awaitable[None]],
    ) -> DeliveryOutcome:
        started = False
        try:
            async with asyncio.timeout(source.timeout_seconds), self._client(source) as client:
                url = self._destination(source, destination)
                if len(text) > 24_000:
                    raise ProviderError("text_too_large")
                if source.kind == "github":
                    headers = await self._verified_github_headers(client, source)
                    data: dict[str, Any] = {"body": notification_body(text, operation_id)}
                else:
                    app_secret = _secret(source.app_secret_env)
                    try:
                        app_secret.encode("utf-8")
                    except UnicodeError:
                        raise ProviderError("credential_rejected") from None
                    token = _object(await self._request(
                        client, source, "POST", "https://open.feishu.cn/open-apis/auth/v3/tenant_access_token/internal",
                        data={"app_id": source.app_id, "app_secret": app_secret},
                    ))
                    if token.get("code") != 0:
                        raise ProviderError("credential_rejected")
                    headers = {"Authorization": "Bearer " + self._bearer(token.get("tenant_access_token"))}
                    data = {
                        "msg_type": "text", "content": json.dumps({"text": text}, ensure_ascii=False),
                        "uuid": str(uuid5(NAMESPACE_URL, f"praxis:{source.source_id}:{operation_id}")),
                        "reply_in_thread": True,
                    }
                await authorize()
                started = True
                answer = _object(await self._request(
                    client, source, "POST", url, headers=headers, data=data, dispatch=True,
                ))
                if source.kind == "github":
                    if str(_object(answer.get("user")).get("id")) != source.outbound_principal:
                        raise ProviderError("outbound_identity_mismatch", uncertain=True)
                    remote_id = str(_number(answer.get("id")))
                else:
                    # A successful HTTP response with an opaque application error
                    # (including duplicate UUID) provides no proof of non-delivery.
                    if answer.get("code") != 0:
                        raise ProviderError("remote_outcome_unknown", uncertain=True)
                    remote_id = _identifier(_object(answer.get("data")).get("message_id"))
                return DeliveryOutcome("sent", remote_id=remote_id)
        except TimeoutError:
            return DeliveryOutcome("uncertain" if started else "unsent", "deadline_exceeded", safe_retry=not started)
        except PermissionError:
            return DeliveryOutcome("revoked", "authorization_revoked")
        except UnicodeError:
            return DeliveryOutcome("uncertain" if started else "failed", "invalid_remote_response")
        except ProviderError as error:
            if error.uncertain or (started and error.reason == "invalid"):
                return DeliveryOutcome("uncertain", error.reason)
            if error.retryable:
                return DeliveryOutcome("unsent", error.reason, retry_after=error.retry_after, safe_retry=True)
            return DeliveryOutcome("failed", error.reason)

    async def reconcile(
        self, source: Source, destination: str, text: str, operation_id: str, *,
        authorize: Callable[[], Awaitable[None]],
    ) -> DeliveryOutcome:
        """Only exact body and immutable author ID prove a GitHub effect."""
        if source.kind != "github":
            return DeliveryOutcome("uncertain", "provider_has_no_lookup")
        try:
            async with asyncio.timeout(source.timeout_seconds), self._client(source) as client:
                url = self._destination(source, destination)
                headers = self._github_headers(source)
                body = notification_body(text, operation_id)
                for page in range(1, 11):
                    await authorize()
                    comments = await self._request(
                        client, source, "GET", f"{url}?per_page=100&page={page}", headers=headers,
                    )
                    if not isinstance(comments, list):
                        raise ProviderError("invalid_remote_response")
                    for comment in comments:
                        if (
                            isinstance(comment, dict) and comment.get("body") == body
                            and isinstance(author := comment.get("user"), dict)
                            and str(author.get("id")) == source.outbound_principal
                        ):
                            return DeliveryOutcome("sent", remote_id=str(_number(comment.get("id"))))
                    if len(comments) < 100:
                        break
        except PermissionError:
            return DeliveryOutcome("revoked", "authorization_revoked")
        except ProviderError as error:
            return DeliveryOutcome("uncertain", error.reason, retry_after=error.retry_after)
        except TimeoutError:
            return DeliveryOutcome("uncertain", "deadline_exceeded")
        except UnicodeError:
            return DeliveryOutcome("uncertain", "invalid_remote_response")
        return DeliveryOutcome("uncertain", "remote_not_proven")

    async def poll_ci(
        self, source: Source, destination: str, head_sha: str, *,
        authorize: Callable[[], Awaitable[None]],
    ) -> CISnapshot:
        if source.kind != "github" or not re.fullmatch(SHA_PATTERN, head_sha):
            raise ProviderError("invalid_destination")
        self._destination(source, destination)
        number = destination.rsplit(":", 1)[-1]
        repo = f"https://api.github.com/repos/{source.repository}"
        try:
            async with asyncio.timeout(source.timeout_seconds), self._client(source) as client:
                await authorize()
                headers = await self._verified_github_headers(client, source)

                async def get(path: str) -> dict[str, Any]:
                    await authorize()
                    return _object(await self._request(client, source, "GET", repo + path, headers=headers))

                pull = await get(f"/pulls/{number}")
                observed = _text(_object(pull.get("head")).get("sha"))
                if observed != head_sha:
                    return CISnapshot(head_sha=observed)
                checks: list[CICheck] = []
                for page in range(1, 4):
                    response = await get(f"/commits/{head_sha}/check-runs?filter=latest&per_page=100&page={page}")
                    runs = response.get("check_runs")
                    if not isinstance(runs, list) or len(runs) > 100:
                        raise ProviderError("invalid_remote_response")
                    for value in runs:
                        run = _object(value)
                        if run.get("head_sha") != head_sha:
                            continue
                        app = _number(_object(run.get("app")).get("id"))
                        checks.append(CICheck(
                            identity=f"{app}:{_text(run.get('name'))}", run_id=_number(run.get("id")),
                            state=check_state(run.get("status"), run.get("conclusion")),
                        ))
                    if len(runs) < 100 or response.get("total_count") == page * 100:
                        return CISnapshot(head_sha=head_sha, checks=tuple(checks))
                raise ProviderError("response_too_large")
        except (UnicodeError, ValidationError):
            raise ProviderError("invalid_remote_response") from None

    @staticmethod
    def _publication_repo(source: Source, intent: PublicationIntent) -> str:
        if (
            not source.enabled or source.kind != "github" or source.source_id != intent.request.source_id
            or (source.repository or "").casefold() != intent.target.repository.casefold()
            or source.outbound_principal != intent.actor
        ):
            raise ChannelForbiddenError()
        return f"https://api.github.com/repos/{source.repository}"

    @staticmethod
    def _head_ref(intent: PublicationIntent) -> str:
        return "/git/ref/heads/" + quote(intent.target.branch, safe="/")

    @staticmethod
    def _published_pr(value: dict[str, Any], intent: PublicationIntent, body: str) -> bool:
        head, base = _object(value.get("head")), _object(value.get("base"))
        return (
            head.get("sha") == intent.target.head_sha and head.get("ref") == intent.target.branch
            and str(_object(head.get("repo")).get("full_name", "")).casefold() == intent.target.repository.casefold()
            and base.get("ref") == intent.request.base
            and str(_object(base.get("repo")).get("full_name", "")).casefold() == intent.target.repository.casefold()
            and value.get("title") == intent.request.title and value.get("body") == body
            and str(_object(value.get("user")).get("id")) == intent.actor
        )

    @staticmethod
    def _published_reply(value: dict[str, Any], intent: PublicationIntent, body: str) -> bool:
        exact = (
            value.get("in_reply_to_id") == intent.request.comment_id and value.get("body") == body
            and value.get("commit_id") == intent.target.head_sha
            and str(_object(value.get("user")).get("id")) == intent.actor
        )
        anchor = intent.review_anchor
        return exact and (anchor is None or value.get("path") == anchor.path and value.get("line") == anchor.line)

    async def publish(
        self, source: Source, intent: PublicationIntent, *, authorize: Callable[[bool], Awaitable[None]],
    ) -> DeliveryOutcome:
        started = False

        async def permit(effect: bool) -> None:
            nonlocal started
            await authorize(effect)
            started = effect

        try:
            repo = self._publication_repo(source, intent)
            request = intent.request
            async with asyncio.timeout(source.timeout_seconds), self._client(source) as client:
                await authorize(False)
                headers = await self._verified_github_headers(client, source)
                if request.kind == "push":
                    if self._git is None:
                        raise ProviderError("publication_target_mismatch")
                    token = headers["Authorization"].removeprefix("Bearer ")
                    if await self._git.push(intent, token, permit):
                        return DeliveryOutcome("sent", remote_id=intent.target.head_sha)
                    return DeliveryOutcome("uncertain", "remote_outcome_unknown")

                async def get(path: str) -> dict[str, Any]:
                    await authorize(False)
                    return _object(await self._request(client, source, "GET", repo + path, headers=headers))

                assert request.body is not None
                body = notification_body(request.body, intent.operation_id)
                if request.kind == "open_pr":
                    branch = await get(self._head_ref(intent))
                    if (
                        branch.get("ref") != f"refs/heads/{intent.target.branch}"
                        or _object(branch.get("object")).get("sha") != intent.target.head_sha
                    ):
                        raise ProviderError("publication_target_mismatch")
                    path = "/pulls"
                    data = {"head": intent.target.branch, "base": request.base, "title": request.title, "body": body}
                    proves = self._published_pr
                else:
                    path = f"/pulls/{intent.pull_request}/comments/{request.comment_id}/replies"
                    comment = await get(f"/pulls/comments/{request.comment_id}")
                    anchor = intent.review_anchor
                    if anchor is None:
                        matches_anchor = comment.get("commit_id") == intent.target.head_sha
                    else:
                        old_commit = comment.get("original_commit_id", comment.get("commit_id"))
                        old_line = comment.get("original_line", comment.get("line"))
                        matches_anchor = (
                            old_commit == anchor.original_sha and old_line == anchor.original_line
                            and comment.get("path") == anchor.path and comment.get("side") == "RIGHT"
                        )
                    if (
                        comment.get("id") != request.comment_id or not matches_anchor
                        or comment.get("pull_request_url") != f"{repo}/pulls/{intent.pull_request}"
                    ):
                        raise ProviderError("publication_scope_mismatch")
                    pull = await get(f"/pulls/{intent.pull_request}")
                    if (
                        _object(pull.get("head")).get("sha") != intent.target.head_sha
                        or anchor is not None and _object(pull.get("base", {})).get("sha") != anchor.base_sha
                    ):
                        raise ProviderError("publication_target_mismatch")
                    data = {"body": body}
                    proves = self._published_reply
                await permit(True)
                result = _object(await self._request(
                    client, source, "POST", repo + path, headers=headers, data=data, dispatch=True,
                ))
                if not proves(result, intent, body):
                    return DeliveryOutcome("uncertain", "publication_scope_mismatch")
                return DeliveryOutcome("sent", remote_id=str(_number(result.get("id"))))
        except TimeoutError:
            return DeliveryOutcome("uncertain" if started else "unsent", "deadline_exceeded", safe_retry=not started)
        except PermissionError:
            return DeliveryOutcome("revoked", "authorization_revoked", definitely_unsent=not started)
        except ProviderError as exc:
            if exc.retryable and not exc.uncertain:
                return DeliveryOutcome("unsent", exc.reason, retry_after=exc.retry_after, safe_retry=True)
            if exc.uncertain or (started and exc.reason == "invalid"):
                return DeliveryOutcome("uncertain", exc.reason)
            return DeliveryOutcome("failed", exc.reason)
        except (OSError, UnicodeError, ValueError):
            return DeliveryOutcome("uncertain" if started else "failed", "invalid_remote_response")

    async def reconcile_publication(
        self, source: Source, intent: PublicationIntent, *, authorize: Callable[[bool], Awaitable[None]],
    ) -> DeliveryOutcome:
        try:
            repo = self._publication_repo(source, intent)
            request = intent.request
            async with asyncio.timeout(source.timeout_seconds), self._client(source) as client:
                await authorize(False)
                headers = await self._verified_github_headers(client, source)

                async def get(path: str) -> Any:
                    await authorize(False)
                    return await self._request(client, source, "GET", repo + path, headers=headers)

                if request.kind == "push":
                    branch = _object(await get(self._head_ref(intent)))
                    if (
                        branch.get("ref") == f"refs/heads/{intent.target.branch}"
                        and _object(branch.get("object")).get("sha") == intent.target.head_sha
                    ):
                        return DeliveryOutcome("sent", remote_id=intent.target.head_sha)
                else:
                    assert request.body is not None
                    body = notification_body(request.body, intent.operation_id)
                    if request.kind == "open_pr":
                        owner = intent.target.repository.split("/", 1)[0]
                        params = urlencode({"state": "all", "head": f"{owner}:{intent.target.branch}",
                                            "base": request.base, "per_page": 100})
                        path, proves = f"/pulls?{params}", self._published_pr
                    else:
                        path, proves = f"/pulls/{intent.pull_request}/comments?per_page=100", self._published_reply
                    for page in range(1, 11):
                        values = await get(f"{path}&page={page}")
                        if not isinstance(values, list) or len(values) > 100:
                            raise ProviderError("invalid_remote_response")
                        for value in values:
                            if isinstance(value, dict) and proves(value, intent, body):
                                return DeliveryOutcome("sent", remote_id=str(_number(value.get("id"))))
                        if len(values) < 100:
                            break
        except PermissionError:
            return DeliveryOutcome("revoked", "authorization_revoked")
        except ProviderError as exc:
            return DeliveryOutcome("uncertain", exc.reason, retry_after=exc.retry_after)
        except TimeoutError:
            return DeliveryOutcome("uncertain", "deadline_exceeded")
        except (OSError, UnicodeError, ValueError):
            return DeliveryOutcome("uncertain", "invalid_remote_response")
        return DeliveryOutcome("uncertain", "remote_not_proven")
