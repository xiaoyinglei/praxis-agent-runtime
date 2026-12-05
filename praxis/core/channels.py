"""Admit authenticated channel input through existing Praxis controls."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from hashlib import sha256
from pathlib import Path
from sqlite3 import Connection
from typing import cast

from praxis.core.channel_delivery import ChannelCI, ChannelReviews, Publication
from praxis.core.channel_outbox import ChannelOutbox
from praxis.core.host_jobs import HostJobs
from praxis.core.session import Session
from praxis.protocol.channel_delivery import CIProvider, GitTarget, PublicationProvider, ReviewPositionResolver
from praxis.protocol.channels import (
    CHANNEL_INPUT_KEY,
    ChannelForbiddenError,
    ChannelRegistration,
    ChannelRoute,
    Envelope,
    OutboxProvider,
    ProviderError,
    Source,
)
from praxis.protocol.host import HostJobInvalidError
from praxis.protocol.json import JsonValue, canonical_json
from praxis.protocol.policy import PermissionPolicy
from praxis.store.channel_outbox import own_notification_echo_tx, register_cursors_tx
from praxis.store.channels import (
    ChannelInput,
    RegisteredSource,
    check_input_revision_tx,
    check_source_revision_tx,
    delivery_identity,
    input_tx,
    list_sources_tx,
    register_source_tx,
    remember_delivery_tx,
    replay_input_tx,
    revoke_source_tx,
    source_tx,
)
from praxis.store.log import ItemEntry, Store, append_items_tx
from praxis.store.turns import get_turn_tx, latest_turn_tx

type ParseEvent = Callable[[Source, Mapping[str, str], bytes], Envelope | dict[str, str] | None]
_CHANNEL_EVIDENCE = "channel_evidence"


class Channels:
    """Administration is local; receive consumes signed bytes and persisted grants only."""

    def __init__(
        self,
        workspace: Path,
        store: Store,
        open_controls: Callable[[str], Session],
        parse_event: ParseEvent,
        outbox_provider: OutboxProvider,
        *,
        ci_provider: CIProvider,
        publication_provider: PublicationProvider,
        git_target: Callable[[Path], GitTarget],
        policy: Callable[[Path], PermissionPolicy],
        git_ref_target: Callable[[Path, str], GitTarget] | None = None,
        review_position: ReviewPositionResolver | None = None,
        repository_id: Callable[[Path], str] | None = None,
        validate_branch: Callable[[Path, str], None] | None = None,
    ) -> None:
        self.workspace = str(workspace)
        self._store = store
        self._open_controls = open_controls
        self._parse_event = parse_event
        self.ci = ChannelCI(store, workspace, ci_provider, policy)
        self.reviews = ChannelReviews(store, workspace, review_position)
        self.publication = Publication(
            store, workspace, git_target, policy, ref_target=git_ref_target, review=self.reviews.observe,
            repository_id=repository_id,
            validate_branch=validate_branch,
        )
        self.outbox = ChannelOutbox(
            store, self.workspace, outbox_provider,
            publication=self.publication, publication_provider=publication_provider,
        )

    def close(self) -> None:
        self._store.close()

    def register(self, config: ChannelRegistration) -> RegisteredSource:
        # Validate all named control targets against the same registered workspace.
        controls: list[Session] = []
        try:
            for tid in sorted({route.thread_id for route in config.routes}):
                controls.append(self._open_controls(tid))

            def register(conn: Connection) -> RegisteredSource:
                for session in controls:
                    session.check_root_thread_tx(conn)
                previous = source_tx(conn, config.source.source_id)
                current = register_source_tx(conn, self.workspace, config)
                register_cursors_tx(conn, current, reset=previous is not None and previous.revision != current.revision)
                return current

            return self._store.transact(register)
        finally:
            for session in controls:
                session.close()

    def list_sources(self) -> tuple[RegisteredSource, ...]:
        return self._store.snapshot(lambda conn: list_sources_tx(conn, self.workspace))

    def revoke(self, source_id: str) -> int:
        return self._store.transact(lambda conn: revoke_source_tx(conn, self.workspace, source_id))

    def receive_source(self, source_id: str) -> RegisteredSource:
        source = self._store.snapshot(lambda conn: source_tx(conn, source_id))
        if source is None or not source.enabled or source.workspace != self.workspace:
            raise ChannelForbiddenError()
        return source

    def receive(
        self, source: RegisteredSource, headers: Mapping[str, str], raw: bytes, *, deadline: float,
    ) -> dict[str, str | int | None]:
        provider = source.registration.source
        event = self._parse_event(provider, headers, raw)
        if time.monotonic() >= deadline:
            raise TimeoutError("channel receive deadline exceeded")
        if event is None or isinstance(event, dict):
            self._store.snapshot(lambda conn: self._source_current(conn, source))
            return {"challenge": event["challenge"]} if event is not None else {"status": "ignored"}
        if provider.kind == "github":
            def own_echo(conn: Connection) -> bool:
                self._source_current(conn, source)
                return own_notification_echo_tx(conn, source, event)

            if self._store.snapshot(own_echo):
                return {"status": "ignored_echo"}
        if (
            event.source_id != provider.source_id or event.conversation_id != event.destination
            or event.principal_kind != "user" and event.operation != "evidence"
            or event.operation not in ("input", "steer", "evidence", "status")
        ):
            raise ChannelForbiddenError()
        route = source.grant(event.destination, event.principal, event.operation)
        digest = sha256(raw).hexdigest()
        controls = self._open_controls(route.thread_id)
        try:
            return self._store.transact(
                lambda conn: self._admit(conn, source, route, controls, event, digest, deadline)
            )
        except HostJobInvalidError:
            raise ChannelForbiddenError() from None
        finally:
            controls.close()

    def _source_current(self, conn: Connection, source: RegisteredSource) -> None:
        identity = source.registration.source.source_id
        if source.workspace != self.workspace:
            raise ChannelForbiddenError()
        check_source_revision_tx(conn, identity, self.workspace, source.revision)

    def _admit(
        self, conn: Connection, source: RegisteredSource, route: ChannelRoute, controls: Session,
        event: Envelope, body_hash: str, deadline: float,
    ) -> dict[str, str | int | None]:
        self._source_current(conn, source)
        if time.monotonic() >= deadline:
            raise TimeoutError("channel receive deadline exceeded")
        provider = source.registration.source.kind
        prior = replay_input_tx(conn, provider, event, body_hash)
        if prior is not None:
            if prior.revision != source.revision or prior.thread_id != route.thread_id:
                raise ChannelForbiddenError()
            remember_delivery_tx(conn, prior, event.event_id, body_hash, new=False)
            return prior.receipt()
        try:
            controls.check_root_thread_tx(conn)
        except ValueError:
            raise ChannelForbiddenError() from None
        input_id = delivery_identity(provider, event)
        job_id = None
        turn_id = None
        if event.operation == "input":
            text = event.text
            if event.attachments:
                text += "\nProvider attachment references (untrusted, not local paths): " + canonical_json(
                    list(event.attachments)
                )
            if not text.strip():
                raise ProviderError("invalid")
            job_id = HostJobs(controls).enqueue_start_tx(conn, f"channel:{input_id}", text).job_id
        elif event.operation == "steer":
            turn_id = event.request_id
            if turn_id is None or not event.text.strip():
                raise ProviderError("invalid")
            turn = get_turn_tx(conn, turn_id)
            reference = turn.binding.get(CHANNEL_INPUT_KEY) if turn is not None else None
            origin = input_tx(conn, reference) if isinstance(reference, str) else None
            if origin is None or origin.source_id != event.source_id or origin.destination != event.destination:
                raise ChannelForbiddenError()
            check_input_revision_tx(conn, origin, self.workspace, route.thread_id)
            try:
                controls.steer_tx(conn, event.text, expected_turn_id=turn_id, channel_input_id=input_id)
            except ValueError:
                raise ChannelForbiddenError() from None
        elif event.operation == "evidence":
            self.ci.receive_tx(conn, source, route, event)
            append_items_tx(conn, route.thread_id, None, [ItemEntry(_CHANNEL_EVIDENCE, {
                "receipt_id": input_id, "source_id": event.source_id, "destination": event.destination,
                "principal": event.principal, "evidence": cast(dict[str, JsonValue], event.evidence),
            })])
        else:
            current = latest_turn_tx(conn, route.thread_id)
            turn_id = current.turn_id if current is not None else None
        receipt = ChannelInput(
            input_id, event.source_id, provider, source.revision, event.digest, event.native_id, event.principal,
            event.destination, route.thread_id, event.operation, job_id, turn_id,
        )
        remember_delivery_tx(conn, receipt, event.event_id, body_hash, new=True)
        if time.monotonic() >= deadline:
            raise TimeoutError("channel receive deadline exceeded")
        return receipt.receipt()
