"""Indexed channel registry and immutable delivery receipts."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from json import loads
from sqlite3 import Connection, Row
from typing import Literal

from praxis.protocol.agents import ROOT_WORKSPACE_KEY
from praxis.protocol.channels import (
    CHANNEL_INPUT_KEY,
    ChannelConflictError,
    ChannelForbiddenError,
    ChannelRegistration,
    ChannelRoute,
    Envelope,
    ProviderKind,
)
from praxis.protocol.items import Item, ItemKind
from praxis.protocol.json import JsonValue, canonical_json
from praxis.store.log import turn_has_item_tx


@dataclass(frozen=True, slots=True)
class RegisteredSource:
    registration: ChannelRegistration
    workspace: str
    revision: int
    enabled: bool

    def grant(self, destination: str, principal: str, operation: str) -> ChannelRoute:
        route = self.registration.route(destination, principal, operation)
        if not self.enabled or route is None:
            raise ChannelForbiddenError()
        return route


@dataclass(frozen=True, slots=True)
class ChannelInput:
    input_id: str
    source_id: str
    provider: ProviderKind
    revision: int
    digest: str
    native_id: str
    principal: str
    destination: str
    thread_id: str
    operation: str
    job_id: int | None
    turn_id: str | None

    def receipt(self) -> dict[str, str | int | None]:
        return {"status": "accepted", "receipt_id": self.input_id, "job_id": self.job_id, "turn_id": self.turn_id}


def _source(row: Row) -> RegisteredSource:
    return RegisteredSource(
        ChannelRegistration.model_validate_json(row["config"]), row["workspace"], row["revision"], bool(row["enabled"]),
    )


def source_tx(conn: Connection, source_id: str) -> RegisteredSource | None:
    row = conn.execute("SELECT * FROM channel_sources WHERE source_id = ?", (source_id,)).fetchone()
    return _source(row) if row is not None else None


def list_sources_tx(conn: Connection, workspace: str) -> tuple[RegisteredSource, ...]:
    return tuple(_source(row) for row in conn.execute(
        "SELECT * FROM channel_sources WHERE workspace = ? ORDER BY source_id", (workspace,)
    ))


def register_source_tx(conn: Connection, workspace: str, config: ChannelRegistration) -> RegisteredSource:
    source_id = config.source.source_id
    current = source_tx(conn, source_id)
    if current is not None and current.workspace != workspace:
        raise ChannelForbiddenError()
    enabled = config.source.enabled
    if current is not None and current.registration == config and current.enabled == enabled:
        return current
    revision = 1 if current is None else current.revision + 1
    conn.execute(
        "INSERT INTO channel_sources(source_id, workspace, revision, config, enabled) VALUES (?, ?, ?, ?, ?)"
        " ON CONFLICT(source_id) DO UPDATE SET revision = excluded.revision, config = excluded.config,"
        " enabled = excluded.enabled",
        (source_id, workspace, revision, config.model_dump_json(), enabled),
    )
    return RegisteredSource(config, workspace, revision, enabled)


def revoke_source_tx(conn: Connection, workspace: str, source_id: str) -> int:
    row = conn.execute(
        "UPDATE channel_sources SET revision = revision + enabled, enabled = 0"
        " WHERE workspace = ? AND source_id = ? RETURNING revision", (workspace, source_id)
    ).fetchone()
    if row is None:
        raise ChannelForbiddenError()
    return int(row["revision"])


def _input(row: Row) -> ChannelInput:
    return ChannelInput(**{name: row[name] for name in ChannelInput.__dataclass_fields__})


def input_tx(
    conn: Connection, value: str | int, *, key: Literal["input_id", "job_id"] = "input_id",
) -> ChannelInput | None:
    row = conn.execute(f"SELECT * FROM channel_inputs WHERE {key} = ?", (value,)).fetchone()
    return _input(row) if row is not None else None


def check_source_revision_tx(conn: Connection, source_id: str, workspace: str, revision: int) -> None:
    row = conn.execute(
        "SELECT 1 FROM channel_sources WHERE source_id = ? AND workspace = ? AND revision = ? AND enabled = 1",
        (source_id, workspace, revision),
    ).fetchone()
    if row is None:
        raise ChannelForbiddenError()


def check_input_revision_tx(conn: Connection, input_: ChannelInput, workspace: str, thread_id: str) -> None:
    if input_.thread_id != thread_id:
        raise ChannelForbiddenError()
    check_source_revision_tx(conn, input_.source_id, workspace, input_.revision)


def live_input_source_tx(conn: Connection, input_: ChannelInput, workspace: str, thread_id: str) -> RegisteredSource:
    source = source_tx(conn, input_.source_id)
    if (
        source is None or source.workspace != workspace or source.revision != input_.revision
        or source.registration.source.kind != input_.provider or input_.thread_id != thread_id
        or source.grant(input_.destination, input_.principal, input_.operation).thread_id != thread_id
    ):
        raise ChannelForbiddenError()
    return source


def delivery_identity(provider: ProviderKind, event: Envelope) -> str:
    return sha256(canonical_json([provider, event.source_id, event.event_id]).encode()).hexdigest()


def replay_input_tx(conn: Connection, provider: ProviderKind, event: Envelope, body_hash: str) -> ChannelInput | None:
    prior = conn.execute(
        "SELECT input.*, delivery.body_hash FROM channel_delivery_ids AS delivery"
        " JOIN channel_inputs AS input ON input.input_id = delivery.input_id"
        " WHERE delivery.source_id = ? AND delivery.provider = ? AND delivery.delivery_id = ?",
        (event.source_id, provider, event.event_id),
    ).fetchone()
    if prior is not None:
        if prior["body_hash"] != body_hash or prior["digest"] != event.digest:
            raise ChannelConflictError()
        return _input(prior)
    identities = [(event.digest, "digest")]
    if event.native_id:
        identities.append((event.native_id, "native_id"))
    result: ChannelInput | None = None
    for value, key in identities:
        row = conn.execute(
            f"SELECT * FROM channel_inputs WHERE source_id = ? AND provider = ? AND {key} = ?"
            + (" AND native_id <> ''" if key == "native_id" else ""),
            (event.source_id, provider, value),
        ).fetchone()
        if row is not None:
            if row["digest"] != event.digest or (result is not None and row["input_id"] != result.input_id):
                raise ChannelConflictError()
            result = _input(row)
    return result


def remember_delivery_tx(
    conn: Connection, input_: ChannelInput, delivery_id: str, body_hash: str, *, new: bool,
) -> None:
    if new:
        conn.execute(
            "INSERT INTO channel_inputs(input_id, source_id, provider, revision, digest, native_id, principal,"
            " destination, thread_id, operation, job_id, turn_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (input_.input_id, input_.source_id, input_.provider, input_.revision, input_.digest, input_.native_id,
             input_.principal, input_.destination, input_.thread_id, input_.operation, input_.job_id, input_.turn_id),
        )
    conn.execute("INSERT OR IGNORE INTO channel_delivery_ids VALUES (?, ?, ?, ?, ?)",
                 (input_.source_id, input_.provider, delivery_id, body_hash, input_.input_id))


def turn_source_tx(
    conn: Connection, binding: Mapping[str, JsonValue], workspace: str, thread_id: str,
) -> RegisteredSource | None:
    visited: set[str] = set()
    while CHANNEL_INPUT_KEY not in binding:
        parent = binding.get("parent_turn_id")
        if not isinstance(parent, str):
            return None
        if parent in visited:
            raise ChannelForbiddenError()
        visited.add(parent)
        row = conn.execute("SELECT thread_id, binding FROM turns WHERE turn_id = ?", (parent,)).fetchone()
        if row is None:
            raise ChannelForbiddenError()
        binding = loads(row["binding"])
        thread_id = row["thread_id"]
        bound_workspace = binding.get(ROOT_WORKSPACE_KEY)
        if isinstance(bound_workspace, str):
            workspace = bound_workspace
    reference = binding[CHANNEL_INPUT_KEY]
    input_ = input_tx(conn, reference) if isinstance(reference, str) else None
    if input_ is None or input_.operation != "input" or input_.job_id is None:
        raise ChannelForbiddenError()
    return live_input_source_tx(conn, input_, workspace, thread_id)


def eligible_channel_items_tx(
    conn: Connection, items: list[Item], workspace: str, thread_id: str, *, active_turn_id: str | None = None,
    is_context_window: bool = False,
) -> list[Item]:
    """Project live channel inputs or prior inputs with a committed response.

    Unknown calls without a model response do not authorize a new Turn or memory
    extraction to consume that original input.
    """
    if not any(CHANNEL_INPUT_KEY in item.payload for item in items):
        return items
    answered = {item.turn_id for item in items if item.kind == ItemKind.MODEL_RESPONSE}
    visible: list[Item] = []
    for item in items:
        reference = item.payload.get(CHANNEL_INPUT_KEY)
        if CHANNEL_INPUT_KEY not in item.payload:
            visible.append(item)
        elif item.kind == ItemKind.USER_MESSAGE and item.turn_id != active_turn_id:
            if item.turn_id in answered or (
                is_context_window and item.turn_id is not None
                and turn_has_item_tx(conn, item.turn_id, ItemKind.MODEL_RESPONSE)
            ):
                visible.append(item)
        elif active_turn_id is not None and item.turn_id == active_turn_id and isinstance(reference, str):
            input_ = input_tx(conn, reference)
            if input_ is None:
                continue
            if item.kind == ItemKind.STEERING:
                if input_.operation != "steer" or input_.turn_id != active_turn_id:
                    continue
            elif item.kind != ItemKind.USER_MESSAGE or input_.operation != "input":
                continue
            try:
                check_input_revision_tx(conn, input_, workspace, thread_id)
            except ChannelForbiddenError:
                continue
            visible.append(item)
    return visible
