"""Publication approval drafts and finite CI watches on the shared store."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from sqlite3 import Connection, Row

from pydantic import TypeAdapter

from praxis.protocol.channel_delivery import SHA_PATTERN, CICheck, CIRequest, CISnapshot, PublicationIntent

_CHECKS = TypeAdapter(dict[str, CICheck])


@dataclass(frozen=True, slots=True)
class CIWatch:
    watch_id: str
    workspace: str
    source_id: str
    revision: int
    destination: str
    thread_id: str
    repository: str
    request: CIRequest
    head_sha: str
    results: dict[str, CICheck]
    expires_at: float
    due_at: float | None
    polls: int
    version: int

    def public(self, *, head: CIHead | None = None) -> dict[str, object]:
        results = self.results if head is None or (head.sha == self.head_sha and not head.uncertain) else {}
        return {
            "watch_id": self.watch_id, "source_id": self.source_id, "destination": self.destination,
            "head_sha": head.sha if head is not None else self.head_sha, "checks": {
                name: results[name].state if name in results else "pending" for name in self.request.checks
            },
            "polls": self.polls, "max_polls": self.request.max_polls, "expires_at": self.expires_at,
        }


@dataclass(frozen=True, slots=True)
class CIHead:
    sha: str
    generation: int
    uncertain: bool


def get_intent_tx(conn: Connection, workspace: str, operation_id: str) -> PublicationIntent | None:
    row = conn.execute(
        "SELECT intent FROM channel_publication_intents WHERE operation_id = ? AND workspace = ?",
        (operation_id, workspace),
    ).fetchone()
    return PublicationIntent.model_validate_json(row["intent"]) if row is not None else None


def put_intent_tx(conn: Connection, intent: PublicationIntent) -> None:
    conn.execute(
        "INSERT INTO channel_publication_intents(operation_id, workspace, intent) VALUES (?, ?, ?)",
        (intent.operation_id, intent.workspace, intent.model_dump_json()),
    )


def get_publication_preview_tx(conn: Connection, workspace: str, preview_id: str) -> PublicationIntent | None:
    rows = conn.execute(
        "SELECT intent FROM channel_publication_intents WHERE workspace = ?"
        " AND json_extract(intent, '$.preview_id') = ? LIMIT 2",
        (workspace, preview_id),
    ).fetchall()
    return PublicationIntent.model_validate_json(rows[0]["intent"]) if len(rows) == 1 else None


def renew_intent_tx(conn: Connection, intent: PublicationIntent) -> None:
    conn.execute(
        "UPDATE channel_publication_intents SET intent = ? WHERE operation_id = ? AND workspace = ?",
        (intent.model_dump_json(), intent.operation_id, intent.workspace),
    )


def list_intents_tx(conn: Connection, workspace: str) -> list[PublicationIntent]:
    rows = conn.execute(
        "SELECT intent FROM channel_publication_intents WHERE workspace = ? ORDER BY operation_id LIMIT 500",
        (workspace,),
    )
    return [PublicationIntent.model_validate_json(row["intent"]) for row in rows]


def review_payloads_tx(
    conn: Connection, thread_id: str, source_id: str, destination: str, revision: int, *, receipt_id: str | None = None,
) -> list[dict[str, object]]:
    query = (
        "SELECT items.payload FROM items JOIN channel_inputs ON channel_inputs.input_id ="
        " json_extract(items.payload, '$.receipt_id')"
        " WHERE items.thread_id = ? AND items.kind = 'channel_evidence'"
        " AND channel_inputs.thread_id = items.thread_id AND channel_inputs.source_id = ?"
        " AND channel_inputs.destination = ? AND channel_inputs.revision = ?"
        " AND json_extract(items.payload, '$.evidence.event') IN ('pull_request','pull_request_review_comment')"
    )
    if receipt_id is not None:
        rows = conn.execute(
            query + " AND channel_inputs.input_id = ? ORDER BY items.seq DESC LIMIT 1",
            (thread_id, source_id, destination, revision, receipt_id),
        )
    else:
        rows = conn.execute(
            query + " AND json_type(items.payload, '$.evidence.head_sha') = 'text'"
            " AND json_type(items.payload, '$.evidence.base_sha') = 'text' ORDER BY items.seq DESC LIMIT 64",
            (thread_id, source_id, destination, revision),
        )
    return [json.loads(row["payload"])["evidence"] for row in rows]


def _watch(row: Row) -> CIWatch:
    data = dict(row)
    data["results"] = _CHECKS.validate_json(data["results"])
    data["request"] = CIRequest.model_validate_json(data["request"])
    return CIWatch(**data)


def get_watch_tx(conn: Connection, workspace: str, watch_id: str) -> CIWatch | None:
    row = conn.execute(
        "SELECT * FROM channel_ci_watches WHERE watch_id = ? AND workspace = ?", (watch_id, workspace),
    ).fetchone()
    return _watch(row) if row is not None else None


def list_watches_tx(conn: Connection, workspace: str) -> list[CIWatch]:
    return [_watch(row) for row in conn.execute(
        "SELECT * FROM channel_ci_watches WHERE workspace = ? ORDER BY watch_id LIMIT 500", (workspace,),
    )]


def watches_for_target_tx(
    conn: Connection, source_id: str, destination: str, revision: int, *, now: float,
) -> list[CIWatch]:
    return [_watch(row) for row in conn.execute(
        "SELECT * FROM channel_ci_watches WHERE source_id = ? AND destination = ? AND revision = ?"
        " AND expires_at > ? LIMIT 32", (source_id, destination, revision, now),
    )]


def ci_head_tx(
    conn: Connection, workspace: str, source_id: str, destination: str, revision: int,
) -> CIHead | None:
    row = conn.execute(
        "SELECT head_sha, generation, uncertain FROM channel_ci_heads"
        " WHERE workspace = ? AND source_id = ? AND destination = ? AND revision = ?",
        (workspace, source_id, destination, revision),
    ).fetchone()
    if row is not None:
        return CIHead(row["head_sha"], row["generation"], bool(row["uncertain"]))
    # Databases from before channel_ci_heads still have the authenticated
    # synchronize receipts. Replay their connected transitions in item order.
    history = conn.execute(
        "SELECT json_extract(items.payload, '$.evidence.before_sha') AS prior_sha,"
        " json_extract(items.payload, '$.evidence.head_sha') AS head_sha"
        " FROM channel_inputs AS input JOIN channel_sources AS source ON source.source_id = input.source_id"
        " JOIN items ON items.thread_id = input.thread_id AND items.kind = 'channel_evidence'"
        " AND json_extract(items.payload, '$.receipt_id') = input.input_id"
        " WHERE source.workspace = ? AND input.source_id = ? AND input.destination = ? AND input.revision = ?"
        " AND input.provider = 'github' AND input.operation = 'evidence'"
        " AND json_extract(items.payload, '$.evidence.event') = 'pull_request'"
        " AND json_extract(items.payload, '$.evidence.action') = 'synchronize' ORDER BY items.seq",
        (workspace, source_id, destination, revision),
    )
    current, uncertain = None, False
    for event in history:
        before, after = event["prior_sha"], event["head_sha"]
        if (
            before != after and isinstance(before, str) and re.fullmatch(SHA_PATTERN, before)
            and isinstance(after, str) and re.fullmatch(SHA_PATTERN, after)
        ):
            if current is None or current == before:
                current = after
            elif current != after:
                uncertain = True
    return CIHead(current, 0, uncertain) if current is not None else None


def record_ci_head_tx(
    conn: Connection, workspace: str, source_id: str, destination: str, revision: int, head_sha: str,
    *, uncertain: bool,
) -> bool:
    return conn.execute(
        "INSERT INTO channel_ci_heads(workspace, source_id, destination, revision, head_sha, generation, uncertain)"
        " VALUES (?, ?, ?, ?, ?, 1, ?)"
        " ON CONFLICT(workspace, source_id, destination, revision) DO UPDATE SET"
        " head_sha = excluded.head_sha, generation = channel_ci_heads.generation + 1, uncertain = excluded.uncertain"
        " WHERE channel_ci_heads.head_sha != excluded.head_sha"
        " OR channel_ci_heads.uncertain != excluded.uncertain OR excluded.uncertain",
        (workspace, source_id, destination, revision, head_sha, uncertain),
    ).rowcount == 1


def insert_watch_tx(
    conn: Connection, *, watch_id: str, workspace: str, revision: int, thread_id: str, repository: str,
    request: CIRequest, now: float, head_sha: str,
) -> CIWatch:
    conn.execute(
        "INSERT OR IGNORE INTO channel_ci_watches(watch_id, workspace, source_id, revision, destination,"
        " thread_id, repository, request, head_sha, results, expires_at, due_at)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, '{}', ?, ?)",
        (watch_id, workspace, request.source_id, revision, request.destination, thread_id, repository,
         request.model_dump_json(), head_sha, now + request.ttl_seconds, now),
    )
    result = get_watch_tx(conn, workspace, watch_id)
    assert result is not None
    return result


def next_watch_tx(conn: Connection, workspace: str, now: float) -> CIWatch | None:
    row = conn.execute(
        "SELECT * FROM channel_ci_watches WHERE workspace = ? AND due_at <= ? ORDER BY due_at, watch_id LIMIT 1",
        (workspace, now),
    ).fetchone()
    return _watch(row) if row is not None else None


def pause_watch_tx(conn: Connection, watch: CIWatch) -> None:
    conn.execute("UPDATE channel_ci_watches SET due_at = NULL WHERE watch_id = ?", (watch.watch_id,))


def reserve_poll_tx(conn: Connection, watch: CIWatch, due_at: float) -> CIWatch:
    conn.execute(
        "UPDATE channel_ci_watches SET polls = polls + 1, due_at = ? WHERE watch_id = ?", (due_at, watch.watch_id),
    )
    result = get_watch_tx(conn, watch.workspace, watch.watch_id)
    assert result is not None
    return result


def advance_head_tx(conn: Connection, watch: CIWatch, before: str, head_sha: str) -> None:
    if watch.head_sha == before and before != head_sha:
        conn.execute(
            "UPDATE channel_ci_watches SET head_sha = ?, results = '{}', version = version + 1 WHERE watch_id = ?",
            (head_sha, watch.watch_id),
        )


def record_ci_tx(conn: Connection, watch: CIWatch, observation: CISnapshot, *, polled: bool) -> bool:
    """Fold only evidence for the selected commit and exact app/check identity."""
    if watch.head_sha != observation.head_sha:
        return False
    results = {} if polled else dict(watch.results)
    for check in observation.checks:
        if check.identity not in watch.request.checks:
            continue
        signed = watch.results.get(check.identity)
        if polled and signed is not None and signed.reset and signed.run_id == check.run_id:
            check = signed
        previous = results.get(check.identity)
        if previous is not None and not check.reset:
            if previous.run_id != check.run_id:
                # Native run IDs do not establish ordering. A complete poll can select the current run.
                check = previous.model_copy(update={"state": "pending"})
            elif previous.reset or (previous.state != "pending" and check.state == "pending"):
                continue
        results[check.identity] = check
    if results != watch.results:
        conn.execute(
            "UPDATE channel_ci_watches SET results = ?, version = version + 1 WHERE watch_id = ?",
            (json.dumps({name: check.model_dump(mode="json") for name, check in results.items()}), watch.watch_id),
        )
    return True
