"""Indexed host-job facts. The caller owns the SQLite transaction."""

from __future__ import annotations

import os
import stat
from pathlib import Path
from sqlite3 import Connection, Row

from praxis.protocol.host import HostJob, HostJobConflictError, HostJobInvalidError, HostJobState, HostOperation
from praxis.protocol.items import ItemKind

_JOB_COLUMNS = "job_id, request_key, operation, thread_id, workspace, turn_id, state, rejection"


def _to_job(row: Row) -> HostJob:
    return HostJob(**{name: row[name] for name in _JOB_COLUMNS.split(", ")})


def find_job_tx(conn: Connection, request_key: str, *, payload_hash: str | None = None) -> HostJob | None:
    row = conn.execute(
        f"SELECT {_JOB_COLUMNS}, payload_hash FROM host_jobs WHERE request_key = ?", (request_key,),
    ).fetchone()
    if row is None:
        return None
    if payload_hash is not None and row["payload_hash"] != payload_hash:
        raise HostJobConflictError(f"host request key {request_key!r} already refers to a different payload")
    return _to_job(row)


def get_job_tx(conn: Connection, job_id: int) -> HostJob | None:
    row = conn.execute(f"SELECT {_JOB_COLUMNS} FROM host_jobs WHERE job_id = ?", (job_id,)).fetchone()
    return None if row is None else _to_job(row)


def list_jobs_tx(
    conn: Connection, state: HostJobState, *, after_job_id: int, limit: int,
) -> tuple[HostJob, ...]:
    rows = conn.execute(
        f"SELECT {_JOB_COLUMNS} FROM host_jobs WHERE state = ? AND job_id > ? ORDER BY job_id LIMIT ?",
        (state, after_job_id, limit),
    )
    return tuple(_to_job(row) for row in rows)


def _location_stat(path: Path, *, directory: bool) -> os.stat_result:
    label = "workspace" if directory else "database"
    try:
        info = path.stat(follow_symlinks=False)
    except OSError as exc:
        raise HostJobInvalidError(f"queued {label} is unavailable") from exc
    if not (stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode)):
        raise HostJobInvalidError(f"queued {label} has changed type")
    return info


def _identity(info: os.stat_result) -> str:
    return f"{info.st_dev}:{info.st_ino}"


def check_job_location_tx(conn: Connection, job: HostJob, db_path: Path) -> os.stat_result:
    root = _location_stat(Path(job.workspace), directory=True)
    row = conn.execute(
        "SELECT workspace_identity, database_identity FROM host_job_locations WHERE job_id = ?",
        (job.job_id,),
    ).fetchone()
    if row is None:
        # Older resume requests still have a Turn binding checked by the caller.
        if job.operation == "resume":
            return root
        raise HostJobInvalidError("legacy start has no workspace identity, submit a new request")
    if row[0] != _identity(root):
        raise HostJobInvalidError("queued workspace has been replaced")
    if row[1] != _identity(_location_stat(db_path, directory=False)):
        raise HostJobInvalidError("queued database has been replaced")
    return root


def enqueue_job_tx(
    conn: Connection,
    *,
    db_path: Path,
    request_key: str,
    operation: HostOperation,
    thread_id: str,
    workspace: str,
    turn_id: str | None,
    payload: str,
    payload_hash: str,
) -> HostJob:
    workspace_id = _identity(_location_stat(Path(workspace), directory=True))
    database_id = _identity(_location_stat(db_path, directory=False))
    row = conn.execute(
        "INSERT INTO host_jobs (request_key, operation, thread_id, workspace, turn_id, payload,"
        f" payload_hash, state) VALUES (?, ?, ?, ?, ?, ?, ?, 'queued') RETURNING {_JOB_COLUMNS}",
        (request_key, operation, thread_id, workspace, turn_id, payload, payload_hash),
    ).fetchone()
    conn.execute(
        "INSERT INTO host_job_locations(job_id, workspace_identity, database_identity) VALUES (?, ?, ?)",
        (row["job_id"], workspace_id, database_id),
    )
    return _to_job(row)


def is_queue_head_tx(conn: Connection, job: HostJob, *, resume_only: bool) -> bool:
    operation_filter = " AND operation = 'resume'" if resume_only else ""
    row = conn.execute(
        "SELECT job_id FROM host_jobs WHERE thread_id = ? AND state = 'queued'"
        f"{operation_filter} ORDER BY job_id LIMIT 1",
        (job.thread_id,),
    ).fetchone()
    return row is not None and row["job_id"] == job.job_id


def job_payload_tx(conn: Connection, job_id: int) -> str:
    row = conn.execute("SELECT payload FROM host_jobs WHERE job_id = ?", (job_id,)).fetchone()
    assert row is not None
    return str(row["payload"])


def set_job_state_tx(
    conn: Connection, job: HostJob, state: HostJobState, *, turn_id: str | None, rejection: str | None = None,
) -> HostJob:
    row = conn.execute(
        f"UPDATE host_jobs SET state = ?, turn_id = ?, rejection = ? WHERE job_id = ? AND state = ?"
        f" RETURNING {_JOB_COLUMNS}",
        (state, turn_id, rejection, job.job_id, job.state),
    ).fetchone()
    assert row is not None
    return _to_job(row)


def paused_host_turn_ids_tx(conn: Connection, after_turn_id: str, limit: int) -> tuple[str, ...]:
    return tuple(
        row["turn_id"] for row in conn.execute(
            "SELECT turn_id FROM turns WHERE status = 'paused' AND turn_id > ? AND EXISTS ("
            " SELECT 1 FROM host_jobs WHERE host_jobs.turn_id = turns.turn_id"
            " AND host_jobs.state IN ('accepted', 'finished')"
            ") ORDER BY turn_id LIMIT ?",
            (after_turn_id, limit),
        )
    )


def host_owns_pause_tx(conn: Connection, turn_id: str, pause_seq: int) -> bool:
    # Initial start creates a RUNNING turn without a status item. Every later
    # RUNNING interval follows an exact status item, the resume request's epoch.
    prior = conn.execute(
        "SELECT seq, json_extract(payload, '$.to') AS status FROM items"
        " WHERE turn_id = ? AND kind = ? AND seq < ? ORDER BY seq DESC LIMIT 2",
        (turn_id, ItemKind.TURN_STATUS, pause_seq),
    ).fetchall()
    if not prior:
        operation, source_seq = "start", None
    elif len(prior) == 2 and prior[0]["status"] == "running":
        operation, source_seq = "resume", prior[1]["seq"]
    else:
        return False
    return conn.execute(
        "SELECT 1 FROM host_jobs WHERE turn_id = ? AND state IN ('accepted', 'finished')"
        " AND operation = ? AND CASE WHEN operation = 'resume' THEN json_extract(payload, '$.status_seq') END IS ?",
        (turn_id, operation, source_seq),
    ).fetchone() is not None
