"""Persist work for the host and admit it through Session's existing driver."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from functools import partial
from hashlib import sha256
from pathlib import Path
from sqlite3 import Connection
from typing import Literal

from pydantic import ValidationError

from praxis.core.approvals import ready_approvals
from praxis.core.execution import ExecutionIdentityError, resolve_execution_location_tx
from praxis.core.locks import ThreadBusy, ThreadExecutionLock, thread_execution_lock
from praxis.core.resolutions import RESOLUTION_PAUSES
from praxis.core.session import (
    ApprovalSnapshotChangedError,
    ConversationBusy,
    ResumeNotConfirmed,
    Session,
    validate_budget_extension,
)
from praxis.core.statemachine import IllegalTransition, TurnStatus
from praxis.protocol.attachments import draft_job_key
from praxis.protocol.budget import BUDGET_CONTENTION_REASON
from praxis.protocol.channels import CHANNEL_INPUT_KEY, ChannelForbiddenError
from praxis.protocol.completion import COMPLETION_RETRY_REASONS
from praxis.protocol.host import (
    DraftStart,
    HostJob,
    HostJobInvalidError,
    HostJobState,
    HostOperation,
    ResumeInput,
    StartInput,
)
from praxis.protocol.items import ItemKind
from praxis.protocol.json import JsonValue, canonical_json
from praxis.protocol.policy import PermissionPolicy
from praxis.store.approval_state import read_approval_pause_tx
from praxis.store.channels import (
    ChannelInput,
    RegisteredSource,
    check_input_revision_tx,
    input_tx,
    live_input_source_tx,
    turn_source_tx,
)
from praxis.store.host import (
    check_job_location_tx,
    enqueue_job_tx,
    find_job_tx,
    get_job_tx,
    host_owns_pause_tx,
    is_queue_head_tx,
    job_payload_tx,
    list_jobs_tx,
    paused_host_turn_ids_tx,
    set_job_state_tx,
)
from praxis.store.log import ItemEntry, ensure_thread_tx
from praxis.store.turns import Turn, get_turn_tx, last_status_reason_tx, last_status_seq_tx, thread_has_status_tx


class HostJobs:
    """Queue using a controls Session and admit using a matching execution Session.

    The list is database-wide and ordered by arrival. Lookups and execution
    require the Session to match the job's persisted thread and workspace.
    """

    def __init__(self, session: Session) -> None:
        self._session = session
        self._store = session.store

    def owns_pause(self, turn_id: str, status_seq: int) -> bool:
        return self._store.snapshot(lambda conn: host_owns_pause_tx(conn, turn_id, status_seq))

    def enqueue_start(self, request_key: str, text: str) -> HostJob:
        return self._store.transact(lambda conn: self.enqueue_start_tx(conn, request_key, text))

    def enqueue_start_tx(self, conn: Connection, request_key: str, text: str) -> HostJob:
        """Enqueue within the caller's transaction, including external delivery facts."""
        if not isinstance(text, str):
            raise HostJobInvalidError("host start text must be a string")
        return self._enqueue_tx(conn, request_key, "start", canonical_json(text))

    def enqueue_draft(self, revision: int) -> HostJob:
        """Queue the same explicit draft revision only once."""
        key = draft_job_key(self._session.thread_id, revision)
        payload = canonical_json(DraftStart(draft_revision=revision).model_dump())
        digest = self._payload_hash("start", self._session.thread_id, str(self._session.workspace), None, payload)
        existing = self._store.snapshot(lambda conn: find_job_tx(conn, key, payload_hash=digest))
        if existing is not None:
            self._check_job_identity(existing)
            return existing
        self._session.draft_input(revision)
        return self._store.transact(lambda conn: self._enqueue_tx(conn, key, "start", payload))

    def enqueue_resume(
        self,
        request_key: str,
        turn_id: str,
        *,
        status_seq: int,
        confirm: bool = False,
        approval_request_seq: int | None = None,
        reconcile: Mapping[str, Literal["ok", "failed"]] | None = None,
        resolutions: Mapping[str, str] | None = None,
        extend: Mapping[str, int] | None = None,
    ) -> HostJob:
        return self._store.transact(lambda conn: self.enqueue_resume_tx(
            conn, request_key, turn_id, status_seq=status_seq, confirm=confirm,
            approval_request_seq=approval_request_seq, reconcile=reconcile, extend=extend,
            resolutions=resolutions,
        ))

    def enqueue_resume_tx(
        self,
        conn: Connection,
        request_key: str,
        turn_id: str,
        *,
        status_seq: int,
        confirm: bool = False,
        approval_request_seq: int | None = None,
        reconcile: Mapping[str, Literal["ok", "failed"]] | None = None,
        resolutions: Mapping[str, str] | None = None,
        extend: Mapping[str, int] | None = None,
    ) -> HostJob:
        """Bind explicit resume input to the exact status item observed by the caller."""
        if not isinstance(turn_id, str) or not turn_id:
            raise HostJobInvalidError("host resume requires a turn ID")
        try:
            payload = ResumeInput(
                status_seq=status_seq, confirm=confirm, approval_request_seq=approval_request_seq,
                reconcile=dict(reconcile or {}), extend=dict(extend or {}), resolutions=dict(resolutions or {}),
            )
            if payload.extend:
                validate_budget_extension(turn_id, payload.extend)
        except ValueError as exc:
            raise HostJobInvalidError(str(exc)) from exc
        encoded = canonical_json(payload.model_dump(exclude=set() if payload.resolutions else {"resolutions"}))
        return self._enqueue_tx(conn, request_key, "resume", encoded, turn_id, payload)

    @staticmethod
    def _approval_key(turn_id: str, pause_seq: int, request_seq: int) -> str:
        return f"host:approval:{turn_id}:{pause_seq}:{request_seq}"

    def enqueue_approval(self, turn_id: str, pause_seq: int, request_seq: int) -> HostJob:
        """Observe or enqueue the same exact approval job the worker discovers."""
        return self.enqueue_resume(
            self._approval_key(turn_id, pause_seq, request_seq), turn_id,
            status_seq=pause_seq, approval_request_seq=request_seq,
        )

    def _enqueue_tx(
        self,
        conn: Connection,
        request_key: str,
        operation: HostOperation,
        payload: str,
        turn_id: str | None = None,
        resume: ResumeInput | None = None,
    ) -> HostJob:
        if not isinstance(request_key, str) or not request_key.strip() or "\x00" in request_key:
            raise HostJobInvalidError("host request key must be nonempty text without NUL bytes")
        thread_id = self._session.thread_id
        workspace = str(self._session.workspace)
        digest = self._payload_hash(operation, thread_id, workspace, turn_id, payload)
        previous = find_job_tx(conn, request_key, payload_hash=digest)
        if previous is not None:
            return previous
        if resume is None:
            try:
                self._session.check_root_thread_tx(conn)
            except ValueError as exc:
                raise HostJobInvalidError(str(exc)) from exc
            ensure_thread_tx(conn, thread_id)
        else:
            assert turn_id is not None
            self._validate_resume_target_tx(conn, get_turn_tx(conn, turn_id), resume)
        return enqueue_job_tx(
            conn, db_path=self._store.db_path, request_key=request_key, operation=operation, thread_id=thread_id,
            workspace=workspace, turn_id=turn_id, payload=payload, payload_hash=digest,
        )

    @staticmethod
    def _payload_hash(
        operation: HostOperation, thread_id: str, workspace: str, turn_id: str | None, payload: str,
    ) -> str:
        identity = canonical_json([operation, thread_id, workspace, turn_id, payload])
        return sha256(identity.encode("utf-8")).hexdigest()

    def enqueue_ready_approvals(self, *, after_turn_id: str, limit: int) -> str:
        """Queue recorded decisions for host-owned execution intervals, in bounded pages."""
        candidates = self._store.snapshot(lambda conn: paused_host_turn_ids_tx(conn, after_turn_id, limit))
        for turn_id in candidates:
            self._store.transact(partial(self._queue_approval_tx, turn_id=turn_id))
        return candidates[-1] if len(candidates) == limit else ""

    def _queue_approval_tx(self, conn: Connection, turn_id: str) -> None:
        turn = get_turn_tx(conn, turn_id)
        if turn is None or turn.status != TurnStatus.PAUSED:
            return
        for decision in ready_approvals(turn, read_approval_pause_tx(conn, turn_id)):
            if not host_owns_pause_tx(conn, turn_id, decision.pause_seq):
                return
            try:
                location = resolve_execution_location_tx(conn, turn, self._store.db_path)
            except ExecutionIdentityError:
                return
            workspace = str(location.workspace)
            key = self._approval_key(turn_id, decision.pause_seq, decision.request_seq)
            payload = ResumeInput(
                status_seq=decision.pause_seq, approval_request_seq=decision.request_seq, reconcile={}, extend={},
            )
            encoded = canonical_json(payload.model_dump(exclude={"resolutions"}))
            digest = self._payload_hash("resume", turn.thread_id, workspace, turn_id, encoded)
            if find_job_tx(conn, key, payload_hash=digest) is None:
                enqueue_job_tx(
                    conn, db_path=self._store.db_path, request_key=key, operation="resume",
                    thread_id=turn.thread_id, workspace=workspace,
                    turn_id=turn_id, payload=encoded, payload_hash=digest,
                )

    def reconcile_accepted(self, *, after_job_id: int, limit: int) -> int:
        """Close jobs whose executions settled, including those the recovery sweep interrupted."""
        jobs = self.list("accepted", after_job_id=after_job_id, limit=limit)
        for job in jobs:
            self._finish(job)
        return jobs[-1].job_id if len(jobs) == limit else 0

    def _validate_resume_target_tx(
        self, conn: Connection, turn: Turn | None, resume: ResumeInput, *, job: HostJob | None = None,
    ) -> None:
        thread_id = job.thread_id if job is not None else self._session.thread_id
        workspace = Path(job.workspace) if job is not None else self._session.workspace
        if turn is None or turn.thread_id != thread_id:
            raise HostJobInvalidError("resume turn does not belong to this thread")
        if turn.status not in (TurnStatus.PAUSED, TurnStatus.INTERRUPTED) or (
            last_status_seq_tx(conn, turn) != resume.status_seq
        ):
            raise HostJobInvalidError("resume epoch is stale or no longer resumable")
        location = resolve_execution_location_tx(conn, turn, self._store.db_path)
        if location.workspace != workspace:
            raise HostJobInvalidError("resume job has a different execution workspace")
        if resume.resolutions and (
            resume.confirm or resume.reconcile or resume.extend or resume.approval_request_seq is not None
            or last_status_reason_tx(conn, turn) not in RESOLUTION_PAUSES
        ):
            raise HostJobInvalidError("resolve unresolved actions at their original pause, separately")
        if turn.status == TurnStatus.INTERRUPTED:
            if not resume.confirm or resume.approval_request_seq is not None:
                raise HostJobInvalidError("an interrupted epoch requires explicit confirmation")
            return
        if resume.confirm:
            raise HostJobInvalidError("confirmation requires an interrupted epoch")
        if resume.approval_request_seq is not None:
            if resume.reconcile or resume.extend:
                raise HostJobInvalidError("durable approval work must be resumed separately")
            pause_items = read_approval_pause_tx(conn, turn.turn_id)
            if not any(
                approval.request_seq == resume.approval_request_seq for approval in ready_approvals(turn, pause_items)
            ):
                raise HostJobInvalidError("approval has no unconsumed decision in this pause")
        elif (
            not resume.reconcile and not resume.resolutions and not resume.extend
            and last_status_reason_tx(conn, turn) not in (BUDGET_CONTENTION_REASON, *COMPLETION_RETRY_REASONS)
        ):
            raise HostJobInvalidError(
                "a paused turn requires reconciliation, a budget extension or a recorded decision"
            )

    def get(self, request_key: str) -> HostJob | None:
        job = self._store.snapshot(lambda conn: find_job_tx(conn, request_key))
        if job is not None:
            self._check_job_identity(job)
        return job

    def list(self, state: HostJobState, *, after_job_id: int = 0, limit: int = 100) -> tuple[HostJob, ...]:
        if limit <= 0 or after_job_id < 0:
            raise HostJobInvalidError("host job list requires a positive limit and nonnegative cursor")
        return self._store.snapshot(lambda conn: list_jobs_tx(conn, state, after_job_id=after_job_id, limit=limit))

    def _job(self, job_id: int) -> HostJob:
        job = self._store.snapshot(lambda conn: get_job_tx(conn, job_id))
        if job is None:
            raise HostJobInvalidError(f"unknown host job: {job_id!r}")
        self._check_job_identity(job)
        return job

    def _check_job_identity(self, job: HostJob) -> None:
        if job.thread_id != self._session.thread_id or job.workspace != str(self._session.workspace):
            raise HostJobInvalidError("job belongs to a different execution thread or workspace")

    async def run(self, job_id: int, *, ceiling: PermissionPolicy | None = None) -> HostJob:
        """Try one job under the existing execution claim. Busy work remains durable."""
        job = self._job(job_id)
        if job.state == "accepted":
            return self._finish(job)
        if job.state != "queued":
            return job
        with self.claim_queued(job) as ownership:
            if ownership is None:
                return self._job(job_id)
            return await self.run_claimed(job_id, ownership, ceiling=ceiling)

    def is_dispatchable(self, job: HostJob) -> bool:
        """Check the observed queue head before spending a dispatch slot on it."""
        def eligible(conn: Connection) -> bool:
            current = get_job_tx(conn, job.job_id)
            return (
                current == job and job.state == "queued"
                and not thread_has_status_tx(conn, job.thread_id, TurnStatus.RUNNING)
                and self._eligible_head_tx(conn, job)
            )

        return self._store.snapshot(eligible)

    def _job_source_tx(self, conn: Connection, job: HostJob) -> tuple[ChannelInput | None, RegisteredSource | None]:
        if job.operation == "start":
            input_ = input_tx(conn, job.job_id, key="job_id")
            if input_ is None:
                return None, None
            source = live_input_source_tx(conn, input_, job.workspace, job.thread_id)
            return input_, source
        turn = get_turn_tx(conn, job.turn_id) if job.turn_id is not None else None
        resumed_source = turn_source_tx(conn, turn.binding, job.workspace, job.thread_id) if turn is not None else None
        return None, resumed_source

    def job_ceiling(self, job: HostJob) -> PermissionPolicy | None:
        """Validate the source before assembling tools or a model for this job."""
        _, source = self._store.snapshot(lambda conn: self._job_source_tx(conn, job))
        return source.registration.ceiling if source is not None else None

    @contextmanager
    def claim_queued(self, job: HostJob) -> Iterator[ThreadExecutionLock | None]:
        """Hold a queued job's verified thread claim across trusted runtime assembly."""
        if not self.is_dispatchable(job):
            yield None
            return
        try:
            expected_root = self._store.snapshot(lambda conn: self._preflight_tx(conn, job))
            ownership = thread_execution_lock(Path(job.workspace), job.thread_id, expected_root=expected_root)
        except (
            HostJobInvalidError, ExecutionIdentityError, ValidationError, FileNotFoundError, NotADirectoryError,
        ) as exc:
            self._reject_if_queued(job, str(exc))
            yield None
            return
        except ThreadBusy:
            yield None
            return
        with ownership:
            if not self.is_dispatchable(job):
                yield None
                return
            try:
                self._store.snapshot(lambda conn: self._preflight_tx(conn, job))
                self.job_ceiling(job)
            except (ChannelForbiddenError, HostJobInvalidError, ExecutionIdentityError, ValidationError) as exc:
                self.reject_queued(job, ownership, str(exc))
                yield None
                return
            yield ownership

    def _preflight_tx(self, conn: Connection, job: HostJob) -> os.stat_result:
        root = check_job_location_tx(conn, job, self._store.db_path)
        if job.operation == "resume":
            assert job.turn_id is not None
            resume = ResumeInput.model_validate_json(job_payload_tx(conn, job.job_id))
            self._validate_resume_target_tx(conn, get_turn_tx(conn, job.turn_id), resume, job=job)
        return root

    def reject_queued(self, job: HostJob, ownership: ThreadExecutionLock, reason: str) -> HostJob:
        """Record deterministic preparation failure without creating an execution turn."""
        ownership.check(Path(job.workspace), job.thread_id)
        return self._reject_if_queued(job, reason)

    def _reject_if_queued(self, job: HostJob, reason: str) -> HostJob:
        """An unavailable root cannot be locked. Only reject the unchanged queue entry."""
        def reject(conn: Connection) -> HostJob:
            current = get_job_tx(conn, job.job_id)
            if current is None or (current.workspace, current.thread_id) != (job.workspace, job.thread_id):
                raise HostJobInvalidError("job does not belong to this execution claim")
            if current != job or current.state != "queued":
                return current
            return set_job_state_tx(
                conn, current, "rejected", turn_id=current.turn_id, rejection=reason,
            )

        return self._store.transact(reject)

    async def run_claimed(
        self, job_id: int, ownership: ThreadExecutionLock, *, ceiling: PermissionPolicy | None = None,
    ) -> HostJob:
        ownership.check(self._session.workspace, self._session.thread_id)
        job = self._job(job_id)
        if job.state == "accepted":
            return self._finish(job)
        if job.state != "queued" or not self._store.snapshot(lambda conn: self._eligible_head_tx(conn, job)):
            return job
        try:
            self.job_ceiling(job)
        except ChannelForbiddenError as exc:
            return self.reject_queued(job, ownership, str(exc))
        # The persisted channel ceiling is restored by Session; another host
        # ceiling, if supplied by a trusted caller, still narrows execution.
        with self._session.host_permissions(ownership, ceiling) as refresh_permissions:
            return await self._run_queued(job, ownership, refresh_permissions)

    @staticmethod
    def _eligible_head_tx(conn: Connection, job: HostJob) -> bool:
        # A resumable turn prevents new starts. Its resume can bypass blocked
        # starts, with FIFO preserved among the eligible resume requests.
        resume_only = thread_has_status_tx(conn, job.thread_id, TurnStatus.PAUSED, TurnStatus.INTERRUPTED)
        return is_queue_head_tx(conn, job, resume_only=resume_only)

    async def _run_queued(
        self, job: HostJob, ownership: ThreadExecutionLock, refresh_permissions: Callable[[], None],
    ) -> HostJob:
        payload = self._store.snapshot(lambda conn: job_payload_tx(conn, job.job_id))
        try:
            if job.operation == "start":
                start = StartInput.model_validate_json(payload).root
                message = (
                    ItemEntry(ItemKind.USER_MESSAGE, {"text": start}) if isinstance(start, str)
                    else self._session.draft_input(start.draft_revision, queued=True)
                )
                binding = self._session.submission_binding(ownership)
                accepted = self._store.transact(
                    lambda conn: self._admit_start(conn, job, message, binding, ownership)
                )
                if accepted.state == "queued":
                    return accepted
                assert accepted.turn_id is not None
                refresh_permissions()
                await self._session.drive_owned(accepted.turn_id, ownership)
            else:
                await self._resume(job, payload, ownership, refresh_permissions)
        except (ConversationBusy, ApprovalSnapshotChangedError):
            return self._job(job.job_id)
        except (ChannelForbiddenError, ValueError, ResumeNotConfirmed, IllegalTransition) as exc:
            current = self._job(job.job_id)
            if current.state != "queued" or isinstance(exc, ValidationError):
                raise
            rejection = str(exc)
            return self._store.transact(
                lambda conn: set_job_state_tx(conn, current, "rejected", turn_id=current.turn_id, rejection=rejection)
            )
        return self._finish(self._job(job.job_id))

    def _admit_start(
        self,
        conn: Connection,
        job: HostJob,
        message: ItemEntry,
        binding: Mapping[str, JsonValue],
        ownership: ThreadExecutionLock,
    ) -> HostJob:
        if thread_has_status_tx(conn, job.thread_id, TurnStatus.RUNNING, TurnStatus.PAUSED, TurnStatus.INTERRUPTED):
            return job
        check_job_location_tx(conn, job, self._store.db_path)
        input_ = input_tx(conn, job.job_id, key="job_id")
        if input_ is not None:
            check_input_revision_tx(conn, input_, job.workspace, job.thread_id)
            binding = {**binding, CHANNEL_INPUT_KEY: input_.input_id}
            message = ItemEntry(message.kind, {**message.payload, CHANNEL_INPUT_KEY: input_.input_id})
        turn_id = self._session.create_submission_tx(conn, message, binding, ownership)
        return set_job_state_tx(conn, job, "accepted", turn_id=turn_id)

    async def _resume(
        self, job: HostJob, payload: str, ownership: ThreadExecutionLock, refresh_permissions: Callable[[], None],
    ) -> None:
        turn_id = job.turn_id
        assert turn_id is not None
        resume = ResumeInput.model_validate_json(payload)

        def validate(conn: Connection, turn: Turn | None) -> None:
            check_job_location_tx(conn, job, self._store.db_path)
            self._validate_resume_target_tx(conn, turn, resume)
            if thread_has_status_tx(conn, job.thread_id, TurnStatus.RUNNING):
                raise ConversationBusy("thread already has a running turn")

        self._store.snapshot(lambda conn: validate(conn, get_turn_tx(conn, turn_id)))

        def prepare(conn: Connection, turn: Turn) -> None:
            validate(conn, turn)
            set_job_state_tx(conn, job, "accepted", turn_id=turn_id)

        await self._session.resume_owned(
            turn_id, ownership, confirm=resume.confirm, reconcile=resume.reconcile, extend=resume.extend,
            resolutions=resume.resolutions,
            approval_request_seq=resume.approval_request_seq,
            approval_pause_seq=resume.status_seq if resume.approval_request_seq is not None else None,
            prepare_admission=prepare, refresh_admitted_permissions=refresh_permissions,
        )

    def _finish(self, job: HostJob) -> HostJob:
        """Recover the request through its linked turn, without dispatching it again."""
        assert job.state == "accepted" and job.turn_id is not None
        turn_id = job.turn_id

        def finish(conn: Connection) -> HostJob:
            current = get_job_tx(conn, job.job_id)
            assert current is not None
            if current.state != "accepted":
                return current
            turn = get_turn_tx(conn, turn_id)
            if turn is None or turn.thread_id != job.thread_id:
                raise HostJobInvalidError("accepted job has no matching execution turn")
            if turn.status == TurnStatus.RUNNING:
                return job
            return set_job_state_tx(conn, job, "finished", turn_id=turn_id)

        return self._store.transact(finish)
