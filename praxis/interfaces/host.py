"""Detached POSIX worker. Execution and recovery go through the Praxis SDK."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import signal
import threading
import time
from collections.abc import Callable
from dataclasses import replace
from logging.handlers import RotatingFileHandler
from pathlib import Path
from uuid import UUID

from praxis.interfaces.host_process import HostPaths, HostRecord, host_status, process_identity
from praxis.interfaces.sdk import (
    ChannelForbiddenError,
    Channels,
    HostJob,
    HostJobs,
    ModelResponse,
    ScriptedAdapter,
    Session,
    connect_mcp_servers,
    load_scripted_responses,
    open_channels,
    open_session,
    open_session_controls,
    resolve_declared_policy,
)

logger = logging.getLogger(__name__)

_POLL = 0.15
_HEARTBEAT = 1.0
_PAGE = 32
_PARALLEL = 4
_SHUTDOWN_GRACE = 8.0


def _channel_worker_exited(task: asyncio.Task[None]) -> None:
    if not task.cancelled() and (error := task.exception()) is not None:
        logger.error("%s stopped (%s)", task.get_name(), type(error).__name__)


class ReadyPipe:
    def __init__(self, fd: int) -> None:
        self.fd = fd

    def send(self, outcome: str, **fields: object) -> None:
        if self.fd < 0:
            return
        fd, self.fd = self.fd, -1
        try:
            # One write smaller than PIPE_BUF. Losing the caller never stops the worker.
            data = json.dumps({"outcome": outcome, **fields}, ensure_ascii=False).encode()
            os.write(fd, data)
        except BrokenPipeError:
            pass
        finally:
            os.close(fd)


async def _run_job(
    ledger: HostJobs, db: Path, job: HostJob, model: str | None,
    script: list[ModelResponse] | None, scripted_delay: float, stopping: Callable[[], bool],
    memory_workspace: Path | None = None, tool_mode: str = "auto",
) -> None:
    with ledger.claim_queued(job) as ownership:
        if ownership is None or stopping():
            return
        workspace = Path(job.workspace)
        bundle = session = None
        try:
            try:
                ceiling = ledger.job_ceiling(job)
                adapter = None
                if script is not None:
                    offset = 0
                    if job.turn_id is not None:
                        controls = open_session_controls(workspace, thread_id=job.thread_id, db_path=db, read_only=True)
                        try:
                            offset = controls.model_response_count(job.turn_id)
                        finally:
                            controls.close()
                    adapter = ScriptedAdapter(script[offset:], delay_seconds=scripted_delay)
                policy = resolve_declared_policy(workspace, None)
                if ceiling is None:
                    bundle = await connect_mcp_servers(workspace, policy=policy)
                else:
                    def authorize_discovery() -> None:
                        ledger.job_ceiling(job)

                    bundle = await connect_mcp_servers(
                        workspace, policy=policy, ceilings=(ceiling,), authorize_discovery=authorize_discovery,
                    )
                session = open_session(
                    workspace, adapter, model=model, thread_id=job.thread_id, db_path=db, resume_turn_id=job.turn_id,
                    run_sweep=False, extra_tools=bundle.tools, integrations=(bundle,),
                    tool_mode=tool_mode, enable_memory=workspace == memory_workspace, consume_memory=False,
                )
            except (ChannelForbiddenError, KeyError, ValueError) as exc:
                if not stopping():
                    ledger.reject_queued(job, ownership, f"assembly_failed: {str(exc)[:500]}")
                    logger.warning("job=%s rejected during assembly: %s", job.job_id, exc)
                return
            if stopping():
                return
            result = await HostJobs(session).run_claimed(job.job_id, ownership)
            if result.state != "queued":
                logger.info(
                    "job=%s thread=%s turn=%s state=%s",
                    result.job_id, result.thread_id, result.turn_id, result.state,
                )
        finally:
            if session is not None:
                await session.aclose()
            elif bundle is not None:
                await bundle.aclose()


async def _serve(
    args: argparse.Namespace, paths: HostPaths, record: HostRecord, ready: ReadyPipe,
    stop: threading.Event,
) -> None:
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, stop.set)
    script = load_scripted_responses(args.scripted) if args.scripted is not None else None
    controls = open_session_controls(args.workspace, thread_id="default", db_path=paths.db)
    pending: dict[str, asyncio.Task[None]] = {}
    memory_session: Session | None = None
    channels: Channels | None = None
    channel_tasks: list[asyncio.Task[None]] = []
    request = paths.stop_request(record.generation)

    def stopping() -> bool:
        return stop.is_set() or request.exists()

    try:
        interrupted = controls.recover_interrupted()
        if interrupted:
            logger.info("recovered interrupted turns: %s", interrupted)
        ledger = HostJobs(controls)
        if script is None or args.enable_memory:
            adapter = ScriptedAdapter(script, delay_seconds=args.scripted_delay) if script is not None else None
            runtime = open_session(
                args.workspace, adapter, model=args.model, db_path=paths.db, thread_id="default", tools=(),
                run_sweep=False, enable_memory=args.enable_memory, tool_mode=args.tool_mode,
            )
            if args.enable_memory:
                memory_session = runtime
            else:
                await runtime.aclose()
        channels = open_channels(args.workspace, db_path=paths.db)
        channel_tasks = [
            asyncio.create_task(channels.outbox.serve(stopping), name="channel outbox"),
            asyncio.create_task(channels.ci.serve(stopping), name="channel CI"),
        ]
        for channel_task in channel_tasks:
            channel_task.add_done_callback(_channel_worker_exited)
        paths.write(record)
        ready.send("ready", generation=record.generation, pid=record.pid)
        queue_after = accepted_after = 0
        approval_after = ""
        heartbeat = time.monotonic()
        if memory_session is not None and not stopping():
            memory_session.wake_host_memory()
        while not stopping():
            if time.monotonic() - heartbeat >= _HEARTBEAT:
                paths.write(replace(record, heartbeat_at=time.time()))
                heartbeat = time.monotonic()
                interrupted = controls.recover_interrupted()
                if interrupted:
                    logger.info("recovered interrupted turns: %s", interrupted)
                if memory_session is not None and not stopping():
                    memory_session.wake_host_memory()
            for thread_id, task in list(pending.items()):
                if task.done():
                    del pending[thread_id]
                    try:
                        task.result()
                    except asyncio.CancelledError:
                        logger.info("host job cancelled in thread %s", thread_id)
                    except Exception:
                        logger.exception("host job failed in thread %s", thread_id)
                        controls.recover_interrupted()
            approval_after = ledger.enqueue_ready_approvals(after_turn_id=approval_after, limit=_PAGE)
            accepted_after = ledger.reconcile_accepted(after_job_id=accepted_after, limit=_PAGE)
            if len(pending) < _PARALLEL:
                jobs = ledger.list("queued", after_job_id=queue_after, limit=_PAGE)
                for job in jobs:
                    if stopping():
                        break
                    queue_after = job.job_id
                    if job.thread_id not in pending and ledger.is_dispatchable(job):
                        pending[job.thread_id] = asyncio.create_task(
                            _run_job(
                                ledger, paths.db, job, args.model, script, args.scripted_delay, stopping,
                                tool_mode=args.tool_mode,
                                memory_workspace=memory_session.workspace if memory_session is not None else None,
                            ),
                        )
                        if len(pending) == _PARALLEL:
                            break
                else:
                    if len(jobs) < _PAGE:
                        queue_after = 0
            await asyncio.sleep(_POLL)
    finally:
        try:
            if ready.fd < 0:
                stop.set()
                paths.write(replace(record, state="stopping", heartbeat_at=time.time()))
        finally:
            try:
                for task in pending.values():
                    task.cancel()
                for channel_task in channel_tasks:
                    channel_task.cancel()
                try:
                    if memory_session is not None:
                        await memory_session.aclose()
                finally:
                    await asyncio.gather(*pending.values(), return_exceptions=True)
                    await asyncio.gather(*channel_tasks, return_exceptions=True)
            finally:
                if channels is not None:
                    channels.close()
                controls.close()
                request.unlink(missing_ok=True)


def _watch_shutdown(
    paths: HostPaths, record: HostRecord, stop: threading.Event, done: threading.Event,
) -> None:
    # The CLI request must arm the deadline even if the event loop is stuck.
    request = paths.stop_request(record.generation)
    while not stop.is_set() and not request.exists():
        if done.wait(_POLL):
            return
    stop.set()
    if done.wait(_SHUTDOWN_GRACE):
        return
    try:
        paths.write(replace(
            record, state="error", exited_at=time.time(), exit_code=-signal.SIGKILL, error_code="shutdown_timeout",
        ))
    finally:
        os.kill(os.getpid(), signal.SIGKILL)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--db-path", type=Path, required=True)
    parser.add_argument("--generation", type=lambda token: UUID(token).hex, required=True)
    parser.add_argument("--ready-fd", type=int, required=True)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--model")
    selection.add_argument("--scripted", type=Path)
    parser.add_argument("--scripted-delay", type=float, default=0.0)
    parser.add_argument("--tool-mode", choices=("auto", "full"), default="auto")
    parser.add_argument("--enable-memory", action="store_true")
    args = parser.parse_args()
    ready = ReadyPipe(args.ready_fd)
    os.set_inheritable(args.ready_fd, False)
    paths = HostPaths.resolve(args.workspace, args.db_path)
    deadline = time.monotonic() + 8
    try:
        paths.db.parent.mkdir(parents=True, exist_ok=True)
        while True:
            lock = paths.try_lock()
            if lock is not None:
                break
            status = host_status(paths)
            if status["state"] in ("running", "stopping"):
                ready.send("already-running", generation=status["generation"], pid=status["pid"])
                return 0
            if time.monotonic() >= deadline:
                ready.send("error", error_code="owner_not_ready")
                return 1
            time.sleep(0.05)
    except OSError as exc:
        ready.send("error", error_code="lock_failed", message=str(exc)[:500])
        return 1

    # Keep the successful flock open until the operating system exits the process.
    identity = process_identity(os.getpid())
    if identity is None:
        ready.send("error", error_code="process_identity_unavailable")
        return 1
    os.pwrite(lock, args.generation.encode("ascii"), 0)
    now = time.time()
    record = HostRecord(args.generation, os.getpid(), identity, now, now)
    code, error = 0, None
    stop, done = threading.Event(), threading.Event()
    watchdog = threading.Thread(target=_watch_shutdown, args=(paths, record, stop, done), daemon=True)
    watchdog.start()
    try:
        handler = RotatingFileHandler(paths.path("log"), maxBytes=1_000_000, backupCount=3, encoding="utf-8")
        logging.basicConfig(level=logging.INFO, handlers=[handler], format="%(asctime)s %(levelname)s %(message)s")
        asyncio.run(_serve(args, paths, record, ready, stop))
    except Exception as exc:
        code, error = 1, "startup_failed" if ready.fd >= 0 else "worker_failed"
        logger.exception("worker generation %s exited with an error", record.generation)
        ready.send("error", error_code=error, message=str(exc)[:500])
    finally:
        try:
            paths.write(replace(
                record, state="error" if code else "stopped", heartbeat_at=time.time(), exited_at=time.time(),
                exit_code=code, error_code=error,
            ))
        finally:
            done.set()
    return code


if __name__ == "__main__":
    raise SystemExit(main())
