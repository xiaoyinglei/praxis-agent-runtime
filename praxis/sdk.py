"""Public session lifecycle for embedding the Praxis workspace agent."""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path

from praxis.interfaces import sdk as _runtime
from praxis.interfaces.sdk import (
    CompletionPolicy,
    ConversationBusy,
    Item,
    Limits,
    PermissionMode,
    PermissionPolicy,
    ResumeAction,
    ResumeNotConfirmed,
    Session,
    SessionOptions,
    TurnResult,
    TurnStatus,
    open_reader,
)

__all__ = [
    "CompletionPolicy",
    "ConversationBusy",
    "Item",
    "Limits",
    "PermissionMode",
    "PermissionPolicy",
    "ResumeAction",
    "ResumeNotConfirmed",
    "Session",
    "SessionOptions",
    "TurnResult",
    "TurnStatus",
    "open_controls",
    "open_reader",
    "open_session",
]


@asynccontextmanager
async def open_session(
    workspace: str | Path = ".",
    *,
    thread_id: str | None = None,
    model: str | None = None,
    db_path: Path | None = None,
    policy: PermissionPolicy | None = None,
    mode: PermissionMode | None = None,
    resume_turn_id: str | None = None,
    options: SessionOptions | None = None,
) -> AsyncIterator[Session]:
    """Open an execution session on the current event loop with workspace policy."""
    root = Path(workspace).resolve()
    if options is not None and not isinstance(options, SessionOptions):
        raise TypeError("options must be SessionOptions")
    if resume_turn_id is not None and options is not None:
        raise ValueError("resume uses the stored session options, use resume(extend=...) for extra budget")
    settings = options or SessionOptions()
    ceiling = None
    if resume_turn_id is not None:
        location = _runtime.resolve_resume_location(root, resume_turn_id, db_path=db_path, thread_id=thread_id)
        root, db_path, thread_id = location.workspace, location.db_path, location.thread_id
        ceiling = _runtime.channel_resume_ceiling(root, db_path, resume_turn_id)

    def authorize_discovery() -> None:
        if db_path is not None and resume_turn_id is not None:
            _runtime.channel_resume_ceiling(root, db_path, resume_turn_id)

    declared = _runtime.resolve_declared_policy(root, policy)
    bundle = await _runtime.connect_mcp_servers(
        root,
        policy=declared,
        ceilings=(ceiling,) if ceiling is not None else (),
        authorize_discovery=authorize_discovery if ceiling is not None else None,
    )
    try:
        session = _runtime.open_session(
            root,
            model=model,
            thread_id=thread_id if thread_id is not None else "default",
            db_path=db_path,
            policy=policy,
            mode=mode,
            budget=settings.budget,
            enable_memory=settings.enable_memory,
            enable_delivery=settings.enable_delivery,
            defer_extensions=settings.defer_extensions,
            completion_policy=settings.completion_policy,
            extra_tools=bundle.tools,
            integrations=(bundle,),
            resume_turn_id=resume_turn_id,
        )
    except BaseException:
        await bundle.aclose()
        raise
    try:
        yield session
    finally:
        await session.aclose()


@contextmanager
def open_controls(
    workspace: str | Path = ".",
    *,
    thread_id: str | None = None,
    db_path: Path | None = None,
    turn_id: str | None = None,
) -> Iterator[Session]:
    """Read committed state or issue controls without opening a model connection."""
    root = Path(workspace).resolve()
    if turn_id is not None:
        location = _runtime.resolve_resume_location(root, turn_id, db_path=db_path, thread_id=thread_id)
        root, db_path, thread_id = location.workspace, location.db_path, location.thread_id
    session = _runtime.open_session_controls(
        root, thread_id=thread_id if thread_id is not None else "default", db_path=db_path,
    )
    try:
        session.recover_interrupted()
        yield session
    finally:
        session.close()
