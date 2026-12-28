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
    ToolPreview,
    TurnResult,
    TurnStatus,
    open_reader,
    preview_tools,
)
from praxis.protocol.messages import ToolCall, ToolError, ToolResult
from praxis.protocol.tools import ToolDefinition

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
    "ToolCall",
    "ToolDefinition",
    "ToolError",
    "ToolPreview",
    "ToolResult",
    "TurnResult",
    "TurnStatus",
    "open_controls",
    "open_reader",
    "open_session",
    "preview_tools",
]


@asynccontextmanager
async def open_session(
    workspace: str | Path = ".",
    *,
    thread_id: str | None = None,
    model: str | None = None,
    scripted: Path | None = None,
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
    if scripted is not None and model is not None:
        raise ValueError("choose one of scripted and model")
    adapter = _runtime.ScriptedAdapter(_runtime.load_scripted_responses(scripted)) if scripted is not None else None
    settings = options or SessionOptions()
    if resume_turn_id is not None:
        location = _runtime.resolve_resume_location(root, resume_turn_id, db_path=db_path, thread_id=thread_id)
        root, db_path, thread_id = location.workspace, location.db_path, location.thread_id
    session, _ = await _runtime.open_connected_session(
        root,
        thread_id=thread_id if thread_id is not None else "default",
        model=model,
        adapter=adapter,
        db_path=db_path,
        policy=policy,
        mode=mode,
        resume_turn_id=resume_turn_id,
        options=settings,
    )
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
