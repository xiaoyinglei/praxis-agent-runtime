"""Public session lifecycle for embedding the Praxis workspace agent."""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import Literal, Protocol

from praxis.interfaces import sdk as _runtime
from praxis.interfaces.sdk import (
    CheckpointPreview,
    CompletionPolicy,
    ConversationBusy,
    DeliveryPreview,
    Item,
    Limits,
    PermissionMode,
    PermissionPolicy,
    PublicationRequest,
    ReadyApproval,
    ResumeAction,
    ResumeNotConfirmed,
    Session,
    SessionOptions,
    ToolPreview,
    Turn,
    TurnResult,
    TurnStatus,
    VerifyReport,
    WorkspaceCheckpoint,
    open_reader,
    preview_tools,
)
from praxis.protocol.messages import ToolCall, ToolError, ToolResult
from praxis.protocol.tools import ToolDefinition
from praxis.protocol.workspaces import TurnReviewFile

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
    "SessionControls",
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


class SessionControls(Protocol):
    """Committed history, control requests and explicit operator actions without a model.

    Use open_session to submit new input or continue a model Turn. Here resume
    only completes a pending operator action such as a rewind or commit.
    """

    @property
    def thread_id(self) -> str: ...
    @property
    def workspace(self) -> Path: ...
    @property
    def active_turn_id(self) -> str | None: ...

    def status(self, turn_id: str) -> Turn: ...
    def status_seq(self, turn_id: str) -> int | None: ...
    def result(self, turn_id: str, *, compare_workspace: bool = False) -> TurnResult: ...
    def turn_budget_limits(self, turn_id: str) -> Limits: ...
    def turns(self) -> list[Turn]: ...
    def recent_turns(self, *, limit: int, status: str | None = None) -> list[Turn]: ...
    def items(self, *, after_seq: int = 0, limit: int | None = None) -> list[Item]: ...
    def recent_items(self, *, limit: int, before_seq: int | None = None) -> list[Item]: ...
    def turn_history(self, turn_id: str, *, before_seq: int, limit: int) -> list[Item]: ...
    def messages(self) -> list[dict[str, object]]: ...
    def verify(self) -> VerifyReport: ...

    def steer(self, text: str, *, expected_turn_id: str | None = None) -> None: ...
    def record_approval(self, turn_id: str, request_seq: int, verdict: Literal["allow", "deny"]) -> int: ...
    def ready_approvals(self) -> tuple[ReadyApproval, ...]: ...
    def request_cancel(self, turn_id: str) -> str: ...
    def recover_interrupted(self) -> list[str]: ...

    def checkpoints(self) -> tuple[WorkspaceCheckpoint, ...]: ...
    def review_checkpoint(self, turn_id: str) -> WorkspaceCheckpoint | None: ...
    def review_turn(self, turn_id: str) -> tuple[WorkspaceCheckpoint | None, list[TurnReviewFile], bool]: ...
    async def checkpoint_preview(self, checkpoint_id: str) -> CheckpointPreview: ...
    async def rewind(self, checkpoint_id: str, *, expected_preview_id: str) -> TurnResult: ...
    async def commit_preview(self, source_turn_id: str, branch_name: str, message: str) -> DeliveryPreview: ...
    async def commit(self, message: str, branch_name: str, *, expected_preview_id: str) -> TurnResult: ...
    async def inspect_workspace_bundle(self, bundle_id: str, *, paths: Sequence[str] | None = None) -> TurnResult: ...
    async def apply_workspace_bundle(self, bundle_id: str) -> TurnResult: ...
    async def verify_changes(
        self, check: str, *, preview_id: str | None = None, checkpoint_id: str | None = None,
        bundle_id: str | None = None, current: bool = False, source_turn_id: str | None = None,
    ) -> TurnResult: ...
    async def publication_preview(self, request: PublicationRequest, *, branch: str, commit_sha: str) -> TurnResult: ...
    async def open_pull_request(self, preview_id: str) -> TurnResult: ...
    async def push_delivery(self, preview_id: str) -> TurnResult: ...
    async def reply_to_review(self, preview_id: str) -> TurnResult: ...
    async def resume(
        self,
        turn_id: str,
        *,
        confirm: bool = False,
        approval: Mapping[str, Literal["allow", "deny"]] | None = None,
        reconcile: Mapping[str, Literal["ok", "failed"]] | None = None,
        resolutions: Mapping[str, str] | None = None,
    ) -> TurnResult:
        """Continue an operator action. A model Turn requires an execution session."""
        ...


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
) -> Iterator[SessionControls]:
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
