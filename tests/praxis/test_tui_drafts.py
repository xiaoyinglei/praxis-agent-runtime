"""C6 lifecycle of user drafts and attachment references."""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path

import pytest

from praxis.interfaces.chat import Chat
from praxis.interfaces.sdk import (
    ArtifactStore,
    HostJobConflictError,
    HostJobs,
    ItemKind,
    ModelResponse,
    PermissionPolicy,
    ScriptedAdapter,
    ToolCall,
    ToolRule,
    TurnStatus,
    Usage,
    open_session,
    open_session_controls,
)


def _answer(text: str = "done") -> ModelResponse:
    return ModelResponse(text, (), Usage(1, 1), "stop")


def test_interrupted_draft_and_attachments_survive_reopen_and_history_rollover(workspace: Path) -> None:
    async def run() -> None:
        session = open_session(workspace, ScriptedAdapter([]), thread_id="draft")
        try:
            attachment = session.add_attachment("notes.md", b"# Observed fact\nThe count is seven.\n")
            first = session.save_draft("Use the notes.", (attachment,))
            failed = await session.submit_draft(first.revision)
            assert failed.status is TurnStatus.INTERRUPTED
        finally:
            await session.aclose()

        adapter = ScriptedAdapter([_answer()] * 106)
        reopened = open_session(workspace, adapter, thread_id="draft")
        try:
            for sequence in range(105):
                await reopened.submit(f"Unrelated question {sequence}.")
            draft = reopened.draft()
            assert draft is not None and draft.text == "Use the notes." and draft.attachments == (attachment,)
            assert draft.turn_id == failed.turn_id and draft.turn_status == "interrupted" and not draft.editable
            finished = await reopened.resume(failed.turn_id, confirm=True)
            assert finished.turn_id == failed.turn_id
            request = adapter.last_request
            assert finished.status is TurnStatus.COMPLETED and request is not None
            assert any("The count is seven." in message.content for message in request.messages)
            assert reopened.draft() is None
            items = reopened.items()
            entries = [item for item in items if item.kind == ItemKind.USER_MESSAGE and item.turn_id == finished.turn_id]
            message, = entries
            assert message.payload["attachments"][0]["digest"] == attachment.digest
            artifacts = ArtifactStore(workspace / ".praxis" / "artifacts")
            artifacts.gc(ArtifactStore.referenced_by(items), now=time.time() + 14400)
            assert artifacts.get(attachment.digest) is not None
        finally:
            await reopened.aclose()

    asyncio.run(run())


def test_paused_draft_belongs_to_original_turn_and_is_not_resubmitted(workspace: Path) -> None:
    policy = PermissionPolicy(tools=(ToolRule(pattern="write", decision="ask"),))
    response = ModelResponse(
        "",
        (ToolCall("edit", "write", {"path": "note.txt", "content": "from draft"}),),
        Usage(1, 1),
        "tool_calls",
    )

    async def run() -> None:
        session = open_session(workspace, ScriptedAdapter([response, _answer()]), thread_id="pause-draft", policy=policy)
        try:
            attachment = session.add_attachment("evidence.txt", b"First input.")
            draft = session.save_draft("Write the note.", (attachment,))
            paused = await session.submit_draft(draft.revision)
            assert paused.status is TurnStatus.PAUSED
            visible = session.draft()
            assert visible is not None and visible.turn_id == paused.turn_id and visible.turn_status == "paused"
            with pytest.raises(ValueError, match="resume"):
                await session.submit_draft(draft.revision)
            confirmed = await session.resume(paused.turn_id, approval={"edit": "allow"})
            assert confirmed.status is TurnStatus.COMPLETED
            assert session.draft() is None
            messages = [item for item in session.items() if item.kind == ItemKind.USER_MESSAGE]
            assert len(messages) == 1 and messages[0].turn_id == paused.turn_id
            assert (workspace / "note.txt").read_text() == "from draft"
        finally:
            await session.aclose()

    asyncio.run(run())


def test_editor_draft_update_and_missing_attachment_fail_before_sampling(workspace: Path) -> None:
    adapter = ScriptedAdapter([])

    async def run() -> None:
        session = open_session(workspace, adapter, thread_id="version")
        peer = open_session_controls(workspace, thread_id="version")
        try:
            old = session.save_draft("First")
            newer = peer.save_draft("Second", expected_revision=old.revision)
            with pytest.raises(ValueError, match="draft.*changed"):
                await session.submit_draft(old.revision)
            assert session.draft() == newer
            ref = session.add_attachment("source.txt", b"source")
            (workspace / ".praxis" / "artifacts" / ref.digest[:2] / ref.digest).unlink()
            with pytest.raises(ValueError, match="attachment"):
                await session.submit("Invalid attachment", attachments=(ref,))
            assert adapter.last_request is None
            assert not session.turns()
        finally:
            await peer.aclose()
            await session.aclose()

    asyncio.run(run())


def test_host_applies_the_queued_draft_revision_even_if_the_editor_changes(workspace: Path) -> None:
    async def run() -> None:
        thread_id = "host-draft"
        controls = open_session_controls(workspace, thread_id=thread_id)
        adapter = ScriptedAdapter([_answer()])
        executor = open_session(workspace, adapter, thread_id=thread_id)
        try:
            attachment = controls.add_attachment("queued.txt", b"original attachment")
            draft = controls.save_draft("original prompt", (attachment,))
            jobs = HostJobs(controls)
            queued = jobs.enqueue_draft(draft.revision)
            assert jobs.enqueue_draft(draft.revision) == queued
            waiting = controls.draft()
            assert waiting is not None and not waiting.editable and waiting.turn_status == "queued"
            newer = controls.save_draft("new independent draft", expected_revision=draft.revision)
            assert newer.revision != draft.revision
            finished = await HostJobs(executor).run(queued.job_id)
            assert finished.state == "finished"
            items = controls.items()
            user, = [item for item in items if item.kind == ItemKind.USER_MESSAGE]
            assert user.payload["text"] == "original prompt"
            assert user.payload["draft_revision"] == draft.revision
            assert adapter.last_request is not None
            assert any("original attachment" in message.content for message in adapter.last_request.messages)
            assert controls.draft() == newer
        finally:
            await executor.aclose()
            await controls.aclose()

    asyncio.run(run())


def test_host_start_cannot_claim_a_draft_with_a_different_payload(workspace: Path) -> None:
    controls = open_session_controls(workspace, thread_id="draft-key")
    try:
        draft = controls.save_draft("authentic input")
        jobs = HostJobs(controls)
        jobs.enqueue_start(f"host:draft:{controls.thread_id}:{draft.revision}", "different input")
        with pytest.raises(HostJobConflictError):
            jobs.enqueue_draft(draft.revision)
        assert controls.draft() == draft
    finally:
        controls.close()


def test_busy_admission_and_cancellation_each_keep_the_editor_draft(workspace: Path) -> None:
    async def run() -> None:
        adapter = ScriptedAdapter([_answer()], delay_seconds=20)
        session = open_session(workspace, adapter, thread_id="cancel-draft")
        try:
            ref = session.add_attachment("saved.txt", b"keep these bytes")
            with session.claim_execution():
                result = await Chat(session).submit_editor("Keep this input.", (ref,), None)
                assert isinstance(result, str) and result.startswith("busy:")
            draft = session.draft()
            assert draft is not None and draft.editable and draft.attachments == (ref,)
            task = asyncio.create_task(session.submit_draft(draft.revision))
            async with asyncio.timeout(5):
                while session.active_turn_id is None:
                    assert not task.done(), task.result()
                    await asyncio.sleep(0)
            assert session.request_cancel(session.active_turn_id) == "signalled"
            cancelled = await task
            assert cancelled.status is TurnStatus.CANCELLED
            retained = session.draft()
            assert retained is not None and retained.turn_status == "cancelled"
            assert retained.text == draft.text and retained.attachments == (ref,)
        finally:
            await session.aclose()

    asyncio.run(run())


def test_cancel_during_foreground_draft_save_preserves_it_without_sampling(
    workspace: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        adapter = ScriptedAdapter([_answer()])
        session = open_session(workspace, adapter, thread_id="save-cancel")
        chat = Chat(session)
        loop = asyncio.get_running_loop()
        saving = asyncio.Event()
        release = threading.Event()
        original = session.save_draft

        def hold(*args, **kwargs):
            result = original(*args, **kwargs)
            loop.call_soon_threadsafe(saving.set)
            if not release.wait(5):
                raise TimeoutError("test did not release the draft save")
            return result

        ref = session.add_attachment("draft.txt", b"retain while cancelling")
        monkeypatch.setattr(session, "save_draft", hold)
        task = asyncio.create_task(chat.submit_editor("Keep the editor unchanged.", (ref,), None))
        try:
            await asyncio.wait_for(saving.wait(), timeout=5)
            assert chat.interrupt()
            release.set()
            assert await asyncio.wait_for(task, timeout=5) == "cancelled"
            assert adapter.last_request is None and session.turns() == []
            draft = session.draft()
            assert draft is not None and draft.editable and draft.attachments == (ref,)
        finally:
            release.set()
            await asyncio.gather(task, return_exceptions=True)
            await session.aclose()

    asyncio.run(run())
