"""Local delivery through public SDK and command entry points."""

from __future__ import annotations

import asyncio
import json
import shlex
import subprocess
import tempfile
from pathlib import Path

import pytest

from praxis.adapters.sandbox.base import probe_backend
from praxis.interfaces.sdk import (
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
from praxis.protocol.session import SessionOptions
from praxis.store.artifacts import ArtifactStore
from praxis.store.log import ItemEntry
from tests.praxis.acceptance.test_background_host import HostCLI


def test_turn_review_survives_reopen_and_unknown_items(tmp_path: Path) -> None:
    note = tmp_path / "note.txt"
    note.write_bytes(b"initial")

    async def run() -> None:
        writer = open_session(
            tmp_path,
            ScriptedAdapter(
                [
                    ModelResponse("", (ToolCall("baseline", "read", {"path": note.name}),), Usage(1, 1), "tool_calls"),
                    ModelResponse(
                        content="",
                        tool_calls=(ToolCall("edit", "write", {"path": note.name, "content": "saved"}),),
                        usage=Usage(1, 1),
                        finish_reason="tool_calls",
                    ),
                    ModelResponse(content="done", tool_calls=(), usage=Usage(1, 1), finish_reason="stop"),
                ]
            ),
            thread_id="review",
        )
        try:
            result = await writer.submit("Edit note.txt")
            assert result.status is TurnStatus.COMPLETED
            assert writer.review_checkpoint(result.turn_id) is None
        finally:
            await writer.aclose()

        control = open_session_controls(tmp_path, thread_id="review")
        try:
            assert control.review_checkpoint(result.turn_id) is None
            saved, files, partial = control.review_turn(result.turn_id)
            assert saved and saved.trigger == "turn_review" and not partial
            assert [(file.before, file.after) for file in files] == [(b"initial", b"saved")]
            control.store.append_items("review", result.turn_id, [ItemEntry("future_kind", {"version": 2})])
        finally:
            await control.aclose()

        note.write_bytes(b"later manual change")
        reopened = open_session_controls(tmp_path, thread_id="review")
        try:
            assert reopened.review_turn(result.turn_id) == (saved, files, False)
            assert len([item for item in reopened.items() if item.kind == ItemKind.TURN_REVIEW]) == 1
            assert reopened.items()[-1].kind == "future_kind"
            assert note.read_bytes() == b"later manual change"
        finally:
            await reopened.aclose()

    asyncio.run(run())


def test_operator_rewind_reopens_an_approval_without_a_model(tmp_path: Path) -> None:
    workspace = tmp_path / "repo"
    workspace.mkdir()
    note = workspace / "note.txt"
    note.write_bytes(b"before")
    adapter = ScriptedAdapter(
        [
            ModelResponse("", (ToolCall("baseline", "read", {"path": note.name}),), Usage(1, 1), "tool_calls"),
            ModelResponse(
                content="",
                tool_calls=(ToolCall("edit", "write", {"path": "note.txt", "content": "after"}),),
                finish_reason="tool_calls",
                usage=Usage(1, 1),
            ),
            ModelResponse(content="done", tool_calls=(), finish_reason="stop", usage=Usage(1, 1)),
        ]
    )

    async def run() -> None:
        writer = open_session(workspace, adapter, thread_id="delivery")
        try:
            assert (await writer.submit("Edit note.txt")).status is TurnStatus.COMPLETED
            checkpoint, = writer.checkpoints()
        finally:
            await writer.aclose()

        controls = open_session_controls(workspace, thread_id="delivery")
        try:
            preview = await controls.checkpoint_preview(checkpoint.checkpoint_id)
            paused = await controls.rewind(checkpoint.checkpoint_id, expected_preview_id=preview.preview_id)
            assert paused.status is TurnStatus.PAUSED
            approval, = paused.pending_approvals
            items = controls.store.read_turn_items(paused.turn_id)
            declaration = next(item for item in items if item.kind == "operator_request")
            request = next(item for item in items if item.kind == ItemKind.APPROVAL_REQUEST)
            assert request.payload["declaration_seq"] == declaration.seq
            assert request.payload["input"]["preview_id"] == preview.preview_id
            assert request.payload["effects"] == ("destructive", "write_workspace")
            assert all(item.kind not in (ItemKind.MODEL_RESPONSE, ItemKind.TOOL_DISPATCH) for item in items)
            assert note.read_bytes() == b"after"
        finally:
            await controls.aclose()

        reopened = open_session_controls(workspace, thread_id="delivery")
        try:
            result = await reopened.resume(paused.turn_id, approval={approval.call_id: "allow"})
            assert result.status is TurnStatus.COMPLETED
            items = reopened.store.read_turn_items(paused.turn_id)
            assert all(item.kind != ItemKind.MODEL_RESPONSE for item in items)
            assert len([item for item in items if item.kind == ItemKind.TOOL_DISPATCH]) == 1
            assert note.read_bytes() == b"before"
            assert [entry.trigger for entry in reopened.checkpoints()].count("rewind_anchor") == 1
        finally:
            await reopened.aclose()

    asyncio.run(run())


def test_cli_checkpoint_rewind_uses_ordinary_resume_without_model_credentials(tmp_path: Path) -> None:
    cli = HostCLI(tmp_path)
    note = cli.workspace / "note.txt"
    note.write_bytes(b"initial")
    script = tmp_path / "model.json"
    script.write_text(
        json.dumps(
            [
                {
                    "content": "",
                    "tool_calls": [
                        {"type": "tool_call", "call_id": "baseline", "name": "read", "input": {"path": note.name}}
                    ],
                },
                {
                    "content": "",
                    "tool_calls": [
                        {
                            "type": "tool_call",
                            "call_id": "change",
                            "name": "write",
                            "input": {"path": "note.txt", "content": "modified"},
                        }
                    ],
                },
                {"content": "done"},
            ]
        ),
        encoding="utf-8",
    )
    cli.run("run", "Edit the note", "--scripted", str(script), "--thread", "delivery")
    checkpoint, = json.loads(cli.run("checkpoint", "list", "--thread", "delivery", "--json"))
    checkpoint_id = checkpoint["checkpoint_id"]
    preview = json.loads(cli.run("checkpoint", "preview", checkpoint_id, "--thread", "delivery", "--json"))
    paused = json.loads(cli.run(
        "checkpoint", "rewind", checkpoint_id, "--preview-id", preview["preview_id"],
        "--thread", "delivery", "--json", code=2,
    ))
    assert note.read_bytes() == b"modified"
    approval, = paused["approvals"]
    assert approval["targets"] == [{"kind": "path", "value": str(note.resolve())}]
    assert approval["input"]["preview_id"] == preview["preview_id"]
    cli.run("resume", paused["turn_id"], "--allow", approval["call_id"])
    assert note.read_bytes() == b"initial"


def _git(root: Path, *args: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(root), *args])


def test_operator_commits_only_attributed_paths_with_explicit_approval(tmp_path: Path) -> None:
    _git(tmp_path, "init", "-q")
    (tmp_path / "note.txt").write_bytes(b"initial\n")
    (tmp_path / "local.txt").write_bytes(b"base\n")
    _git(tmp_path, "add", "note.txt", "local.txt")
    _git(tmp_path, "-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-qm", "base")
    (tmp_path / "local.txt").write_bytes(b"user staged\n")
    _git(tmp_path, "add", "local.txt")
    index = (tmp_path / ".git" / "index").read_bytes()
    head = _git(tmp_path, "rev-parse", "HEAD")

    def frame(*calls: ToolCall) -> ModelResponse:
        return ModelResponse("" if calls else "done", calls, Usage(1, 1), "tool_calls" if calls else "stop")

    async def run() -> None:
        session = open_session(
            tmp_path,
            ScriptedAdapter(
                [
                    frame(ToolCall("read", "read", {"path": "note.txt"})),
                    frame(ToolCall("change", "write", {"path": "note.txt", "content": "agent change\n"})),
                    frame(),
                ]
            ),
            thread_id="delivery",
            options=SessionOptions(enable_delivery=True),
        )
        try:
            source = await session.submit("Edit note.txt")
            assert source.status is TurnStatus.COMPLETED
            assert (tmp_path / "note.txt").read_bytes() == b"agent change\n"
        finally:
            await session.aclose()

        policy = PermissionPolicy(tools=(ToolRule(pattern="*", decision="allow"),))
        controls = open_session_controls(tmp_path, thread_id="delivery", policy=policy, mode="bypass")
        try:
            branch, message = "praxis/isolated", "Save the agent's edit"
            preview = await controls.commit_preview(source.turn_id, branch, message)
            assert preview.changed_paths == ("note.txt",) and not preview.conflicts
            pending = await controls.commit(message, branch, expected_preview_id=preview.preview_id)
            assert pending.status is TurnStatus.PAUSED
            approval, = pending.pending_approvals
            assert not _git(tmp_path, "for-each-ref", "refs/heads/praxis")
            done = await controls.resume(pending.turn_id, approval={approval.call_id: "allow"})
            assert done.status is TurnStatus.COMPLETED
            items = controls.store.read_turn_items(done.turn_id)
            assert all(item.kind != ItemKind.MODEL_RESPONSE for item in items)
            assert sum(item.kind == ItemKind.TOOL_DISPATCH for item in items) == 1
        finally:
            await controls.aclose()
        assert _git(tmp_path, "show", "praxis/isolated:note.txt") == b"agent change\n"
        assert _git(tmp_path, "show", "praxis/isolated:local.txt") == b"base\n"
        assert _git(tmp_path, "rev-parse", "HEAD") == head
        assert (tmp_path / ".git" / "index").read_bytes() == index
        assert (tmp_path / "local.txt").read_bytes() == b"user staged\n"

    asyncio.run(run())


def test_cli_commit_rejects_a_stale_preview_and_can_approve_a_fresh_one(tmp_path: Path) -> None:
    cli = HostCLI(tmp_path)
    root = cli.workspace
    note = root / "note.txt"
    note.write_bytes(b"original\n")
    _git(root, "init", "-q")
    _git(root, "add", "note.txt")
    _git(root, "-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-qm", "base")
    script = tmp_path / "delivery-model.json"
    script.write_text(
        json.dumps(
            [
                {
                    "content": "",
                    "tool_calls": [
                        {"type": "tool_call", "call_id": "read", "name": "read", "input": {"path": "note.txt"}}
                    ],
                },
                {
                    "content": "",
                    "tool_calls": [
                        {
                            "type": "tool_call",
                            "call_id": "edit",
                            "name": "write",
                            "input": {"path": "note.txt", "content": "agent\n"},
                        }
                    ],
                },
                {"content": "done"},
            ]
        ),
        encoding="utf-8",
    )
    run = cli.run("run", "Edit note.txt", "--scripted", str(script), "--enable-delivery")
    source, = [line.split()[1] for line in run.splitlines() if line.startswith("turn: ")]
    options = ("--branch", "praxis/cli-edit", "--message", "CLI edit", "--json")
    first = json.loads(cli.run("delivery", "preview", source, *options))
    paused = json.loads(cli.run("delivery", "commit", *options, "--preview-id", first["preview_id"], code=2))
    approval, = paused["approvals"]
    assert {"kind": "git_ref", "value": "refs/heads/praxis/cli-edit"} in approval["targets"]
    note.write_bytes(b"editor save\n")
    cli.run("resume", paused["turn_id"], "--allow", approval["call_id"], code=1)
    assert not _git(root, "for-each-ref", "refs/heads/praxis")
    assert note.read_bytes() == b"editor save\n"

    note.write_bytes(b"agent\n")
    second = json.loads(cli.run("delivery", "preview", source, *options))
    pending = json.loads(cli.run("delivery", "commit", *options, "--preview-id", second["preview_id"], code=2))
    request, = pending["approvals"]
    cli.run("resume", pending["turn_id"], "--allow", request["call_id"])
    assert _git(root, "show", "praxis/cli-edit:note.txt") == b"agent\n"


@pytest.mark.skipif(not probe_backend().available, reason="no sandbox backend")
def test_verification_runs_on_candidate_and_keeps_products_private(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    note = workspace / "note.txt"
    note.write_text("initial")
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    adapter = ScriptedAdapter(
        [
            ModelResponse(
                "", (ToolCall("edit", "write", {"path": "note.txt", "content": "changed"}),), Usage(1, 1), "tool_calls"
            ),
            ModelResponse("done", (), Usage(1, 1), "stop"),
        ]
    )

    async def run() -> None:
        session = open_session(workspace, adapter, thread_id="delivery")
        try:
            assert (await session.submit("Edit note.txt")).status is TurnStatus.COMPLETED
            checkpoint, = session.checkpoints()
        finally:
            await session.aclose()
        config = workspace / ".praxis" / "delivery_checks.json"
        command = (
            'test "$(cat note.txt)" = initial && '
            f'! cat {shlex.quote(str(note.resolve()))} >/dev/null 2>&1 && '
            'printf output > verified-product.txt && sleep 0.5 && printf verified'
        )
        config.write_text(json.dumps({"checks": {"smoke": {"command": command}}}))
        controls = open_session_controls(workspace, thread_id="delivery")
        try:
            preview = await controls.checkpoint_preview(checkpoint.checkpoint_id)
            rewind = await controls.rewind(checkpoint.checkpoint_id, expected_preview_id=preview.preview_id)
            rewind_approval, = rewind.pending_approvals
            restored = await controls.resume(rewind.turn_id, approval={rewind_approval.call_id: "allow"})
            assert restored.status is TurnStatus.COMPLETED

            pending = await controls.verify_changes("smoke", checkpoint_id=checkpoint.checkpoint_id)
            assert pending.status is TurnStatus.PAUSED
            approval, = pending.pending_approvals
            checked = await controls.resume(pending.turn_id, approval={approval.call_id: "allow"})
            events = controls.store.read_turn_items(checked.turn_id)
            receipt, = [item for item in events if item.kind == ItemKind.TOOL_RESULT]
            metadata = receipt.payload["evidence"]
            assert checked.status is TurnStatus.COMPLETED, (checked, receipt.payload)
            assert receipt.payload["status"] == "ok"
            assert metadata["exit_code"] == 0
            assert metadata["tree"] == checkpoint.tree
            assert metadata["version"] == metadata["observed_version"] == checkpoint.checkpoint_id
            log = ArtifactStore(workspace / ".praxis" / "artifacts").get(metadata["log_digest"])
            assert log is not None and b"verified" in log
            assert not (workspace / "verified-product.txt").exists()
            assert note.read_text() == "initial"

            pending = await controls.verify_changes("smoke", checkpoint_id=checkpoint.checkpoint_id)
            approval, = pending.pending_approvals
            running = asyncio.create_task(controls.resume(pending.turn_id, approval={approval.call_id: "allow"}))
            async with asyncio.timeout(5):
                while not any(scratch.glob("praxis-scratch-*/**/verified-product.txt")):
                    assert not running.done(), running.result()
                    await asyncio.sleep(0.01)
                note.write_text("external save")
            stale = await running
            stale_receipt, = [
                item for item in controls.store.read_turn_items(stale.turn_id) if item.kind == ItemKind.TOOL_RESULT
            ]
            assert stale.status is TurnStatus.FAILED
            assert stale_receipt.payload["error"]["code"] == "verification_stale"
            assert stale_receipt.payload["evidence"]["exit_code"] == 0
            assert stale_receipt.payload["evidence"]["observed_version"] != checkpoint.checkpoint_id
            assert note.read_text() == "external save"
        finally:
            await controls.aclose()

    asyncio.run(run())


@pytest.mark.skipif(not probe_backend().available, reason="no sandbox backend")
def test_delivery_command_records_a_bundle_without_editing_the_workspace(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    note = workspace / "note.txt"
    note.write_text("user's dirty note")
    note.chmod(0o600)
    command = (
        """test "$(cat note.txt)" = "user's dirty note" && """
        f"! cat {shlex.quote(str(note.resolve()))} >/dev/null 2>&1 && "
        "printf 'agent update' > note.txt && printf product > product.txt"
    )
    adapter = ScriptedAdapter(
        [
            ModelResponse("", (ToolCall("command", "bash", {"command": command}),), Usage(1, 1), "tool_calls"),
            ModelResponse("done", (), Usage(1, 1), "stop"),
        ]
    )

    async def run() -> None:
        session = open_session(
            workspace, adapter, thread_id="delivery", options=SessionOptions(enable_delivery=True), mode="bypass"
        )
        try:
            turn = await session.submit("Produce the two candidate files")
            if turn.status is TurnStatus.PAUSED:
                approval, = turn.pending_approvals
                turn = await session.resume(turn.turn_id, approval={approval.call_id: "allow"})
            events = session.store.read_turn_items(turn.turn_id)
            result, = [item for item in events if item.kind == ItemKind.TOOL_RESULT]
            assert result.payload["status"] == "ok", result.payload
            receipt, = [item for item in events if item.kind == ItemKind.WORKSPACE_BUNDLE]
            assert result.payload["evidence"]["bundle_id"] == receipt.payload["bundle_id"]
            assert receipt.payload["bundle_paths"] == ("note.txt", "product.txt")
            assert receipt.payload["preimages"]["product.txt"] is None
            assert receipt.payload["postimages"]["product.txt"] is not None
            raw = ArtifactStore(workspace / ".praxis" / "artifacts").get(receipt.payload["bundle_id"])
            assert raw is not None and b"agent update" in raw and b"product" in raw
            assert note.read_text() == "user's dirty note"
            assert not (workspace / "product.txt").exists()

            inspected = await session.inspect_workspace_bundle(receipt.payload["bundle_id"], paths=("note.txt",))
            assert inspected.status is TurnStatus.COMPLETED, inspected
            selection, = [
                item for item in session.store.read_turn_items(inspected.turn_id)
                if item.kind == ItemKind.WORKSPACE_BUNDLE
            ]
            selected_id = selection.payload["bundle_id"]
            assert selected_id != receipt.payload["bundle_id"]
            assert selection.payload["bundle_paths"] == ("note.txt",)
            assert selection.payload["preimages"]["note.txt"] == receipt.payload["preimages"]["note.txt"]
            assert selection.payload["postimages"]["note.txt"] == receipt.payload["postimages"]["note.txt"]

            config = workspace / ".praxis" / "delivery_checks.json"
            check = 'test "$(cat note.txt)" = "agent update" && test ! -e product.txt'
            config.write_text(json.dumps({"checks": {"smoke": {"command": check}}}))
            pending = await session.verify_changes("smoke", bundle_id=selected_id)
            approval, = pending.pending_approvals
            verified = await session.resume(pending.turn_id, approval={approval.call_id: "allow"})
            assert verified.status is TurnStatus.COMPLETED, verified
            verified_receipt, = [
                item for item in session.store.read_turn_items(verified.turn_id) if item.kind == ItemKind.TOOL_RESULT
            ]
            assert verified_receipt.payload["evidence"]["version"] == selected_id
            assert verified_receipt.payload["evidence"]["exit_code"] == 0
            assert note.read_text() == "user's dirty note"

            pending = await session.apply_workspace_bundle(selected_id)
            assert pending.status is TurnStatus.PAUSED
            approval, = pending.pending_approvals
            replacement = tmp_path / "editor-save"
            replacement.write_text("editor retained")
            replacement.replace(note)
            conflict = await session.resume(pending.turn_id, approval={approval.call_id: "allow"})
            assert conflict.status is TurnStatus.FAILED
            assert note.read_text() == "editor retained"
            note.write_text("user's dirty note")
            note.chmod(0o640)
            pending = await session.apply_workspace_bundle(selected_id)
            approval, = pending.pending_approvals
            conflict = await session.resume(pending.turn_id, approval={approval.call_id: "allow"})
            assert conflict.status is TurnStatus.FAILED
            assert note.stat().st_mode & 0o777 == 0o640
            note.chmod(0o600)
            pending = await session.apply_workspace_bundle(selected_id)
            approval, = pending.pending_approvals
            applied = await session.resume(pending.turn_id, approval={approval.call_id: "allow"})
            assert applied.status is TurnStatus.COMPLETED, applied
            assert note.read_text() == "agent update"
            assert note.stat().st_mode & 0o777 == 0o600
            assert not (workspace / "product.txt").exists()
        finally:
            await session.aclose()

    asyncio.run(run())
