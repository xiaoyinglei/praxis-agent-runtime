"""Publication drafts and approval receipts from the public delivery controls."""

from __future__ import annotations

import asyncio
import json
import signal
from pathlib import Path

import pytest

from praxis.adapters.channels.git_publication import GitPublication
from praxis.core.channel_delivery import Publication
from praxis.interfaces.sdk import (
    ChannelConflictError,
    HostJobs,
    ItemKind,
    ModelResponse,
    ReviewRequest,
    ScriptedAdapter,
    ToolCall,
    TurnStatus,
    Usage,
    open_channels,
    open_session,
    open_session_controls,
)
from praxis.protocol.session import SessionOptions
from praxis.tools.builtins.child_env import child_env
from tests.praxis.acceptance.test_background_host import HostCLI
from tests.praxis.test_channel_outbox import _host, _loopback_provider, _wait
from tests.praxis.test_channel_publication_ci import (
    _DESTINATION,
    _REPO,
    _SIGNING,
    _TOKEN,
    _git,
    _publication,
    _register,
    _remote,
    _repository,
    _signed,
)


async def _make_delivery(root: Path, thread: str, branch: str) -> str:
    frames = [
        ModelResponse(
            "",
            (
                ToolCall(
                    "create",
                    "write",
                    {
                        "path": "changed.txt",
                        "content": "deliver this\n",
                    },
                ),
            ),
            Usage(1, 1),
            "tool_calls",
        ),
        ModelResponse("ready", (), Usage(1, 1), "stop"),
    ]
    writer = open_session(root, ScriptedAdapter(frames), thread_id=thread, options=SessionOptions(enable_delivery=True))
    try:
        work = await writer.submit("Create the delivery file")
        assert work.status is TurnStatus.COMPLETED
        message = "Delivery commit"
        preview = await writer.commit_preview(work.turn_id, branch, message)
        pending = await writer.commit(message, branch, expected_preview_id=preview.preview_id)
        approval, = pending.pending_approvals
        receipt = await writer.resume(pending.turn_id, approval={approval.call_id: "allow"})
        assert receipt.status is TurnStatus.COMPLETED
    finally:
        await writer.aclose()
    return _git(root, "rev-parse", f"refs/heads/{branch}")


def _publication_clock(monkeypatch: pytest.MonkeyPatch, now: list[float]) -> None:
    init = Publication.__init__

    def clocked(publication, *args, **kwargs):
        init(publication, *args, **kwargs)
        publication._clock = lambda: now[0]

    monkeypatch.setattr(Publication, "__init__", clocked)


@pytest.mark.parametrize("change", ["ref", "repository", "expired", "none"])
def test_delivery_ref_draft_requires_its_own_approval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str,
) -> None:
    cli = HostCLI(tmp_path)
    root = cli.workspace
    monkeypatch.setenv("TEST_DELIVERY_TOKEN", _TOKEN)
    cli.env["TEST_DELIVERY_TOKEN"] = _TOKEN
    now = [1000.0]
    if change == "expired":
        _publication_clock(monkeypatch, now)
    base = _repository(root)
    thread, branch = "delivery-thread", "praxis/approved"

    async def run() -> None:
        sha = await _make_delivery(root, thread, branch)
        assert sha != base and _git(root, "rev-parse", "HEAD") == base
        with _remote(sha, branch=branch) as (remote, port):
            channels = open_channels(root, outbox_provider=_loopback_provider(port))
            try:
                _register(channels)
                controls = open_session_controls(root, thread_id=thread)
                try:
                    request = _publication(ttl_seconds=1) if change == "expired" else _publication()
                    rejected = await controls.publication_preview(_publication(base="main..bad"), branch=branch,
                                                                  commit_sha=sha)
                    assert rejected.status is TurnStatus.FAILED
                    drafted = await controls.publication_preview(request, branch=branch, commit_sha=sha)
                    assert drafted.status is TurnStatus.COMPLETED, drafted
                    result, = [
                        item for item in controls.store.read_turn_items(drafted.turn_id)
                        if item.kind == ItemKind.TOOL_RESULT
                    ]
                    draft = result.payload["evidence"]
                    operation = draft["operation_id"]
                    preview_id = draft["preview_id"]
                    assert draft["target"]["branch"] == branch
                    assert draft["target"]["head_sha"] == sha
                    assert channels.outbox.list() == []
                    with pytest.raises(ChannelConflictError):
                        channels.publication.approve(operation)
                    (root / "changed.txt").unlink()
                    _git(root, "switch", branch)
                    try:
                        with pytest.raises(ChannelConflictError):
                            channels.publication.prepare(request)
                    finally:
                        _git(root, "switch", "feature")

                    if change == "none":
                        config = tmp_path / "pr.json"
                        config.write_text(request.model_dump_json())
                        cli_draft = json.loads(cli.run(
                            "delivery", "publication-preview", str(config), "--branch", branch,
                            "--sha", sha, "--thread", thread, "--json",
                        ))
                        assert json.loads(cli_draft["output"])["operation_id"] == operation
                        paused_json = json.loads(cli.run(
                            "delivery", "open-pr", "--preview-id", preview_id, "--thread", thread, "--json", code=2,
                        ))
                        approve, = paused_json["approvals"]
                        turn_id, call_id = paused_json["turn_id"], approve["call_id"]
                    else:
                        paused = await controls.open_pull_request(preview_id)
                        approval, = paused.pending_approvals
                        assert paused.status is TurnStatus.PAUSED
                        turn_id, call_id = paused.turn_id, approval.call_id
                        if change == "ref":
                            _git(root, "update-ref", f"refs/heads/{branch}", base, sha)
                        elif change == "repository":
                            clone = tmp_path / "clone"
                            _git(tmp_path, "clone", "--no-local", str(root), str(clone))
                            _git(clone, "branch", branch, f"refs/remotes/origin/{branch}")
                            _git(clone, "remote", "set-url", "origin", f"https://github.com/{_REPO}.git")
                            (root / ".git").rename(tmp_path / "original.git")
                            (clone / ".git").rename(root / ".git")
                            assert _git(root, "rev-parse", f"refs/heads/{branch}") == sha
                        else:
                            now[0] += 2
                            renewed = await controls.publication_preview(request, branch=branch, commit_sha=sha)
                            assert renewed.status is TurnStatus.COMPLETED
                            latest = json.loads(renewed.output)
                            assert latest["operation_id"] == operation and latest["preview_id"] != preview_id
                    assert channels.outbox.list() == []
                    assert remote.requests == []
                    finished = await controls.resume(turn_id, approval={call_id: "allow"})
                    if change != "none":
                        assert finished.status is TurnStatus.FAILED
                        assert channels.outbox.list() == []
                        assert remote.requests == []
                        return
                    assert finished.status is TurnStatus.COMPLETED, finished
                    queued, = channels.outbox.list()
                    assert queued["state"] == "queued"
                    assert queued["operation_id"] == operation
                    assert queued["turn_id"] == finished.turn_id
                    assert _git(root, "rev-parse", "HEAD") == base
                finally:
                    await controls.aclose()
                remote.hold_ack = True
                with _host(root, port) as process:
                    assert remote.accepted.wait(8)
                    assert channels.outbox.list()[0]["state"] == "sending"
                    process.kill()
                    assert process.wait(timeout=5) == -signal.SIGKILL
                remote.release_ack.set()
                with _host(root, port):
                    _wait(lambda: channels.outbox.list()[0]["state"] == "sent")
                assert remote.posts == ["pulls"]
                assert remote.pulls[0]["head"]["sha"] == sha
                assert remote.pulls[0]["head"]["ref"] == branch
            finally:
                channels.close()

    asyncio.run(run())


def test_expired_unsent_queue_can_be_reapproved_without_losing_its_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path
    _repository(root)
    branch, thread = "praxis/reapprove", "delivery-thread"
    monkeypatch.setenv("TEST_DELIVERY_TOKEN", _TOKEN)
    now = [1000.0]
    _publication_clock(monkeypatch, now)

    async def run() -> None:
        sha = await _make_delivery(root, thread, branch)
        with _remote(sha, branch=branch) as (remote, port):
            channels = open_channels(root, outbox_provider=_loopback_provider(port))
            channels.outbox._clock = lambda: now[0]
            controls = open_session_controls(root, thread_id=thread)
            try:
                _register(channels)
                request = _publication(ttl_seconds=1)
                first = await controls.publication_preview(request, branch=branch, commit_sha=sha)
                draft = json.loads(first.output)
                paused = await controls.open_pull_request(draft["preview_id"])
                approval, = paused.pending_approvals
                accepted = await controls.resume(paused.turn_id, approval={approval.call_id: "allow"})
                assert accepted.status is TurnStatus.COMPLETED
                original, = channels.outbox.list()
                dispatch_id = original["source_item_id"]
                now[0] += 2
                assert not await channels.outbox.deliver_one()
                expired, = channels.outbox.list()
                assert expired["state"] == "failed" and expired["send_attempts"] == 0
                assert remote.requests == []

                refreshed = await controls.publication_preview(request, branch=branch, commit_sha=sha)
                new = json.loads(refreshed.output)
                assert new["operation_id"] == draft["operation_id"] and new["preview_id"] != draft["preview_id"]
                pending = await controls.open_pull_request(new["preview_id"])
                approval, = pending.pending_approvals
                accepted = await controls.resume(pending.turn_id, approval={approval.call_id: "allow"})
                assert accepted.status is TurnStatus.COMPLETED
                historical = channels.publication.recover_dispatch(thread, dispatch_id, "open_pr")
                assert historical is not None and historical["preview_id"] == draft["preview_id"]
                assert await channels.outbox.deliver_one()
                assert channels.outbox.list()[0]["state"] == "sent" and remote.posts == ["pulls"]
            finally:
                await controls.aclose()
                channels.close()

    asyncio.run(run())


def test_delivery_push_cli_uses_the_recorded_ref(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cli = HostCLI(tmp_path)
    root = cli.workspace
    branch, thread = "praxis/pinned-push", "delivery-thread"
    base = _repository(root)
    sha = asyncio.run(_make_delivery(root, thread, branch))
    monkeypatch.setenv("TEST_DELIVERY_TOKEN", _TOKEN)
    cli.env["TEST_DELIVERY_TOKEN"] = _TOKEN
    bare = tmp_path / "private-origin.git"
    _git(tmp_path, "init", "--bare", str(bare))
    git = GitPublication(child_env)
    native = git._git

    async def private_transport(cwd: Path, env: dict[str, str], *args: str) -> bool:
        if args[0] != "push":
            return await native(cwd, env, *args)
        assert args == ("push", "--no-verify", "--", f"https://github.com/{_REPO}.git", f"{sha}:refs/heads/{branch}")
        return await native(cwd, env, "-c", "protocol.file.allow=always", *args[:-2], str(bare), args[-1])

    monkeypatch.setattr(git, "_git", private_transport)
    with _remote(sha, branch=branch) as (remote, port):
        provider = _loopback_provider(port)
        provider._git = git
        channels = open_channels(root, outbox_provider=provider)
        try:
            _register(channels)
            config = tmp_path / "push.json"
            config.write_text(_publication(kind="push", base=None, title=None, body=None).model_dump_json())
            draft = json.loads(cli.run(
                "delivery", "publication-preview", str(config), "--branch", branch, "--sha", sha, "--thread", thread,
                "--json",
            ))
            preview_id = json.loads(draft["output"])["preview_id"]
            pending = json.loads(cli.run(
                "delivery", "push", "--preview-id", preview_id, "--thread", thread, "--json", code=2,
            ))
            approval, = pending["approvals"]
            assert remote.requests == [] and channels.outbox.list() == []
            cli.run("resume", pending["turn_id"], "--allow", approval["call_id"])
            assert asyncio.run(channels.outbox.deliver_one())
            assert channels.outbox.list()[0]["state"] == "sent"
            assert _git(bare, "rev-parse", f"refs/heads/{branch}") == sha
            assert _git(root, "rev-parse", "HEAD") == base
        finally:
            channels.close()


def test_a_channel_turn_cannot_prepare_a_different_registered_principal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path
    thread, branch = "delivery-thread", "praxis/channel-audience"
    _repository(root)
    monkeypatch.setenv("TEST_DELIVERY_SIGNER", _SIGNING)

    async def run() -> None:
        sha = await _make_delivery(root, thread, branch)
        channels = open_channels(root)
        try:
            _register(channels)
            accepted = _signed(channels, "issue_comment", {
                "action": "created", "sender": {"id": 10, "type": "User"}, "issue": {"number": 9},
                "comment": {"id": 51, "user": {"id": 10}, "body": "Prepare publication"},
            })
            frames = [
                ModelResponse(
                    "",
                    (
                        ToolCall(
                            "draft",
                            "preview_publication",
                            {
                                "branch": branch,
                                "commit_sha": sha,
                                "request": _publication().model_dump(mode="json"),
                            },
                        ),
                    ),
                    Usage(1, 1),
                    "tool_calls",
                ),
                ModelResponse("done", (), Usage(1, 1), "stop"),
            ]
            session = open_session(
                root, ScriptedAdapter(frames), thread_id=thread, options=SessionOptions(enable_delivery=True)
            )
            try:
                job = await HostJobs(session).run(accepted["job_id"])
                result, = [
                    item for item in session.store.read_turn_items(job.turn_id)
                    if item.kind == ItemKind.TOOL_RESULT
                ]
                assert result.payload["error"]["code"] == "publication_unavailable"
                assert "channel_authority_unavailable" in str(result.payload)
                assert channels.publication.list() == [] and channels.outbox.list() == []
            finally:
                await session.aclose()
        finally:
            channels.close()

    asyncio.run(run())


def test_anchored_review_reply_requires_matching_remote_path_and_position(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path
    branch, thread = "praxis/anchored-review", "delivery-thread"
    base = _repository(root)
    monkeypatch.setenv("TEST_DELIVERY_SIGNER", _SIGNING)
    monkeypatch.setenv("TEST_DELIVERY_TOKEN", _TOKEN)

    async def run() -> None:
        sha = await _make_delivery(root, thread, branch)
        with _remote(sha, branch=branch) as (remote, port):
            remote.base_sha = base
            remote.review_comment = {
                "original_commit_id": sha, "original_line": 1, "path": "changed.txt", "side": "RIGHT",
            }
            remote.review_reply = {"path": "changed.txt", "line": 1}
            channels = open_channels(root, outbox_provider=_loopback_provider(port))
            try:
                _register(channels)
                signed = _signed(channels, "pull_request_review_comment", {
                    "action": "created", "pull_request": {"number": 9, "head": {"sha": sha}, "base": {"sha": base}},
                    "comment": {
                        "id": 31, "user": {"id": 10}, "body": "Question", "commit_id": sha, "line": 1,
                        **remote.review_comment,
                    },
                })
                request = _publication(
                    kind="review_reply", base=None, title=None, body="Thanks", comment_id=31,
                    review_receipt_id=signed["receipt_id"],
                )
                controls = open_session_controls(root, thread_id=thread)
                try:
                    drafted = await controls.publication_preview(request, branch=branch, commit_sha=sha)
                    assert drafted.status is TurnStatus.COMPLETED
                    draft = json.loads(drafted.output)
                    assert draft["review_anchor"]["path"] == "changed.txt"
                    assert draft["review_anchor"]["line"] == 1
                    pending = await controls.reply_to_review(draft["preview_id"])
                    approval, = pending.pending_approvals
                    done = await controls.resume(pending.turn_id, approval={approval.call_id: "allow"})
                    assert done.status is TurnStatus.COMPLETED
                finally:
                    await controls.aclose()
                assert await channels.outbox.deliver_one()
                assert remote.posts == ["pulls/9/comments/31/replies"]
                assert channels.outbox.list()[0]["state"] == "sent"
            finally:
                channels.close()

    asyncio.run(run())


def test_signed_review_receipt_reanchors_only_an_unchanged_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cli = HostCLI(tmp_path)
    root = cli.workspace
    _repository(root)
    note = root / "note.txt"

    def commit(text: str) -> str:
        note.write_text(text)
        _git(root, "add", "note.txt")
        _git(root, "-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-qm", "Test review")
        return _git(root, "rev-parse", "HEAD")

    base = commit("before\nnext\n")
    old = commit("before\nreviewed\nnext\n")
    new = commit("inserted\nbefore\nreviewed\nnext\n")
    changed = commit("inserted\nbefore\nrewritten\nnext\n")
    monkeypatch.setenv("TEST_DELIVERY_SIGNER", _SIGNING)
    channels = open_channels(root)
    try:
        _register(channels)
        receipt = _signed(channels, "pull_request_review_comment", {
            "action": "created",
            "pull_request": {"number": 9, "head": {"sha": old}, "base": {"sha": base}},
            "comment": {"id": 31, "user": {"id": 10}, "body": "Please recheck this line.", "commit_id": old,
                        "original_commit_id": old, "line": 2, "original_line": 2, "path": "note.txt", "side": "RIGHT"},
        })
        request = ReviewRequest(
            source_id="github", principal="8", destination=_DESTINATION, receipt_id=receipt["receipt_id"], head_sha=old,
        )
        initial = channels.reviews.observe(request)
        assert initial.anchor is not None and initial.anchor.line == 2

        def synchronize(before: str, after: str) -> None:
            _signed(channels, "pull_request", {
                "action": "synchronize", "before": before,
                "pull_request": {"id": 5, "number": 9, "head": {"sha": after}, "base": {"sha": base}},
            })

        synchronize(old, new)
        stale = channels.reviews.observe(request)
        assert stale.status == "stale" and stale.anchor is None
        assert stale.body == "Please recheck this line."
        config = tmp_path / "review.json"
        config.write_text(request.model_copy(update={"head_sha": new}).model_dump_json())
        remapped = json.loads(cli.run("delivery", "review", str(config)))
        assert remapped["status"] == "anchored"
        assert remapped["anchor"]["line"] == 3
        assert remapped["anchor"]["original_sha"] == old
        assert remapped["anchor"]["head_sha"] == new

        synchronize(new, changed)
        ambiguous = channels.reviews.observe(request.model_copy(update={"head_sha": changed}))
        assert ambiguous.status == "ambiguous" and ambiguous.anchor is None
        assert ambiguous.body == stale.body
    finally:
        channels.close()
