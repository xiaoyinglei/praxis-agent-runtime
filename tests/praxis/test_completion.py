from __future__ import annotations

import asyncio
import json
import subprocess
from collections.abc import Iterator
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from praxis.adapters.sandbox.base import probe_backend
from praxis.adapters.workspaces.delivery import GitDelivery
from praxis.core import turn as turn_runtime
from praxis.core.agents import children_summary
from praxis.core.completion import CompletionEvidence, evaluate_completion
from praxis.core.delivery import DeliveryJournal
from praxis.core.events import EventBus
from praxis.core.locks import WorkspaceWriteLock
from praxis.core.statemachine import TurnStatus, transition
from praxis.interfaces.cli.main import EXIT_USAGE, app
from praxis.interfaces.sdk import ScriptedAdapter, open_channels, open_session, open_session_controls
from praxis.protocol.agents import ROOT_WORKSPACE_KEY
from praxis.protocol.channel_delivery import CIRequest, GitTarget, PublicationIntent, PublicationRequest
from praxis.protocol.channels import ChannelRegistration, OutboxState
from praxis.protocol.completion import CompletionCI, CompletionPolicy, CompletionPublication, completion_from_binding
from praxis.protocol.delivery import DeliveryConflictError
from praxis.protocol.items import ItemKind
from praxis.protocol.json import JsonValue
from praxis.protocol.messages import ToolCall
from praxis.protocol.models import ModelResponse, Usage
from praxis.protocol.operations import CheckObservation
from praxis.protocol.session import SessionOptions
from praxis.store.channel_delivery import put_intent_tx
from praxis.store.channel_outbox import get_outbox_tx, insert_outbox_tx, settle_outbox_tx
from praxis.store.channels import RegisteredSource
from praxis.store.log import ItemEntry, Store
from praxis.store.turns import create_turn
from tests.praxis.test_channel_publication_ci import _DESTINATION, _SIGNING, _register, _repository, _run, _signed
from tests.praxis.tool_facts import allow_permission

_ROOT = "parent"
_TURN = "source"
_OTHER = "other"


def test_policy_schema_is_strict_and_legacy_binding_has_no_requirements() -> None:
    assert completion_from_binding({}) is None
    policy = CompletionPolicy.model_validate_json(
        '{"version":1,"local_checks":["unit"],"integrate_write_children":true}',
    )
    assert policy.local_checks == ("unit",)
    with pytest.raises(ValidationError):
        CompletionPolicy.model_validate({"integrate_write_children": 1})
    with pytest.raises(ValidationError):
        CompletionPolicy.model_validate({"version": True})
    with pytest.raises(ValidationError):
        CompletionPolicy(local_checks=("unit", "unit"))
    with pytest.raises(ValidationError):
        CompletionPolicy(local_checks=("a" * 121,))
    with pytest.raises(ValidationError):
        CompletionPolicy.model_validate({"unexpected": False})
    with pytest.raises(ValueError):
        completion_from_binding({"completion_policy": None})


def test_invalid_completion_policy_is_rejected_before_sdk_or_cli_sampling(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    adapter = ScriptedAdapter([])
    invalid = {"integrate_write_children": 1}
    with pytest.raises(ValidationError):
        CompletionPolicy.model_validate(invalid)
    with pytest.raises(TypeError, match="completion_policy"):
        open_session(workspace, adapter, options=SessionOptions(completion_policy=invalid))
    assert adapter.last_request is None
    config = tmp_path / "completion.json"
    config.write_text('{"version":2}', encoding="utf-8")
    result = CliRunner().invoke(app, [
        "run", "finish", "--workspace", str(workspace), "--completion-policy", str(config),
        "--scripted", str(tmp_path / "unread-script.json"),
    ])
    assert result.exit_code == EXIT_USAGE, result.output
    assert "invalid completion policy" in result.output
    assert "scripted" not in result.output.split("Error", 1)[-1]
    assert not (workspace / ".praxis").exists()


def test_sdk_completion_resumes_with_live_receipts_and_rejects_an_external_save(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    note = workspace / "note.txt"
    note.write_text("ready\n", encoding="utf-8")
    policy = CompletionPolicy(local_checks=("smoke",))
    responses = [ModelResponse("done", (), Usage(1, 1), "stop")] * 2

    async def run() -> None:
        session = open_session(
            workspace, ScriptedAdapter(responses), thread_id=_ROOT, options=SessionOptions(completion_policy=policy)
        )
        try:
            first = await session.submit("complete the task")
            assert (first.status, first.reason) == (TurnStatus.PAUSED, "completion_blocked")
            assert first.verification == "pending"
            assert first.verification_checks == ("smoke",)
            assert first.verification_version is None and not first.verification_proof_ids
            assert completion_from_binding(session.status(first.turn_id).binding) == policy
            items = session.store.read_turn_items(first.turn_id)
            feedback, = [item for item in items if item.kind == ItemKind.COMPLETION_FEEDBACK]
            assert "local_check_required (smoke)" in feedback.payload["text"]
        finally:
            await session.aclose()

        config = workspace / ".praxis" / "delivery_checks.json"

        async def verify(command: str, expected: TurnStatus, verdict: str) -> None:
            config.write_text(json.dumps({"checks": {"smoke": {"command": command}}}), encoding="utf-8")
            controls = open_session_controls(workspace, thread_id=_ROOT)
            try:
                pending = await controls.verify_changes("smoke", current=True, source_turn_id=first.turn_id)
                if not probe_backend().available:
                    assert pending.verification == "unknown"
                    assert pending.status is TurnStatus.FAILED
                    assert not pending.pending_approvals
                    results = [item.payload for item in controls.items() if item.kind == ItemKind.TOOL_RESULT]
                    denied = results[-1]
                    assert (denied["name"], denied["error"]["code"], denied["error"]["message"]) == (
                        "verify_changes",
                        "permission_denied",
                        "sandbox_unavailable",
                    )
                    return
                approval, = pending.pending_approvals
                assert pending.verification == "pending" and pending.verification_checks == ("smoke",)
                checked = await controls.resume(pending.turn_id, approval={approval.call_id: "allow"})
                assert checked.status is expected, checked
                assert checked.verification == verdict, checked
                assert checked.verification_checks == ("smoke",)
                if verdict == "unknown":
                    assert checked.reason == "verification_unavailable"
                    assert not checked.verification_proof_ids and checked.verification_version is None
                else:
                    assert checked.verification_version and len(checked.verification_proof_ids) == 1
                assert controls.result(checked.turn_id).verification == checked.verification
            finally:
                await controls.aclose()

        async def resume(expected: TurnStatus, verification: str) -> None:
            adapter = ScriptedAdapter([])
            reopened = open_session(workspace, adapter, resume_turn_id=first.turn_id)
            try:
                resumed = await reopened.resume(first.turn_id)
                assert resumed.status is expected, resumed
                assert resumed.verification == verification
                assert reopened.result(first.turn_id).verification == verification
                if verification == "passed":
                    receipt = next(item for item in reversed(reopened.items()) if item.kind == ItemKind.TOOL_RESULT)
                    assert resumed.verification_version and resumed.verification_checks == ("smoke",)
                    assert resumed.verification_proof_ids == (receipt.item_id,)
                assert adapter.last_request is None
            finally:
                await reopened.aclose()

        await verify("exit 1", TurnStatus.FAILED, "failed")
        await resume(TurnStatus.PAUSED, "failed" if probe_backend().available else "pending")
        if not probe_backend().available:
            return  # The denied check cannot satisfy the original Turn's completion policy.
        empty = workspace / "empty"
        empty.mkdir()
        await verify("test ! -d empty", TurnStatus.FAILED, "unknown")
        empty.rmdir()
        command = 'test "$(cat note.txt)" = ready && printf isolated > marker.txt'
        await verify(command, TurnStatus.COMPLETED, "passed")
        note.write_text("editor change\n", encoding="utf-8")
        await resume(TurnStatus.PAUSED, "pending")
        assert note.read_text(encoding="utf-8") == "editor change\n"
        note.write_text("ready\n", encoding="utf-8")
        await verify(command, TurnStatus.COMPLETED, "passed")
        await resume(TurnStatus.COMPLETED, "passed")
        status = CliRunner().invoke(app, ["status", first.turn_id, "--workspace", str(workspace), "--thread", _ROOT])
        assert status.exit_code == 0 and "verification: passed" in status.output and "smoke" in status.output
        assert "workspace matches checked version" in status.output
        note.write_text("new work after completion\n", encoding="utf-8")
        changed = CliRunner().invoke(app, ["status", first.turn_id, "--workspace", str(workspace), "--thread", _ROOT])
        assert changed.exit_code == 0 and "verification: passed" in changed.output
        assert "workspace differs from checked version" in changed.output
        assert not (workspace / "marker.txt").exists()

    asyncio.run(run())


def _create(store: Store, workspace: Path) -> None:
    store.ensure_thread(_ROOT)
    for turn in (_TURN, _OTHER):
        create_turn(store, turn_id=turn, thread_id=_ROOT, binding={ROOT_WORKSPACE_KEY: str(workspace)})


def _record(
    store: Store, turn: str, name: str, args: dict[str, JsonValue], metadata: dict[str, JsonValue], *,
    status: str = "ok", source: str = "builtin",
) -> None:
    (window,) = store.append_items(
        _ROOT,
        turn,
        [
            ItemEntry(
                ItemKind.MODEL_RESPONSE,
                {
                    "tool_calls": ({"type": "tool_call", "call_id": name, "name": name, "input": args},),
                },
            )
        ],
    )
    call = store.append_items(
        _ROOT,
        turn,
        [
            ItemEntry(
                ItemKind.TOOL_DISPATCH,
                {
                    "permission": allow_permission(),
                    "source": source,
                    "call_id": name,
                    "name": name,
                    "declaration_seq": window.seq,
                    "input": args,
                },
            )
        ],
    )[0]
    store.append_items(
        _ROOT,
        turn,
        [
            ItemEntry(
                ItemKind.TOOL_RESULT,
                {
                    "dispatch_id": call.item_id,
                    "call_id": name,
                    "name": name,
                    "declaration_seq": window.seq,
                    "status": status,
                    "evidence": metadata,
                    **({"output": "done"} if status == "ok" else {"error": {"code": status, "message": "failed"}}),
                },
            )
        ],
    )


def _verification(store: Store, turn: str, *, source_turn: str | None, status: str = "ok") -> None:
    arguments: dict[str, JsonValue] = {"check": "unit", "checkpoint_id": "a" * 40}
    metadata: dict[str, JsonValue] = {
        "check": "unit", "selector": "checkpoint_id", "version": "a" * 40, "observed_version": "a" * 40,
        "tree": "b" * 40, "exit_code": 0, "check_revision": "unit:" + "c" * 64,
        "observed_check_revision": "unit:" + "c" * 64,
    }
    if source_turn is not None:
        metadata["source_turn_id"] = source_turn
    _record(store, turn, "verify_changes", arguments, metadata, status=status)


def test_local_receipt_must_bind_source_and_current_version_after_mutation(tmp_path: Path) -> None:
    store = Store(tmp_path / "turns.sqlite")
    try:
        _create(store, tmp_path)
        policy = CompletionPolicy(local_checks=("unit",))

        def evaluate(current: bool = True) -> CompletionEvidence:
            return evaluate_completion(
                store, turn_id=_TURN, thread_id=_ROOT, workspace=tmp_path, policy=policy,
                current_check=lambda _receipt, _commit: "live-tree" if current else None,
            )

        assert evaluate().blockers[0].code == "local_check_required"
        _verification(store, _OTHER, source_turn=None)
        assert evaluate().blockers[0].code == "local_check_required"
        _verification(store, _OTHER, source_turn=_TURN)
        assert evaluate().blockers == ()
        assert evaluate().version == "live-tree"
        assert evaluate(False).blockers[0].code == "local_check_required"

        _record(store, _TURN, "apply_patch", {}, {"file_changes": ({"path": "changed"},)})
        assert evaluate().blockers[0].code == "local_check_required"
        _verification(store, _TURN, source_turn=None)
        assert evaluate().blockers == ()
        _verification(store, _TURN, source_turn=None, status="error")
        assert evaluate().blockers[0].code == "local_check_required"
    finally:
        store.close()


def test_selected_write_child_needs_successful_integration_or_explicit_discard(tmp_path: Path) -> None:
    store = Store(tmp_path / "turns.sqlite")
    try:
        _create(store, tmp_path)
        child = "child"
        store.ensure_thread(child)
        create_turn(store, turn_id="child-turn", thread_id=child, binding={"parent_turn_id": _TURN})
        store.append_items(_ROOT, _TURN, [ItemEntry(ItemKind.CHILD_ALLOCATION, {
            "child_thread_id": child, "child_root_turn_id": "child-turn", "parent_turn_id": _TURN,
            "workspace_mode": "write", "workspace": str(tmp_path / child), "allocation_id": "allocation",
        })])

        def evaluate(policy: CompletionPolicy) -> CompletionEvidence:
            return evaluate_completion(store, turn_id=_TURN, thread_id=_ROOT, workspace=tmp_path, policy=policy)

        assert not evaluate(CompletionPolicy()).blockers
        policy = CompletionPolicy(integrate_write_children=True)
        assert evaluate(policy).blockers[0].disposition == "wait"
        transition(store, EventBus(), "child-turn", TurnStatus.COMPLETED, reason="test")
        assert evaluate(policy).blockers[0].code == "child_disposition_required"
        _record(store, _TURN, "integrate_child_workspace", {"child_thread_id": child, "action": "inspect"}, {
            "child_thread_id": child, "action": "inspect", "bundle_id": "d" * 64,
        })
        assert evaluate(policy).blockers[0].code == "child_disposition_required"
        _record(store, _TURN, "integrate_child_workspace", {"child_thread_id": child, "action": "discard"}, {
            "child_thread_id": child, "action": "discard",
        })
        assert not evaluate(policy).blockers
    finally:
        store.close()


def _git(workspace: Path, *arguments: str) -> str:
    return subprocess.run(
        ("git", "-C", str(workspace), "-c", "user.name=Test", "-c", "user.email=test@example.invalid", *arguments),
        check=True, capture_output=True, text=True,
    ).stdout.strip()


@pytest.fixture
def committed_workspace(tmp_path: Path) -> Iterator[tuple[Store, Path, DeliveryJournal, str]]:
    workspace = (tmp_path / "repo").resolve()
    workspace.mkdir()
    _git(workspace, "init", "-q", "-b", "main")
    file = workspace / "file.txt"
    file.write_bytes(before := b"base\n")
    _git(workspace, "add", "file.txt")
    _git(workspace, "commit", "-qm", "base")
    store = Store(tmp_path / "turns.sqlite")
    try:
        store.ensure_thread(_ROOT)
        create_turn(store, turn_id=_TURN, thread_id=_ROOT, binding={
            ROOT_WORKSPACE_KEY: str(workspace), "enable_delivery": True,
        })
        create_turn(store, turn_id=_OTHER, thread_id=_ROOT, binding={ROOT_WORKSPACE_KEY: str(workspace)})
        file.write_bytes(after := b"delivery\n")
        _record(store, _TURN, "write", {"path": str(file)}, {"file_changes": ({
            "path": str(file), "before": {"mode": 0o644, "sha256": sha256(before).hexdigest()},
            "after": {"mode": 0o644, "sha256": sha256(after).hexdigest()},
        },)})
        journal = DeliveryJournal(store, _ROOT, workspace, GitDelivery(workspace))
        branch, message = "praxis/delivery", "Delivery"
        preview = journal.preview(_TURN, branch, message)
        args = {"preview_id": preview.preview_id, "branch_name": branch, "message": message}
        (window,) = store.append_items(
            _ROOT,
            _OTHER,
            [
                ItemEntry(
                    ItemKind.MODEL_RESPONSE,
                    {
                        "tool_calls": (
                            {"type": "tool_call", "call_id": "commit", "name": "commit_changes", "input": args},
                        ),
                    },
                )
            ],
        )
        call = store.append_items(
            _ROOT,
            _OTHER,
            [
                ItemEntry(
                    ItemKind.TOOL_DISPATCH,
                    {
                        "permission": allow_permission(),
                        "source": "builtin",
                        "call_id": "commit",
                        "name": "commit_changes",
                        "declaration_seq": window.seq,
                        "input": args,
                    },
                )
            ],
        )[0]
        with WorkspaceWriteLock(workspace) as lock:
            assert lock.try_acquire()
            result = journal.commit(lock.fd, _OTHER, call.item_id, preview.preview_id, branch, message)
        assert result.status == "committed"
        sha = result.intent.commit_sha
        store.append_items(
            _ROOT,
            _OTHER,
            [
                ItemEntry(
                    ItemKind.TOOL_RESULT,
                    {
                        "dispatch_id": call.item_id,
                        "call_id": "commit",
                        "name": "commit_changes",
                        "declaration_seq": window.seq,
                        "status": "ok",
                        "output": "committed",
                        "evidence": {
                            "workspace": str(workspace),
                            "target_ref": preview.target_ref,
                            "commit_sha": sha,
                            "preview_id": preview.preview_id,
                        },
                    },
                )
            ],
        )
        yield store, workspace, journal, sha
    finally:
        store.close()


@pytest.mark.parametrize("writable", [True, False])
def test_only_unaccounted_writers_invalidate_a_delivery_candidate(
    committed_workspace: tuple[Store, Path, DeliveryJournal, str], writable: bool,
) -> None:
    store, _, journal, _ = committed_workspace
    (window,) = store.append_items(
        _ROOT,
        _TURN,
        [
            ItemEntry(
                ItemKind.MODEL_RESPONSE,
                {
                    "tool_calls": ({"type": "tool_call", "call_id": "process", "name": "bash", "input": {}},),
                },
            )
        ],
    )
    store.append_items(
        _ROOT,
        _TURN,
        [
            ItemEntry(
                ItemKind.TOOL_DISPATCH,
                {
                    "permission": allow_permission(),
                    "source": "builtin",
                    "name": "bash",
                    "call_id": "process",
                    "declaration_seq": window.seq,
                    "effects": ("execute_process",),
                    "workspace_writable": writable,
                    "input": {},
                },
            )
        ],
    )
    branch = "praxis/delivery"
    if writable:
        assert journal.completion_commit(_TURN, branch) is None
        with pytest.raises(DeliveryConflictError, match="incomplete"):
            journal.preview(_TURN, branch, "Delivery")
    else:
        assert journal.completion_commit(_TURN, branch) is not None


def test_commit_proof_binds_the_source_and_rechecks_the_live_candidate_and_ref(
    committed_workspace: tuple[Store, Path, DeliveryJournal, str],
) -> None:
    store, workspace, journal, sha = committed_workspace
    policy = CompletionPolicy(commit_branch="praxis/delivery")

    def evaluate(turn_id: str = _TURN) -> CompletionEvidence:
        return evaluate_completion(
            store, turn_id=turn_id, thread_id=_ROOT, workspace=workspace, policy=policy, delivery=journal,
        )

    assert evaluate().blockers == ()
    assert evaluate().version == sha
    assert evaluate(_OTHER).blockers[0].code == "commit_required"
    (workspace / "file.txt").write_bytes(b"external edit\n")
    assert evaluate().blockers[0].code == "commit_required"
    (workspace / "file.txt").write_bytes(b"delivery\n")
    _git(workspace, "update-ref", "refs/heads/praxis/delivery", "HEAD")
    assert evaluate().blockers[0].code == "commit_required"


def test_committed_candidate_requires_verification_of_the_exact_git_tree(
    committed_workspace: tuple[Store, Path, DeliveryJournal, str],
) -> None:
    store, workspace, journal, sha = committed_workspace
    policy = CompletionPolicy(commit_branch="praxis/delivery", local_checks=("unit",))

    def evaluate() -> CompletionEvidence:
        return evaluate_completion(
            store, turn_id=_TURN, thread_id=_ROOT, workspace=workspace, policy=policy, delivery=journal,
            current_check=lambda _receipt, _commit: "verified",
        )

    _verification(store, _TURN, source_turn=None)
    assert evaluate().blockers[0].code == "local_check_required"
    preview = journal.preview(_TURN, "praxis/delivery", "Delivery")
    arguments: dict[str, JsonValue] = {"check": "unit", "preview_id": preview.preview_id}
    metadata: dict[str, JsonValue] = {
        "selector": "preview_id", "version": preview.preview_id, "observed_version": preview.preview_id,
        "check": "unit", "check_revision": "unit:revision", "observed_check_revision": "unit:revision",
        "exit_code": 0, "tree": "f" * 40,
    }
    _record(store, _OTHER, "verify_changes", arguments, metadata)
    assert evaluate().blockers[0].code == "local_check_required"
    _record(store, _OTHER, "verify_changes", arguments, {**metadata, "tree": preview.tree})
    assert evaluate().blockers == ()
    assert evaluate().version == sha


def test_only_exact_current_ci_passes(
    committed_workspace: tuple[Store, Path, DeliveryJournal, str],
) -> None:
    store, workspace, journal, sha = committed_workspace
    ci = CompletionCI(source_id="source", destination="github:test/repo:9", principal="42", checks=("7:unit",))
    policy = CompletionPolicy(commit_branch="praxis/delivery", ci=ci)
    current = CheckObservation("test/repo", 9, sha, "passed", sha, (("7:unit", "pass"),))

    def evaluate(observation: CheckObservation) -> CompletionEvidence:
        def read(request: CIRequest) -> CheckObservation:
            assert request.head_sha == sha
            assert request.checks == ("7:unit",)
            return observation

        return evaluate_completion(
            store, turn_id=_TURN, thread_id=_ROOT, workspace=workspace, policy=policy, delivery=journal, ci_checks=read,
        )

    for stale in (
        replace(current, observed_sha="a" * 40), replace(current, expected_sha="a" * 40),
        replace(current, pull_request=91), replace(current, repository="test/other"),
        replace(current, checks=(("8:unit", "pass"),)), replace(current, status="pending"),
    ):
        assert evaluate(stale).blockers[0].disposition == "wait"
    assert evaluate(current).blockers == ()
    assert evaluate(current).version == sha


def test_completion_rechecks_a_signed_head_change_before_terminal_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TEST_DELIVERY_SIGNER", _SIGNING)
    base_sha = _repository(tmp_path)
    branch = "praxis/delivery"
    policy = CompletionPolicy(commit_branch=branch, ci=CompletionCI(
        source_id="github", destination=_DESTINATION, principal="8", checks=("7:unit",),
    ))

    async def run() -> None:
        adapter = ScriptedAdapter(
            [
                ModelResponse(
                    "",
                    (
                        ToolCall(
                            "delivery-write",
                            "write",
                            {
                                "path": "delivery.txt",
                                "content": "candidate\n",
                            },
                        ),
                    ),
                    Usage(1, 1),
                    "tool_calls",
                ),
                ModelResponse("ready for delivery", (), Usage(1, 1), "stop"),
                ModelResponse("signed checks are green", (), Usage(1, 1), "stop"),
            ]
        )
        source = open_session(
            tmp_path,
            adapter,
            thread_id="delivery-thread",
            options=SessionOptions(completion_policy=policy, enable_delivery=True),
        )
        channels = open_channels(tmp_path)
        try:
            first = await source.submit("Write and deliver a file with the required CI proof")
            assert (first.status, first.reason) == (TurnStatus.PAUSED, "completion_blocked")
            preview = await source.commit_preview(first.turn_id, branch, "Deliver the CI candidate")
            pending = await source.commit("Deliver the CI candidate", branch, expected_preview_id=preview.preview_id)
            approval, = pending.pending_approvals
            committed = await source.resume(pending.turn_id, approval={approval.call_id: "allow"})
            assert committed.status is TurnStatus.COMPLETED, committed

            sha = _git(tmp_path, "rev-parse", f"refs/heads/{branch}")
            request = CIRequest(
                source_id="github", destination=_DESTINATION, principal="8", head_sha=sha, checks=("7:unit",),
            )
            _register(channels)
            channels.ci.watch(request)
            _signed(channels, "check_run", {"action": "completed", "check_run": _run(sha, 11)})
            assert channels.ci.checks(request).status == "passed"

            attempted_completion = False

            def interleave_head_change(store, bus, turn_id, to, **kwargs):
                nonlocal attempted_completion
                if turn_id == first.turn_id and to is TurnStatus.COMPLETED and not attempted_completion:
                    attempted_completion = True
                    # The signed ingress is a separate connection to the same database.
                    _signed(channels, "pull_request", {"action": "synchronize", "before": sha, "pull_request": {
                        "number": 9, "id": 9, "head": {"sha": base_sha},
                    }})
                    assert channels.ci.checks(request).status == "stale"
                return transition(store, bus, turn_id, to, **kwargs)

            monkeypatch.setattr(turn_runtime, "transition", interleave_head_change)
            result = await source.resume(first.turn_id)
            assert attempted_completion
            assert (result.status, result.reason) == (TurnStatus.PAUSED, "completion_waiting")
            assert result.verification == "pending" and result.verification_checks == ("7:unit",)
            candidates = [
                item for item in source.store.read_turn_items(first.turn_id)
                if item.kind == ItemKind.COMPLETION_CANDIDATE
            ]
            assert candidates[-1].payload["blockers"][0]["code"] == "ci_current_checks_required"
        finally:
            channels.close()
            await source.aclose()

    asyncio.run(run())


def test_publication_needs_a_sent_exact_managed_outbox_receipt(
    committed_workspace: tuple[Store, Path, DeliveryJournal, str],
) -> None:
    store, workspace, journal, sha = committed_workspace
    publication = CompletionPublication(
        source_id="source", destination="github:test/repo:9", principal="42", kind="push",
    )
    policy = CompletionPolicy(commit_branch="praxis/delivery", publication=publication)

    def evaluate() -> CompletionEvidence:
        return evaluate_completion(
            store, turn_id=_TURN, thread_id=_ROOT, workspace=workspace, policy=policy, delivery=journal,
        )

    assert evaluate().blockers[0].code == "publication_required"
    request = PublicationRequest.model_validate(publication.model_dump())
    source = RegisteredSource(
        ChannelRegistration.model_validate({
            "source": {"source_id": "source", "kind": "github", "repository": "test/repo",
                       "webhook_secret_env": "TEST_COMPLETION_WEBHOOK", "outbound_token_env": "TEST_COMPLETION_TOKEN",
                       "outbound_principal": "42"},
            "routes": [{"destination": "github:test/repo:9", "thread_id": _ROOT,
                        "grants": [{"principal": "42", "operations": ["push"]}]}],
            "ceiling": {},
        }),
        str(workspace), 1, True,
    )
    committed = journal.completion_commit(_TURN, "praxis/delivery")
    assert committed is not None
    intent = PublicationIntent(
        operation_id="a" * 64, preview_id="b" * 64, workspace=str(workspace), thread_id=_ROOT,
        source_revision=1, actor="42", policy_revision="1", expires_at=20, request=request,
        target=GitTarget(repository="test/repo", remote="origin", branch="praxis/delivery", head_sha=sha),
        target_version=2, repository_id=committed[1].intent.preview.repository_id,
    )
    call = store.append_items(
        _ROOT,
        _OTHER,
        [
            ItemEntry(
                ItemKind.TOOL_DISPATCH,
                {
                    "source": "builtin",
                    "name": "push_delivery",
                    "input": {"preview_id": intent.preview_id},
                },
            )
        ],
    )[0]
    store.transact(lambda conn: (
        put_intent_tx(conn, intent),
        insert_outbox_tx(
            conn, operation_id=intent.operation_id, source=source, principal=request.principal,
            destination=request.destination, thread_id=_ROOT, turn_id=_OTHER, source_item_id=call.item_id,
            kind="push", text="", now=10, expires_at=20,
        ),
    ))
    store.append_items(
        _ROOT,
        _OTHER,
        [
            ItemEntry(
                ItemKind.PUBLICATION_QUEUED,
                {
                    "workspace": str(workspace),
                    "kind": "push",
                    "operation_id": intent.operation_id,
                    "dispatch_id": call.item_id,
                    "preview_id": intent.preview_id,
                },
            )
        ],
    )

    def settle(state: OutboxState, remote_id: str | None = None) -> None:
        def write(conn):
            row = get_outbox_tx(conn, str(workspace), intent.operation_id)
            assert row is not None
            settle_outbox_tx(conn, row, state, remote_id=remote_id)

        store.transact(write)

    assert evaluate().blockers[0].code == "publication_pending"
    settle("sent", "c" * 40)
    assert evaluate().blockers[0].disposition == "reconcile"
    settle("sent", sha)
    assert evaluate().blockers == ()


def test_unknown_effects_block_plain_completion_and_keep_a_stable_digest(tmp_path: Path) -> None:
    store = Store(tmp_path / "turns.sqlite")
    try:
        _create(store, tmp_path)

        def evaluate(*unknown: str) -> CompletionEvidence:
            return evaluate_completion(
                store, turn_id=_TURN, thread_id=_ROOT, workspace=tmp_path, policy=None, unknown_calls=unknown,
            )

        assert evaluate().blockers == ()
        unknown = evaluate("first", "second")
        assert all(blocker.disposition == "reconcile" for blocker in unknown.blockers)
        assert evaluate("second", "first", "second").digest == unknown.digest
    finally:
        store.close()


def test_split_child_delivery_requires_all_inspected_versions_and_fresh_parent_check(tmp_path: Path) -> None:
    store = Store(tmp_path / "turns.sqlite")
    try:
        _create(store, tmp_path)
        store.ensure_thread("child")
        create_turn(store, turn_id="child-turn", thread_id="child", binding={"parent_turn_id": _TURN})
        store.append_items(_ROOT, _TURN, [ItemEntry(ItemKind.CHILD_ALLOCATION, {
            "child_thread_id": "child", "child_root_turn_id": "child-turn", "parent_turn_id": _TURN,
            "workspace_mode": "write", "workspace": str(tmp_path / "child"), "allocation_id": "allocation",
        })])
        transition(store, EventBus(), "child-turn", TurnStatus.COMPLETED, reason="test")

        def blockers() -> set[str]:
            evidence = evaluate_completion(
                store, turn_id=_TURN, thread_id=_ROOT, workspace=tmp_path,
                policy=CompletionPolicy(integrate_write_children=True, local_checks=("unit",)),
                current_check=lambda _receipt, _commit: "live-tree",
            )
            return {b.code for b in evidence.blockers}

        def inspect(entries: dict[str, str], bundle: str, *, subset: bool) -> None:
            args: dict[str, JsonValue] = {"child_thread_id": "child", "action": "inspect"}
            if subset:
                args["paths"] = tuple(entries)
            _record(store, _TURN, "integrate_child_workspace", args, {
                **args, "paths": tuple(entries), "entry_ids": entries, "bundle_id": bundle,
            })

        def apply(paths: tuple[str, ...], bundle: str, *, conflict: bool = False) -> None:
            args: dict[str, JsonValue] = {
                "child_thread_id": "child", "action": "apply", "bundle_id": bundle, "paths": paths,
            }
            _record(store, _TURN, "integrate_child_workspace", args, {
                **args, "conflicts": paths if conflict else (), "applied": () if conflict else paths,
                "file_changes": (),
            }, status="error" if conflict else "ok")

        def disposition() -> str | None:
            child, = children_summary(store, _ROOT, _TURN)
            assert child.state == "done"
            return child.integration

        assert disposition() == "unreviewed"
        inspect({"a": "1", "b": "2"}, "f" * 64, subset=False)
        _verification(store, _TURN, source_turn=None)
        apply(("a", "b"), "f" * 64, conflict=True)
        assert disposition() == "reviewed"
        assert blockers() == {"child_disposition_required"}
        inspect({"a": "1"}, "a" * 64, subset=True)
        apply(("a",), "a" * 64)
        assert disposition() == "partial"
        assert blockers() == {"child_disposition_required", "local_check_required"}
        _verification(store, _TURN, source_turn=None)
        inspect({"b": "2"}, "b" * 64, subset=True)
        apply(("b",), "b" * 64)
        assert disposition() == "applied"
        assert blockers() == {"local_check_required"}
        _verification(store, _TURN, source_turn=None)
        assert not blockers()
        inspect({"a": "3", "b": "2"}, "c" * 64, subset=False)
        assert disposition() == "partial"
        assert blockers() == {"child_disposition_required"}
    finally:
        store.close()
