"""Compare the committed evidence of a local repair via CLI and SDK."""

from __future__ import annotations

import asyncio
import json
import subprocess
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import pytest

from praxis.adapters.sandbox.base import probe_backend
from praxis.interfaces.sdk import (
    CompletionPolicy,
    Item,
    ItemKind,
    Limits,
    ScriptedAdapter,
    TurnResult,
    TurnStatus,
    fold_turn_facts,
    load_scripted_responses,
    open_session,
    open_session_controls,
)
from praxis.protocol.session import SessionOptions
from tests.praxis.acceptance.test_background_host import HostCLI
from tests.praxis.acceptance.test_dirty_delivery import _git

_THREAD = "cross-layer"
_BRANCH = "praxis/offset"
_REF = f"refs/heads/{_BRANCH}"
_MESSAGE = "Honor the caller's offset"
_PROMPT = "Repair the offset calculation in the implementation and caller, and add regression coverage."
_ANSWER = "The offset calculation and regression coverage are ready."
_POLICY = CompletionPolicy(local_checks=("regression",), commit_branch=_BRANCH)
_TOKENS = 20_000
_BASE = {
    "offset.sh": 'offset() { printf "%s\\n" "$(($1 + 1))"; }\n',
    "entry.sh": '. ./offset.sh\noffset "$1"\n',
    "regression.sh": 'test "$(/bin/sh entry.sh 5 3)" = 8\n',
    "notes.txt": "tracked baseline\n",
}
_REPAIR = {
    "offset.sh": 'offset() { printf "%s\\n" "$(($1 + $2))"; }\n',
    "entry.sh": '. ./offset.sh\noffset "$1" "${2:-1}"\n',
    "regression.sh": (
        'set -e\ntest "$(/bin/sh entry.sh 5 3)" = 8\n'
        'test "$(/bin/sh entry.sh 7 0)" = 7\ntest "$(/bin/sh entry.sh 5)" = 6\n'
    ),
}


def _write(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def _seed(root: Path) -> None:
    _git(root, "init", "-q")
    for path, text in _BASE.items():
        _write(root / path, text)
    _git(root, "add", *sorted(_BASE))
    _git(root, "-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-qm", "seed")


def _dirty_copy(seed: Path, root: Path) -> tuple[bytes, bytes]:
    _git(root, "clone", "--quiet", "--local", str(seed), ".")
    _write(root / "notes.txt", "user staged\n")
    _git(root, "add", "--", "notes.txt")
    _write(root / "notes.txt", "user unstaged\n")
    _write(root / "scratch.txt", "user untracked\n")
    configuration = root / ".praxis"
    configuration.mkdir()
    _write(configuration / "delivery_checks.json", json.dumps({
        "checks": {"regression": {
            "command": "/bin/sh regression.sh && test ! -e scratch.txt && "
            'test "$(cat notes.txt)" = "tracked baseline" && printf checked',
        }},
    }))
    return _git(root, "rev-parse", "HEAD"), (root / ".git" / "index").read_bytes()


def _source_script(path: Path) -> None:
    _write(
        path,
        json.dumps(
            [
                {
                    "content": "",
                    "usage": {"input_tokens": 3, "output_tokens": 2},
                    "tool_calls": [
                        {"type": "tool_call", "call_id": f"read-{name}", "name": "read", "input": {"path": name}}
                        for name in _REPAIR
                    ],
                },
                {
                    "content": "",
                    "usage": {"input_tokens": 4, "output_tokens": 2},
                    "tool_calls": [
                        {
                            "type": "tool_call",
                            "call_id": f"edit-{name}",
                            "name": "write",
                            "input": {"path": name, "content": value},
                        }
                        for name, value in _REPAIR.items()
                    ],
                },
                {"content": _ANSWER, "usage": {"input_tokens": 5, "output_tokens": 2}},
                {"content": _ANSWER, "usage": {"input_tokens": 7, "output_tokens": 2}},
            ]
        ),
    )


@dataclass(frozen=True)
class Delivery:
    source: str
    rejected: str
    verify: str
    commit: str
    preview: str
    tree: str


def _cli_delivery(cli: HostCLI, script: Path, policy: Path, empty_script: Path) -> Delivery:
    def run(*args: str, code: int = 0) -> str:
        return cli.run(*args, "--thread", _THREAD, code=code)

    output = run(
        "run", _PROMPT, "--scripted", str(script), "--completion-policy", str(policy),
        "--max-tokens", str(_TOKENS), code=2,
    )
    source, = [line.split()[1] for line in output.splitlines() if line.startswith("turn: ")]
    options = ("--branch", _BRANCH, "--message", _MESSAGE, "--json")

    def approve(pending: dict, *, code: int = 0) -> str:
        request, = pending["approvals"]
        run("resume", pending["turn_id"], "--allow", request["call_id"], code=code)
        return pending["turn_id"]

    preview = json.loads(run("delivery", "preview", source, *options))
    pending = json.loads(run("delivery", "commit", *options, "--preview-id", preview["preview_id"], code=2))
    _write(cli.workspace / "entry.sh", "# concurrent editor save\n")
    rejected = approve(pending, code=1)
    assert not _git(cli.workspace, "for-each-ref", _REF)
    assert (cli.workspace / "entry.sh").read_text(encoding="utf-8") == "# concurrent editor save\n"
    _write(cli.workspace / "entry.sh", _REPAIR["entry.sh"])

    preview = json.loads(run("delivery", "preview", source, *options))
    assert preview["changed_paths"] == sorted(_REPAIR)
    verified = approve(json.loads(run(
        "delivery", "verify", "--check", "regression", "--preview-id", preview["preview_id"], "--json", code=2,
    )))
    pending = json.loads(run("delivery", "commit", *options, "--preview-id", preview["preview_id"], code=2))
    assert not _git(cli.workspace, "for-each-ref", _REF)
    committed = approve(pending)
    assert _ANSWER in run("resume", source, "--scripted", str(empty_script))
    return Delivery(source, rejected, verified, committed, preview["preview_id"], preview["tree"])


async def _sdk_delivery(root: Path, script: Path) -> Delivery:
    source_session = open_session(
        root, ScriptedAdapter(load_scripted_responses(script)), thread_id=_THREAD,
        options=SessionOptions(completion_policy=_POLICY, budget=Limits(tokens=_TOKENS)),
    )
    try:
        source = await source_session.submit(_PROMPT)
        assert (source.status, source.reason) == (TurnStatus.PAUSED, "completion_blocked")
    finally:
        await source_session.aclose()

    async def approve(pending: TurnResult, expected: TurnStatus = TurnStatus.COMPLETED) -> str:
        assert pending.status is TurnStatus.PAUSED
        request, = pending.pending_approvals
        controls = open_session_controls(root, thread_id=_THREAD)
        try:
            result = await controls.resume(pending.turn_id, approval={request.call_id: "allow"})
            assert result.status is expected, result
            return result.turn_id
        finally:
            await controls.aclose()

    controls = open_session_controls(root, thread_id=_THREAD)
    try:
        preview = await controls.commit_preview(source.turn_id, _BRANCH, _MESSAGE)
        pending = await controls.commit(_MESSAGE, _BRANCH, expected_preview_id=preview.preview_id)
        _write(root / "entry.sh", "# concurrent editor save\n")
        rejected = await approve(pending, TurnStatus.FAILED)
        assert not _git(root, "for-each-ref", _REF)
        assert (root / "entry.sh").read_text(encoding="utf-8") == "# concurrent editor save\n"
        _write(root / "entry.sh", _REPAIR["entry.sh"])

        preview = await controls.commit_preview(source.turn_id, _BRANCH, _MESSAGE)
        assert preview.changed_paths == tuple(sorted(_REPAIR)) and preview.tree
        verified = await approve(await controls.verify_changes("regression", preview_id=preview.preview_id))
        pending = await controls.commit(_MESSAGE, _BRANCH, expected_preview_id=preview.preview_id)
        assert not _git(root, "for-each-ref", _REF)
        committed = await approve(pending)
    finally:
        await controls.aclose()
    adapter = ScriptedAdapter([])
    source_session = open_session(root, adapter, resume_turn_id=source.turn_id)
    try:
        result = await source_session.resume(source.turn_id)
        assert result.status is TurnStatus.COMPLETED and result.output == _ANSWER
        assert adapter.last_request is None
    finally:
        await source_session.aclose()
    return Delivery(source.turn_id, rejected, verified, committed, preview.preview_id, preview.tree)


def _facts(entry: str, root: Path, delivery: Delivery, initial: tuple[bytes, bytes]) -> tuple:
    head, index = initial
    assert _git(root, "rev-parse", "HEAD") == head
    assert (root / ".git" / "index").read_bytes() == index
    assert (root / "scratch.txt").read_text(encoding="utf-8") == "user untracked\n"
    assert (root / "notes.txt").read_text(encoding="utf-8") == "user unstaged\n"
    assert _git(root, "show", ":notes.txt") == b"user staged\n"
    assert _git(root, "show", f"{_REF}:notes.txt") == b"tracked baseline\n"
    assert _git(root, "rev-parse", f"{_REF}^") == head
    assert _git(root, "rev-parse", f"{_REF}^{{tree}}").decode().strip() == delivery.tree
    sha = _git(root, "rev-parse", _REF).decode().strip()
    changed = _git(root, "diff-tree", "--no-commit-id", "--name-only", "-r", _REF).decode().splitlines()
    assert changed == sorted(_REPAIR)
    for name, text in _REPAIR.items():
        assert _git(root, "show", f"{_REF}:{name}").decode() == text

    controls = open_session_controls(root, thread_id=_THREAD, read_only=True)
    try:
        assert controls.result(delivery.source).status is TurnStatus.COMPLETED
        assert controls.turn_budget_limits(delivery.source).tokens == _TOKENS
        items = controls.items()

        def related(turn: str, kind: ItemKind) -> list[Item]:
            return [item for item in items if item.turn_id == turn and item.kind == kind]

        source_items = [item for item in items if item.turn_id == delivery.source]
        user, = related(delivery.source, ItemKind.USER_MESSAGE)
        assert user.payload["text"] == _PROMPT
        model = related(delivery.source, ItemKind.MODEL_RESPONSE)
        assert len(model) == 4
        calls = related(delivery.source, ItemKind.TOOL_DISPATCH)
        assert [item.payload["input"]["path"] for item in calls] == [*list(_REPAIR), *list(_REPAIR)]
        for tool, window in (("read", model[0]), ("write", model[1])):
            assert [item.payload["declaration_seq"] for item in calls if item.payload["name"] == tool] == [
                window.seq,
            ] * len(_REPAIR)
        claims = related(delivery.source, ItemKind.MODEL_BUDGET_CLAIM)
        spends = related(delivery.source, ItemKind.MODEL_BUDGET_DISPATCH)
        settled = related(delivery.source, ItemKind.MODEL_BUDGET_SETTLED)
        assert [item.payload["tokens"] for item in claims] == [5, 6, 7, 9]
        assert len(claims) == len(spends) == len(settled) == len(model)
        for claim, spend, receipt in zip(claims, spends, settled, strict=True):
            assert claim.seq < spend.seq < receipt.seq
            assert claim.payload["claim_id"] == spend.payload["claim_id"] == receipt.payload["claim_id"]
            assert receipt.payload["outcome"] == "settled" and receipt.payload["tokens"] == claim.payload["tokens"]
        latest_candidate = related(delivery.source, ItemKind.COMPLETION_CANDIDATE)[-1]
        assert latest_candidate.payload["version"] == sha and not latest_candidate.payload["blockers"]

        effects = []
        approval_seqs = []
        for operation in (delivery.rejected, delivery.verify, delivery.commit):
            declaration, = related(operation, ItemKind.OPERATOR_REQUEST)
            request, = related(operation, ItemKind.APPROVAL_REQUEST)
            decision, = related(operation, ItemKind.APPROVAL_DECISION)
            consumed, = related(operation, ItemKind.APPROVAL_CONSUMED)
            assert declaration.seq == request.payload["declaration_seq"] == decision.payload["declaration_seq"]
            assert request.seq == decision.payload["request_seq"] == consumed.payload["request_seq"]
            assert request.payload["input_hash"] == decision.payload["input_hash"]
            assert not related(operation, ItemKind.MODEL_RESPONSE)
            effects.append((request.payload["name"], request.payload["effects"]))
            approval_seqs.append([request.seq, decision.seq, consumed.seq])
        rejected, = related(delivery.rejected, ItemKind.TOOL_RESULT)
        assert rejected.payload["error"]["code"] == "delivery_conflict"
        assert not related(delivery.rejected, ItemKind.DELIVERY_COMMIT_INTENT)
        verified, = related(delivery.verify, ItemKind.TOOL_RESULT)
        checked = verified.payload["evidence"]
        assert verified.payload["status"] == "ok" and checked["exit_code"] == 0
        assert checked["tree"] == delivery.tree
        assert checked["version"] == checked["observed_version"] == delivery.preview
        committed, = related(delivery.commit, ItemKind.TOOL_RESULT)
        assert committed.payload["status"] == "ok"
        assert committed.payload["evidence"]["commit_sha"] == sha
        assert committed.payload["evidence"]["preview_id"] == delivery.preview
        assert {verified.item_id, committed.item_id} <= set(latest_candidate.payload["proof_ids"])
        print(json.dumps({
            "entry": entry, "base": head.decode().strip(), "ref": _REF, "commit": sha,
            "tree": delivery.tree, "preview": delivery.preview, "changed": changed,
            "unchanged_index_sha256": sha256(index).hexdigest(), "turn": delivery.source,
            "approval_request_decision_consumed_seqs": approval_seqs,
            "stale_receipt_seq": rejected.seq, "verification_receipt_seq": verified.seq,
            "commit_receipt_seq": committed.seq, "completion_candidate_seq": latest_candidate.seq,
        }))
        return head, delivery.tree, tuple(changed), tuple(effects), fold_turn_facts(source_items, unit_costs=None)
    finally:
        controls.close()


@pytest.mark.skipif(not probe_backend().available, reason="isolated local verification needs a sandbox backend")
def test_public_cli_and_sdk_deliver_the_same_cross_layer_repair(tmp_path: Path) -> None:
    seed = tmp_path / "seed"
    seed.mkdir()
    _seed(seed)
    failed = subprocess.run(("/bin/sh", "regression.sh"), cwd=seed, capture_output=True, check=False)
    assert failed.returncode == 1
    script = tmp_path / "script.json"
    _source_script(script)
    policy = tmp_path / "completion.json"
    _write(policy, _POLICY.model_dump_json())
    empty_script = tmp_path / "no-more-model.json"
    _write(empty_script, "[]")

    cli_root = tmp_path / "cli"
    cli_root.mkdir()
    cli = HostCLI(cli_root)
    sdk_root = tmp_path / "sdk"
    sdk_root.mkdir()
    cli_initial = _dirty_copy(seed, cli.workspace)
    sdk_initial = _dirty_copy(seed, sdk_root)
    cli_delivery = _cli_delivery(cli, script, policy, empty_script)
    sdk_delivery = asyncio.run(_sdk_delivery(sdk_root, script))

    cli_facts = _facts("cli", cli.workspace, cli_delivery, cli_initial)
    sdk_facts = _facts("sdk", sdk_root, sdk_delivery, sdk_initial)
    assert cli_facts == sdk_facts
    usage = cli_facts[-1]
    assert usage.tokens == 27 and usage.steps == 3
