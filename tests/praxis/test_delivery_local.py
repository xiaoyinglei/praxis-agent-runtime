"""The local delivery adapter against real Git workspaces."""

from __future__ import annotations

import hashlib
import multiprocessing
import os
import pickle
import shlex
import signal
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest

from praxis.adapters.workspaces.delivery import GitDelivery
from praxis.core.locks import WorkspaceWriteLock
from praxis.protocol.delivery import (
    DeliveryCandidate,
    DeliveryChange,
    DeliveryCommitIntent,
    DeliveryConflictError,
    DeliveryError,
    DeliveryFileVersion,
    DeliveryUnavailableError,
)


def _git(root: Path, *args: str, input_data: bytes | None = None) -> bytes:
    return subprocess.run(
        ("git", "-C", str(root), "-c", "user.name=Test", "-c", "user.email=test@example.invalid", *args),
        check=True, capture_output=True, input=input_data,
    ).stdout


def _version(data: bytes) -> DeliveryFileVersion:
    return DeliveryFileVersion(hashlib.sha256(data).hexdigest(), "100644")


def _candidate() -> DeliveryCandidate:
    return DeliveryCandidate(
        "source-turn", (DeliveryChange("agent.txt", _version(b"base\n"), _version(b"ours\r\n")),),
        "praxis/delivery", "Deliver selected file",
    )


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "--quiet", "--initial-branch=main")
    (root / "agent.txt").write_bytes(b"base\n")
    (root / "user.txt").write_bytes(b"base user\n")
    (root / ".gitattributes").write_text("agent.txt text eol=lf filter=probe diff=probe\n", encoding="utf-8")
    _git(root, "add", ".")
    _git(root, "commit", "-qm", "base")
    (root / "agent.txt").write_bytes(b"ours\r\n")
    return root


def test_commits_raw_candidate_without_helpers_or_changes_to_index_and_head(repo: Path) -> None:
    (repo / "user.txt").write_bytes(b"user staged\n")
    _git(repo, "add", "user.txt")
    (repo / "user.txt").write_bytes(b"user unstaged\n")
    (repo / "untracked").write_bytes(b"user untracked\n")
    head = _git(repo, "rev-parse", "HEAD")
    index = (repo / ".git/index").read_bytes()
    marker = repo / "helper-ran"
    probe = shlex.join((sys.executable, "-c", f"from pathlib import Path; Path({str(marker)!r}).touch()"))
    _git(repo, "config", "filter.probe.clean", probe)
    _git(repo, "config", "diff.probe.textconv", probe)
    hooks = repo / ".git/hooks"
    hook = hooks / "reference-transaction"
    hook.write_text(f"#!/bin/sh\n{probe}\n", encoding="utf-8")
    hook.chmod(0o755)

    candidate = _candidate()
    service = GitDelivery(repo)
    preview = service.preview(candidate)
    assert not preview.conflicts and preview.tree
    assert preview.changed_paths == ("agent.txt",)
    assert preview.base_sha.encode() == head.strip()
    assert preview.index_digest == hashlib.sha256(index).hexdigest()
    assert "ours" in preview.diff_excerpt and "user staged" not in preview.diff_excerpt
    intents: list[DeliveryCommitIntent] = []

    def record(intent: DeliveryCommitIntent) -> None:
        assert intent.preview == preview
        assert _git(repo, "cat-file", "-t", intent.commit_sha) == b"commit\n"
        assert subprocess.run(
            ("git", "-C", str(repo), "show-ref", "--verify", "--quiet", preview.target_ref)
        ).returncode != 0
        intents.append(intent)

    with WorkspaceWriteLock(repo) as lock:
        assert lock.try_acquire()
        result = service.commit(lock.fd, candidate, preview.preview_id, record_intent=record)
    assert result.status == "committed" and result.intent == intents[0]
    assert GitDelivery(repo).reconcile(intents[0]).status == "committed"
    assert _git(repo, "show", f"{result.intent.commit_sha}:agent.txt") == b"ours\r\n"
    assert _git(repo, "show", f"{result.intent.commit_sha}:user.txt") == b"base user\n"
    assert _git(repo, "rev-parse", "HEAD") == head
    assert (repo / ".git/index").read_bytes() == index
    assert (repo / "user.txt").read_bytes() == b"user unstaged\n"
    assert (repo / "untracked").read_bytes() == b"user untracked\n"
    assert not marker.exists()


@pytest.mark.parametrize("dimension", ["preimage", "postimage", "staged"])
def test_refuses_unowned_file_evidence(repo: Path, dimension: str) -> None:
    candidate = _candidate()
    if dimension == "preimage":
        candidate = replace(candidate, changes=(replace(candidate.changes[0], before=_version(b"user dirty\n")),))
    elif dimension == "postimage":
        (repo / "agent.txt").write_bytes(b"another editor save\n")
    else:
        _git(repo, "add", "agent.txt")
    preview = GitDelivery(repo).preview(candidate)
    assert preview.tree is None
    assert [entry.path for entry in preview.conflicts] == ["agent.txt"]
    assert dimension in preview.conflicts[0].reason


def test_approval_binds_the_entire_real_index(repo: Path) -> None:
    service = GitDelivery(repo)
    candidate = _candidate()
    preview = service.preview(candidate)
    (repo / "user.txt").write_bytes(b"user staged later\n")
    _git(repo, "add", "user.txt")
    index = (repo / ".git/index").read_bytes()
    intents: list[DeliveryCommitIntent] = []
    with WorkspaceWriteLock(repo) as lock:
        assert lock.try_acquire()
        with pytest.raises(DeliveryConflictError, match="preview"):
            service.commit(lock.fd, candidate, preview.preview_id, record_intent=intents.append)
    assert not intents
    assert (repo / ".git/index").read_bytes() == index


def test_candidate_preserves_git_modes_and_only_selected_paths(repo: Path) -> None:
    (repo / "script").write_bytes(b"#!/bin/sh\n")
    (repo / "script").chmod(0o751)
    (repo / "link").symlink_to("../example")
    (repo / "user.txt").unlink()
    candidate = replace(_candidate(), changes=(
        DeliveryChange("script", None, DeliveryFileVersion(_version(b"#!/bin/sh\n").sha256, "100755")),
        DeliveryChange("link", None, DeliveryFileVersion(_version(b"../example").sha256, "120000")),
        DeliveryChange("user.txt", _version(b"base user\n"), None),
    ))
    service = GitDelivery(repo)
    preview = service.preview(candidate)
    assert preview.changed_paths == ("link", "script", "user.txt")
    assert not preview.conflicts and preview.tree is not None
    entries = _git(repo, "ls-tree", preview.tree)
    assert any(line.startswith(b"100755 ") and line.endswith(b"\tscript") for line in entries.splitlines())
    assert any(line.startswith(b"120000 ") and line.endswith(b"\tlink") for line in entries.splitlines())
    assert b"\tuser.txt" not in entries
    assert _git(repo, "show", preview.tree + ":agent.txt") == b"base\n"
    assert _git(repo, "show", preview.tree + ":link") == b"../example"


def test_materialize_reads_exact_git_objects_into_an_isolated_root(repo: Path) -> None:
    attrs = repo / ".gitattributes"
    attrs.write_bytes(attrs.read_bytes() + b"user.txt export-ignore\n")
    _git(repo, "add", ".gitattributes")
    _git(repo, "commit", "-qm", "archive attributes are present")
    script = b"#!/bin/sh\r\n"
    (repo / "script").write_bytes(script)
    (repo / "script").chmod(0o751)
    (repo / "link").symlink_to("script")
    candidate = replace(_candidate(), changes=(
        *_candidate().changes,
        DeliveryChange("script", None, DeliveryFileVersion(hashlib.sha256(script).hexdigest(), "100755")),
        DeliveryChange("link", None, DeliveryFileVersion(hashlib.sha256(b"script").hexdigest(), "120000")),
    ))
    service = GitDelivery(repo)
    preview = service.preview(candidate)
    (repo / "agent.txt").write_bytes(b"later parent bytes")
    (repo / "user.txt").write_bytes(b"other parent bytes")
    (repo / "untracked-later").write_bytes(b"parent only")
    scratch = repo.parent / "host-scratch"
    scratch.mkdir(mode=0o700)

    with service.materialize(preview, scratch=scratch) as verification:
        assert verification.parent == scratch
        assert verification.stat().st_mode & 0o777 == 0o700
        assert not verification.is_relative_to(repo)
        assert not (verification / ".git").exists()
        assert not (verification / "untracked-later").exists()
        assert (verification / "agent.txt").read_bytes() == b"ours\r\n"
        assert (verification / "user.txt").read_bytes() == b"base user\n"
        assert (verification / "script").read_bytes() == script
        assert (verification / "script").stat().st_mode & 0o111 == 0o111
        assert os.readlink(verification / "link") == "script"
        (verification / "agent.txt").write_bytes(b"verification side effect")
        assert (repo / "agent.txt").read_bytes() == b"later parent bytes"
    assert not verification.exists()
    assert (repo / "user.txt").read_bytes() == b"other parent bytes"
    assert list(scratch.iterdir()) == []

    alias = scratch.with_name("aliased-scratch")
    alias.symlink_to(scratch, target_is_directory=True)
    with pytest.raises(DeliveryError, match="absolute directory"), service.materialize(preview, scratch=alias):
        pytest.fail("a symlink is not a verification scratch root")


def test_materialize_rejects_a_different_tree_and_an_escaping_link(repo: Path) -> None:
    service = GitDelivery(repo)
    preview = service.preview(_candidate())
    base_tree = _git(repo, "rev-parse", "HEAD^{tree}").decode().strip()
    with pytest.raises(DeliveryError), service.materialize(replace(preview, tree=base_tree)):
        pytest.fail("a different tree must not materialize")
    with (
        pytest.raises(DeliveryError, match="object type"),
        service.materialize(replace(preview, tree=preview.base_sha)),
    ):
        pytest.fail("a commit is not a verification tree")

    alternative = b"another attributed version"
    (repo / "agent.txt").write_bytes(alternative)
    old_candidate = _candidate()
    alternative_preview = service.preview(replace(
        old_candidate, changes=(replace(old_candidate.changes[0], after=_version(alternative)),),
    ))
    assert alternative_preview.changed_paths == preview.changed_paths
    with (
        pytest.raises(DeliveryError, match="preview version"),
        service.materialize(replace(preview, tree=alternative_preview.tree)),
    ):
        pytest.fail("matching path names are insufficient for a different version")

    (repo / "agent.txt").write_bytes(b"ours\r\n")
    escape = b"../external"
    (repo / "escape").symlink_to(os.fsdecode(escape))
    candidate = replace(_candidate(), changes=(
        *_candidate().changes,
        DeliveryChange("escape", None, DeliveryFileVersion(hashlib.sha256(escape).hexdigest(), "120000")),
    ))
    outside = repo.parent / "external"
    outside.write_bytes(b"keep")
    with pytest.raises(DeliveryError, match="symbolic link"), service.materialize(service.preview(candidate)):
        pytest.fail("an escaping link must not materialize")
    assert outside.read_bytes() == b"keep"


@pytest.mark.parametrize("branch", ["main", "praxis/../main", "praxis-shadow/delivery"])
def test_ref_namespace_is_exact(repo: Path, branch: str) -> None:
    with pytest.raises(DeliveryConflictError, match="branch"):
        GitDelivery(repo).preview(replace(_candidate(), branch_name=branch))


def test_existing_ref_needs_a_trusted_tip_and_must_not_be_symbolic(repo: Path) -> None:
    candidate = _candidate()
    head = _git(repo, "rev-parse", "HEAD").decode().strip()
    _git(repo, "update-ref", "refs/heads/praxis/delivery", head)
    with pytest.raises(DeliveryConflictError, match="owned"):
        GitDelivery(repo).preview(candidate)
    owned = replace(candidate, owned_tip=head)
    assert not GitDelivery(repo).preview(owned).conflicts
    _git(repo, "symbolic-ref", "refs/heads/praxis/delivery", "refs/heads/main")
    with pytest.raises(DeliveryConflictError, match="symbolic"):
        GitDelivery(repo).preview(owned)


def test_checked_out_target_is_rejected_even_with_a_trusted_tip(repo: Path) -> None:
    head = _git(repo, "rev-parse", "HEAD").decode().strip()
    _git(repo, "branch", "praxis/delivery")
    _git(repo, "worktree", "add", str(repo.parent / "other-worktree"), "praxis/delivery")
    with pytest.raises(DeliveryConflictError, match="checked out"):
        GitDelivery(repo).preview(replace(_candidate(), owned_tip=head))


def test_git_cas_preserves_symbolic_ref_created_after_approval(repo: Path) -> None:
    target = "refs/heads/praxis/delivery"
    head = _git(repo, "rev-parse", "HEAD").decode().strip()
    _git(repo, "update-ref", target, head)
    candidate = replace(_candidate(), owned_tip=head)
    intents: list[DeliveryCommitIntent] = []

    class SymbolicRace(GitDelivery):
        def _update_ref(self, *args, **kwargs):
            _git(repo, "symbolic-ref", target, "refs/heads/main")
            return super()._update_ref(*args, **kwargs)

    service = SymbolicRace(repo)
    preview = service.preview(candidate)
    with WorkspaceWriteLock(repo) as lock:
        assert lock.try_acquire()
        result = service.commit(lock.fd, candidate, preview.preview_id, record_intent=intents.append)
    assert result.status == "conflict"
    assert result.reason is not None and "symbolic" in result.reason
    assert _git(repo, "symbolic-ref", target) == b"refs/heads/main\n"
    assert _git(repo, "rev-parse", "HEAD").strip() == os.fsencode(head)


def test_external_index_lock_is_left_to_its_owner(repo: Path) -> None:
    candidate = _candidate()
    service = GitDelivery(repo)
    preview = service.preview(candidate)
    index = (repo / ".git/index").read_bytes()
    index_lock = repo / ".git/index.lock"
    with index_lock.open("xb") as owner:
        owner.write(b"external staging operation")
        owner.flush()
        with WorkspaceWriteLock(repo) as lock:
            assert lock.try_acquire()
            with pytest.raises(DeliveryConflictError, match="index.*locked"):
                service.commit(lock.fd, candidate, preview.preview_id, record_intent=lambda _: pytest.fail("intent"))
        assert index_lock.read_bytes() == b"external staging operation"
    assert (repo / ".git/index").read_bytes() == index
    assert not (repo / ".git" / preview.target_ref).exists()


def test_user_cannot_stage_same_path_between_final_index_check_and_publication(
    repo: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = GitDelivery(repo)
    candidate = _candidate()
    preview = service.preview(candidate)
    real_check = service._check_current
    attempted: list[int] = []

    def stage_after_check(*args: object) -> None:
        real_check(*args)
        if (repo / ".git" / (preview.target_ref + ".lock")).exists():
            staged = subprocess.run(("git", "-C", str(repo), "add", "agent.txt"), capture_output=True, check=False)
            attempted.append(staged.returncode)

    monkeypatch.setattr(service, "_check_current", stage_after_check)
    with WorkspaceWriteLock(repo) as lock:
        assert lock.try_acquire()
        receipt = service.commit(lock.fd, candidate, preview.preview_id, record_intent=lambda _: None)
    assert attempted, "the user staging operation did not run during the ref transaction"
    if 0 in attempted:
        assert receipt.status == "conflict"
        assert not (repo / ".git" / preview.target_ref).exists()
    else:
        assert receipt.status == "committed"
        assert _git(repo, "diff", "--cached", "--name-only") == b""


def test_staged_paths_come_from_the_same_index_bytes_as_the_receipt(repo: Path) -> None:
    index = repo / ".git/index"
    unstaged = index.read_bytes()
    _git(repo, "add", "agent.txt")
    staged = index.read_bytes()

    class IndexRace(GitDelivery):
        def _index_entries(self, *args, **kwargs):
            index.write_bytes(unstaged)
            try:
                return super()._index_entries(*args, **kwargs)
            finally:
                index.write_bytes(staged)

    preview = IndexRace(repo).preview(_candidate())
    assert preview.index_digest == hashlib.sha256(staged).hexdigest()
    assert preview.tree is None
    assert [conflict.reason for conflict in preview.conflicts] == ["delivery path is already staged"]
    assert index.read_bytes() == staged


@pytest.mark.parametrize("changed_ref", ["HEAD", "target"])
def test_git_ref_cas_refuses_races_after_the_intent_was_saved(repo: Path, changed_ref: str) -> None:
    candidate = _candidate()
    head = _git(repo, "rev-parse", "HEAD").decode().strip()
    tree = _git(repo, "rev-parse", "HEAD^{tree}").decode().strip()
    other = _git(repo, "commit-tree", tree, "-p", head, "-m", "external commit").decode().strip()
    intents: list[DeliveryCommitIntent] = []

    class RacingDelivery(GitDelivery):
        def _update_ref(self, *args, **kwargs):
            assert intents
            ref = "HEAD" if changed_ref == "HEAD" else "refs/heads/praxis/delivery"
            _git(repo, "update-ref", ref, other)
            return super()._update_ref(*args, **kwargs)

    service = RacingDelivery(repo)
    preview = service.preview(candidate)
    with WorkspaceWriteLock(repo) as lock:
        assert lock.try_acquire()
        result = service.commit(lock.fd, candidate, preview.preview_id, record_intent=intents.append)
    assert result.status == "conflict"
    assert GitDelivery(repo).reconcile(intents[0]).status == "unknown"
    if changed_ref == "HEAD":
        assert not (repo / ".git/refs/heads/praxis/delivery").exists()
    else:
        assert _git(repo, "rev-parse", preview.target_ref).strip() == os.fsencode(other)
        assert _git(repo, "rev-parse", "HEAD").strip() == os.fsencode(head)


def test_non_git_does_not_advertise_a_commit(tmp_path: Path) -> None:
    with pytest.raises(DeliveryUnavailableError, match="Git"):
        GitDelivery(tmp_path).preview(_candidate())


def _commit_then_kill(repo: Path, preview_id: str, receipt: Path, phase: str) -> None:
    popen = subprocess.Popen
    ref_pid: int | None = None

    def capture_ref(argv, *args, **kwargs):
        nonlocal ref_pid
        child = popen(argv, *args, **kwargs)
        if "update-ref" in argv:
            ref_pid = child.pid
        return child

    class InterruptedDelivery(GitDelivery):
        _updating = False

        def _check_current(self, *args, **kwargs):
            if self._updating and phase in {"prepared", "ref_stopped"}:
                assert (repo / ".git/index.lock").exists()
                if phase == "ref_stopped":
                    assert ref_pid is not None
                    (repo.parent / "ref-pid").write_text(str(ref_pid))
                    os.kill(ref_pid, signal.SIGSTOP)
                os.kill(os.getpid(), signal.SIGKILL)
            super()._check_current(*args, **kwargs)

        def _update_ref(self, *args, **kwargs):
            self._updating = True
            super()._update_ref(*args, **kwargs)
            if phase == "committed":
                os.kill(os.getpid(), signal.SIGKILL)

    def record(intent: DeliveryCommitIntent) -> None:
        with receipt.open("xb") as stream:
            pickle.dump(intent, stream)
            stream.flush()
            os.fsync(stream.fileno())
        if phase == "intent":
            os.kill(os.getpid(), signal.SIGKILL)

    with WorkspaceWriteLock(repo) as lock, patch.object(subprocess, "Popen", side_effect=capture_ref):
        assert lock.try_acquire()
        InterruptedDelivery(repo).commit(lock.fd, _candidate(), preview_id, record_intent=record)


@pytest.mark.parametrize("phase", ["intent", "prepared", "ref_stopped", "committed"])
def test_sigkill_reopens_the_durable_local_delivery_intent(repo: Path, phase: str) -> None:
    preview = GitDelivery(repo).preview(_candidate())
    index = (repo / ".git/index").read_bytes()
    receipt = repo.parent / "delivery-intent"
    child = multiprocessing.get_context("spawn").Process(
        target=_commit_then_kill, args=(repo, preview.preview_id, receipt, phase),
    )
    child.start()
    ref_pid_path = repo.parent / "ref-pid"
    try:
        child.join(15)
        assert child.exitcode == -signal.SIGKILL
        if phase == "ref_stopped":
            assert ref_pid_path.is_file()
            assert (repo / ".git/index.lock").exists()
            blocked = subprocess.run(("git", "-C", str(repo), "add", "agent.txt"), capture_output=True, check=False)
            assert blocked.returncode != 0 and b"index.lock" in blocked.stderr
    finally:
        if child.is_alive():
            child.kill()
            child.join(5)
        if ref_pid_path.is_file():
            os.kill(int(ref_pid_path.read_text()), signal.SIGCONT)
    with receipt.open("rb") as stream:
        intent: DeliveryCommitIntent = pickle.load(stream)
    assert intent.preview == preview
    recovered = GitDelivery(repo).reconcile(intent)
    after_ref = phase == "committed"
    assert recovered.status == ("committed" if after_ref else "unknown")
    if after_ref:
        assert recovered.observed_ref == intent.commit_sha
        with WorkspaceWriteLock(repo) as lock:
            assert lock.try_acquire()
            with pytest.raises(DeliveryConflictError):
                GitDelivery(repo).commit(
                    lock.fd, _candidate(), preview.preview_id, record_intent=lambda _: pytest.fail("replayed"),
                )
    else:
        assert not (repo / ".git" / preview.target_ref).exists()
    deadline = time.monotonic() + 5
    while list((repo / ".git").rglob("*.lock")):
        assert time.monotonic() < deadline
        time.sleep(0.02)
    assert _git(repo, "rev-parse", "HEAD").strip() == os.fsencode(preview.base_sha)
    assert (repo / ".git/index").read_bytes() == index
