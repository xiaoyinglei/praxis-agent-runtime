"""Real Git registration and allocation leases for child workspace cleanup."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from praxis.adapters.workspaces.checkpoints import ShadowCheckpoints
from praxis.adapters.workspaces.git import GitWorktreeProvisioner
from praxis.core.locks import WorkspaceWriteLock
from praxis.tools.builtins.child_env import child_env


def _git(repo: Path, *args: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(repo), *args])


@pytest.fixture
def parent(tmp_path: Path) -> tuple[Path, Path, GitWorktreeProvisioner]:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "--quiet")
    (repo / "document").write_bytes(b"parent content")
    _git(repo, "add", "document")
    _git(repo, "-c", "user.name=Test", "-c", "user.email=t@example.invalid", "commit", "-qm", "initial")
    database = tmp_path / "parent.sqlite"
    database.touch()
    return repo, database, GitWorktreeProvisioner(child_env)


def test_cleanup_requires_released_lease_and_negative_exact_allocation_check(
    parent: tuple[Path, Path, GitWorktreeProvisioner],
) -> None:
    repo, database, provisioner = parent
    unrelated = repo.parent / "unrelated"
    _git(repo, "worktree", "add", "--detach", str(unrelated))
    shutil.rmtree(unrelated)

    with provisioner.prepare_for_allocation(
        repo, "child", parent_db=database, child_root_turn_id="turn", allocation_id="allocation",
    ) as child:
        assert (child / "document").read_bytes() == b"parent content"
        assert provisioner.cleanup_candidates(repo, database) == ()

    candidate, = provisioner.cleanup_candidates(repo, database)
    assert (candidate.child_thread_id, candidate.child_root_turn_id, candidate.allocation_id) == (
        "child", "turn", "allocation",
    )
    assert candidate.lock_path == child
    other_db = database.with_name("other.sqlite")
    other_db.touch()
    assert provisioner.cleanup_candidates(repo, other_db) == ()
    with WorkspaceWriteLock(child) as lease:
        assert lease.try_acquire()
        assert not provisioner.cleanup(candidate, workspace_fd=lease.fd, has_allocation=lambda _: True)
        assert child.exists()
        orphan_checkpoints = ShadowCheckpoints(child)
        orphan_checkpoints.snapshot(lease.fd, trigger="pre_write", origin_id="orphan")
        assert orphan_checkpoints.shadow_root.is_dir()
        assert provisioner.cleanup(candidate, workspace_fd=lease.fd, has_allocation=lambda _: False)
    assert not child.exists()
    assert not orphan_checkpoints.shadow_root.exists()
    listed = _git(repo, "worktree", "list", "--porcelain", "-z")
    assert os.fsencode(child) not in listed
    assert os.fsencode(unrelated) in listed
    assert provisioner.cleanup_candidates(repo, database) == ()


def test_cleanup_does_not_treat_a_reused_directory_as_the_old_checkout(
    parent: tuple[Path, Path, GitWorktreeProvisioner],
) -> None:
    repo, database, provisioner = parent
    with provisioner.prepare_for_allocation(
        repo, "child", parent_db=database, child_root_turn_id="turn", allocation_id="allocation",
    ) as child:
        assert child.is_dir()
    candidate, = provisioner.cleanup_candidates(repo, database)
    original = child.with_name("moved-by-user")
    child.rename(original)
    child.mkdir()
    (child / ".git").write_bytes((original / ".git").read_bytes())
    (child / "user-file").write_bytes(b"preserve me")

    assert provisioner.cleanup_candidates(repo, database) == ()
    with WorkspaceWriteLock(child) as lease:
        assert lease.try_acquire()
        with pytest.raises((OSError, RuntimeError), match="identity|ownership"):
            provisioner.discard_managed(
                repo, child, parent_db=database, allocation_id="allocation", workspace_fd=lease.fd,
            )
        with pytest.raises((OSError, RuntimeError), match="identity|ownership"):
            provisioner.cleanup(candidate, workspace_fd=lease.fd, has_allocation=lambda _: False)
    assert (child / "user-file").read_bytes() == b"preserve me"
    assert (original / "document").read_bytes() == b"parent content"
    assert os.fsencode(child) in _git(repo, "worktree", "list", "--porcelain", "-z")


def test_managed_discard_preserves_workspace_with_rewind_evidence(
    parent: tuple[Path, Path, GitWorktreeProvisioner],
) -> None:
    repo, database, provisioner = parent
    with provisioner.prepare_for_allocation(
        repo, "child", parent_db=database, child_root_turn_id="turn", allocation_id="allocation",
    ) as child:
        evidence = child / ".praxis/rewind/operation/file.before"
        evidence.parent.mkdir(parents=True)
        evidence.write_bytes(b"editor saved after preview")
    with WorkspaceWriteLock(child) as lease:
        assert lease.try_acquire()
        with pytest.raises(OSError, match="rewind evidence"):
            provisioner.discard_managed(
                repo, child, parent_db=database, allocation_id="allocation", workspace_fd=lease.fd,
            )
    assert evidence.read_bytes() == b"editor saved after preview"


def test_orphan_cleanup_retries_after_shadow_owner_removal(
    parent: tuple[Path, Path, GitWorktreeProvisioner], monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo, database, provisioner = parent
    with provisioner.prepare_for_allocation(
        repo, "child", parent_db=database, child_root_turn_id="turn", allocation_id="allocation",
    ) as child:
        assert child.is_dir()
    candidate, = provisioner.cleanup_candidates(repo, database)
    shadow = ShadowCheckpoints(child)
    rmdir = Path.rmdir

    def interrupt_final_shadow_rmdir(path: Path) -> None:
        if path == shadow.shadow_root:
            raise OSError("interrupted after removing the shadow owner file")
        rmdir(path)

    with WorkspaceWriteLock(child) as lease:
        assert lease.try_acquire()
        shadow.snapshot(lease.fd, trigger="pre_write", origin_id="orphan")
        with monkeypatch.context() as m:
            m.setattr(Path, "rmdir", interrupt_final_shadow_rmdir)
            with pytest.raises(OSError, match="interrupted"):
                provisioner.cleanup(candidate, workspace_fd=lease.fd, has_allocation=lambda _: False)
        assert list(shadow.shadow_root.iterdir()) == []
        assert child.is_dir()
    reopened = GitWorktreeProvisioner(child_env)
    candidate, = reopened.cleanup_candidates(repo, database)
    with WorkspaceWriteLock(child) as lease:
        assert lease.try_acquire()
        assert reopened.cleanup(candidate, workspace_fd=lease.fd, has_allocation=lambda _: False)
    assert not shadow.shadow_root.exists()
    assert not child.exists()


def test_kill9_after_checkout_retirement_preserves_reused_name_on_retry(
    parent: tuple[Path, Path, GitWorktreeProvisioner],
) -> None:
    repo, database, provisioner = parent
    with provisioner.prepare_for_allocation(
        repo, "child", parent_db=database, child_root_turn_id="turn", allocation_id="allocation",
    ) as child:
        assert child.is_dir()
    barrier = repo.parent / "retired"
    script = """
import signal
import sys
from pathlib import Path
from praxis.adapters.workspaces import git
from praxis.core.locks import WorkspaceWriteLock
from praxis.tools.builtins.child_env import child_env

repo, database, child, barrier = map(Path, sys.argv[1:])
real_retire = git._retire_directory

def hold_after_retirement(source, retired, expected):
    real_retire(source, retired, expected)
    if source == child:
        barrier.touch()
        signal.pause()

git._retire_directory = hold_after_retirement
with WorkspaceWriteLock(child) as lock:
    assert lock.try_acquire()
    git.GitWorktreeProvisioner(child_env).discard_managed(
        repo, child, parent_db=database, allocation_id="allocation", workspace_fd=lock.fd,
    )
"""
    process = subprocess.Popen(
        [sys.executable, "-c", script, str(repo), str(database), str(child), str(barrier)],
    )
    try:
        deadline = time.monotonic() + 10
        while not barrier.is_file():
            assert process.poll() is None and time.monotonic() < deadline
            time.sleep(0.02)
        process.kill()
        assert process.wait(timeout=5) == -9
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=5)
    assert not child.exists()
    child.mkdir()
    (child / "user-file").write_bytes(b"new owner")
    candidate, = provisioner.cleanup_candidates(repo, database)
    assert candidate.discard_requested
    assert candidate.lock_path is not None and candidate.lock_path != child
    retired = candidate.lock_path
    assert (retired / "document").read_bytes() == b"parent content"
    with WorkspaceWriteLock(retired) as lock:
        assert lock.try_acquire()
        assert provisioner.cleanup(candidate, workspace_fd=lock.fd, has_allocation=lambda _: True)
    assert not retired.exists()
    assert (child / "user-file").read_bytes() == b"new owner"
    assert os.fsencode(child) not in _git(repo, "worktree", "list", "--porcelain", "-z")


def test_inspect_uses_allocation_base_after_child_commit_and_parent_advance(
    parent: tuple[Path, Path, GitWorktreeProvisioner],
) -> None:
    repo, database, provisioner = parent
    with provisioner.prepare_for_allocation(
        repo, "child", parent_db=database, child_root_turn_id="turn", allocation_id="allocation",
    ) as child:
        base = _git(child, "rev-parse", "HEAD").decode().strip()
    (child / "document").write_bytes(b"committed edit")
    (child / "new").write_bytes(b"created")
    _git(child, "add", "document", "new")
    _git(child, "-c", "user.name=Test", "-c", "user.email=t@example.invalid", "commit", "-qm", "child")
    (child / "draft").write_bytes(b"uncommitted edit")
    (repo / "document").write_bytes(b"parent edit")
    _git(repo, "-c", "user.name=Test", "-c", "user.email=t@example.invalid", "commit", "-qam", "parent")

    reopened = GitWorktreeProvisioner(child_env)
    inspection = reopened.inspect(child)
    assert inspection.paths == ("document", "draft", "new")
    assert inspection.base_commit == base
    assert "uncommitted edit" in inspection.diff_preview
    assert "committed edit" in inspection.diff_preview
    assert inspection.bundle is not None
    result = reopened.apply(repo, inspection.bundle, preimages=inspection.preimages)
    assert result.conflicts == ["document"] and not result.applied
    assert (repo / "document").read_bytes() == b"parent edit"
    assert not (repo / "new").exists() and not (repo / "draft").exists()
    assert (child / "document").read_bytes() == b"committed edit"
