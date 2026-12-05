"""Real Git and workspace evidence for private checkpoints and rewind."""

from __future__ import annotations

import errno
import multiprocessing
import os
import pickle
import shutil
import signal
import subprocess
import sys
from pathlib import Path

import pytest

from praxis.adapters.workspaces import checkpoints as checkpoint_adapter
from praxis.adapters.workspaces.checkpoints import ShadowCheckpoints
from praxis.core.locks import WorkspaceWriteLock
from praxis.protocol.workspaces import CheckpointConflictError, CheckpointError, RewindIntent


def _git(root: Path, *args: str) -> bytes:
    return subprocess.check_output(("git", "-C", str(root), *args))


def test_shadow_cannot_be_reopened_at_a_reused_workspace_path(tmp_path: Path) -> None:
    root = tmp_path / "workspace"
    root.mkdir()
    (root / "note").write_text("previous workspace")
    old = ShadowCheckpoints(root)
    with WorkspaceWriteLock(root) as lock:
        assert lock.try_acquire()
        receipt = old.snapshot(lock.fd, trigger="pre_write", origin_id="original")

    root.rename(tmp_path / "moved")
    root.mkdir()
    (root / "note").write_text("new workspace")
    current = ShadowCheckpoints(root)
    for checkpoints in (old, current):
        with pytest.raises(CheckpointError):
            checkpoints.preview(receipt.checkpoint_id)
    with WorkspaceWriteLock(root) as lock:
        assert lock.try_acquire()
        latest = current.snapshot(lock.fd, trigger="pre_write", origin_id="replacement")
    assert current.get(latest.checkpoint_id) == latest


def test_materialize_non_git_checkpoint_uses_its_raw_bytes_and_modes(tmp_path: Path) -> None:
    root = tmp_path / "workspace"
    root.mkdir()
    note = root / "note"
    note.write_bytes(b"original\0\r\n")
    note.chmod(0o751)
    (root / "subtree").mkdir()
    (root / "subtree" / "link").symlink_to("../note")
    store = ShadowCheckpoints(root, shadow_root=tmp_path / "shadow.git")
    with WorkspaceWriteLock(root) as lock:
        assert lock.try_acquire()
        checkpoint = store.snapshot(lock.fd, trigger="pre_write", origin_id="materialize")
    note.write_bytes(b"parent changed")
    note.chmod(0o600)
    (root / "extra").write_bytes(b"parent only")
    with store.materialize(checkpoint.checkpoint_id) as verification:
        assert not verification.is_relative_to(root)
        assert not (verification / "extra").exists()
        restored = verification / "note"
        assert restored.read_bytes() == b"original\0\r\n"
        assert restored.stat().st_mode & 0o777 == 0o751
        assert os.readlink(verification / "subtree" / "link") == "../note"
        restored.write_bytes(b"candidate changed")
        assert note.read_bytes() == b"parent changed"
    assert not verification.exists()
    with pytest.raises(CheckpointError), store.materialize(checkpoint.tree):
        pytest.fail("an unrecorded object is not a checkpoint")
    scratch = tmp_path / "host-scratch"
    scratch.mkdir(mode=0o700)
    with store.materialize(checkpoint.checkpoint_id, scratch=scratch) as verification:
        assert verification.parent == scratch
        assert (verification / "note").read_bytes() == b"original\0\r\n"
    assert list(scratch.iterdir()) == []


def test_materialize_non_git_checkpoint_rejects_an_escaping_link(tmp_path: Path) -> None:
    root = tmp_path / "workspace"
    root.mkdir()
    (root / "link").symlink_to("../external")
    outside = tmp_path / "external"
    outside.write_bytes(b"keep")
    store = ShadowCheckpoints(root, shadow_root=tmp_path / "shadow.git")
    with WorkspaceWriteLock(root) as lock:
        assert lock.try_acquire()
        checkpoint = store.snapshot(lock.fd, trigger="pre_write", origin_id="escape")
    with pytest.raises(CheckpointError, match="symbolic link"), store.materialize(checkpoint.checkpoint_id):
        pytest.fail("an escaping link must not materialize")
    assert outside.read_bytes() == b"keep"


def test_orphan_shadow_removal_can_retry_after_its_last_owner_marker_was_unlinked(tmp_path: Path) -> None:
    root = tmp_path / "workspace"
    root.mkdir()
    store = ShadowCheckpoints(root)
    with WorkspaceWriteLock(root) as lock:
        assert lock.try_acquire()
        store.snapshot(lock.fd, trigger="pre_write", origin_id="orphan")
        info = os.fstat(lock.fd)
    workspace_inode = info.st_dev, info.st_ino
    shadow_inode = checkpoint_adapter.unallocated_shadow_inode(root, workspace_inode)
    assert shadow_inode is not None
    # Only the actual directory from the tombstone can be removed without a marker.
    for path in store.shadow_root.iterdir():
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
    foreign = store.shadow_root / "foreign"
    foreign.write_bytes(b"keep")
    with pytest.raises((OSError, CheckpointError)):
        checkpoint_adapter.remove_unallocated_shadow(root, workspace_inode, expected_shadow_inode=shadow_inode)
    assert foreign.read_bytes() == b"keep"
    foreign.unlink()
    with pytest.raises(CheckpointError, match="identity changed"):
        checkpoint_adapter.remove_unallocated_shadow(
            root, workspace_inode, expected_shadow_inode=(shadow_inode[0], shadow_inode[1] + 1),
        )
    assert store.shadow_root.is_dir()
    checkpoint_adapter.remove_unallocated_shadow(root, workspace_inode, expected_shadow_inode=shadow_inode)
    assert not store.shadow_root.exists()


@pytest.mark.parametrize("is_git", [True, False])
def test_checkpoint_rewind_preserves_raw_workspace_and_real_git(
    tmp_path: Path, is_git: bool,
) -> None:
    root = tmp_path / "workspace"
    root.mkdir()
    binary = root / "run"
    binary.write_bytes(b"head\0\r\n")
    if is_git:
        _git(root, "init", "--quiet")
        (root / ".gitignore").write_text("ignored.bin\n")
        (root / ".gitattributes").write_text("run text eol=lf\n")
        _git(root, "add", ".")
        _git(root, "-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-qm", "base")
        binary.write_bytes(b"staged\0\r\n")
        _git(root, "add", "run")
        (root / "ignored.bin").write_bytes(b"ignored before")
        index = (root / ".git/index").read_bytes()
        head = _git(root, "rev-parse", "HEAD")
    binary.write_bytes(b"working\0\r\n")
    binary.chmod(0o751)
    (root / "untracked").write_bytes(b"before")
    (root / "link").symlink_to("../outside")
    outside = tmp_path / "outside"
    outside.write_bytes(b"user file")
    (root / ".venv").mkdir()
    (root / ".venv" / "dependency").write_bytes(b"protected")
    os.mkfifo(root / "pipe")

    shadow = tmp_path / "shadow.git"
    store = ShadowCheckpoints(root, shadow_root=shadow)
    with WorkspaceWriteLock(root) as lock:
        assert lock.try_acquire()
        first = store.snapshot(lock.fd, trigger="pre_write", origin_id="turn-1")
    assert store.get(first.checkpoint_id) == first
    assert ".venv" in first.protected
    assert "pipe" in first.unsupported
    assert subprocess.check_output(
        ("git", f"--git-dir={shadow}", "show", f"{first.checkpoint_id}:run")
    ) == b"working\0\r\n"
    assert subprocess.check_output(
        ("git", f"--git-dir={shadow}", "ls-tree", first.tree, "run")
    ).startswith(b"100755 blob ")

    binary.write_bytes(b"after\xff")
    binary.chmod(0o700)
    (root / "untracked").unlink()
    (root / "link").unlink()
    (root / "extra").write_bytes(b"extra")
    if is_git:
        (root / "ignored.bin").write_bytes(b"ignored after")
        assert "ignored.bin" in first.protected
    preview = store.preview(first.checkpoint_id)
    assert {change.path for change in preview.changes} == {"extra", "link", "run", "untracked"}
    assert preview.target_tree == first.tree
    assert preview.current_tree != preview.target_tree
    intents: list[RewindIntent] = []

    def before_apply(intent: RewindIntent) -> None:
        assert binary.read_bytes() == b"after\xff"
        assert store.get(intent.anchor_checkpoint_id).tree == preview.current_tree
        intents.append(intent)

    with WorkspaceWriteLock(root) as lock:
        assert lock.try_acquire()
        result = store.restore(
            lock.fd, first.checkpoint_id, preview.preview_id, operation_id="rewind-1",
            record_intent=before_apply,
        )
    assert result.intent == intents[0]
    assert {path.status for path in result.paths} == {"applied"}
    assert outside.read_bytes() == b"user file"
    assert (root / ".venv" / "dependency").read_bytes() == b"protected"
    assert binary.read_bytes() == b"working\0\r\n"
    assert binary.stat().st_mode & 0o777 == 0o751
    assert binary.stat().st_nlink == 1
    assert (root / "untracked").read_bytes() == b"before"
    assert os.readlink(root / "link") == "../outside"
    assert not (root / "extra").exists()

    undo = store.preview(intents[0].anchor_checkpoint_id)
    with WorkspaceWriteLock(root) as lock:
        assert lock.try_acquire()
        store.restore(
            lock.fd, undo.checkpoint_id, undo.preview_id, operation_id="rewind-2",
            record_intent=intents.append,
        )
    assert binary.read_bytes() == b"after\xff"
    assert binary.stat().st_mode & 0o777 == 0o700
    assert (root / "extra").read_bytes() == b"extra"
    assert not (root / "untracked").exists()
    assert not os.path.lexists(root / "link")
    if is_git:
        assert (root / "ignored.bin").read_bytes() == b"ignored after"
        assert (root / ".git/index").read_bytes() == index
        assert _git(root, "rev-parse", "HEAD") == head


def test_stale_preview_fails_before_durable_intent(tmp_path: Path) -> None:
    root = tmp_path / "workspace"
    root.mkdir()
    path = root / "document"
    path.write_bytes(b"original")
    store = ShadowCheckpoints(root, shadow_root=tmp_path / "shadow.git")
    with WorkspaceWriteLock(root) as lock:
        assert lock.try_acquire()
        first = store.snapshot(lock.fd, trigger="pre_write", origin_id="turn-1")
    path.write_bytes(b"tool edit")
    preview = store.preview(first.checkpoint_id)
    path.write_bytes(b"late user save")
    intents: list[RewindIntent] = []
    with WorkspaceWriteLock(root) as lock:
        assert lock.try_acquire()
        with pytest.raises(CheckpointConflictError, match="preview changed"):
            store.restore(
                lock.fd, first.checkpoint_id, preview.preview_id, operation_id="stale",
                record_intent=intents.append,
            )
    assert not intents
    assert path.read_bytes() == b"late user save"


def test_preview_covers_directory_transitions_and_protects_unrepresented_empty_dirs(tmp_path: Path) -> None:
    root = tmp_path / "workspace"
    root.mkdir()
    node = root / "node"
    node.write_bytes(b"previous file")
    store = ShadowCheckpoints(root, shadow_root=tmp_path / "shadow.git")
    with WorkspaceWriteLock(root) as lock:
        assert lock.try_acquire()
        first = store.snapshot(lock.fd, trigger="pre_write", origin_id="turn-1")

    node.unlink()
    (node / "subdirectory").mkdir(parents=True)
    nested = node / "subdirectory" / "document"
    nested.write_bytes(b"nested file")
    empty = node / "external-empty"
    empty.mkdir()
    blocked = store.preview(first.checkpoint_id)
    assert blocked.conflicts == ("node",)
    assert "node/external-empty" in blocked.unsupported
    empty.rmdir()

    preview = store.preview(first.checkpoint_id)
    assert preview.directories_removed == ("node", "node/subdirectory")
    targets: list[tuple[Path, ...]] = []
    with WorkspaceWriteLock(root) as lock:
        assert lock.try_acquire()
        result = store.restore(
            lock.fd, first.checkpoint_id, preview.preview_id, operation_id="make-file",
            record_intent=lambda _: None, authorize=targets.append,
        )
    assert targets == [(node, nested.parent, nested)]
    assert node.read_bytes() == b"previous file"
    assert result.intent is not None
    assert {path.status for path in result.paths} == {"applied"}

    undo_id = result.intent.anchor_checkpoint_id
    undo = store.preview(undo_id)
    assert undo.directories_created == ("node", "node/subdirectory")
    with WorkspaceWriteLock(root) as lock:
        assert lock.try_acquire()
        result = store.restore(lock.fd, undo_id, undo.preview_id, operation_id="make-dir", record_intent=lambda _: None)
    assert nested.read_bytes() == b"nested file"
    assert {path.status for path in result.paths} == {"applied"}


def _seed_rewind(tmp_path: Path) -> tuple[Path, ShadowCheckpoints, str]:
    root = tmp_path / "workspace"
    root.mkdir()
    (root / "a").write_bytes(b"a before")
    (root / "b").write_bytes(b"b before")
    store = ShadowCheckpoints(root, shadow_root=tmp_path / "shadow.git")
    with WorkspaceWriteLock(root) as lock:
        assert lock.try_acquire()
        checkpoint = store.snapshot(lock.fd, trigger="pre_write", origin_id="turn-1")
    (root / "a").write_bytes(b"a after")
    (root / "b").write_bytes(b"b after")
    return root, store, checkpoint.checkpoint_id


def test_other_process_can_save_after_intent_without_a_rewind_overwriting_it(tmp_path: Path) -> None:
    root, store, target = _seed_rewind(tmp_path)
    preview = store.preview(target)

    def record(_intent: RewindIntent) -> None:
        subprocess.run(
            (sys.executable, "-c", "from pathlib import Path; Path('a').write_bytes(b'external')"),
            cwd=root, check=True,
        )

    with WorkspaceWriteLock(root) as lock:
        assert lock.try_acquire()
        result = store.restore(lock.fd, target, preview.preview_id, operation_id="changed", record_intent=record)
    assert result.reason and "intent was recorded" in result.reason
    assert [(path.path, path.status) for path in result.paths] == [("a", "conflict"), ("b", "not_applied")]
    assert (root / "a").read_bytes() == b"external"
    assert (root / "b").read_bytes() == b"b after"


def test_rename_race_retains_independent_evidence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, store, target = _seed_rewind(tmp_path)
    preview = store.preview(target)
    rename = os.rename

    def save_before_rename(src: str, dst: str, **kwargs: int) -> None:
        if src == "a" and dst.endswith(".before"):
            (root / "replacement").write_bytes(b"external atomic save")
            rename(root / "replacement", root / "a")
        rename(src, dst, **kwargs)

    monkeypatch.setattr(os, "rename", save_before_rename)
    with WorkspaceWriteLock(root) as lock:
        assert lock.try_acquire()
        result = store.restore(lock.fd, target, preview.preview_id, operation_id="raced", record_intent=lambda _: None)
    first, second = result.paths
    assert first.status == "conflict"
    assert second.status == "not_applied"
    assert first.retained_path is not None
    retained = Path(first.retained_path)
    assert retained.read_bytes() == b"external atomic save"
    assert (root / "a").read_bytes() == b"external atomic save"
    assert not (root / "a").samefile(retained)
    (root / "a").write_bytes(b"user continued editing")
    assert retained.read_bytes() == b"external atomic save"
    assert (root / "b").read_bytes() == b"b after"


@pytest.mark.parametrize(
    ("destination_recreated", "copy_failed"), [(False, False), (True, False), (True, True)],
)
def test_late_hardlink_leaves_independent_conflict_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, destination_recreated: bool, copy_failed: bool,
) -> None:
    root, store, target = _seed_rewind(tmp_path)
    preview = store.preview(target)
    external = tmp_path / "external"
    original = root / "a"
    rename = os.rename

    def link_before_displacement(src: str, dst: str, **kwargs: int) -> None:
        if src == "a" and dst.endswith(".before"):
            os.link(original, external)
            rename(src, dst, **kwargs)
            if destination_recreated:
                original.write_bytes(b"new editor version")
        else:
            rename(src, dst, **kwargs)

    monkeypatch.setattr(os, "rename", link_before_displacement)
    if copy_failed:
        def no_space(*_args: object) -> None:
            raise OSError(errno.ENOSPC, "injected conflict evidence write failure")

        monkeypatch.setattr(checkpoint_adapter, "_copy_conflict", no_space)
    with WorkspaceWriteLock(root) as lock:
        assert lock.try_acquire()
        result = store.restore(
            lock.fd, target, preview.preview_id, operation_id="late-hardlink", record_intent=lambda _: None,
        )
    first, second = result.paths
    assert (first.status, second.status) == ("conflict", "not_applied")
    assert external.read_bytes() == b"a after"
    assert list((root / ".praxis" / "rewind").glob("*/*.before")) == []
    assert original.read_bytes() == (b"new editor version" if destination_recreated else b"a after")
    assert original.samefile(external) is not destination_recreated
    assert external.stat().st_nlink == (1 if destination_recreated else 2)
    if copy_failed:
        assert first.retained_path is None and result.reason is not None
        assert "conflict evidence write failure" in result.reason
    else:
        assert first.retained_path is not None
        retained = Path(first.retained_path)
        assert retained.read_bytes() == b"a after"
        assert not retained.samefile(external)
        external.write_bytes(b"user continued editing")
        assert retained.read_bytes() == b"a after"


def test_reconcile_reports_deletion_after_a_completed_file_install(tmp_path: Path) -> None:
    root = tmp_path / "workspace"
    root.mkdir()
    restored = root / "restored"
    restored.write_bytes(b"checkpoint bytes")
    store = ShadowCheckpoints(root, shadow_root=tmp_path / "shadow.git")
    with WorkspaceWriteLock(root) as lock:
        assert lock.try_acquire()
        target = store.snapshot(lock.fd, trigger="pre_write", origin_id="turn-1")
        restored.unlink()
        preview = store.preview(target.checkpoint_id)
        result = store.restore(
            lock.fd, target.checkpoint_id, preview.preview_id, operation_id="created", record_intent=lambda _: None,
        )
    assert result.intent is not None
    assert result.paths[0].status == "applied"
    assert restored.read_bytes() == b"checkpoint bytes"
    restored.unlink()
    [path] = store.reconcile(result.intent)
    assert path.status == "conflict"
    assert not restored.exists()
    [receipt] = (root / ".praxis" / "rewind").glob("*/*.installed")
    receipt.write_bytes(b"invalid receipt")
    [path] = store.reconcile(result.intent)
    assert path.status == "unknown"


def test_reconcile_cannot_rule_out_install_when_unreceipted_new_file_is_deleted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "workspace"
    root.mkdir()
    restored = root / "restored"
    restored.write_bytes(b"checkpoint bytes")
    store = ShadowCheckpoints(root, shadow_root=tmp_path / "shadow.git")

    def fail_receipt(*_args: object) -> None:
        raise OSError("interrupted before the install receipt")

    monkeypatch.setattr(store, "_record_install", fail_receipt)
    with WorkspaceWriteLock(root) as lock:
        assert lock.try_acquire()
        target = store.snapshot(lock.fd, trigger="pre_write", origin_id="turn-1")
        restored.unlink()
        preview = store.preview(target.checkpoint_id)
        result = store.restore(
            lock.fd, target.checkpoint_id, preview.preview_id, operation_id="created", record_intent=lambda _: None,
        )
    assert result.intent is not None
    assert result.paths[0].status == "unknown"
    assert restored.read_bytes() == b"checkpoint bytes"
    restored.unlink()
    [path] = store.reconcile(result.intent)
    assert path.status == "unknown"


def test_reconcile_does_not_accept_a_shared_retired_preimage(tmp_path: Path) -> None:
    root = tmp_path / "workspace"
    root.mkdir()
    store = ShadowCheckpoints(root, shadow_root=tmp_path / "shadow.git")
    with WorkspaceWriteLock(root) as lock:
        assert lock.try_acquire()
        target = store.snapshot(lock.fd, trigger="pre_write", origin_id="empty")
        (root / "deleted").write_bytes(b"user bytes")
        preview = store.preview(target.checkpoint_id)
        result = store.restore(
            lock.fd, target.checkpoint_id, preview.preview_id, operation_id="delete", record_intent=lambda _: None,
        )
    assert result.intent is not None
    original, = result.paths
    assert original.status == "applied" and original.retained_path is not None
    # The on-disk state also occurs after a new link, quarantine rename, and SIGKILL before rechecking nlink.
    alias = tmp_path / "editor-alias"
    os.link(original.retained_path, alias)
    [path] = store.reconcile(result.intent)
    assert path.status == "conflict"
    assert path.retained_path is None
    assert alias.read_bytes() == b"user bytes"


def test_late_file_creation_wins_against_native_rewind_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, store, target = _seed_rewind(tmp_path)
    preview = store.preview(target)
    rename = checkpoint_adapter._rename_noreplace

    def create_before_install(src_fd: int, src: str, dst_fd: int, dst: str) -> None:
        if dst == "a" and src.endswith(".after"):
            (root / dst).write_bytes(b"latest user save")
        rename(src_fd, src, dst_fd, dst)

    monkeypatch.setattr(checkpoint_adapter, "_rename_noreplace", create_before_install)
    with WorkspaceWriteLock(root) as lock:
        assert lock.try_acquire()
        result = store.restore(lock.fd, target, preview.preview_id, operation_id="create", record_intent=lambda _: None)
    first, second = result.paths
    assert first.status == "conflict"
    assert second.status == "not_applied"
    assert first.retained_path is not None and Path(first.retained_path).read_bytes() == b"a after"
    assert (root / "a").read_bytes() == b"latest user save"
    assert (root / "a").stat().st_nlink == 1
    assert (root / "b").read_bytes() == b"b after"


def _killed_rewind(
    root: Path, shadow: Path, target: str, preview_id: str, journal: Path, phase: str,
) -> None:
    class InterruptedShadow(ShadowCheckpoints):
        def _apply_change(self, *args: object) -> None:
            super()._apply_change(*args)  # type: ignore[arg-type]
            if phase == "after_receipt":
                os.kill(os.getpid(), signal.SIGKILL)

        def _record_install(self, *args: object) -> None:
            if phase == "before_receipt":
                os.kill(os.getpid(), signal.SIGKILL)
            super()._record_install(*args)  # type: ignore[arg-type]

    store = InterruptedShadow(root, shadow_root=shadow)

    def record(intent: RewindIntent) -> None:
        with journal.open("xb") as stream:
            pickle.dump(intent, stream)
            stream.flush()
            os.fsync(stream.fileno())
        if phase == "before_effect":
            os.kill(os.getpid(), signal.SIGKILL)

    with WorkspaceWriteLock(root) as lock:
        assert lock.try_acquire()
        store.restore(lock.fd, target, preview_id, operation_id="interrupted", record_intent=record)


@pytest.mark.parametrize("phase", ["before_effect", "before_receipt", "after_receipt"])
def test_sigkill_reconcile_uses_the_original_anchor_and_path_evidence(tmp_path: Path, phase: str) -> None:
    root, store, target = _seed_rewind(tmp_path)
    preview = store.preview(target)
    journal = tmp_path / "intent.pickle"
    child = multiprocessing.get_context("spawn").Process(
        target=_killed_rewind, args=(root, store.shadow_root, target, preview.preview_id, journal, phase),
    )
    child.start()
    try:
        child.join(15)
        assert child.exitcode == -signal.SIGKILL
    finally:
        if child.is_alive():
            child.kill()
            child.join(5)

    with journal.open("rb") as stream:
        intent: RewindIntent = pickle.load(stream)
    reopened = ShadowCheckpoints(root, shadow_root=store.shadow_root)
    assert reopened.get(intent.anchor_checkpoint_id).tree == preview.current_tree
    expected = {"before_effect": "not_applied", "before_receipt": "unknown", "after_receipt": "applied"}[phase]
    paths = reopened.reconcile(intent)
    assert [(path.path, path.status) for path in paths] == [("a", expected), ("b", "not_applied")]
    assert (root / "a").read_bytes() == (b"a after" if phase == "before_effect" else b"a before")
    assert (root / "a").stat().st_nlink == 1
    assert (root / "b").read_bytes() == b"b after"
    assert reopened.reconcile(intent) == paths
