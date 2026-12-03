"""Build a Git tree from attributed worktree bytes and publish an exact local ref."""

from __future__ import annotations

import hashlib
import json
import os
import re
import select
import shutil
import stat
import subprocess
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import BinaryIO, cast

from praxis.adapters.workspaces.checkpoints import (
    file_stat_version,
    materialize_workspace_tree,
    open_workspace_directory,
)
from praxis.adapters.workspaces.index_lock import IndexLock, hold_index_lock
from praxis.protocol.delivery import (
    DeliveryCandidate,
    DeliveryChange,
    DeliveryCommitIntent,
    DeliveryCommitResult,
    DeliveryConflict,
    DeliveryConflictError,
    DeliveryError,
    DeliveryFileVersion,
    DeliveryMode,
    DeliveryPreview,
    DeliveryUnavailableError,
)
from praxis.protocol.floor import floor_reason, host_private_paths
from praxis.protocol.workspaces import DIFF_PREVIEW_LIMIT_BYTES, WorkspaceFileVersion

_OID = re.compile(r"[0-9a-f]{40}(?:[0-9a-f]{24})?")
_DIGEST = re.compile(r"[0-9a-f]{64}")
_FILE = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
_GIT_TIMEOUT = 60
_GIT_ENV = {
    "PATH": os.defpath,
    "LC_ALL": "C",
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_TERMINAL_PROMPT": "0",
    "GIT_NO_LAZY_FETCH": "1",
    "GIT_ALLOW_PROTOCOL": "",
    "GIT_NO_REPLACE_OBJECTS": "1",
}
_GIT_CONFIG = (
    "core.hooksPath=/dev/null",
    "core.fsmonitor=false",
    "core.splitIndex=false",
    "commit.gpgsign=false",
    "protocol.allow=never",
    "gc.auto=0",
    "maintenance.auto=false",
    "i18n.commitEncoding=UTF-8",
    "user.name=Praxis Delivery",
    "user.email=delivery@praxis.invalid",
)

type _Version = tuple[int, int, int, int, int, int]
type _Entry = tuple[str, str]


def _sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _encoded(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode()


def _preview_identity(preview: DeliveryPreview, changes: tuple[DeliveryChange, ...]) -> str:
    return _sha256(_encoded([
        asdict(replace(preview, preview_id="")),
        [asdict(change) for change in sorted(changes, key=lambda item: item.path)],
    ]))


def _path(value: str) -> Path:
    if not isinstance(value, str) or "\x00" in value or any(part in {"", ".", ".."} for part in value.split("/")):
        raise DeliveryConflictError(f"invalid delivery path: {value!r}")
    return Path(value)


def _oid(raw: bytes) -> str:
    oid = raw.strip().decode("ascii")
    if _OID.fullmatch(oid) is None:
        raise DeliveryError("Git returned an invalid object ID")
    return oid


def _message(message: str) -> bytes:
    return (message if message.endswith("\n") else message + "\n").encode()


def _file_version(root_fd: int, path: Path) -> _Version | None:
    try:
        with open_workspace_directory(root_fd, path.parent) as parent:
            return file_stat_version(os.stat(path.name, dir_fd=parent, follow_symlinks=False))
    except FileNotFoundError:
        return None


@dataclass(frozen=True, slots=True)
class _Repository:
    git_dir: Path
    common_dir: Path
    index: Path
    identity: str
    head: str


@dataclass(frozen=True, slots=True)
class _Prepared:
    preview: DeliveryPreview
    repository: _Repository
    versions: dict[str, _Version | None]
    index_lock: IndexLock | None = None


class GitDelivery:
    """Local delivery uses native Git plumbing and a disposable candidate index."""

    def __init__(self, workspace: Path) -> None:
        self.workspace = workspace.resolve()
        self._git = shutil.which("git", path=os.defpath)
        self._private = host_private_paths()

    def _argv(self, *args: str, repository: _Repository | None = None) -> list[str]:
        if self._git is None:
            raise DeliveryUnavailableError("Git is unavailable on this host")
        config = [arg for value in _GIT_CONFIG for arg in ("-c", value)]
        explicit = [] if repository is None else [
            f"--git-dir={repository.git_dir}", f"--work-tree={self.workspace}",
        ]
        return [self._git, "--no-optional-locks", "-C", str(self.workspace), *config, *explicit, *args]

    def _run(
        self, *args: str, index: Path | None = None, data: bytes | None = None,
        source: BinaryIO | None = None, output: BinaryIO | None = None, check: bool = True,
        repository: _Repository | None = None,
    ) -> subprocess.CompletedProcess[bytes]:
        env = dict(_GIT_ENV)
        if index is not None:
            env["GIT_INDEX_FILE"] = str(index)
        try:
            result = subprocess.run(
                self._argv(*args, repository=repository), env=env, input=data, stdin=source,
                stdout=subprocess.PIPE if output is None else output, stderr=subprocess.PIPE,
                timeout=_GIT_TIMEOUT, check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise DeliveryError(f"Git {args[0]} unavailable: {exc}") from exc
        if check and result.returncode != 0:
            raise DeliveryError(f"Git {args[0]} failed: {result.stderr[:500].decode(errors='replace').strip()}")
        return result

    def _workspace_inode(self, workspace_fd: int) -> tuple[int, int]:
        info = os.fstat(workspace_fd)
        identity = info.st_dev, info.st_ino
        if not stat.S_ISDIR(info.st_mode) or file_stat_version(self.workspace.lstat())[:2] != identity:
            raise DeliveryConflictError("workspace identity changed before local delivery")
        return identity

    @contextmanager
    def _read_workspace(self) -> Iterator[int]:
        descriptor = os.open(self.workspace, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            self._workspace_inode(descriptor)
            yield descriptor
            self._workspace_inode(descriptor)
        finally:
            os.close(descriptor)

    def _repository(self, workspace_fd: int) -> _Repository:
        workspace_inode = self._workspace_inode(workspace_fd)
        root = self._run("rev-parse", "--show-toplevel", check=False)
        if root.returncode or Path(os.fsdecode(root.stdout.removesuffix(b"\n"))).resolve() != self.workspace:
            raise DeliveryUnavailableError("local delivery requires the root of a Git worktree")
        paths = self._run(
            "rev-parse", "--path-format=absolute", "--absolute-git-dir", "--git-common-dir", "--git-path", "index",
        ).stdout.removesuffix(b"\n").split(b"\n")
        if len(paths) != 3:
            raise DeliveryUnavailableError("workspace Git metadata paths cannot be represented")
        git_dir, common_dir, index = (Path(os.fsdecode(path)) for path in paths)
        if not all(path.is_absolute() for path in (git_dir, common_dir, index)):
            raise DeliveryUnavailableError("workspace Git metadata paths are not absolute")
        head = self._run("rev-parse", "--verify", "--quiet", "HEAD^{commit}", check=False)
        if head.returncode:
            raise DeliveryUnavailableError("local delivery requires an existing Git HEAD commit")
        identity = self._repository_identity(workspace_inode, git_dir, common_dir)
        return _Repository(git_dir, common_dir, index, identity, _oid(head.stdout))

    def _repository_identity(self, workspace_inode: tuple[int, int], git_dir: Path, common_dir: Path) -> str:
        git_dir, common_dir = git_dir.resolve(strict=True), common_dir.resolve(strict=True)
        return _sha256(_encoded([
            str(self.workspace), workspace_inode,
            str(git_dir), file_stat_version(git_dir.lstat())[:2],
            str(common_dir), file_stat_version(common_dir.lstat())[:2],
        ]))

    def _target(self, branch_name: str) -> str:
        if not isinstance(branch_name, str) or not branch_name.startswith("praxis/") or "\x00" in branch_name:
            raise DeliveryConflictError("delivery branch must be under praxis/")
        target = "refs/heads/" + branch_name
        if self._run("check-ref-format", target, check=False).returncode:
            raise DeliveryConflictError(f"invalid delivery branch: {branch_name!r}")
        return target

    def _ref(self, target: str) -> str | None:
        symbolic = self._run("symbolic-ref", "--quiet", target, check=False)
        if symbolic.returncode == 0:
            raise DeliveryConflictError("delivery branch is a symbolic ref")
        if symbolic.returncode != 1:
            raise DeliveryError("cannot establish that the delivery branch is a direct ref")
        result = self._run("rev-parse", "--verify", "--quiet", target, check=False)
        return None if result.returncode else _oid(result.stdout)

    def _check_not_checked_out(self, target: str) -> None:
        listing = self._run("worktree", "list", "--porcelain", "-z").stdout
        if os.fsencode(f"branch {target}") in listing.split(b"\0"):
            raise DeliveryConflictError("delivery branch is checked out in a worktree")

    @staticmethod
    def _index_digest(index: Path, *, snapshot: Path | None = None, lock: IndexLock | None = None) -> str:
        lock_path = index.with_name(index.name + ".lock")

        def check_lock() -> None:
            try:
                info = lock_path.stat(follow_symlinks=False)
            except FileNotFoundError:
                if lock is not None:
                    raise DeliveryConflictError("the real Git index lock disappeared before publication") from None
                return
            if lock is None:
                raise DeliveryConflictError("the real Git index is locked by another operation")
            if (info.st_dev, info.st_ino) != (lock.device, lock.inode):
                raise DeliveryConflictError("the real Git index lock changed before publication")

        check_lock()
        try:
            descriptor = os.open(index, _FILE)
        except FileNotFoundError:
            check_lock()
            return _sha256(b"")
        with os.fdopen(descriptor, "rb") as stream:
            before = os.fstat(stream.fileno())
            if not stat.S_ISREG(before.st_mode):
                raise DeliveryConflictError("the real Git index is not a regular file")
            if snapshot is None:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            else:
                hasher = hashlib.sha256()
                with snapshot.open("xb") as captured:
                    while data := stream.read(1024 * 1024):
                        hasher.update(data)
                        captured.write(data)
                digest = hasher.hexdigest()
            expected = file_stat_version(before)
            if expected != file_stat_version(os.fstat(stream.fileno())) or expected != file_stat_version(index.lstat()):
                raise DeliveryConflictError("the real Git index changed during delivery")
            check_lock()
            return digest

    def _head_entries(self, head: str, *, repository: _Repository | None = None) -> dict[str, _Entry]:
        entries: dict[str, _Entry] = {}
        listing = self._run("ls-tree", "-r", "-z", head, repository=repository).stdout
        for record in listing.split(b"\0"):
            if record:
                header, path = record.split(b"\t", 1)
                mode, _kind, oid = header.decode("ascii").split()
                entries[os.fsdecode(path)] = (mode, oid)
        return entries

    def _index_entries(self, snapshot: Path, repository: _Repository) -> dict[str, list[_Entry]]:
        entries: dict[str, list[_Entry]] = {}
        staged = self._run("ls-files", "--stage", "-z", index=snapshot, repository=repository).stdout
        for record in staged.split(b"\0"):
            if record:
                header, path = record.split(b"\t", 1)
                mode, oid, stage = header.decode("ascii").split()
                entries.setdefault(os.fsdecode(path), []).append((mode if stage == "0" else "unmerged", oid))
        return entries

    def _has_preimage(self, entry: _Entry | None, expected: DeliveryFileVersion | None) -> bool:
        if entry is None or expected is None:
            return entry is None and expected is None
        mode, oid = entry
        if mode != expected.mode:
            return False
        return self._blob_sha256(oid) == expected.sha256

    def _blob_sha256(self, oid: str, *, repository: _Repository | None = None) -> str:
        with tempfile.TemporaryFile("w+b") as original:
            self._run("cat-file", "blob", oid, output=original, repository=repository)
            original.seek(0)
            return hashlib.file_digest(original, "sha256").hexdigest()

    def _capture_postimage(
        self, root: int, path: Path, version: _Version, expected: DeliveryFileVersion, repository: _Repository,
    ) -> str | None:
        mode: DeliveryMode
        with open_workspace_directory(root, path.parent) as parent:
            if stat.S_ISLNK(version[2]):
                mode = "120000"
                payload = os.fsencode(os.readlink(path.name, dir_fd=parent))
                if mode != expected.mode or _sha256(payload) != expected.sha256:
                    return None
                blob = self._run("hash-object", "-w", "--no-filters", "--stdin", data=payload, repository=repository)
            elif stat.S_ISREG(version[2]):
                mode = "100755" if version[2] & 0o111 else "100644"
                if mode != expected.mode:
                    return None
                with os.fdopen(os.open(path.name, _FILE, dir_fd=parent), "rb") as stream:
                    if file_stat_version(os.fstat(stream.fileno())) != version:
                        return None
                    if hashlib.file_digest(stream, "sha256").hexdigest() != expected.sha256:
                        return None
                    stream.seek(0)
                    blob = self._run(
                        "hash-object", "-w", "--no-filters", "--stdin", source=stream, repository=repository,
                    )
                    if file_stat_version(os.fstat(stream.fileno())) != version:
                        return None
            else:
                return None
            if file_stat_version(os.stat(path.name, dir_fd=parent, follow_symlinks=False)) != version:
                return None
            return _oid(blob.stdout)

    def _tree_and_diff(
        self, repository: _Repository, index_rows: list[bytes], paths: tuple[str, ...],
    ) -> tuple[str, str, str]:
        head = repository.head
        with tempfile.TemporaryDirectory(prefix="praxis-delivery-index-") as scratch:
            index = Path(scratch) / "index"
            self._run("read-tree", head, index=index, repository=repository)
            self._run(
                "update-index", "-z", "--index-info", data=b"".join(index_rows), index=index, repository=repository,
            )
            tree = _oid(self._run("write-tree", index=index, repository=repository).stdout)
        names = self._run("diff-tree", "-r", "--no-renames", "--name-only", "-z", head, tree).stdout
        actual_paths = tuple(sorted(os.fsdecode(value) for value in names.split(b"\0") if value))
        if actual_paths != paths:
            raise DeliveryConflictError("candidate tree changes paths outside the attributed set")
        with tempfile.TemporaryFile("w+b") as diff:
            self._run(
                "diff-tree", "-r", "-p", "--binary", "--full-index", "--no-renames", "--no-ext-diff",
                "--no-textconv", "--no-color", head, tree, output=diff,
            )
            diff.seek(0)
            excerpt = diff.read(DIFF_PREVIEW_LIMIT_BYTES).decode("utf-8", errors="backslashreplace")
            excerpt = excerpt.encode()[:DIFF_PREVIEW_LIMIT_BYTES].decode("utf-8", errors="ignore")
            diff.seek(0)
            digest = hashlib.file_digest(diff, "sha256").hexdigest()
        return tree, excerpt, digest

    @staticmethod
    def _validate(candidate: DeliveryCandidate) -> None:
        if not isinstance(candidate.source_turn_id, str) or not candidate.source_turn_id:
            raise DeliveryConflictError("delivery requires an attributed source turn")
        if not isinstance(candidate.message, str) or not candidate.message.strip() or "\x00" in candidate.message:
            raise DeliveryConflictError("delivery requires a valid commit message")
        if not candidate.changes or len({change.path for change in candidate.changes}) != len(candidate.changes):
            raise DeliveryConflictError("delivery requires unique attributed paths")
        for change in candidate.changes:
            _path(change.path)
            if change.before == change.after:
                raise DeliveryConflictError(f"delivery path has no attributed change: {change.path!r}")
            for version in (change.before, change.after):
                if version is not None and (
                    version.mode not in ("100644", "100755", "120000")
                    or not isinstance(version.sha256, str) or _DIGEST.fullmatch(version.sha256) is None
                ):
                    raise DeliveryConflictError(f"invalid attributed file version: {change.path!r}")

    def _prepare(self, root: int, candidate: DeliveryCandidate) -> _Prepared:
        self._validate(candidate)
        repository = self._repository(root)
        target = self._target(candidate.branch_name)
        old = self._ref(target)
        if old != candidate.owned_tip:
            raise DeliveryConflictError("delivery branch is not owned at the expected ref value")
        self._check_not_checked_out(target)
        base = self._head_entries(repository.head)
        with tempfile.TemporaryDirectory(prefix="praxis-delivery-real-index-") as scratch:
            snapshot = Path(scratch) / "index"
            index_digest = self._index_digest(repository.index, snapshot=snapshot)
            staged = self._index_entries(snapshot, repository)
        index_rows: list[bytes] = []
        versions: dict[str, _Version | None] = {}
        conflicts: list[DeliveryConflict] = []
        for change in sorted(candidate.changes, key=lambda item: item.path):
            relative = _path(change.path)
            head_entry = base.get(change.path)
            reason = ""
            if floor_reason(self.workspace / relative, write=True, private_paths=self._private):
                reason = "protected delivery path"
            elif any(base.get(parent.as_posix(), ("", ""))[0] == "160000" for parent in (relative, *relative.parents)):
                reason = "delivery path intersects a Git submodule"
            elif not self._has_preimage(head_entry, change.before):
                reason = "HEAD differs from the attributed preimage"
            elif staged.get(change.path, []) != ([] if head_entry is None else [head_entry]):
                reason = "delivery path is already staged"
            if reason:
                conflicts.append(DeliveryConflict(change.path, reason))
                continue
            try:
                observed = _file_version(root, relative)
                versions[change.path] = observed
                if observed is None and change.after is None:
                    row = f"0 {'0' * len(repository.head)}\t".encode()
                elif observed is not None and change.after is not None:
                    oid = self._capture_postimage(root, relative, observed, change.after, repository)
                    row = b"" if oid is None else f"{change.after.mode} {oid}\t".encode()
                else:
                    row = b""
            except OSError:
                row = b""
            if not row:
                conflicts.append(DeliveryConflict(change.path, "worktree differs from the attributed postimage"))
            else:
                index_rows.append(row + os.fsencode(change.path) + b"\0")

        paths = tuple(sorted(change.path for change in candidate.changes))
        tree: str | None = None
        diff = ""
        diff_sha256: str | None = None
        if not conflicts:
            tree, diff, diff_sha256 = self._tree_and_diff(repository, index_rows, paths)
        preview = DeliveryPreview(
            "", candidate.source_turn_id, str(self.workspace), repository.identity, repository.head, index_digest,
            target, old, tree, candidate.message, paths, diff, diff_sha256, tuple(conflicts),
        )
        identity = _preview_identity(preview, candidate.changes)
        prepared = _Prepared(replace(preview, preview_id=identity), repository, versions)
        self._check_current(root, prepared)
        return prepared

    def _check_current(self, root: int, prepared: _Prepared) -> None:
        repository, preview = prepared.repository, prepared.preview
        current = self._repository(root)
        if current.identity != repository.identity or current.index != repository.index:
            raise DeliveryConflictError("Git repository identity changed during delivery")
        if current.head != repository.head:
            raise DeliveryConflictError("Git HEAD changed during delivery")
        if self._ref(preview.target_ref) != preview.expected_old_ref:
            raise DeliveryConflictError("delivery branch changed during delivery")
        self._check_not_checked_out(preview.target_ref)
        if self._index_digest(repository.index, lock=prepared.index_lock) != preview.index_digest:
            raise DeliveryConflictError("real Git index changed during delivery")
        for path, original in prepared.versions.items():
            try:
                if _file_version(root, _path(path)) == original:
                    continue
            except OSError:
                pass
            raise DeliveryConflictError(f"worktree changed while preparing delivery: {path!r}")

    def preview(self, candidate: DeliveryCandidate) -> DeliveryPreview:
        with self._read_workspace() as root:
            return self._prepare(root, candidate).preview

    def repository_id(self) -> str:
        """Read the same workspace and Git metadata identity used by commit receipts."""
        with self._read_workspace() as root:
            return self._repository(root).identity

    def _materialization_entries(
        self, preview: DeliveryPreview, repository: _Repository,
    ) -> dict[str, WorkspaceFileVersion]:
        if (
            preview.workspace != str(self.workspace) or preview.repository_id != repository.identity
            or preview.conflicts or preview.tree is None or _OID.fullmatch(preview.tree) is None
            or _OID.fullmatch(preview.base_sha) is None
        ):
            raise DeliveryConflictError("verification preview is invalid for this Git repository")
        for oid, expected_type in ((preview.tree, b"tree\n"), (preview.base_sha, b"commit\n")):
            if self._run("cat-file", "-t", oid, repository=repository).stdout != expected_type:
                raise DeliveryConflictError("verification preview has the wrong Git object type")
        before = self._head_entries(preview.base_sha, repository=repository)
        after = self._head_entries(preview.tree, repository=repository)
        paths = tuple(sorted(path for path in before.keys() | after.keys() if before.get(path) != after.get(path)))
        if paths != preview.changed_paths:
            raise DeliveryConflictError("verification tree does not match the approved preview paths")

        def file_version(entry: _Entry | None) -> DeliveryFileVersion | None:
            if entry is None:
                return None
            mode, oid = entry
            if mode not in ("100644", "100755", "120000") or _OID.fullmatch(oid) is None:
                raise DeliveryConflictError("verification preview contains an unsupported Git file version")
            return DeliveryFileVersion(self._blob_sha256(oid, repository=repository), cast(DeliveryMode, mode))

        changes = tuple(
            DeliveryChange(path, file_version(before.get(path)), file_version(after.get(path))) for path in paths
        )
        if _preview_identity(preview, changes) != preview.preview_id:
            raise DeliveryConflictError("verification tree does not match the approved preview version")
        entries = {}
        permission_bits = {"100644": 0o644, "100755": 0o755, "120000": 0o777}
        for path, (mode, oid) in after.items():
            if mode not in permission_bits or _OID.fullmatch(oid) is None:
                raise DeliveryConflictError(f"unsupported entry in verification tree: {path!r}")
            entries[path] = WorkspaceFileVersion(cast(DeliveryMode, mode), oid, permission_bits[mode])
        return entries

    @contextmanager
    def materialize(self, preview: DeliveryPreview, *, scratch: Path | None = None) -> Iterator[Path]:
        with self._read_workspace() as workspace:
            repository = self._repository(workspace)
            entries = self._materialization_entries(preview, repository)

            def read_blob(oid: str, stream: BinaryIO) -> None:
                self._run("cat-file", "blob", oid, output=stream, repository=repository)

            with materialize_workspace_tree(
                self.workspace, entries, read_blob, error=DeliveryError, scratch=scratch,
            ) as root:
                if self._repository(workspace).identity != repository.identity:
                    raise DeliveryConflictError("Git repository identity changed during verification materialization")
                yield root

    def _update_ref(self, root: int, prepared: _Prepared, commit_sha: str) -> None:
        preview = prepared.preview
        expected = preview.expected_old_ref or "0" * len(preview.base_sha)
        commands = os.fsencode(
            f"start\nverify HEAD {preview.base_sha}\noption no-deref\n"
            f"update {preview.target_ref} {commit_sha} {expected}\nprepare\n"
        )
        with hold_index_lock(prepared.repository.index) as index_lock, tempfile.TemporaryFile("w+b") as errors:
            prepared = replace(prepared, index_lock=index_lock)
            process = subprocess.Popen(
                self._argv(
                    "update-ref", "--stdin", "--create-reflog", "-m", f"Praxis delivery {preview.preview_id}",
                    repository=prepared.repository,
                ),
                env=_GIT_ENV, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors, bufsize=0,
                pass_fds=(index_lock.keepalive_fd,),
            )
            writer, reader = process.stdin, process.stdout
            assert writer is not None and reader is not None

            def expect(reply: bytes) -> bool:
                return bool(select.select([reader], [], [], _GIT_TIMEOUT)[0] and reader.readline() == reply)

            try:
                writer.write(commands)
                if not expect(b"start: ok\n") or not expect(b"prepare: ok\n"):
                    errors.seek(0)
                    detail = errors.read(500).decode(errors="replace").strip()
                    raise DeliveryConflictError(detail or "Git could not prepare the delivery ref transaction")
                # Git has locked HEAD and the target. Recheck the direct ref
                # type here because Git's old-OID test can resolve a symref.
                self._check_current(root, prepared)
                writer.write(b"commit\n")
                if not expect(b"commit: ok\n"):
                    raise DeliveryError("Git delivery ref completion could not be confirmed")
            finally:
                with suppress(BrokenPipeError):
                    writer.close()
                reader.close()
                try:
                    process.wait(timeout=_GIT_TIMEOUT)
                except subprocess.TimeoutExpired:
                    process.terminate()
                    process.wait(timeout=5)

    def commit(
        self, workspace_fd: int, candidate: DeliveryCandidate, expected_preview_id: str, *,
        record_intent: Callable[[DeliveryCommitIntent], None],
    ) -> DeliveryCommitResult:
        if not isinstance(expected_preview_id, str) or _DIGEST.fullmatch(expected_preview_id) is None:
            raise DeliveryConflictError("delivery requires an approved preview ID")
        prepared = self._prepare(workspace_fd, candidate)
        preview = prepared.preview
        if preview.preview_id != expected_preview_id:
            raise DeliveryConflictError("the approved delivery preview changed before execution")
        if preview.tree is None or preview.conflicts:
            raise DeliveryConflictError("the approved delivery preview contains conflicts")
        commit_sha = _oid(self._run(
            "commit-tree", preview.tree, "-p", preview.base_sha, "-F", "-", data=_message(preview.message),
            repository=prepared.repository,
        ).stdout)
        intent = DeliveryCommitIntent(preview, commit_sha)
        record_intent(intent)
        try:
            self._update_ref(workspace_fd, prepared, commit_sha)
        except DeliveryConflictError as exc:
            return DeliveryCommitResult(intent, "conflict", reason=str(exc))
        except (DeliveryError, OSError) as exc:
            observed = self.reconcile(intent)
            return observed if observed.status == "committed" else replace(observed, reason=str(exc))
        return self.reconcile(intent)

    def reconcile(self, intent: DeliveryCommitIntent) -> DeliveryCommitResult:
        preview = intent.preview
        try:
            with self._read_workspace() as root:
                repository = self._repository(root)
                if (
                    str(self.workspace) != preview.workspace or repository.identity != preview.repository_id
                    or preview.tree is None or _OID.fullmatch(intent.commit_sha) is None
                    or not preview.target_ref.startswith("refs/heads/")
                    or self._target(preview.target_ref.removeprefix("refs/heads/")) != preview.target_ref
                ):
                    raise DeliveryError("delivery intent does not belong to this repository")
                observed = self._ref(preview.target_ref)
                if observed != intent.commit_sha:
                    return DeliveryCommitResult(intent, "unknown", observed, "delivery ref does not confirm the commit")
                commit = self._run("cat-file", "commit", observed).stdout
                header, _, body = commit.partition(b"\n\n")
                lines = header.splitlines()
                parents = [line for line in lines if line.startswith(b"parent ")]
                if (
                    not lines or lines[0] != f"tree {preview.tree}".encode()
                    or parents != [f"parent {preview.base_sha}".encode()]
                    or body != _message(preview.message)
                ):
                    raise DeliveryError("recorded commit does not match the delivery tree, parent, and message")
                return DeliveryCommitResult(intent, "committed", observed)
        except (DeliveryError, OSError) as exc:
            return DeliveryCommitResult(intent, "unknown", reason=str(exc))
