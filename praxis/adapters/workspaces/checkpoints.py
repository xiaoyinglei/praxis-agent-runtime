"""Workspace snapshots in a private Git object store and candidate index.

The real checkout supplies only its ignore and gitlink rules. File content
comes from the leased workspace descriptor and bypasses Git attributes and
filters. Rewind journals its anchor and exact path changes before editing.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import tempfile
from collections.abc import Callable, Iterator, Mapping
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import BinaryIO, Literal, cast

from praxis.atomic_fs import rename_noreplace as _rename_noreplace
from praxis.protocol.floor import ensure_host_state_dir, floor_reason, host_checkpoints_dir, host_private_paths
from praxis.protocol.workspaces import (
    CheckpointChange,
    CheckpointConflictError,
    CheckpointError,
    CheckpointPreview,
    RewindIntent,
    RewindPathResult,
    RewindResult,
    WorkspaceCheckpoint,
    WorkspaceFileVersion,
)

_DIRECTORY = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
_FILE = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
_OID = re.compile(r"[a-f0-9]{40}")
_TRIGGERS = ("pre_write", "rewind_anchor", "verification", "turn_review")
_MODES = ("100644", "100755", "120000")
_REFS = "refs/checkpoints/"
_REWIND_DIR = Path(".praxis/rewind")
_OWNER_FILE = "praxis-workspace-owner"
_GIT_ENV = {
    "PATH": os.defpath,
    "LC_ALL": "C",
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_TERMINAL_PROMPT": "0",
    "GIT_NO_LAZY_FETCH": "1",
}

type _Mode = Literal["100644", "100755", "120000"]
type _Trigger = Literal["pre_write", "rewind_anchor", "verification", "turn_review"]
type _Version = tuple[int, int, int, int, int, int]
type _PathStatus = Literal["applied", "not_applied", "conflict", "unknown"]


def _digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _workspace_identity(workspace: Path, inode: tuple[int, int] | None) -> str:
    return _digest(os.fsencode(workspace) + b"\0" + str(inode).encode("ascii"))


def _verify_shadow_marker(root: int, identity: str) -> None:
    with os.fdopen(os.open(_OWNER_FILE, _FILE, dir_fd=root), "rb") as marker:
        if not stat.S_ISREG(os.fstat(marker.fileno()).st_mode) or marker.read(65) != identity.encode("ascii"):
            raise CheckpointError("shadow Git repository does not belong to this workspace")


@contextmanager
def _open_shadow(root: Path) -> Iterator[int]:
    descriptor = os.open(root, _DIRECTORY)
    try:
        if not _private_directory(os.fstat(descriptor)):
            raise CheckpointError("unsafe shadow Git repository directory")
        yield descriptor
    finally:
        os.close(descriptor)


def _verify_shadow_owner(root: Path, identity: str) -> None:
    with _open_shadow(root) as descriptor:
        _verify_shadow_marker(descriptor, identity)


def unallocated_shadow_inode(workspace: Path, inode: tuple[int, int]) -> tuple[int, int] | None:
    """Return the verified shadow directory identity for the cleanup tombstone."""
    identity = _workspace_identity(workspace, inode)
    root = host_checkpoints_dir() / identity
    if not os.path.lexists(root):
        return None
    if not _private_directory(root.parent.lstat()):
        raise CheckpointError("unsafe checkpoint state directory")
    with _open_shadow(root) as descriptor:
        _verify_shadow_marker(descriptor, identity)
        return file_stat_version(os.fstat(descriptor))[:2]


def remove_unallocated_shadow(
    workspace: Path, inode: tuple[int, int], *, expected_shadow_inode: tuple[int, int],
) -> None:
    """Remove an orphan's shadow using the directory identity saved before cleanup."""
    identity = _workspace_identity(workspace, inode)
    root = host_checkpoints_dir() / identity
    if not os.path.lexists(root):
        return
    if not _private_directory(root.parent.lstat()):
        raise CheckpointError("unsafe checkpoint state directory")
    with _open_shadow(root) as descriptor:
        if file_stat_version(os.fstat(descriptor))[:2] != expected_shadow_inode:
            raise CheckpointError("shadow Git repository identity changed before cleanup")
        try:
            _verify_shadow_marker(descriptor, identity)
        except FileNotFoundError:
            # The marker is unlinked last. A retry may remove only the empty
            # directory with the identity already persisted in the tombstone.
            pass
        else:
            for entry in os.listdir(descriptor):
                if entry != _OWNER_FILE:
                    entry_type = os.stat(entry, dir_fd=descriptor, follow_symlinks=False).st_mode
                    if stat.S_ISDIR(entry_type):
                        shutil.rmtree(entry, dir_fd=descriptor)
                    else:
                        os.unlink(entry, dir_fd=descriptor)
            os.unlink(_OWNER_FILE, dir_fd=descriptor)
            os.fsync(descriptor)
        if file_stat_version(root.lstat())[:2] != expected_shadow_inode:
            raise CheckpointError("shadow Git repository moved during cleanup")
        root.rmdir()


def _copy_conflict(staging: int, label: str, displaced: _Version) -> None:
    """Save independent evidence before putting the displaced inode back."""
    source, temporary = label + ".before", label + ".conflict-pending"
    if stat.S_ISLNK(displaced[2]):
        target = os.readlink(source, dir_fd=staging)
        os.symlink(target, temporary, dir_fd=staging)
    elif stat.S_ISREG(displaced[2]):
        with os.fdopen(os.open(source, _FILE, dir_fd=staging), "rb") as reader:
            if file_stat_version(os.fstat(reader.fileno())) != displaced:
                raise CheckpointConflictError("external file changed while recording rewind conflict")
            with os.fdopen(os.open(
                temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=staging,
            ), "wb") as writer:
                shutil.copyfileobj(reader, writer)
                writer.flush()
                os.fchmod(writer.fileno(), stat.S_IMODE(displaced[2]))
                os.fsync(writer.fileno())
    else:
        raise CheckpointConflictError("external entry retained in rewind evidence")
    if _lstat(staging, source) != displaced:
        raise CheckpointConflictError("external entry changed while recording rewind conflict")
    _rename_noreplace(staging, temporary, staging, label + ".conflict")
    os.fsync(staging)


def _read_install(staging: int, label: str) -> _Version | None:
    try:
        with os.fdopen(os.open(label + ".installed", _FILE, dir_fd=staging), "rb") as receipt:
            if not stat.S_ISREG(os.fstat(receipt.fileno()).st_mode):
                raise CheckpointError("invalid rewind installation receipt")
            value = json.loads(receipt.read(256))
    except FileNotFoundError:
        return None
    except ValueError as exc:
        raise CheckpointError("invalid rewind installation receipt") from exc
    if not isinstance(value, list) or len(value) != 6 or any(type(entry) is not int for entry in value):
        raise CheckpointError("invalid rewind installation receipt")
    return cast(_Version, tuple(value))


def contains_rewind_evidence(workspace: Path) -> bool:
    return os.path.lexists(workspace / _REWIND_DIR)


def _json(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode()


def file_stat_version(data: os.stat_result) -> _Version:
    return data.st_dev, data.st_ino, data.st_mode, data.st_size, data.st_mtime_ns, data.st_ctime_ns


def _relative(value: str) -> Path:
    if any(part in {"", ".", ".."} for part in value.split("/")) or "\x00" in value:
        raise CheckpointError(f"unsafe checkpoint path: {value!r}")
    return Path(value)


@contextmanager
def open_workspace_directory(root: int, path: Path = Path(), *, create: bool = False) -> Iterator[int]:
    descriptor = os.dup(root)
    try:
        for part in path.parts:
            try:
                next_fd = os.open(part, _DIRECTORY, dir_fd=descriptor)
            except FileNotFoundError:
                if not create:
                    raise
                with suppress(FileExistsError):
                    os.mkdir(part, 0o700, dir_fd=descriptor)
                next_fd = os.open(part, _DIRECTORY, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = next_fd
        yield descriptor
    finally:
        os.close(descriptor)


def _lstat(parent: int, name: str) -> _Version | None:
    try:
        return file_stat_version(os.stat(name, dir_fd=parent, follow_symlinks=False))
    except FileNotFoundError:
        return None


def _private_directory(info: os.stat_result) -> bool:
    return stat.S_ISDIR(info.st_mode) and stat.S_IMODE(info.st_mode) == 0o700 and info.st_uid == os.getuid()


def _verify_blob_bytes(object_id: str, stream: BinaryIO, error: type[RuntimeError]) -> None:
    if re.fullmatch(r"[0-9a-f]{40}(?:[0-9a-f]{24})?", object_id) is None:
        raise error("invalid Git blob object ID")
    size = os.fstat(stream.fileno()).st_size
    algorithm = "sha1" if len(object_id) == 40 else "sha256"
    digest = hashlib.new(algorithm, f"blob {size}\0".encode(), usedforsecurity=False)
    stream.seek(0)
    while data := stream.read(1024 * 1024):
        digest.update(data)
    if digest.hexdigest() != object_id:
        raise error("Git blob bytes do not match the fixed verification version")
    stream.seek(0)


@contextmanager
def materialize_workspace_tree(
    source: Path, entries: Mapping[str, WorkspaceFileVersion], read_blob: Callable[[str, BinaryIO], None], *,
    error: type[RuntimeError], scratch: Path | None = None,
) -> Iterator[Path]:
    """Populate a fresh root through directory descriptors from verified raw Git objects."""
    private = host_private_paths()
    if scratch is None:
        scratch = Path(tempfile.gettempdir()).resolve()
    else:
        try:
            metadata = scratch.lstat()
            if not scratch.is_absolute() or not stat.S_ISDIR(metadata.st_mode):
                raise error("verification scratch must be an absolute directory without a final symbolic link")
            scratch = scratch.resolve(strict=True)
            if file_stat_version(scratch.lstat())[:2] != file_stat_version(metadata)[:2]:
                raise error("verification scratch identity changed")
        except OSError as exc:
            raise error(f"verification scratch is unavailable: {exc}") from exc
    if scratch.is_relative_to(source) or floor_reason(scratch, write=True, private_paths=private):
        raise error("verification requires scratch outside the source and safety floor")
    with tempfile.TemporaryDirectory(prefix="praxis-verify-", dir=scratch) as temporary:
        root = Path(temporary).resolve()
        if root.is_relative_to(source) or floor_reason(root, write=True, private_paths=private):
            raise error("verification requires a temporary directory outside the source and safety floor")
        links: list[Path] = []
        root_fd = os.open(root, _DIRECTORY)
        try:
            for name, entry in sorted(entries.items()):
                relative = _relative(name)
                destination = root / relative
                if floor_reason(destination, write=True, private_paths=private):
                    raise error(f"protected path in verification tree: {name!r}")
                with open_workspace_directory(root_fd, relative.parent, create=True) as parent:
                    if entry.mode == "120000":
                        with tempfile.TemporaryFile("w+b") as stream:
                            read_blob(entry.blob_id, stream)
                            _verify_blob_bytes(entry.blob_id, stream, error)
                            target = os.fsdecode(stream.read(65537))
                        if (
                            not target or len(target) >= 65537 or "\x00" in target or Path(target).is_absolute()
                            or not Path(os.path.abspath(destination.parent / target)).is_relative_to(root)
                        ):
                            raise error(f"unsafe symbolic link in verification tree: {name!r}")
                        os.symlink(target, relative.name, dir_fd=parent)
                        links.append(destination)
                    elif entry.mode in ("100644", "100755"):
                        if not 0 <= entry.permissions <= 0o777:
                            raise error(f"unsupported file permissions in verification tree: {name!r}")
                        descriptor = os.open(
                            relative.name,
                            os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                            0o600,
                            dir_fd=parent,
                        )
                        with os.fdopen(descriptor, "w+b") as stream:
                            read_blob(entry.blob_id, stream)
                            _verify_blob_bytes(entry.blob_id, stream, error)
                            os.fchmod(stream.fileno(), entry.permissions)
                    else:
                        raise error(f"unsupported entry in verification tree: {name!r}")
            for link in links:
                try:
                    target_path = link.resolve()
                except (OSError, RuntimeError) as exc:
                    raise error(f"unresolvable symbolic link in verification tree: {link.relative_to(root)}") from exc
                if not target_path.is_relative_to(root) or floor_reason(target_path, write=True, private_paths=private):
                    raise error(f"unsafe symbolic link in verification tree: {link.relative_to(root)}")
        except OSError as exc:
            raise error(f"could not materialize verification tree: {exc}") from exc
        finally:
            os.close(root_fd)
        yield root


def _tree_changes(
    before: dict[str, WorkspaceFileVersion], after: dict[str, WorkspaceFileVersion],
) -> tuple[CheckpointChange, ...]:
    return tuple(
        CheckpointChange(path, before.get(path), after.get(path))
        for path in sorted(before.keys() | after.keys())
        if before.get(path) != after.get(path)
    )


def _overlap(one: str, other: str) -> bool:
    return one == other or one.startswith(other + "/") or other.startswith(one + "/")


@dataclass(frozen=True, slots=True)
class _Inventory:
    files: dict[str, _Version]
    directories: dict[str, _Version]
    protected: tuple[str, ...]
    unsupported: tuple[str, ...]
    empty_directories: tuple[str, ...]

    @property
    def unrepresented(self) -> tuple[str, ...]:
        return tuple(sorted(self.unsupported + self.empty_directories))


@dataclass(frozen=True, slots=True)
class _Tree:
    oid: str
    entries: dict[str, WorkspaceFileVersion]
    inventory: _Inventory
    in_git: bool


class ShadowCheckpoints:
    def __init__(self, workspace: Path, *, shadow_root: Path | None = None) -> None:
        self.workspace = workspace.resolve()
        self._inode: tuple[int, int] | None
        try:
            self._inode = file_stat_version(self.workspace.lstat())[:2]
        except FileNotFoundError:
            self._inode = None
        self._identity = _workspace_identity(self.workspace, self._inode)
        self.shadow_root = (
            host_checkpoints_dir() / self._identity if shadow_root is None else shadow_root.absolute()
        )
        self._default_root = shadow_root is None
        self._git = shutil.which("git", path=os.defpath)
        self._private = host_private_paths()
        if shadow_root is not None:
            self._private = (*self._private, str(self.shadow_root))

    def _run(
        self,
        *args: str,
        repository: Path | None = None,
        real: bool = False,
        index: Path | None = None,
        data: bytes | None = None,
        descriptors: tuple[int, ...] = (),
        output: int | None = None,
        check: bool = True,
    ) -> subprocess.CompletedProcess[bytes]:
        if self._git is None:
            raise CheckpointError("Git is unavailable on this host")
        invocation = [
            self._git, "--no-optional-locks", "-c", "core.fsmonitor=false",
            "-c", "core.hooksPath=/dev/null", "-c", "commit.gpgsign=false",
            "-c", "user.name=Praxis Checkpoints", "-c", "user.email=checkpoints@praxis.invalid",
        ]
        if not real:
            invocation.append(f"--git-dir={repository or self.shadow_root}")
        env = dict(_GIT_ENV)
        if index is not None:
            env["GIT_INDEX_FILE"] = str(index)
        try:
            result = subprocess.run(
                (*invocation, *args), cwd=self.workspace, env=env, input=data,
                stdout=subprocess.PIPE if output is None else output, stderr=subprocess.PIPE,
                pass_fds=descriptors, timeout=60, check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise CheckpointError(f"checkpoint Git {args[0]} unavailable: {exc}") from exc
        if check and result.returncode:
            reason = result.stderr[:600].decode(errors="replace").strip()
            raise CheckpointError(f"checkpoint Git {args[0]} failed: {reason}")
        return result

    def _verify_repository(self) -> None:
        try:
            if file_stat_version(self.workspace.lstat())[:2] != self._inode:
                raise CheckpointConflictError("workspace root changed since checkpoints were opened")
            _verify_shadow_owner(self.shadow_root, self._identity)
        except FileNotFoundError as exc:
            raise CheckpointError("shadow Git repository does not exist") from exc

    def _initialize(self) -> None:
        if not os.path.lexists(self.shadow_root):
            parent = self.shadow_root.parent
            if self._default_root:
                ensure_host_state_dir()
            parent.mkdir(parents=True, mode=0o700, exist_ok=True)
            if self._default_root and not _private_directory(parent.lstat()):
                raise CheckpointError("unsafe checkpoint state directory")
            with tempfile.TemporaryDirectory(prefix=".shadow-", dir=parent) as stage:
                repository = Path(stage) / "repo"
                repository.mkdir(mode=0o700)
                self._run("init", "--bare", "--template=", "--object-format=sha1", "-q", repository=repository)
                with (repository / _OWNER_FILE).open("xb") as marker:
                    marker.write(self._identity.encode("ascii"))
                    marker.flush()
                    os.fsync(marker.fileno())
                # The workspace writer lease serializes initializers for this identity.
                os.rename(repository, self.shadow_root)
        self._verify_repository()

    def _assert_workspace(self, descriptor: int) -> None:
        if (
            file_stat_version(os.fstat(descriptor))[:2] != self._inode
            or file_stat_version(self.workspace.lstat())[:2] != self._inode
        ):
            raise CheckpointConflictError("workspace root changed during checkpoint access")

    @contextmanager
    def _read_workspace(self) -> Iterator[int]:
        root = os.open(self.workspace, _DIRECTORY)
        try:
            self._assert_workspace(root)
            yield root
            self._assert_workspace(root)
        finally:
            os.close(root)

    def _git_scope(self) -> tuple[bool, set[str], set[str]]:
        found = self._run("rev-parse", "--is-inside-work-tree", real=True, check=False)
        if found.returncode:
            if b"not a git repository" in found.stderr:
                return False, set(), set()
            reason = found.stderr[:500].decode(errors="replace").strip()
            raise CheckpointError(f"cannot determine workspace Git rules: {reason}")
        if found.stdout.strip() != b"true":
            return False, set(), set()
        ignored = self._run(
            "ls-files", "--others", "--ignored", "--exclude-standard", "--directory", "-z", real=True,
        ).stdout
        indexed = self._run("ls-files", "--stage", "-z", real=True).stdout
        return (
            True,
            {os.fsdecode(path).rstrip("/") for path in ignored.split(b"\0") if path},
            {
                os.fsdecode(record.split(b"\t", 1)[1])
                for record in indexed.split(b"\0") if record.startswith(b"160000 ")
            },
        )

    def _inventory(self, root: int, ignored: set[str], gitlinks: set[str]) -> _Inventory:
        files: dict[str, _Version] = {}
        directories: dict[str, _Version] = {}
        protected: list[str] = []
        unsupported: list[str] = []
        empty_directories: list[str] = []

        def walk(directory: int, prefix: Path) -> None:
            with os.scandir(directory) as children:
                names = sorted((child.name for child in children), key=os.fsencode)
            if not names and prefix.parts:
                empty_directories.append(prefix.as_posix())
            for name in names:
                relative = prefix / name
                path = relative.as_posix()
                if path in ignored or floor_reason(self.workspace / relative, write=True, private_paths=self._private):
                    protected.append(path)
                    continue
                if path in gitlinks:
                    unsupported.append(path)
                    continue
                version = _lstat(directory, name)
                if version is None:
                    raise CheckpointConflictError(f"workspace path changed during capture: {path!r}")
                if stat.S_ISDIR(version[2]):
                    with open_workspace_directory(directory, Path(name)) as nested:
                        if file_stat_version(os.fstat(nested)) != version:
                            raise CheckpointConflictError(f"workspace directory changed during capture: {path!r}")
                        if _lstat(nested, ".git") is not None:
                            unsupported.append(path)
                        else:
                            directories[path] = version
                            walk(nested, relative)
                elif stat.S_ISLNK(version[2]) or stat.S_ISREG(version[2]):
                    files[path] = version
                else:
                    unsupported.append(path)

        walk(root, Path())
        return _Inventory(
            files, directories, tuple(sorted(protected)), tuple(sorted(unsupported)), tuple(sorted(empty_directories)),
        )

    def _file_blobs(
        self, root: int, inventory: _Inventory, *, write: bool = True, real: bool = False,
    ) -> dict[str, WorkspaceFileVersion]:
        entries: dict[str, WorkspaceFileVersion] = {}
        flags = ("-w",) if write else ()
        regular = []
        for path, version in inventory.files.items():
            if stat.S_ISLNK(version[2]):
                relative = _relative(path)
                with open_workspace_directory(root, relative.parent) as parent:
                    target = os.fsencode(os.readlink(relative.name, dir_fd=parent))
                    if _lstat(parent, relative.name) != version:
                        raise CheckpointConflictError(f"workspace symlink changed during capture: {path!r}")
                hashed = self._run("hash-object", *flags, "--stdin", data=target, real=real)
                blob = hashed.stdout.strip().decode("ascii")
                entries[path] = WorkspaceFileVersion("120000", blob, stat.S_IMODE(version[2]))
            else:
                regular.append(path)
        # Hash open descriptors in bounded batches, independent of path encoding
        # and checkout filters. This keeps Git process count proportional to batches.
        for offset in range(0, len(regular), 64):
            paths = regular[offset:offset + 64]
            with ExitStack() as stack:
                descriptors = []
                for path in paths:
                    relative = _relative(path)
                    with open_workspace_directory(root, relative.parent) as parent:
                        fd = os.open(relative.name, _FILE, dir_fd=parent)
                    stack.callback(os.close, fd)
                    if file_stat_version(os.fstat(fd)) != inventory.files[path]:
                        raise CheckpointConflictError(f"workspace file changed during capture: {path!r}")
                    descriptors.append(fd)
                feed = b"".join(f"/dev/fd/{fd}\n".encode() for fd in descriptors)
                blobs = self._run(
                    "hash-object", *flags, "--no-filters", "--stdin-paths", data=feed,
                    descriptors=tuple(descriptors), real=real,
                ).stdout.decode("ascii").splitlines()
                if len(blobs) != len(paths):
                    raise CheckpointError("unexpected Git blob count")
                for path, fd, blob in zip(paths, descriptors, blobs, strict=True):
                    version = file_stat_version(os.fstat(fd))
                    if version != inventory.files[path]:
                        raise CheckpointConflictError(f"workspace file changed during capture: {path!r}")
                    mode: _Mode = "100755" if version[2] & 0o111 else "100644"
                    entries[path] = WorkspaceFileVersion(mode, blob, stat.S_IMODE(version[2]))
        return entries

    def _scan_files(
        self, root: int, *, write: bool, real: bool = False,
    ) -> tuple[dict[str, WorkspaceFileVersion], _Inventory, bool]:
        self._assert_workspace(root)
        try:
            scope = self._git_scope()
            inventory = self._inventory(root, scope[1], scope[2])
            entries = self._file_blobs(root, inventory, write=write, real=real)
            if self._git_scope() != scope or self._inventory(root, scope[1], scope[2]) != inventory:
                raise CheckpointConflictError("workspace changed while capturing the current tree")
        except OSError as exc:
            raise CheckpointConflictError(f"cannot capture a stable workspace tree: {exc}") from exc
        self._assert_workspace(root)
        return entries, inventory, scope[0]

    def matches_verification(self, tree: str, *, checkpoint_id: str | None) -> bool:
        """Compare eligible files without creating objects, checkpoints or index entries."""
        if re.fullmatch(r"[0-9a-f]{40}(?:[0-9a-f]{24})?", tree) is None:
            raise CheckpointError("invalid verification tree")
        if checkpoint_id is not None:
            self._verify_repository()
            checkpoint, expected = self._checkpoint(checkpoint_id)
            if checkpoint.tree != tree or checkpoint.unsupported:
                raise CheckpointError("incomplete verification checkpoint")
            with self._read_workspace() as root:
                current, inventory, _ = self._scan_files(root, write=False)
            return not inventory.unrepresented and current == expected

        # Git records the executable bit rather than all POSIX permission bits.
        with self._read_workspace() as root:
            listing = self._run("--no-replace-objects", "ls-tree", "-r", "-z", tree, real=True).stdout
            current, inventory, in_git = self._scan_files(root, write=False, real=True)
        if not in_git or inventory.unrepresented:
            return False
        actual = {
            f"{entry.mode} blob {entry.blob_id}\t".encode() + os.fsencode(path)
            for path, entry in current.items()
        }
        return actual == set(listing.split(b"\0")[:-1])

    def _capture(self, root: int) -> _Tree:
        entries, inventory, in_git = self._scan_files(root, write=True)
        feed = b"".join(
            f"{version.mode} {version.blob_id}\t".encode() + os.fsencode(path) + b"\0"
            for path, version in entries.items()
        )
        with tempfile.TemporaryDirectory(prefix="index-", dir=self.shadow_root) as stage:
            index = Path(stage) / "index"
            self._run("read-tree", "--empty", index=index)
            self._run("update-index", "-z", "--index-info", data=feed, index=index)
            tree = self._run("write-tree", index=index).stdout.strip().decode("ascii")
        return _Tree(tree, entries, inventory, in_git)

    def _save(self, capture: _Tree, trigger: _Trigger, origin_id: str) -> WorkspaceCheckpoint:
        if trigger not in _TRIGGERS or not isinstance(origin_id, str) or not origin_id:
            raise ValueError("checkpoint trigger and origin must be specified")
        metadata = {
            "version": 1, "trigger": trigger, "origin_id": origin_id,
            "permissions": {path: version.permissions for path, version in capture.entries.items()},
            "protected": capture.inventory.protected,
            "unsupported": capture.inventory.unrepresented,
        }
        checkpoint = self._run("commit-tree", capture.oid, "-F", "-", data=_json(metadata)).stdout.strip()
        checkpoint_id = checkpoint.decode("ascii")
        self._run("update-ref", _REFS + checkpoint_id, checkpoint_id)
        return self._checkpoint(checkpoint_id)[0]

    def snapshot(self, workspace_fd: int, *, trigger: _Trigger, origin_id: str) -> WorkspaceCheckpoint:
        self._assert_workspace(workspace_fd)
        self._initialize()
        return self._save(self._capture(workspace_fd), trigger, origin_id)

    def _checkpoint(self, checkpoint_id: str) -> tuple[WorkspaceCheckpoint, dict[str, WorkspaceFileVersion]]:
        if not isinstance(checkpoint_id, str) or _OID.fullmatch(checkpoint_id) is None:
            raise CheckpointError("checkpoint requires a complete Git object ID")
        resolved = self._run("rev-parse", "--verify", "--quiet", _REFS + checkpoint_id, check=False)
        if resolved.returncode or resolved.stdout.strip() != checkpoint_id.encode():
            raise CheckpointError(f"unknown checkpoint: {checkpoint_id}")
        commit = self._run("--no-replace-objects", "cat-file", "commit", checkpoint_id).stdout
        header, divider, data = commit.partition(b"\n\n")
        tree = header.partition(b"\n")[0].removeprefix(b"tree ").decode("ascii")
        if not divider or not header.startswith(b"tree ") or _OID.fullmatch(tree) is None:
            raise CheckpointError("invalid checkpoint Git tree")
        try:
            metadata = json.loads(data)
            version, trigger, origin_id = metadata["version"], metadata["trigger"], metadata["origin_id"]
            permissions = metadata["permissions"]
            protected, unsupported = metadata["protected"], metadata["unsupported"]
            if (
                type(version) is not int or version != 1 or trigger not in _TRIGGERS
                or not isinstance(origin_id, str) or not origin_id or not isinstance(permissions, dict)
                or not isinstance(protected, list) or not isinstance(unsupported, list)
                or any(not isinstance(path, str) for path in (*protected, *unsupported))
            ):
                raise ValueError("invalid checkpoint metadata")
        except (KeyError, TypeError, ValueError) as exc:
            raise CheckpointError("invalid shadow checkpoint metadata") from exc
        entries: dict[str, WorkspaceFileVersion] = {}
        for record in self._run("--no-replace-objects", "ls-tree", "-r", "-z", tree).stdout.split(b"\0"):
            if not record:
                continue
            fields, raw = record.split(b"\t", 1)
            mode, kind, oid = fields.decode("ascii").split()
            path = os.fsdecode(raw)
            _relative(path)
            perms = permissions.get(path)
            if kind != "blob" or mode not in _MODES or type(perms) is not int or not 0 <= perms <= 0o7777:
                raise CheckpointError(f"unsupported entry in shadow Git tree: {path!r}")
            entries[path] = WorkspaceFileVersion(cast(_Mode, mode), oid, perms)
        if permissions.keys() != entries.keys():
            raise CheckpointError("checkpoint permissions do not match its Git tree")
        checkpoint = WorkspaceCheckpoint(
            checkpoint_id, tree, trigger, origin_id, tuple(protected), tuple(unsupported),
        )
        return checkpoint, entries

    def get(self, checkpoint_id: str) -> WorkspaceCheckpoint:
        self._verify_repository()
        return self._checkpoint(checkpoint_id)[0]

    def file_contents(
        self, checkpoint_id: str, files: Mapping[str, tuple[str, int] | None], *, max_bytes: int,
    ) -> dict[str, bytes | None]:
        """Read attributed files only after matching their recorded digests and permissions."""
        self._verify_repository()
        checkpoint, entries = self._checkpoint(checkpoint_id)
        exclusions = (*checkpoint.protected, *checkpoint.unsupported)
        contents: dict[str, bytes | None] = {}
        for path, expected in files.items():
            _relative(path)
            if any(_overlap(path, excluded) for excluded in exclusions):
                raise CheckpointConflictError(f"path is outside the snapshot: {path!r}")
            version = entries.get(path)
            if expected is None and version is None:
                contents[path] = b""
                continue
            if expected is None or version is None or version.permissions != expected[1] or version.mode == "120000":
                raise CheckpointConflictError(f"snapshot does not match recorded edit: {path!r}")
            if _OID.fullmatch(version.blob_id) is None:
                raise CheckpointConflictError(f"snapshot does not match recorded file type: {path!r}")
            # Verify potentially large blobs without allocating their full contents in the bridge.
            with tempfile.TemporaryFile() as blob:
                self._run("--no-replace-objects", "cat-file", "blob", version.blob_id, output=blob.fileno())
                blob.seek(0)
                if hashlib.file_digest(blob, "sha256").hexdigest() != expected[0]:
                    raise CheckpointConflictError(f"snapshot does not match recorded edit: {path!r}")
                if blob.tell() > max_bytes:
                    contents[path] = None
                else:
                    blob.seek(0)
                    contents[path] = blob.read(max_bytes)
        return contents

    @contextmanager
    def materialize(self, checkpoint_id: str, *, scratch: Path | None = None) -> Iterator[Path]:
        self._verify_repository()
        _, entries = self._checkpoint(checkpoint_id)

        def read_blob(oid: str, stream: BinaryIO) -> None:
            if _OID.fullmatch(oid) is None:
                raise CheckpointError("invalid checkpoint blob object ID")
            self._run(
                "--no-replace-objects", "-c", "protocol.allow=never", "cat-file", "blob", oid,
                output=stream.fileno(),
            )

        with materialize_workspace_tree(
            self.workspace, entries, read_blob, error=CheckpointError, scratch=scratch,
        ) as root:
            self._verify_repository()
            yield root

    def _plan(self, root: int, checkpoint_id: str) -> tuple[CheckpointPreview, _Tree]:
        checkpoint, target = self._checkpoint(checkpoint_id)
        current = self._capture(root)
        changes = _tree_changes(current.entries, target)
        excluded = set(current.inventory.protected) | set(current.inventory.unsupported)
        conflicts = {
            change.path for change in changes
            if floor_reason(self.workspace / _relative(change.path), write=True, private_paths=self._private)
            or any(_overlap(change.path, path) for path in excluded)
            or change.after is not None and any(
                path == change.path or path.startswith(change.path + "/")
                for path in current.inventory.empty_directories
            )
        }
        additions = [
            change.path for change in changes if change.before is None and change.path not in conflicts
            and not any(parent.as_posix() in current.entries for parent in _relative(change.path).parents)
        ]
        if additions and current.in_git:
            selection = b"".join(os.fsencode(path) + b"\0" for path in additions)
            result = self._run("check-ignore", "-z", "--stdin", real=True, data=selection, check=False)
            if result.returncode not in {0, 1}:
                raise CheckpointError("could not verify Git ignore rules for rewind targets")
            conflicts.update(os.fsdecode(path) for path in result.stdout.split(b"\0") if path)
        created = tuple(sorted({
            parent.as_posix()
            for change in changes if change.after is not None
            for parent in _relative(change.path).parents
            if parent.parts and parent.as_posix() not in current.inventory.directories
        }))
        removed = tuple(sorted({
            directory
            for change in changes if change.after is not None and change.path in current.inventory.directories
            for directory in current.inventory.directories
            if directory == change.path or directory.startswith(change.path + "/")
        }))
        conflict_paths = tuple(sorted(conflicts))
        preview_id = _digest(_json([
            self._identity, checkpoint_id, checkpoint.tree, current.oid,
            [asdict(change) for change in changes], conflict_paths, created, removed,
        ]))
        return CheckpointPreview(
            preview_id, checkpoint_id, checkpoint.tree, current.oid, changes,
            current.inventory.protected, current.inventory.unrepresented, conflict_paths, created, removed,
        ), current

    def preview(self, checkpoint_id: str) -> CheckpointPreview:
        self._verify_repository()
        with self._read_workspace() as root:
            return self._plan(root, checkpoint_id)[0]

    @contextmanager
    def _staging(self, root: int, operation_id: str, *, create: bool = False) -> Iterator[int]:
        digest = _digest(operation_id.encode())
        with open_workspace_directory(root, _REWIND_DIR, create=create) as parent:
            if create:
                os.mkdir(digest, 0o700, dir_fd=parent)
                os.fsync(parent)
            with open_workspace_directory(parent, Path(digest)) as staging:
                if not _private_directory(os.fstat(staging)):
                    raise CheckpointError("unsafe rewind evidence directory")
                yield staging

    def _record_path(self, operation: str, path: str, suffix: str) -> Path:
        return self.workspace / _REWIND_DIR / _digest(operation.encode()) / (_digest(os.fsencode(path)) + suffix)

    def _assert_parent(self, root: int, path: Path, descriptor: int) -> None:
        self._assert_workspace(root)
        with open_workspace_directory(root, path.parent) as fresh:
            if file_stat_version(os.fstat(fresh))[:2] != file_stat_version(os.fstat(descriptor))[:2]:
                raise CheckpointConflictError(f"rewind parent moved: {path.as_posix()!r}")

    def _write_candidate(self, staging: int, name: str, after: WorkspaceFileVersion) -> None:
        if after.mode == "120000":
            target = self._run("cat-file", "blob", after.blob_id).stdout
            os.symlink(os.fsdecode(target), name, dir_fd=staging)
            return
        fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=staging)
        with os.fdopen(fd, "wb") as stream:
            # Stream directly from Git to avoid an in-memory copy of binary files.
            self._run("cat-file", "blob", after.blob_id, output=stream.fileno())
            os.fchmod(stream.fileno(), after.permissions)
            os.fsync(stream.fileno())

    def _evidence_matches(
        self, parent: int, name: str, expected: WorkspaceFileVersion, version: _Version,
    ) -> bool:
        if expected.permissions != stat.S_IMODE(version[2]):
            return False
        if stat.S_ISLNK(version[2]) and expected.mode == "120000":
            target = os.fsencode(os.readlink(name, dir_fd=parent))
            blob = self._run("hash-object", "--stdin", data=target).stdout.strip()
        elif stat.S_ISREG(version[2]) and expected.mode != "120000":
            fd = os.open(name, _FILE, dir_fd=parent)
            try:
                if file_stat_version(os.fstat(fd)) != version:
                    return False
                blob = self._run(
                    "hash-object", "--no-filters", "--stdin-paths", data=f"/dev/fd/{fd}\n".encode(),
                    descriptors=(fd,),
                ).stdout.strip()
            finally:
                os.close(fd)
        else:
            return False
        return blob == expected.blob_id.encode() and _lstat(parent, name) == version

    def _record_install(self, staging: int, label: str, installed: _Version) -> None:
        temporary = label + ".installed-pending"
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=staging)
        with os.fdopen(fd, "wb") as receipt:
            receipt.write(_json(installed))
            receipt.flush()
            os.fsync(receipt.fileno())
        _rename_noreplace(staging, temporary, staging, label + ".installed")
        os.fsync(staging)

    def _return_displaced(
        self, root: int, staging: int, old: str, parent: int, relative: Path, displaced: _Version,
    ) -> None:
        try:
            self._assert_parent(root, relative, parent)
            with suppress(FileExistsError):
                _rename_noreplace(staging, old, parent, relative.name)
                os.fsync(parent)
        finally:
            # A busy destination can leave the moved name in the journal.
            # Drop that name only if the same file still has a link elsewhere.
            with suppress(FileNotFoundError):
                remaining = os.stat(old, dir_fd=staging, follow_symlinks=False)
                if (
                    file_stat_version(remaining)[:2] == displaced[:2]
                    and remaining.st_nlink > 1 and not stat.S_ISDIR(remaining.st_mode)
                ):
                    os.unlink(old, dir_fd=staging)
            os.fsync(staging)

    def _apply_change(self, root: int, staging: int, change: CheckpointChange, capture: _Tree) -> None:
        relative = _relative(change.path)
        label = _digest(os.fsencode(change.path))
        expected = capture.inventory.files.get(change.path)
        with open_workspace_directory(root, relative.parent) as parent:
            self._assert_parent(root, relative, parent)
            found = _lstat(parent, relative.name)
            if expected is not None:
                if found != expected:
                    raise CheckpointConflictError(f"rewind preimage changed: {change.path!r}")
                if os.stat(relative.name, dir_fd=parent, follow_symlinks=False).st_nlink != 1:
                    raise CheckpointConflictError(f"rewind cannot move a hardlinked preimage: {change.path!r}")
                old = label + ".before"
                os.rename(relative.name, old, src_dir_fd=parent, dst_dir_fd=staging)
                os.fsync(staging)
                os.fsync(parent)
                moved = os.stat(old, dir_fd=staging, follow_symlinks=False)
                displaced = file_stat_version(moved)
                shared = moved.st_nlink != 1
                # Rename changes ctime. The captured inode, mode, size and mtime
                # must still match. Recheck links on the moved inode because an
                # external process can link it between the last stat and rename.
                if (
                    shared or displaced[:-1] != expected[:-1] or change.before is None
                    or not self._evidence_matches(staging, old, change.before, displaced)
                ):
                    try:
                        _copy_conflict(staging, label, displaced)
                    finally:
                        self._return_displaced(root, staging, old, parent, relative, displaced)
                    raise CheckpointConflictError(f"external content retained during rewind: {change.path!r}")
            elif found is not None:
                raise CheckpointConflictError(f"rewind destination appeared: {change.path!r}")
            if change.after is not None:
                self._assert_parent(root, relative, parent)
                after = label + ".after"
                candidate = _lstat(staging, after)
                if candidate is None:
                    raise CheckpointError(f"staged rewind candidate is missing: {change.path!r}")
                _rename_noreplace(staging, after, parent, relative.name)
                os.fsync(parent)
                os.fsync(staging)
                installed = _lstat(parent, relative.name)
                if installed is None or installed[:-1] != candidate[:-1]:
                    raise CheckpointConflictError(f"rewind installation changed: {change.path!r}")
                self._record_install(staging, label, installed)

    def _rewrite_directories(self, root: int, preview: CheckpointPreview, capture: _Tree) -> None:
        for path in reversed(preview.directories_removed):
            relative = _relative(path)
            with open_workspace_directory(root, relative.parent) as parent:
                self._assert_parent(root, relative, parent)
                found = _lstat(parent, relative.name)
                if found is None or found[:2] != capture.inventory.directories[path][:2]:
                    raise CheckpointConflictError(f"rewind directory changed: {path!r}")
                os.rmdir(relative.name, dir_fd=parent)  # Refuses unobserved contents.
                os.fsync(parent)
        for path in preview.directories_created:
            relative = _relative(path)
            with open_workspace_directory(root, relative.parent) as parent:
                self._assert_parent(root, relative, parent)
                os.mkdir(relative.name, 0o700, dir_fd=parent)
                os.fsync(parent)

    def restore(
        self, workspace_fd: int, checkpoint_id: str, expected_preview_id: str, *,
        operation_id: str, record_intent: Callable[[RewindIntent], None],
        authorize: Callable[[tuple[Path, ...]], None] | None = None,
    ) -> RewindResult:
        self._verify_repository()
        if not operation_id:
            raise ValueError("rewind requires an operation ID")
        preview, capture = self._plan(workspace_fd, checkpoint_id)
        if preview.preview_id != expected_preview_id:
            raise CheckpointConflictError("rewind preview changed before execution")
        if preview.conflicts:
            raise CheckpointConflictError(f"rewind intersects protected or unsupported paths: {preview.conflicts!r}")
        if not preview.changes:
            return RewindResult(None, ())
        write_paths = {change.path for change in preview.changes}
        write_paths.update(preview.directories_created)
        write_paths.update(preview.directories_removed)
        if authorize is not None:
            authorize(tuple(self.workspace / _relative(path) for path in sorted(write_paths)))
        root_device = os.fstat(workspace_fd).st_dev
        affected = {path for change in preview.changes for path in (change.path, *_relative(change.path).parents)}
        for path in affected:
            label = str(path)
            version = capture.inventory.files.get(label) or capture.inventory.directories.get(label)
            if version is not None and version[0] != root_device:
                raise CheckpointConflictError(f"rewind crosses a workspace mount at {label!r}")
        anchor = self._save(capture, "rewind_anchor", operation_id)
        intent = RewindIntent(operation_id, anchor.checkpoint_id, preview)
        with suppress(FileNotFoundError), self._staging(workspace_fd, operation_id):
            raise CheckpointConflictError(f"rewind intent already started: {operation_id!r}")
        record_intent(intent)
        try:
            with self._staging(workspace_fd, operation_id, create=True) as staging:
                if os.fstat(staging).st_dev != root_device:
                    raise CheckpointConflictError("rewind evidence directory crosses a workspace mount")
                for change in preview.changes:
                    if change.after is not None:
                        self._write_candidate(staging, _digest(os.fsencode(change.path)) + ".after", change.after)
                os.fsync(staging)
                fresh, observed = self._plan(workspace_fd, checkpoint_id)
                if (
                    fresh.preview_id != preview.preview_id
                    or observed.inventory.files != capture.inventory.files
                    or observed.inventory.directories != capture.inventory.directories
                ):
                    raise CheckpointConflictError("workspace changed after the rewind intent was recorded")
                for change in preview.changes:
                    if change.after is None:
                        self._apply_change(workspace_fd, staging, change, observed)
                self._rewrite_directories(workspace_fd, preview, observed)
                for change in preview.changes:
                    if change.after is not None:
                        self._apply_change(workspace_fd, staging, change, observed)
        except (CheckpointError, OSError) as exc:
            # Recover from the journal without overwriting a late external edit.
            return RewindResult(intent, self._reconcile(workspace_fd, intent), str(exc))
        return RewindResult(intent, self._reconcile(workspace_fd, intent))

    def _reconcile(self, root: int, intent: RewindIntent) -> tuple[RewindPathResult, ...]:
        anchor, before = self._checkpoint(intent.anchor_checkpoint_id)
        target, after = self._checkpoint(intent.preview.checkpoint_id)
        if (
            anchor.trigger != "rewind_anchor" or anchor.origin_id != intent.operation_id
            or anchor.tree != intent.preview.current_tree or target.tree != intent.preview.target_tree
            or _tree_changes(before, after) != intent.preview.changes
        ):
            raise CheckpointError("rewind intent does not match its Git anchor and target")
        try:
            capture = self._capture(root)
            with ExitStack() as stack:
                staging = None
                with suppress(FileNotFoundError):
                    staging = stack.enter_context(self._staging(root, intent.operation_id))
                return tuple(
                    self._reconcile_path(staging, capture, intent, change) for change in intent.preview.changes
                )
        except (CheckpointError, OSError):
            return tuple(RewindPathResult(change.path, "unknown") for change in intent.preview.changes)

    def _reconcile_path(
        self, staging: int | None, capture: _Tree, intent: RewindIntent, change: CheckpointChange,
    ) -> RewindPathResult:
        path = change.path
        label = _digest(os.fsencode(path))
        live = capture.entries.get(path)
        live_version = capture.inventory.files.get(path)
        saved_before = None if staging is None else _lstat(staging, label + ".before")
        if staging is not None and saved_before is not None:
            old_entry = os.stat(label + ".before", dir_fd=staging, follow_symlinks=False)
            if old_entry.st_nlink != 1:
                return RewindPathResult(path, "conflict")
        retained = None if saved_before is None else str(self._record_path(intent.operation_id, path, ".before"))
        if staging is not None and _lstat(staging, label + ".conflict") is not None:
            return RewindPathResult(path, "conflict", str(self._record_path(intent.operation_id, path, ".conflict")))
        if live not in (change.before, change.after) or any(
            _overlap(path, skipped) for skipped in (*capture.inventory.protected, *capture.inventory.unsupported)
        ):
            return RewindPathResult(path, "conflict", retained)
        if staging is not None and saved_before is not None:
            try:
                matched = change.before is not None and self._evidence_matches(
                    staging, label + ".before", change.before, saved_before,
                )
            except (CheckpointError, OSError):
                return RewindPathResult(path, "unknown", retained)
            if not matched:
                return RewindPathResult(path, "conflict", retained)
        status: _PathStatus
        try:
            receipt = None if staging is None else _read_install(staging, label)
        except (CheckpointError, OSError):
            return RewindPathResult(path, "unknown", retained)
        if receipt is not None and (live != change.after or receipt != live_version):
            status = "conflict"
        elif live == change.after and (change.before is None or saved_before is not None) and (
            change.after is None
            or live_version is not None and receipt == live_version
        ):
            status = "applied"
        elif live == change.before and saved_before is None:
            # A new file can disappear after its staged entry was consumed
            # and before its installation receipt was published.
            uncertain_install = (
                staging is not None and change.before is None and change.after is not None
                and _lstat(staging, label + ".after") is None
            )
            status = "unknown" if uncertain_install else "not_applied"
        else:
            status = "unknown"
        return RewindPathResult(path, status, retained)

    def reconcile(self, intent: RewindIntent) -> tuple[RewindPathResult, ...]:
        self._verify_repository()
        with self._read_workspace() as root:
            return self._reconcile(root, intent)
