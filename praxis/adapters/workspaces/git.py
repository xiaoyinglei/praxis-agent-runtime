"""Praxis 子工作区适配器:git worktree 快照实现(阶段4 T7;设计 §5.13)。

``GitWorktreeProvisioner`` 是 protocol.workspaces.ChildWorkspaceProvisioner 的
唯一生产实现(composition 绑定)。控制器裁决:

- 落点 ``host_worktrees_dir()/<sha256(resolve(parent))[:16]>/<child>``
  (R-T8-1 重裁 T7 落点)——库外、父工作区外、宿主私有(根 0o700)、
  **非地板私有集**:子 Session 可经生产工具写自身工作区;父工具/沙箱
  不可达(host_private_paths 逐字不变,S-3);
- ``git -C parent worktree add --detach <path> HEAD``——detach 快照,父工作区
  未提交字节不入快照;integrate 走 diff/patch,不引入 branch merge;
- diff bundle 对比分配时的提交和工作区原始字节,包含 untracked
  清单,自有格式(格式常量唯一在本模块);``.praxis``/``.git`` 在 diff 与
  apply 路径集都排除(子 always 策略文件绝不渗回父);
- apply 逐文件 preimage sha256 复检:任一不一致 → conflicts 且整组不写;
  安装期间出现并发修改时如实记录已应用与保留的文件;
- R-T7-3(T8 收口):untracked 写入前对目标路径**祖先链**做 symlink
  confinement——悬空 symlink 祖先计 conflict;解析后越出 parent_root 的
  symlink 祖先计 conflict(否则 ENOENT→None 假匹配会半写/写出父仓);
- T8 inspect:路径集 + 基线/子两侧 sha256 表 + ≤200_000 字节 diff 预览
  (截断旗标 parity 旧 diff_limit);diff/inspect 支持 paths 子集;
- 非 git 工作区 prepare 抛 ``ChildWorkspaceRequiresGit``(Q5)。

子进程纪律(B33):固定 argv 数组、不经 shell;env 基底由 composition 注入
``tools.builtins.child_env``(adapters 不 import tools),本模块只追加最小
GIT_* 键。宿主 ``os.environ`` 从不读取。
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import secrets
import shutil
import stat
import struct
import subprocess
import tempfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import asdict, dataclass, replace
from pathlib import Path, PurePosixPath
from typing import Literal

from praxis.adapters.workspaces.checkpoints import (
    contains_rewind_evidence,
    remove_unallocated_shadow,
    unallocated_shadow_inode,
)
from praxis.atomic_fs import rename_noreplace
from praxis.protocol.floor import (
    ensure_host_state_dir,
    floor_reason,
    host_private_paths,
    host_worktrees_dir,
)
from praxis.protocol.sandbox import EnvBuilder
from praxis.protocol.workspaces import (
    DIFF_PREVIEW_LIMIT_BYTES,
    ApplyResult,
    ChildWorkspaceRequiresGit,
    ManagedChildWorkspace,
    WorkspaceAppliedFile,
    WorkspaceInspection,
)

# diff bundle 自有格式:magic + 4-byte header 长度 + JSON header + tracked diff
# + 每个 untracked 文件原始字节(长度/摘要见 header)。格式常量只此一处。
_BUNDLE_MAGIC = b"PRAXIS-WORKSPACE-BUNDLE\x00v1\x00"
_BUNDLE_VERSION = 1
_RAW_BUNDLE_MAGIC = b"PRAXIS-WORKSPACE-BUNDLE\x00v2\x00"
_BUNDLE_MODES = frozenset({"100644", "100755", "120000"})
_SHA256_HEX = re.compile(r"[0-9a-f]{64}")

_GIT_TIMEOUT_SECONDS = 60
_MAX_ERROR_CHARS = 512

_GIT_ENV_OVERRIDES = {
    "PATH": os.defpath,
    "GIT_TERMINAL_PROMPT": "0",
    "GIT_NO_LAZY_FETCH": "1",
    "GIT_ALLOW_PROTOCOL": "",
    "GIT_NO_REPLACE_OBJECTS": "1",
}
_GIT_OPTIONS = (
    "-c", "core.hooksPath=/dev/null",
    "-c", "core.fsmonitor=false",
    "-c", "protocol.allow=never",
    "-c", "gc.auto=0",
    "-c", "maintenance.auto=false",
)

_OWNER_DIR = ".allocations"
type _Inode = tuple[int, int]
type _OwnerPhase = Literal["preparing", "ready", "orphan", "discard"]


@dataclass(frozen=True, slots=True)
class _WorktreeOwner:
    parent: Path
    db: Path
    db_inode: _Inode
    child_thread_id: str
    child_root_turn_id: str
    allocation_id: str
    workspace_inode: _Inode
    git_common: Path
    git_common_inode: _Inode
    phase: _OwnerPhase = "preparing"
    git_admin: Path | None = None
    git_admin_inode: _Inode | None = None
    shadow_inode: _Inode | None = None
    base_commit: str | None = None

    @property
    def base(self) -> Path:
        return host_worktrees_dir() / _sha256(os.fsencode(self.parent))[:16]

    @property
    def workspace(self) -> Path:
        return self.base / self.child_thread_id

    @property
    def marker(self) -> Path:
        return self.base / _OWNER_DIR / (self.child_thread_id + ".json")

    @property
    def retired_workspace(self) -> Path:
        return self.marker.with_suffix(".checkout")

    @property
    def retired_admin(self) -> Path:
        key = _sha256(os.fsencode(self.workspace) + b"\0" + self.allocation_id.encode())
        return self.git_common / ("praxis-retired-" + key)


def _inode(path: Path, *, directory: bool) -> _Inode | None:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    expected_type = stat.S_ISDIR if directory else stat.S_ISREG
    if not expected_type(info.st_mode):
        raise OSError(f"unexpected file type for worktree ownership: {path}")
    return info.st_dev, info.st_ino


def _private_dir(path: Path, *, create: bool = False) -> None:
    if create:
        path.mkdir(mode=0o700, exist_ok=True)
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) != 0o700:
        raise OSError(f"unsafe private worktree directory: {path}")


def _sync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@contextmanager
def _allocation_lease(directory: Path, child_id: str) -> Iterator[int | None]:
    path = directory / (child_id + ".lock")
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError("unsafe worktree allocation lease")
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield None
        else:
            yield fd
    finally:
        # Git commands can hold this open description after the controller dies.
        os.close(fd)


def _read_control(path: Path) -> bytes:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise OSError(f"unsafe worktree control file: {path}")
        data = stream.read(65537)
    if len(data) > 65536:
        raise OSError(f"worktree control file is oversized: {path}")
    return data


def _read_owner(marker: Path) -> _WorktreeOwner:
    try:
        data = json.loads(_read_control(marker))

        def pair(key: str) -> _Inode:
            device, inode = data[key]
            if type(device) is not int or type(inode) is not int or device < 0 or inode <= 0:
                raise ValueError(key)
            return device, inode

        phase = data["phase"]
        if data["version"] != 1 or phase not in ("preparing", "ready", "orphan", "discard"):
            raise ValueError("unknown ownership version")
        owner = _WorktreeOwner(
            Path(data["parent"]), Path(data["db"]), pair("db_inode"), data["child_thread_id"],
            data["child_root_turn_id"], data["allocation_id"], pair("workspace_inode"), Path(data["git_common"]),
            pair("git_common_inode"), phase,
            Path(data["git_admin"]) if data["git_admin"] is not None else None,
            pair("git_admin_inode") if data["git_admin_inode"] is not None else None,
            pair("shadow_inode") if data.get("shadow_inode") is not None else None,
            data.get("base_commit"),
        )
        if (
            _validated_child_id(owner.child_thread_id) != marker.stem or owner.marker != marker
            or owner.base_commit is not None and not re.fullmatch(r"[0-9a-f]{40}(?:[0-9a-f]{24})?", owner.base_commit)
            or not all(
                path.is_absolute() and ".." not in path.parts for path in (owner.db, owner.parent, owner.git_common)
            )
            or not all(isinstance(value, str) and value for value in (owner.allocation_id, owner.child_root_turn_id))
            or (owner.git_admin is None) != (owner.git_admin_inode is None)
            or owner.git_admin is not None and owner.git_admin.parent != owner.git_common / "worktrees"
        ):
            raise ValueError("invalid allocation identity")
        return owner
    except (KeyError, TypeError, ValueError) as exc:
        raise OSError(f"invalid worktree ownership record: {marker}") from exc


def _write_owner(owner: _WorktreeOwner) -> None:
    metadata = json.dumps({"version": 1, **asdict(owner)}, default=os.fspath, sort_keys=True).encode()
    with tempfile.NamedTemporaryFile(dir=owner.marker.parent, prefix=".record-", delete=False) as stream:
        candidate = Path(stream.name)
        try:
            stream.write(metadata)
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(candidate, owner.marker)
            _sync_directory(owner.marker.parent)
        finally:
            candidate.unlink(missing_ok=True)


def _git_pointer(base: Path, raw: bytes) -> Path:
    return Path(os.path.abspath(base / os.fsdecode(raw.removesuffix(b"\n").removesuffix(b"\r"))))


def _retire_directory(source: Path, retired: Path, expected: _Inode) -> None:
    staged = _inode(retired, directory=True)
    if staged is None:
        current = _inode(source, directory=True)
        if current is None:
            return
        if current != expected:
            raise OSError(f"worktree ownership identity changed: {source}")
        os.rename(source, retired)
        staged = _inode(retired, directory=True)
    if staged != expected:
        raise OSError(f"directory changed during retirement; retained at {retired}")


@dataclass(frozen=True, slots=True)
class _UntrackedFile:
    """bundle 中的一个 untracked 文件(数据内联,apply 直接重建)。"""

    path: str
    mode: str  # 100644 / 100755 / 120000(symlink)
    sha256: str
    data: bytes


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _bounded(stderr: bytes) -> str:
    return stderr.decode("utf-8", errors="replace")[:_MAX_ERROR_CHARS].strip()


def _repo_relative(raw: str) -> PurePosixPath:
    """bundle 路径校验:相对、无空/. /.. 成分(apply 绝不越出 parent_root)。"""
    rel = PurePosixPath(raw)
    if rel.is_absolute() or not rel.parts or any(part in ("", ".", "..") for part in rel.parts):
        raise ValueError(f"unsafe workspace bundle path: {raw!r}")
    return rel


def _is_excluded(raw: str) -> bool:
    return bool(floor_reason(Path("/") / raw, write=True, private_paths=()))


def _validated_subset(paths: Sequence[str]) -> tuple[str, ...]:
    """integrate paths 子集校验:相对、无越界成分、不含排除路径。"""
    subset: list[str] = []
    for raw in paths:
        rel = _repo_relative(raw)
        if _is_excluded(raw):
            raise ValueError(f"workspace subset must not contain excluded path: {raw!r}")
        subset.append(rel.as_posix())
    return tuple(subset)


def _in_subset(raw: str, subset: Sequence[str]) -> bool:
    return any(raw == entry or raw.startswith(entry + "/") for entry in subset)


def _ancestor_symlink_escape(parent: Path, rel: PurePosixPath) -> bool:
    """R-T7-3:目标路径祖先链的 symlink confinement(承重)。

    任一祖先是 symlink 时:悬空/环链(resolve 失败)→ True;解析后越出
    parent_root → True。解析后仍在父仓内的 symlink 祖先放行(controller
    裁决口径)。不查目标本身——``_file_digest`` 的 lstat 已把非普通文件
    目标计为冲突。
    """
    current = parent
    for part in rel.parts[:-1]:
        current = current / part
        if not current.is_symlink():
            continue
        try:
            resolved = current.resolve(strict=True)
        except OSError:
            return True  # 悬空 symlink/环链:ENOENT 假匹配的病灶
        if not resolved.is_relative_to(parent):
            return True
    return False


type _InspectionFile = tuple[str, bytes] | tuple[str, bytes, int]
type _Image = tuple[str, str] | tuple[str, str, int]  # Git mode, raw SHA-256, optional permissions
type _FileVersion = tuple[int, int, int, int, int, int, int]


@dataclass(frozen=True, slots=True)
class _BundleEntry:
    path: str
    before: _Image | None
    after: _InspectionFile | None


def _image(blob: _InspectionFile | None) -> _Image | None:
    if blob is None:
        return None
    if len(blob) == 3:
        return blob[0], _sha256(blob[1]), blob[2]
    return blob[0], _sha256(blob[1])


def _file_version(info: os.stat_result) -> _FileVersion:
    return (info.st_dev, info.st_ino, info.st_mode, info.st_nlink, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _inspect_entry(
    parent: int, name: str, *, directory_as_missing: bool = False,
) -> tuple[_FileVersion, _InspectionFile] | None:
    try:
        info = os.stat(name, dir_fd=parent, follow_symlinks=False)
    except FileNotFoundError:
        return None
    if stat.S_ISDIR(info.st_mode) and directory_as_missing:
        return None
    version = _file_version(info)
    if stat.S_ISLNK(info.st_mode):
        blob = "120000", os.fsencode(os.readlink(name, dir_fd=parent))
    elif stat.S_ISREG(info.st_mode):
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
        with os.fdopen(fd, "rb") as stream:
            if _file_version(os.fstat(stream.fileno())) != version:
                raise OSError("workspace file changed while reading")
            blob = ("100755" if info.st_mode & 0o111 else "100644"), stream.read()
            if _file_version(os.fstat(stream.fileno())) != version:
                raise OSError("workspace file changed while reading")
    else:
        raise OSError("workspace bundle path is neither a regular file nor a symbolic link")
    if _file_version(os.stat(name, dir_fd=parent, follow_symlinks=False)) != version:
        raise OSError("workspace file changed while reading")
    return version, blob


def _read_inspection_file(root: int, path: Path, *, exact_mode: bool = False) -> _InspectionFile | None:
    """Read a raw blob under the pinned checkout without following links."""
    with ExitStack() as opened:
        parent = root
        try:
            for part in path.parts[:-1]:
                try:
                    next_parent = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
                except NotADirectoryError:
                    if stat.S_ISREG(os.stat(part, dir_fd=parent, follow_symlinks=False).st_mode):
                        return None
                    raise
                opened.callback(os.close, next_parent)
                parent = next_parent
        except FileNotFoundError:
            return None
        captured = _inspect_entry(parent, path.name, directory_as_missing=True)
        if captured is None:
            return None
        version, blob = captured
        if exact_mode and blob[0] != "120000":
            return blob[0], blob[1], stat.S_IMODE(version[2])
        return blob


def _snapshot_files(
    root: Path, read_allowed: Callable[[Path], bool], *, expected_identity: tuple[int, int] | None = None,
) -> dict[str, _InspectionFile]:
    """Collect bounded raw files below a stopped process checkout."""
    files: dict[str, _InspectionFile] = {}
    total = 0
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    descriptor = os.open(root, flags)
    try:
        opened = os.fstat(descriptor)
        if expected_identity is not None and expected_identity != (opened.st_dev, opened.st_ino):
            raise OSError("command candidate identity changed before bundle capture")
        def raise_walk_error(exc: OSError) -> None:
            raise exc

        for base, directories, entries, parent in os.fwalk(".", dir_fd=descriptor, onerror=raise_walk_error):
            relative = Path(base)
            directories[:] = [
                name for name in directories
                if not _is_excluded((relative / name).as_posix()) and read_allowed(relative / name)
            ]
            # fwalk lists symlinks to directories in directories without visiting them.
            for name in (*entries, *directories):
                path = relative / name
                raw = path.as_posix()
                if _is_excluded(raw) or not read_allowed(path):
                    continue
                info = os.stat(name, dir_fd=parent, follow_symlinks=False)
                if stat.S_ISDIR(info.st_mode):
                    continue
                if not stat.S_ISREG(info.st_mode) and not stat.S_ISLNK(info.st_mode):
                    raise OSError(f"command bundle cannot represent {raw!r}")
                if info.st_size > 64 * 1024 * 1024 or total + info.st_size > 256 * 1024 * 1024:
                    raise OSError("command bundle exceeds its snapshot size limit")
                observed = _inspect_entry(parent, name)
                if observed is None or observed[0] != _file_version(info):
                    raise OSError(f"command bundle changed during capture: {raw!r}")
                blob = observed[1]
                if blob[0] != "120000":
                    blob = blob[0], blob[1], stat.S_IMODE(info.st_mode)
                if not _inspection_link_allowed(root, path, blob, read_allowed):
                    raise OSError(f"command bundle contains a link outside its allowed paths: {raw!r}")
                total += len(blob[1])
                files[raw] = blob
        if not os.path.samestat(opened, root.stat(follow_symlinks=False)):
            raise OSError("command candidate identity changed during bundle capture")
    finally:
        os.close(descriptor)
    return files


def _inspection_link_allowed(
    workspace: Path, relative: Path, blob: _InspectionFile | None, read_allowed: Callable[[Path], bool] | None,
) -> bool:
    if read_allowed is None or blob is None or blob[0] != "120000":
        return True
    target = workspace / relative.parent / os.fsdecode(blob[1])
    try:
        lexical = Path(os.path.abspath(target))
        resolved = target.resolve()
        candidates = (lexical.relative_to(workspace), resolved.relative_to(workspace))
    except (OSError, ValueError, RuntimeError):
        return False
    return all(path.parts and not _is_excluded(path.as_posix()) and read_allowed(path) for path in candidates)


def _write_inspection_file(root: Path, relative: Path, blob: _InspectionFile | None) -> None:
    """Render a raw entry without traversing links already in the preview tree."""
    if blob is None:
        return
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    parent = os.open(root, flags)
    try:
        for part in relative.parts[:-1]:
            with suppress(FileExistsError):
                os.mkdir(part, mode=0o700, dir_fd=parent)
            following = os.open(part, flags, dir_fd=parent)
            os.close(parent)
            parent = following
        _write_raw_entry(parent, relative.name, blob)
    finally:
        os.close(parent)


def _blob_permissions(blob: _InspectionFile) -> int:
    if len(blob) == 3:
        return blob[2]
    return 0o755 if blob[0] == "100755" else 0o644


def _write_raw_entry(parent: int, name: str, blob: _InspectionFile) -> None:
    mode, data = blob[:2]
    if mode == "120000":
        os.symlink(os.fsdecode(data), name, dir_fd=parent)
        return
    fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=parent)
    with os.fdopen(fd, "wb") as stream:
        stream.write(data)
        stream.flush()
        os.fchmod(stream.fileno(), _blob_permissions(blob))
        os.fsync(stream.fileno())


@contextmanager
def _bundle_parent(root: int, path: Path, *, create: bool = False) -> Iterator[int]:
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    current = os.dup(root)
    try:
        for part in path.parent.parts:
            try:
                following = os.open(part, flags, dir_fd=current)
            except FileNotFoundError:
                if not create:
                    raise
                with suppress(FileExistsError):
                    os.mkdir(part, dir_fd=current)
                following = os.open(part, flags, dir_fd=current)
            os.close(current)
            current = following
        yield current
    finally:
        os.close(current)


def _bundle_target(
    parent: Path, raw: str, private_paths: tuple[str, ...], allowed: Callable[[Path], bool] | None,
    *, exact_target: bool,
) -> Path:
    relative = _repo_relative(raw)
    if _ancestor_symlink_escape(parent, relative):
        raise OSError("workspace path ancestor escapes the parent")
    named = parent / Path(relative)
    actual = named.parent.resolve() / named.name
    if exact_target and actual != named:
        raise OSError("integration target resolves to a different path")
    if not actual.is_relative_to(parent) or any(
        floor_reason(candidate, write=True, private_paths=private_paths)
        or (allowed is not None and not allowed(candidate))
        for candidate in (named, actual)
    ):
        raise OSError("workspace path is not authorized for integration")
    return actual


@dataclass(frozen=True, slots=True)
class _ParentImage:
    target: Path
    directory_inode: tuple[int, int] | None
    version: _FileVersion | None
    blob: _InspectionFile | None


def _parent_image(root: int, base: Path, target: Path) -> _ParentImage:
    try:
        with _bundle_parent(root, target.relative_to(base)) as directory:
            info = os.fstat(directory)
            observed = _inspect_entry(directory, target.name)
    except FileNotFoundError:
        return _ParentImage(target, None, None, None)
    if observed is None:
        return _ParentImage(target, (info.st_dev, info.st_ino), None, None)
    return _ParentImage(target, (info.st_dev, info.st_ino), *observed)


class _BundleInstallError(OSError):
    def __init__(self, *, installed: bool, retained: Path) -> None:
        self.installed = installed
        self.retained = str(retained)
        super().__init__(f"displaced file retained at {retained}")


def _install_bundle_file(root: int, base: Path, image: _ParentImage, after: _InspectionFile | None) -> None:
    target = image.target
    with _bundle_parent(root, target.relative_to(base), create=after is not None) as directory:
        identity = os.fstat(directory)
        if image.directory_inode is not None and (identity.st_dev, identity.st_ino) != image.directory_inode:
            raise OSError("integration parent directory changed")

        def verify_parent() -> None:
            if not os.path.samestat(os.fstat(root), base.stat(follow_symlinks=False)) or not os.path.samestat(
                identity, target.parent.stat(follow_symlinks=False),
            ):
                raise OSError("integration parent directory changed")

        label = ".praxis-integrate-" + secrets.token_hex(12)
        candidate, backup = label + ".after", label + ".before"
        displaced = installed = False
        try:
            if after is not None:
                _write_raw_entry(directory, candidate, after)
            verify_parent()
            if image.version is not None:
                before_info = os.stat(target.name, dir_fd=directory, follow_symlinks=False)
                if _file_version(before_info) != image.version:
                    raise OSError("integration preimage changed before installation")
                rename_noreplace(directory, target.name, directory, backup)
                displaced = True
                old = _inspect_entry(directory, backup)
                # Rename can change ctime; the preserved inode and actual raw
                # bytes must still match the snapshot taken during preflight.
                if old is None or old[0][:-1] != image.version[:-1] or old[1] != image.blob:
                    raise OSError("integration preimage changed during installation")
            if after is not None:
                verify_parent()
                rename_noreplace(directory, candidate, directory, target.name)
                installed = True
            if displaced:
                assert old is not None
                if _file_version(os.stat(backup, dir_fd=directory, follow_symlinks=False)) != old[0]:
                    raise OSError("displaced integration preimage changed")
                os.unlink(backup, dir_fd=directory)
                displaced = False
        except BaseException:
            if displaced:
                try:
                    rename_noreplace(directory, backup, directory, target.name)
                except OSError as exc:
                    raise _BundleInstallError(installed=installed, retained=target.with_name(backup)) from exc
            raise
        finally:
            with suppress(FileNotFoundError):
                os.unlink(candidate, dir_fd=directory)


def _diff_preview(tracked_diff: bytes) -> tuple[str, bool]:
    """≤200_000 字节预览(UTF-8 边界安全;旧 diff_limit 分页口径 parity)。"""
    end = min(len(tracked_diff), DIFF_PREVIEW_LIMIT_BYTES)
    while end < len(tracked_diff) and tracked_diff[end] & 0xC0 == 0x80:
        end += 1
    return tracked_diff[:end].decode("utf-8", errors="backslashreplace"), end < len(tracked_diff)


def _validated_child_id(child_thread_id: str) -> str:
    if (
        not child_thread_id or child_thread_id in {".", "..", _OWNER_DIR}
        or "/" in child_thread_id or "\x00" in child_thread_id
    ):
        raise ValueError(f"invalid child_thread_id for workspace directory: {child_thread_id!r}")
    return child_thread_id


_DIFF_ESCAPES = {
    ord("\\"): 0x5C,
    ord('"'): 0x22,
    ord("t"): 0x09,
    ord("n"): 0x0A,
    ord("r"): 0x0D,
    ord("f"): 0x0C,
    ord("v"): 0x0B,
    ord("b"): 0x08,
    ord("a"): 0x07,
}


def _unquote_diff_path(token: bytes) -> bytes:
    """git C 引号路径解码(``"a/\\303\\251.txt"`` → 原始字节)。"""
    if not (len(token) >= 2 and token.startswith(b'"') and token.endswith(b'"')):
        return token
    body = token[1:-1]
    out = bytearray()
    index = 0
    while index < len(body):
        byte = body[index]
        index += 1
        if byte != 0x5C:
            out.append(byte)
            continue
        if index >= len(body):
            raise ValueError("malformed quoted path in workspace bundle")
        escaped = body[index]
        index += 1
        if escaped in _DIFF_ESCAPES:
            out.append(_DIFF_ESCAPES[escaped])
            continue
        if 0x30 <= escaped <= 0x37:
            digits = bytes((escaped,)) + body[index : index + 2]
            if len(digits) != 3 or any(digit < 0x30 or digit > 0x37 for digit in digits):
                raise ValueError("malformed octal escape in workspace bundle path")
            out.append(int(digits, 8))
            index += 2
            continue
        raise ValueError("unsupported escape in workspace bundle path")
    return bytes(out)


def _decode_repo_path(token: bytes) -> str | None:
    """``---``/``+++`` 或 ``diff --git`` 的单个路径 token → 仓内相对路径。"""
    if token == b"/dev/null":
        return None
    decoded = _unquote_diff_path(token)
    for prefix in (b"a/", b"b/"):
        if decoded.startswith(prefix):
            return os.fsdecode(decoded[len(prefix) :])
    raise ValueError(f"workspace bundle diff path lacks a/ or b/ prefix: {os.fsdecode(decoded)!r}")


def _header_token(raw: bytes) -> bytes:
    """``---``/``+++`` 行路径:带空格时 git 在行尾补 tab 作分隔。"""
    return raw[:-1] if raw.endswith(b"\t") else raw


def _split_git_diff_header(remainder: bytes) -> tuple[bytes, bytes]:
    """``diff --git a/old b/new`` 的双路径拆分(引号名 + 空格名启发式)。

    二进制 patch 没有 ``---``/``+++`` 行,名字只在这个头里;引号名按 C 转义
    扫描,未引号含空格时用「同一路径两前缀」启发式拆分(git 自身同形态)。
    """
    tokens: list[bytes] = []
    index = 0
    length = len(remainder)
    while index < length:
        if remainder[index] == 0x22:
            end = index + 1
            while end < length:
                if remainder[end] == 0x5C:
                    end += 2
                    continue
                if remainder[end] == 0x22:
                    break
                end += 1
            if end >= length:
                raise ValueError("unterminated quoted path in workspace bundle header")
            tokens.append(remainder[index : end + 1])
            index = end + 1
            if index < length and remainder[index] == 0x20:
                index += 1
        else:
            end = remainder.find(b" ", index)
            if end == -1:
                end = length
            tokens.append(remainder[index:end])
            index = end + 1
    if len(tokens) == 2:
        return tokens[0], tokens[1]
    marker = b" b/"
    start = 0
    while True:
        split = remainder.find(marker, start)
        if split == -1:
            break
        first = remainder[:split]
        second = remainder[split + 1 :]
        if first.startswith(b"a/") and second.startswith(b"b/") and first[2:] == second[2:]:
            return first, second
        start = split + 1
    raise ValueError("ambiguous diff --git header in workspace bundle")


def _diff_declared_paths(tracked_diff: bytes) -> tuple[str, ...]:
    """解析 patch 声明的**两端口径**路径(旧路径删除向量承重)。

    numstat 只报 ``+++`` 新路径;``---``/``+++`` 名字不同的段会被 git apply
    同时删除旧路径。这里对 old≠new 的段直接整组拒绝(本模块 diff 固定
    ``--no-renames``,只产 old==new / /dev/null 形态);旧路径也进入排除校验。
    """
    paths: list[str] = []
    in_header = False
    git_header: bytes | None = None
    old_token: bytes | None = None
    for line in tracked_diff.split(b"\n"):
        if line.startswith(b"diff --git "):
            in_header = True
            git_header = line[len(b"diff --git ") :]
            old_token = None
            continue
        if not in_header:
            continue
        if line.startswith(b"GIT binary patch"):
            if git_header is None:
                raise ValueError("workspace bundle binary section lacks diff --git header")
            old_token, new_token = _split_git_diff_header(git_header)
            old_path = _decode_repo_path(old_token)
            new_path = _decode_repo_path(new_token)
            if old_path is not None and new_path is not None and old_path != new_path:
                raise ValueError("workspace bundle must not contain differing patch paths")
            paths.extend(path for path in (old_path, new_path) if path is not None)
            in_header = False
            continue
        if line.startswith(b"@@"):
            in_header = False
            old_token = None
            continue
        if line.startswith(b"--- "):
            old_token = _header_token(line[4:])
            continue
        if line.startswith(b"+++ "):
            new_token = _header_token(line[4:])
            if old_token is not None:
                old_path = _decode_repo_path(old_token)
                new_path = _decode_repo_path(new_token)
                if old_path is not None and new_path is not None and old_path != new_path:
                    raise ValueError("workspace bundle must not contain differing patch paths")
                paths.extend(path for path in (old_path, new_path) if path is not None)
            old_token = None
    return tuple(paths)


def _encode_bundle(
    tracked_diff: bytes,
    tracked_paths: Sequence[str],
    untracked: Sequence[_UntrackedFile],
) -> bytes:
    header = {
        "version": _BUNDLE_VERSION,
        "tracked_diff_size": len(tracked_diff),
        "tracked_paths": list(tracked_paths),
        "files": [
            {
                "path": file.path,
                "mode": file.mode,
                "sha256": file.sha256,
                "size": len(file.data),
            }
            for file in untracked
        ],
    }
    # ensure_ascii:路径可能含 surrogateescape 字节,ASCII 转义保证 header 可编码。
    header_bytes = json.dumps(
        header, ensure_ascii=True, separators=(",", ":"), sort_keys=True
    ).encode("ascii")
    parts = [_BUNDLE_MAGIC, struct.pack(">I", len(header_bytes)), header_bytes, tracked_diff]
    parts.extend(file.data for file in untracked)
    return b"".join(parts)


def _decode_bundle(bundle: bytes) -> tuple[bytes, tuple[str, ...], tuple[_UntrackedFile, ...]]:
    if not bundle.startswith(_BUNDLE_MAGIC):
        raise ValueError("invalid workspace bundle: bad magic")
    offset = len(_BUNDLE_MAGIC)
    if len(bundle) < offset + 4:
        raise ValueError("invalid workspace bundle: truncated header size")
    (header_size,) = struct.unpack(">I", bundle[offset : offset + 4])
    offset += 4
    header_end = offset + header_size
    if len(bundle) < header_end:
        raise ValueError("invalid workspace bundle: truncated header")
    try:
        header = json.loads(bundle[offset:header_end].decode("ascii"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid workspace bundle header: {exc}") from exc
    offset = header_end
    if header.get("version") != _BUNDLE_VERSION:
        raise ValueError(f"unsupported workspace bundle version: {header.get('version')!r}")
    tracked_diff_size = header["tracked_diff_size"]
    tracked_diff = bundle[offset : offset + tracked_diff_size]
    if len(tracked_diff) != tracked_diff_size:
        raise ValueError("invalid workspace bundle: truncated tracked diff")
    offset += tracked_diff_size
    untracked: list[_UntrackedFile] = []
    for meta in header["files"]:
        size = meta["size"]
        data = bundle[offset : offset + size]
        offset += size
        if len(data) != size or _sha256(data) != meta["sha256"]:
            raise ValueError(f"invalid workspace bundle: corrupt payload for {meta['path']!r}")
        untracked.append(
            _UntrackedFile(
                path=meta["path"],
                mode=meta["mode"],
                sha256=meta["sha256"],
                data=data,
            )
        )
    if offset != len(bundle):
        raise ValueError("invalid workspace bundle: trailing bytes")
    return tracked_diff, tuple(header["tracked_paths"]), tuple(untracked)


def _encode_raw_bundle(entries: Sequence[_BundleEntry], preview: bytes) -> bytes:
    header = json.dumps({
        "preview_size": len(preview),
        "preview_sha256": _sha256(preview),
        "files": [
            {
                "path": entry.path,
                "before": entry.before,
                "after": None if entry.after is None else (
                    entry.after[0], len(entry.after[1]), _sha256(entry.after[1]), *entry.after[2:],
                ),
            }
            for entry in entries
        ],
    }, ensure_ascii=True, separators=(",", ":"), sort_keys=True).encode("ascii")
    parts = [_RAW_BUNDLE_MAGIC, struct.pack(">I", len(header)), header, preview]
    parts.extend(entry.after[1] for entry in entries if entry.after is not None)
    return b"".join(parts)


def _decode_raw_bundle(bundle: bytes) -> tuple[_BundleEntry, ...]:
    start = len(_RAW_BUNDLE_MAGIC) + 4
    if len(bundle) < start:
        raise ValueError("invalid workspace bundle: truncated header size")
    (header_size,) = struct.unpack(">I", bundle[start - 4 : start])
    end = start + header_size
    try:
        header = json.loads(bundle[start:end].decode("ascii"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid workspace bundle header") from exc
    if not isinstance(header, dict) or not isinstance(header.get("files"), list):
        raise ValueError("invalid workspace bundle header")
    offset = end

    def payload(size: object, digest: object) -> bytes:
        nonlocal offset
        if type(size) is not int or size < 0 or offset + size > len(bundle):
            raise ValueError("invalid workspace bundle: wrong payload size")
        data = bundle[offset : offset + size]
        offset += size
        if _sha256(data) != digest:
            raise ValueError("invalid workspace bundle: corrupt payload")
        return data

    try:
        payload(header.get("preview_size"), header.get("preview_sha256"))
    except ValueError as exc:
        raise RuntimeError("patch_failed: invalid workspace bundle preview") from exc
    entries: list[_BundleEntry] = []

    def permissions(parts: list[object], index: int) -> tuple[int, ...]:
        if len(parts) == index:
            return ()
        mode = parts[index]
        if type(mode) is not int or not 0 <= mode <= 0o7777 or parts[0] == "120000":
            raise ValueError("invalid workspace bundle permissions")
        return (mode,)

    for file in header["files"]:
        if not isinstance(file, dict) or not isinstance(file.get("path"), str):
            raise ValueError("invalid workspace bundle file")
        before, after = file.get("before"), file.get("after")
        if before is not None and (
            not isinstance(before, list) or len(before) not in (2, 3)
            or not isinstance(before[0], str) or before[0] not in _BUNDLE_MODES
            or not isinstance(before[1], str) or not _SHA256_HEX.fullmatch(before[1])
        ):
            raise ValueError("invalid workspace bundle preimage")
        if after is not None and (
            not isinstance(after, list) or len(after) not in (3, 4)
            or not isinstance(after[0], str) or after[0] not in _BUNDLE_MODES
        ):
            raise ValueError("invalid workspace bundle postimage")
        prior: _Image | None = None
        following: _InspectionFile | None = None
        if before is not None:
            pre_mode = permissions(before, 2)
            prior = (before[0], before[1], pre_mode[0]) if pre_mode else (before[0], before[1])
        if after is not None:
            post_mode = permissions(after, 3)
            data = payload(after[1], after[2])
            following = (after[0], data, post_mode[0]) if post_mode else (after[0], data)
        entries.append(_BundleEntry(file["path"], prior, following))
    if offset != len(bundle):
        raise ValueError("invalid workspace bundle: trailing bytes")
    return tuple(entries)


def _inspect_bundle(entries: Sequence[_BundleEntry], tracked_diff: bytes) -> WorkspaceInspection:
    preimages = {entry.path: None if entry.before is None else entry.before[1] for entry in entries}
    versions = {entry.path: _image(entry.after) for entry in entries}
    postimages = {path: None if version is None else version[1] for path, version in versions.items()}
    links = {
        entry.path: os.fsdecode(entry.after[1])
        for entry in entries if entry.after is not None and entry.after[0] == "120000"
    }
    preview, truncated = _diff_preview(tracked_diff)
    bundle = _encode_raw_bundle(entries, tracked_diff)
    return WorkspaceInspection(
        tuple(preimages), preimages, postimages, preview, truncated, len(tracked_diff), links,
        bundle_id=_sha256(bundle), bundle=bundle,
        entry_ids={
            entry.path: _sha256(json.dumps([entry.before, versions[entry.path]], separators=(",", ":")).encode())
            for entry in entries
        },
    )


class GitWorktreeProvisioner:
    """git worktree 快照的 write 子工作区 provisioner(protocol 结构匹配)。

    ``env_builder`` 由 composition 绑定 ``tools.builtins.child_env`` 唯一实现
    (R-T15-7 注入纪律:adapters 不 import tools)。
    """

    def __init__(self, env_builder: EnvBuilder) -> None:
        self._env_builder = env_builder

    # -- 子进程唯一出口 ------------------------------------------------------

    def _git(
        self,
        cwd: Path,
        workspace: Path,
        args: Sequence[str],
        *,
        stdin: bytes | None = None,
        lease: int | None = None,
        read_only: bool = False,
        index: Path | None = None,
        object_directory: Path | None = None,
    ) -> subprocess.CompletedProcess[bytes]:
        """Run a host Git operation with system-only executable resolution."""
        binary = shutil.which("git", path=os.defpath)
        if binary is None:
            raise RuntimeError("Git is unavailable for workspace operations")
        with tempfile.TemporaryDirectory(prefix="praxis-workspaces-git-") as scratch:
            env = dict(self._env_builder(Path(scratch), workspace))
            env.update(_GIT_ENV_OVERRIDES)
            if index is not None:
                env["GIT_INDEX_FILE"] = str(index)
            if object_directory is not None:
                env["GIT_OBJECT_DIRECTORY"] = str(object_directory)
            options = ("--no-optional-locks", *_GIT_OPTIONS) if read_only else _GIT_OPTIONS
            return subprocess.run(
                [binary, "-C", str(cwd), *options, *args],
                input=stdin,
                capture_output=True,
                check=False,
                env=env,
                timeout=_GIT_TIMEOUT_SECONDS,
                pass_fds=() if lease is None else (lease,),
            )

    def _inspect_git(
        self, cwd: Path, *args: str, stdin: bytes | None = None, diff: bool = False,
    ) -> bytes:
        result = self._git(cwd, cwd, args, stdin=stdin, read_only=True)
        if result.returncode not in ((0, 1) if diff else (0,)):
            raise RuntimeError(f"Git could not inspect the child workspace: {_bounded(result.stderr)}")
        return result.stdout

    # -- tracked patch 载荷对账 ----------------------------------------------

    def _tracked_payload_paths(self, parent: Path, tracked_diff: bytes) -> tuple[str, ...]:
        """解析 tracked diff 载荷的真实路径(``git apply --numstat -z``)。

        header 的 tracked_paths 是自报清单;真正写父仓的是 diff 载荷。apply 前
        必须逐条校验载荷路径(排除 .praxis/.git、不越界)并与 header 对账——
        否则构造 header 合法、载荷改 ``.praxis`` 的 bundle 会绕过排除。
        """
        if not tracked_diff:
            return ()
        numstat = self._git(parent, parent, ("apply", "--numstat", "-z"), stdin=tracked_diff)
        if numstat.returncode != 0:
            raise RuntimeError(
                f"patch_failed: git apply --numstat rejected the bundle: {_bounded(numstat.stderr)}"
            )
        summary = self._git(parent, parent, ("apply", "--summary"), stdin=tracked_diff)
        if summary.returncode != 0:
            raise RuntimeError(
                f"patch_failed: git apply --summary rejected the bundle: {_bounded(summary.stderr)}"
            )
        for line in summary.stdout.decode("utf-8", errors="replace").splitlines():
            # 本模块生成 diff 时固定 --no-renames;rename/copy 载荷的旧路径
            # 不在 numstat 清单里,无法对账——整组拒绝(不引入 branch/rename 面)。
            if line.strip().startswith(("rename ", "copy ")):
                raise ValueError("workspace bundle must not contain rename/copy payloads")
        paths: list[str] = []
        for record in numstat.stdout.split(b"\0"):
            if not record:
                continue
            fields = record.split(b"\t", 2)
            if len(fields) != 3:
                raise RuntimeError(f"patch_failed: malformed numstat record: {record!r}")
            paths.append(os.fsdecode(fields[2]))
        return tuple(paths)

    # -- prepare -------------------------------------------------------------

    def prepare(self, parent_root: Path, child_thread_id: str, mode: str) -> Path:
        """在库外宿主目录建 detach 快照;非 git → ``ChildWorkspaceRequiresGit``。"""
        parent = Path(parent_root).resolve()
        child_id = _validated_child_id(child_thread_id)
        self._check_repository_root(parent)
        workspace = self._worktree_base(parent, create=True) / child_id
        if os.path.lexists(workspace):
            raise RuntimeError(f"child workspace already exists: {workspace}")
        common = self._common_dir(parent)
        self._add_worktree(parent, workspace)
        pointer = _read_control(workspace / ".git")
        if not pointer.startswith(b"gitdir: "):
            raise OSError("Git did not register the child worktree")
        admin = _git_pointer(workspace, pointer.removeprefix(b"gitdir: "))
        self._checkout_worktree(workspace, common, admin)
        return workspace

    def _add_worktree(self, parent: Path, workspace: Path, *, lease: int | None = None) -> None:
        added = self._git(
            parent, parent, ("worktree", "add", "--detach", "--no-checkout", str(workspace), "HEAD"),
            lease=lease,
        )
        if added.returncode != 0:
            raise RuntimeError(f"git worktree add failed: {_bounded(added.stderr)}")

    def _checkout_worktree(
        self, workspace: Path, common: Path, admin: Path, *, lease: int | None = None,
    ) -> str:
        """Return the exact revision used to populate this checkout and index."""
        if (
            admin.parent != common / "worktrees"
            or _inode(admin.parent, directory=True) is None or _inode(admin, directory=True) is None
            or _git_pointer(admin, _read_control(admin / "gitdir")) != workspace / ".git"
            or _git_pointer(admin, _read_control(admin / "commondir")) != common
        ):
            raise OSError("worktree Git registration ownership changed")
        head = _read_control(admin / "HEAD").strip()
        if re.fullmatch(rb"[0-9a-f]{40}(?:[0-9a-f]{24})?", head) is None:
            raise OSError("child Git worktree must have a detached HEAD")
        object_format = "sha1" if len(head) == 40 else "sha256"
        # The registered Git directory inherits the source repository's local
        # configuration. A fresh Git directory keeps checkout filters out of the host process.
        with tempfile.TemporaryDirectory(prefix="praxis-worktree-checkout-") as scratch:
            root = Path(scratch)
            metadata = root / "checkout.git"
            initialized = self._git(
                root, root,
                ("init", "--quiet", "--bare", "--template=", f"--object-format={object_format}", str(metadata)),
                lease=lease,
            )
            if initialized.returncode != 0:
                raise RuntimeError(f"git checkout configuration failed: {_bounded(initialized.stderr)}")
            checkout = self._git(
                root, root, (f"--git-dir={metadata}", f"--work-tree={workspace}",
                             "read-tree", "-m", "-u", "--no-sparse-checkout", head.decode("ascii")),
                index=admin / "index", object_directory=common / "objects", lease=lease,
            )
            if checkout.returncode != 0:
                raise RuntimeError(f"git worktree checkout failed: {_bounded(checkout.stderr)}")

        return head.decode("ascii")

    def _check_repository_root(self, parent: Path) -> None:
        probe = self._git(parent, parent, ("rev-parse", "--show-toplevel"))
        if probe.returncode != 0:
            detail = _bounded(probe.stderr)
            message = f"write-mode child workspace requires a git repository: {parent}"
            raise ChildWorkspaceRequiresGit(f"{message}: {detail}" if detail else message)
        repository_root = Path(os.fsdecode(probe.stdout.strip())).resolve()
        if repository_root != parent:
            # 与旧快照纪律 parity:子 worktree 以 HEAD 检出整仓;工作区若是仓库
            # 子目录,快照根会与 Session 工作区不一致——明确拒绝而非静默漂移。
            raise RuntimeError(
                "write-mode child workspace requires the git repository root: "
                f"{parent} (repository root is {repository_root})"
            )

    @staticmethod
    def _worktree_base(parent: Path, *, create: bool = False) -> Path:
        digest = _sha256(os.fsencode(parent))[:16]
        root = host_worktrees_dir()
        if root.resolve().is_relative_to(parent):
            raise OSError("private worktree directory is inside the parent workspace")
        if floor_reason(root, write=True, private_paths=host_private_paths()):
            raise OSError("private worktree directory crosses the safety floor")
        if create:
            ensure_host_state_dir()
        _private_dir(root, create=create)
        base = root / digest
        _private_dir(base, create=create)
        return base

    def _common_dir(self, parent: Path) -> Path:
        result = self._git(parent, parent, ("rev-parse", "--path-format=absolute", "--git-common-dir"))
        if result.returncode != 0:
            raise OSError(f"could not verify parent Git repository: {_bounded(result.stderr)}")
        return Path(os.fsdecode(result.stdout.removesuffix(b"\n"))).resolve()

    def _registration(self, owner: _WorktreeOwner, checkout: Path) -> tuple[Path, _Inode] | None:
        """Require Git's checkout pointer and registration to agree with the owned inode."""
        if self._common_dir(owner.parent) != owner.git_common:
            raise OSError("worktree parent Git identity changed")
        if _inode(owner.git_common, directory=True) != owner.git_common_inode:
            raise OSError("worktree parent Git inode changed")
        registrations = owner.git_common / "worktrees"
        pointer = checkout / ".git"
        try:
            raw = _read_control(pointer)
        except FileNotFoundError:
            # Git may have written its backlink before publishing checkout/.git.
            admin = owner.git_admin or registrations / owner.child_thread_id
        else:
            if not raw.startswith(b"gitdir: "):
                raise OSError("invalid worktree ownership pointer")
            admin = _git_pointer(checkout, raw.removeprefix(b"gitdir: "))
            if owner.git_admin is not None and admin != owner.git_admin:
                raise OSError("worktree Git registration identity changed")
        if admin.parent != registrations:
            raise OSError("worktree points outside the parent Git registrations")
        inode = _inode(admin, directory=True)
        if inode is None:
            if os.path.lexists(pointer) or owner.git_admin is not None:
                raise OSError("owned worktree has no matching Git registration")
            return None
        if (
            _inode(registrations, directory=True) is None
            or owner.git_admin_inode is not None and inode != owner.git_admin_inode
            or _git_pointer(admin, _read_control(admin / "gitdir")) != owner.workspace / ".git"
            or _git_pointer(admin, _read_control(admin / "commondir")) != owner.git_common
        ):
            raise OSError("worktree Git registration ownership changed")
        return admin, inode

    @contextmanager
    def prepare_for_allocation(
        self, parent_root: Path, child_thread_id: str, *, parent_db: Path,
        child_root_turn_id: str, allocation_id: str,
    ) -> Iterator[Path]:
        parent = parent_root.resolve()
        child_id = _validated_child_id(child_thread_id)
        self._check_repository_root(parent)
        database = parent_db.resolve()
        common = self._common_dir(parent)
        db_inode, common_inode = _inode(database, directory=False), _inode(common, directory=True)
        if db_inode is None or common_inode is None or not allocation_id or not child_root_turn_id:
            raise OSError("could not prove child allocation ownership")
        base = self._worktree_base(parent, create=True)
        owned = base / _OWNER_DIR
        _private_dir(owned, create=True)
        with _allocation_lease(owned, child_id) as lease:
            if lease is None:
                raise OSError("child worktree allocation is busy")
            workspace = base / child_id
            marker = owned / (child_id + ".json")
            if any(os.path.lexists(path) for path in (workspace, marker, common / "worktrees" / child_id)):
                raise RuntimeError(f"child workspace or Git registration already exists: {workspace}")
            # Persist the precreated inode before Git can register the checkout.
            # Until it moves to the public checkout path, it is an empty private reservation.
            with tempfile.TemporaryDirectory(dir=owned, prefix=".reservation-") as reservation:
                stage = Path(reservation)
                workspace_inode = _inode(stage, directory=True)
                if workspace_inode is None:
                    raise OSError("child worktree reservation disappeared")
                owner = _WorktreeOwner(
                    parent, database, db_inode, child_id, child_root_turn_id, allocation_id, workspace_inode,
                    common, common_inode,
                )
                _write_owner(owner)
                if os.path.lexists(workspace):
                    raise OSError(f"child workspace appeared during allocation: {workspace}")
                os.rename(stage, workspace)
                _sync_directory(base)
            self._add_worktree(parent, workspace, lease=lease)
            registration = self._registration(owner, workspace)
            if registration is None:
                raise OSError("Git did not register the child worktree")
            owner = replace(owner, git_admin=registration[0], git_admin_inode=registration[1])
            _write_owner(owner)
            base_commit = self._checkout_worktree(workspace, common, registration[0], lease=lease)
            _write_owner(replace(owner, phase="ready", base_commit=base_commit))
            yield workspace

    @staticmethod
    def _candidate(owner: _WorktreeOwner) -> ManagedChildWorkspace:
        workspace = owner.workspace
        retiring = owner.phase in ("orphan", "discard")
        lock_path = owner.retired_workspace if retiring and os.path.lexists(owner.retired_workspace) else workspace
        identity = _inode(lock_path, directory=True)
        if identity is not None and identity != owner.workspace_inode:
            raise OSError(f"child workspace ownership identity changed: {lock_path}")
        return ManagedChildWorkspace(
            workspace, owner.child_thread_id, owner.child_root_turn_id, owner.allocation_id,
            owner.phase == "discard", owner.workspace_inode, lock_path if identity is not None else None,
        )

    def cleanup_candidates(self, parent_root: Path, parent_db: Path) -> tuple[ManagedChildWorkspace, ...]:
        parent, database = parent_root.resolve(), parent_db.resolve()
        try:
            directory = self._worktree_base(parent) / _OWNER_DIR
            _private_dir(directory)
        except FileNotFoundError:
            return ()
        identity = _inode(database, directory=False)
        candidates = []
        for marker in sorted(directory.glob("*.json")):
            with suppress(OSError):
                owner = _read_owner(marker)
                if (owner.parent, owner.db, owner.db_inode) != (parent, database, identity):
                    continue
                with _allocation_lease(directory, owner.child_thread_id) as lease:
                    if lease is not None:
                        current = _read_owner(marker)
                        if current == owner:
                            candidates.append(self._candidate(current))
        return tuple(candidates)

    def _remove_owned(self, owner: _WorktreeOwner, workspace_fd: int | None, *, discard: bool) -> None:
        candidate = self._candidate(owner)
        if candidate.lock_path is not None:
            if workspace_fd is None:
                raise OSError("child workspace cleanup requires the owned directory lock")
            info = os.fstat(workspace_fd)
            if (info.st_dev, info.st_ino) != owner.workspace_inode:
                raise OSError("child workspace lock does not match its ownership identity")
            if contains_rewind_evidence(candidate.lock_path):
                raise OSError("child workspace retains rewind evidence and cannot be collected")
        elif workspace_fd is not None:
            raise OSError("child workspace moved before cleanup")
        if _inode(owner.db, directory=False) != owner.db_inode:
            raise OSError("parent allocation database identity changed")
        if _inode(owner.git_common, directory=True) != owner.git_common_inode:
            raise OSError("parent Git identity changed before worktree cleanup")

        if owner.phase not in ("orphan", "discard"):
            binding = self._registration(owner, candidate.lock_path or owner.workspace)
            if binding is not None:
                owner = replace(owner, git_admin=binding[0], git_admin_inode=binding[1])
            if not discard:
                owner = replace(owner, shadow_inode=unallocated_shadow_inode(owner.workspace, owner.workspace_inode))
        owner = replace(owner, phase="discard" if discard else "orphan")
        _write_owner(owner)

        if owner.shadow_inode is not None:
            remove_unallocated_shadow(
                owner.workspace, owner.workspace_inode, expected_shadow_inode=owner.shadow_inode,
            )

        # Retire by inode before deleting. A newly reused original pathname is
        # never passed to Git or to recursive deletion on a cleanup retry.
        _retire_directory(owner.workspace, owner.retired_workspace, owner.workspace_inode)
        if owner.git_admin is not None and owner.git_admin_inode is not None:
            _retire_directory(owner.git_admin, owner.retired_admin, owner.git_admin_inode)
            _sync_directory(owner.git_common)
        _sync_directory(owner.base)
        _sync_directory(owner.marker.parent)
        for retired in (owner.retired_workspace, owner.retired_admin):
            if os.path.lexists(retired):
                shutil.rmtree(retired)
        owner.marker.unlink()
        owner.marker.with_suffix(".lock").unlink(missing_ok=True)
        _sync_directory(owner.marker.parent)

    def cleanup(
        self, candidate: ManagedChildWorkspace, *, workspace_fd: int | None,
        has_allocation: Callable[[ManagedChildWorkspace], bool],
    ) -> bool:
        base = candidate.workspace.parent
        child_id = _validated_child_id(candidate.child_thread_id)
        directory = base / _OWNER_DIR
        _private_dir(directory)
        with _allocation_lease(directory, child_id) as lease:
            if lease is None:
                return False
            try:
                owner = _read_owner(directory / (child_id + ".json"))
            except FileNotFoundError:
                return False
            current = self._candidate(owner)
            if (
                current.workspace != candidate.workspace or current.allocation_id != candidate.allocation_id
                or current.child_root_turn_id != candidate.child_root_turn_id
            ):
                raise OSError("child worktree allocation identity changed")
            if not current.discard_requested and has_allocation(current):
                return False
            self._remove_owned(owner, workspace_fd, discard=current.discard_requested)
            return True

    def discard_managed(
        self, parent_root: Path, workspace: Path, *, parent_db: Path,
        allocation_id: str, workspace_fd: int | None,
    ) -> None:
        parent, database = parent_root.resolve(), parent_db.resolve()
        child_id = _validated_child_id(workspace.name)
        try:
            base = self._worktree_base(parent)
            if workspace != base / child_id:
                raise OSError("child worktree lacks local ownership evidence")
            directory = base / _OWNER_DIR
            _private_dir(directory)
            with _allocation_lease(directory, child_id) as lease:
                if lease is None:
                    raise OSError("child worktree allocation is busy")
                owner = _read_owner(directory / (child_id + ".json"))
                if (owner.parent, owner.db, owner.allocation_id) != (parent, database, allocation_id):
                    raise OSError("child worktree ownership conflicts with the parent allocation")
                self._remove_owned(owner, workspace_fd, discard=True)
        except FileNotFoundError as exc:
            if os.path.lexists(workspace):
                raise OSError("child worktree lacks local ownership evidence") from exc

    # -- diff ----------------------------------------------------------------

    def diff(self, ws: Path, *, paths: Sequence[str] | None = None) -> bytes:
        """Return the same raw, subset-scoped bundle as workspace inspection."""
        bundle = self.inspect(ws, paths=paths).bundle
        assert bundle is not None
        return bundle

    # -- inspect -------------------------------------------------------------

    def _read_head_blobs(self, workspace: Path, oids: Mapping[str, str]) -> dict[str, bytes]:
        """Read selected raw HEAD blobs with one Git plumbing call."""
        if not oids:
            return {}
        ordered = sorted(oids.items())
        stdin = "".join(f"{oid}\n" for _, oid in ordered).encode("ascii")
        out = self._inspect_git(workspace, "cat-file", "--batch", stdin=stdin)
        blobs = {}
        offset = 0
        for path, oid in ordered:
            newline = out.find(b"\n", offset)
            if newline == -1:
                raise RuntimeError("truncated git cat-file batch output")
            header = out[offset:newline].decode("ascii").split()
            offset = newline + 1
            if len(header) != 3 or header[0] != oid or header[1] != "blob":
                raise RuntimeError(f"unexpected git cat-file header for {path!r}: {header!r}")
            size = int(header[2])
            data = out[offset : offset + size]
            if len(data) != size:
                raise RuntimeError(f"truncated git cat-file blob payload for {path!r}")
            offset += size + 1  # blob 后的分隔 LF
            blobs[path] = data
        return blobs

    def _head_symlink_paths(self, parent: Path, paths: Sequence[str]) -> frozenset[str]:
        """HEAD mode 120000 的 touched 路径集(R-T8-2 父侧口径判据)。

        以父仓 HEAD 为模式事实源:preimages 期望值来自子快照基线,父 HEAD
        未漂移时两者同源;父 HEAD 漂移致模式/内容变化时 preimage 复检本就
        conflict(fail-closed),``git apply --check`` 仍是类型错配的最终兜底。
        """
        if not paths:
            return frozenset()
        listing = self._git(parent, parent, ("ls-tree", "-r", "-z", "HEAD"))
        if listing.returncode != 0:
            raise RuntimeError(f"git ls-tree failed: {_bounded(listing.stderr)}")
        wanted = set(paths)
        symlinks: set[str] = set()
        for record in listing.stdout.split(b"\0"):
            if not record:
                continue
            meta, _, raw_path = record.partition(b"\t")
            fields = meta.split(b" ")
            if len(fields) != 3:
                raise RuntimeError(f"malformed git ls-tree record: {record!r}")
            if fields[0] == b"120000":
                path = os.fsdecode(raw_path)
                if path in wanted:
                    symlinks.add(path)
        return frozenset(symlinks)

    def inspect(
        self, ws: Path, *, paths: Sequence[str] | None = None,
        read_allowed: Callable[[Path], bool] | None = None, allocation_id: str | None = None,
        compare_parent: Path | None = None,
    ) -> WorkspaceInspection:
        """Read raw entries without giving Git access to live bytes or index refresh."""
        workspace = Path(ws)
        subset = _validated_subset(paths) if paths is not None else None
        marker = workspace.parent / _OWNER_DIR / (workspace.name + ".json")
        base_commit = None
        if allocation_id is not None or compare_parent is not None or os.path.lexists(marker):
            owner = _read_owner(marker)
            if (
                owner.phase != "ready" or owner.workspace != workspace
                or allocation_id is not None and owner.allocation_id != allocation_id
                or compare_parent is not None and compare_parent != owner.parent
                or _inode(workspace / ".git", directory=False) is None
                or _inode(workspace, directory=True) != owner.workspace_inode
                or self._registration(owner, workspace) is None
            ):
                raise OSError("child workspace ownership changed before inspection")
            base_commit = owner.base_commit
        head: dict[str, tuple[str, str]] = {}
        for record in self._inspect_git(workspace, "ls-tree", "-r", "-z", base_commit or "HEAD").split(b"\0"):
            if record:
                meta, raw_path = record.split(b"\t", 1)
                mode, kind, oid = meta.decode("ascii").split()
                if kind == "blob":
                    head[os.fsdecode(raw_path)] = (mode, oid)
        index = {
            os.fsdecode(record[2:]): record[:2] != b"? "
            for record in self._inspect_git(
                workspace, "ls-files", "-t", "-z", "--cached", "--others", "--exclude-standard",
            ).split(b"\0") if record
        }
        selected: dict[str, _InspectionFile | None] = {}
        private_paths = host_private_paths()
        root = os.open(workspace, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            for raw in sorted(head.keys() | index.keys()):
                relative = Path(_repo_relative(raw))
                if (
                    _is_excluded(raw)
                    or floor_reason(workspace / relative, write=False, private_paths=private_paths)
                    or subset is not None and not _in_subset(raw, subset)
                    or read_allowed is not None and not read_allowed(relative)
                ):
                    continue
                try:
                    blob = _read_inspection_file(root, relative)
                except OSError:
                    continue
                if not _inspection_link_allowed(workspace, relative, blob, read_allowed):
                    continue
                base = head.get(raw)
                if blob is not None and base is not None and blob[0] == base[0]:
                    data = blob[1]
                    algorithm = "sha1" if len(base[1]) == 40 else "sha256"
                    checksum = hashlib.new(algorithm, f"blob {len(data)}\0".encode(), usedforsecurity=False)
                    checksum.update(data)
                    if checksum.hexdigest() == base[1]:
                        continue
                if blob is not None or base is not None:
                    selected[raw] = blob
        finally:
            os.close(root)
        old_blobs = self._read_head_blobs(workspace, {raw: head[raw][1] for raw in selected if raw in head})
        pairs = [
            (raw, (head[raw][0], old_blobs[raw]) if raw in head else None, current)
            for raw, current in selected.items()
        ]
        visible = [
            (raw, prior, current) for raw, prior, current in pairs
            if _inspection_link_allowed(workspace, Path(raw), prior, read_allowed)
        ]
        # New regular files are reviewable before apply. Untracked links
        # remain disclosed separately by target without rendering their bytes.
        preview_paths = {
            raw for raw, _, current in visible if index.get(raw) or current is not None and current[0] != "120000"
        }
        inspection = self._bundle_inspection(visible, preview_paths)
        conflicts = []
        if compare_parent is not None:
            parent_fd = os.open(compare_parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            try:
                for raw, prior, _ in visible:
                    try:
                        actual = _parent_image(parent_fd, compare_parent, compare_parent / raw)
                    except OSError:
                        conflicts.append(raw)
                    else:
                        if actual.blob != prior:
                            conflicts.append(raw)
            finally:
                os.close(parent_fd)
        return replace(inspection, base_commit=base_commit, parent_conflicts=tuple(conflicts))

    def capture_bundle(
        self, before: Path, after: Path, *, read_allowed: Callable[[Path], bool],
        candidate_identity: tuple[int, int] | None = None,
    ) -> WorkspaceInspection:
        """Capture a command candidate with the same preimage format as a child."""
        baseline = _snapshot_files(before, read_allowed)
        candidate = _snapshot_files(after, read_allowed, expected_identity=candidate_identity)
        changed = [
            (raw, baseline.get(raw), candidate.get(raw))
            for raw in sorted(baseline.keys() | candidate.keys()) if baseline.get(raw) != candidate.get(raw)
        ]
        return self._bundle_inspection(changed, set(baseline))

    def select_bundle(
        self, bundle: bytes, before: Path, *, paths: Sequence[str] | None, read_allowed: Callable[[Path], bool],
    ) -> WorkspaceInspection:
        """Recompute a disclosed subset against the original immutable baseline."""
        subset = _validated_subset(paths) if paths is not None else None
        selected: list[tuple[str, _InspectionFile | None, _InspectionFile | None]] = []
        root = os.open(before, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            for entry in _decode_raw_bundle(bundle):
                relative = Path(_repo_relative(entry.path))
                if _is_excluded(entry.path) or subset is not None and not _in_subset(entry.path, subset):
                    continue
                if not read_allowed(relative):
                    raise PermissionError(f"workspace bundle contains a denied path: {entry.path}")
                exact_mode = entry.before is not None and len(entry.before) == 3
                prior = _read_inspection_file(root, relative, exact_mode=exact_mode)
                if _image(prior) != entry.before:
                    raise ValueError(f"workspace bundle baseline changed: {entry.path}")
                selected.append((entry.path, prior, entry.after))
        finally:
            os.close(root)
        return self._bundle_inspection(selected, set())

    def _bundle_inspection(
        self, pairs: Sequence[tuple[str, _InspectionFile | None, _InspectionFile | None]],
        tracked: set[str],
    ) -> WorkspaceInspection:
        entries: list[_BundleEntry] = []
        with tempfile.TemporaryDirectory(prefix="praxis-workspaces-preview-") as stage:
            scratch = Path(stage)
            before, after = scratch / "before", scratch / "after"
            before.mkdir()
            after.mkdir()
            for raw, prior, current in pairs:
                relative = Path(_repo_relative(raw))
                entries.append(_BundleEntry(raw, _image(prior), current))
                if prior is not None or raw in tracked:
                    _write_inspection_file(before, relative, prior)
                    _write_inspection_file(after, relative, current)
            self._inspect_git(scratch, "init", "--bare", "--template=", "-q", "preview.git")
            tracked_diff = self._inspect_git(
                scratch, "--git-dir=preview.git", "diff", "--no-index", "--no-ext-diff", "--no-textconv",
                "--binary", "--no-renames", "--no-color", "--", "before", "after", diff=True,
            )
        return _inspect_bundle(entries, tracked_diff)

    # -- apply ---------------------------------------------------------------

    def _legacy_postimages(
        self, scratch: Path, tracked_diff: bytes, tracked_paths: Sequence[str],
        parent_images: Mapping[str, _ParentImage],
    ) -> dict[str, _InspectionFile | None]:
        """Interpret an old patch against copied, already-checked files."""
        for raw in tracked_paths:
            _write_inspection_file(scratch, Path(raw), parent_images[raw].blob)
        if tracked_diff:
            result = self._git(scratch, scratch, ("apply", "--binary"), stdin=tracked_diff, read_only=True)
            if result.returncode:
                raise RuntimeError(f"patch_failed: git apply refused the private bundle: {_bounded(result.stderr)}")
        root = os.open(scratch, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            return {raw: _read_inspection_file(root, Path(raw)) for raw in tracked_paths}
        finally:
            os.close(root)

    def apply(
        self, parent_root: Path, patch: bytes, *, preimages: Mapping[str, str | None],
        workspace_fd: int | None = None, write_allowed: Callable[[Path], bool] | None = None,
        exact_targets: bool = False,
    ) -> ApplyResult:
        """Validate the entire selection, then install each raw entry against its observed parent inode."""
        parent = Path(parent_root).resolve()
        bundle_id = _sha256(patch)
        private_paths = host_private_paths()
        with ExitStack() as resources:
            legacy = not patch.startswith(_RAW_BUNDLE_MAGIC)
            tracked_diff = b""
            tracked_paths: tuple[str, ...] = ()
            if legacy:
                scratch = Path(resources.enter_context(tempfile.TemporaryDirectory(prefix="praxis-legacy-bundle-")))
                tracked_diff, tracked_paths, untracked = _decode_bundle(patch)
                declared_paths = _diff_declared_paths(tracked_diff)
                payload_paths = self._tracked_payload_paths(scratch, tracked_diff)
                for raw in (*declared_paths, *payload_paths):
                    _repo_relative(raw)
                    if _is_excluded(raw):
                        raise ValueError(f"workspace bundle patch must not touch excluded path: {raw!r}")
                undeclared = sorted((set(declared_paths) | set(payload_paths)) - set(tracked_paths))
                if undeclared:
                    raise ValueError(f"workspace bundle tracked diff does not match header paths: {undeclared!r}")
                entries = (
                    *(_BundleEntry(raw, None, None) for raw in tracked_paths),
                    *(_BundleEntry(file.path, None, (file.mode, file.data)) for file in untracked),
                )
            else:
                entries = _decode_raw_bundle(patch)
            by_path: dict[str, _BundleEntry] = {}
            for entry in entries:
                raw = entry.path
                if _repo_relative(raw).as_posix() != raw or raw in by_path or "\x00" in raw:
                    raise ValueError(f"invalid or duplicate workspace bundle path: {raw!r}")
                if _is_excluded(raw):
                    raise ValueError(f"workspace bundle must not contain excluded path: {raw!r}")
                if raw not in preimages:
                    raise ValueError(f"no authorized preimage for workspace bundle path: {raw!r}")
                if not legacy and preimages[raw] != (None if entry.before is None else entry.before[1]):
                    raise ValueError(f"workspace bundle preimage does not match the approved path: {raw!r}")
                if not legacy and entry.before is None and entry.after is None:
                    raise ValueError(f"workspace bundle entry has neither image: {raw!r}")
                if entry.after is not None and entry.after[0] not in _BUNDLE_MODES:
                    raise ValueError(f"unsupported workspace bundle mode: {entry.after[0]!r}")
                by_path[raw] = entry
            if legacy:
                # An old patch can only touch its explicit checkout files. The
                # scratch Git interpreter never writes to the live parent.
                if any(
                    ancestor.as_posix() in by_path
                    for raw in by_path for ancestor in PurePosixPath(raw).parents
                ):
                    raise ValueError("legacy workspace bundle contains conflicting path families")
                head_links = self._head_symlink_paths(parent, tracked_paths)
            else:
                head_links = frozenset()

            root = (
                os.open(parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
                if workspace_fd is None else os.dup(workspace_fd)
            )
            resources.callback(os.close, root)
            if not os.path.samestat(os.fstat(root), parent.stat(follow_symlinks=False)):
                raise OSError("parent workspace changed after acquiring write ownership")
            images: dict[str, _ParentImage] = {}
            seen: set[Path] = set()
            conflicts: list[str] = []
            for raw in sorted(by_path):
                entry = by_path[raw]
                try:
                    target = _bundle_target(parent, raw, private_paths, write_allowed, exact_target=exact_targets)
                    actual = _parent_image(root, parent, target)
                except (OSError, RuntimeError):
                    conflicts.append(raw)
                    continue
                actual_image = _image(actual.blob)
                if legacy:
                    expected = preimages[raw]
                    compatible = (
                        expected is None if actual_image is None
                        else expected == actual_image[1] and (actual_image[0] == "120000") == (raw in head_links)
                    )
                else:
                    expected_image = entry.before
                    if expected_image is not None and len(expected_image) == 3:
                        compatible = (
                            actual_image == expected_image[:2] and actual.version is not None
                            and stat.S_IMODE(actual.version[2]) == expected_image[2]
                        )
                    else:
                        compatible = actual_image == expected_image
                if not compatible or target in seen:
                    conflicts.append(raw)
                    continue
                images[raw] = actual
                seen.add(target)
            if conflicts:
                return ApplyResult(applied=[], conflicts=conflicts, bundle_id=bundle_id)

            after_images = {raw: entry.after for raw, entry in by_path.items()}
            if legacy and tracked_paths:
                after_images.update(self._legacy_postimages(scratch, tracked_diff, tracked_paths, images))
            applied: list[str] = []
            retained: dict[str, str] = {}
            for raw, image in images.items():
                try:
                    after = after_images[raw]
                    if exact_targets and after is not None and len(after) == 2 and after[0] != "120000":
                        existing = 0o600 if image.version is None else stat.S_IMODE(image.version[2])
                        mode = existing if after[0] == "100755" and existing & 0o111 else (
                            existing | 0o100 if after[0] == "100755" else existing & ~0o111
                        )
                        after = after_images[raw] = after[0], after[1], mode
                    current = _bundle_target(parent, raw, private_paths, write_allowed, exact_target=exact_targets)
                    if current != image.target:
                        raise OSError("integration target changed after preflight")
                    _install_bundle_file(root, parent, image, after)
                except OSError as exc:
                    if isinstance(exc, _BundleInstallError):
                        retained[raw] = exc.retained
                        if exc.installed:
                            applied.append(raw)
                    conflicts.append(raw)
                    break
                applied.append(raw)
            changes: list[WorkspaceAppliedFile] = []
            for raw in applied:
                image, after = images[raw], after_images[raw]
                if any(blob is not None and blob[0] == "120000" for blob in (image.blob, after)):
                    continue
                before_fact = (
                    None if image.blob is None or image.version is None
                    else (_sha256(image.blob[1]), stat.S_IMODE(image.version[2]))
                )
                after_fact = (
                    None if after is None else (_sha256(after[1]), _blob_permissions(after))
                )
                changes.append(WorkspaceAppliedFile(str(image.target), before_fact, after_fact))
            return ApplyResult(
                applied=applied, conflicts=conflicts, bundle_id=bundle_id,
                retained=retained, file_changes=tuple(changes),
            )

    # -- discard -------------------------------------------------------------

    def discard(self, ws: Path) -> None:
        """移除快照 worktree;路径已消失 = 幂等成功。"""
        workspace = Path(ws)
        if not workspace.exists():
            return
        removed = self._git(
            workspace, workspace, ("worktree", "remove", "--force", str(workspace))
        )
        if removed.returncode != 0 and workspace.exists():
            raise RuntimeError(f"git worktree remove failed: {_bounded(removed.stderr)}")
