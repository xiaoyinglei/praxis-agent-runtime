"""workspace 路径围栏(移植旧 filesystem.py:849-856 的 _checked_path,去掉 WorkspaceRuntime 依赖)。

解析相对/绝对路径后 ``resolve()``,结果必须严格位于 workspace 内(含符号链接解析),
越界一律 ``ToolValidationError``。阶段 2 的地板规则在此之前拦截。

另提供 ``atomic_write_bytes``(同目录暂存 + 原子安装 + 可选 ``mode``,唯一
二进制原子写实现):``atomic_write_text`` 编码后委托给它。
filesystem 的 write 与 patch 的逐文件写入共用 ``atomic_write_text`` 这一份实现
(计划裁决 R-P1,禁止复制第二份);materialize_skill_asset 的二进制资产写共用
``atomic_write_bytes``(R-T9-1)。
"""

from __future__ import annotations

import hashlib
import os
import secrets
import stat
from collections.abc import Callable, Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager, nullcontext, suppress
from dataclasses import dataclass
from io import BufferedReader
from pathlib import Path

from praxis.atomic_fs import file_version, rename_noreplace, write_names
from praxis.protocol.json import JsonValue
from praxis.protocol.tools import ResolvedUse, ToolTarget, ToolValidationError


def checked_path(
    workspace: Path,
    value: str,
    *,
    write: bool = False,
    allow_root: bool = False,
) -> Path:
    """Resolve ``value`` against ``workspace`` and confine it strictly inside.

    ``write=True`` 表示允许目标尚不存在(父目录由调用方创建);围栏本身
    不做存在性检查——read 工具把缺失文件映射为 ``not_found`` 结果而非异常。

    ``allow_root=True`` 只为目录清单(list_files)开口:工作区根本身是合法
    的**被列出对象**(它仍严格在围栏内,只是不再是"必须位于其下"的严格子路径)。
    read/write 一律保持默认,不允许把工作区根当作文件目标。
    """
    base = workspace.resolve()
    candidate = Path(value)
    target = (candidate if candidate.is_absolute() else base / candidate).resolve()
    if not target.is_relative_to(base) or (target == base and not allow_root):
        raise ToolValidationError(
            path="$.path",
            message=f"path is outside the workspace: {value!r}",
        )
    return target


def workspace_target(
    workspace: Path, value: str, *, allow_root: bool = False, allow_external: bool = False,
) -> ToolTarget:
    """Bind execution to the real path while retaining the path supplied for authorization."""
    lexical = Path(os.path.abspath(workspace.resolve() / value))
    if allow_external and Path(value).is_absolute() and not lexical.is_relative_to(workspace):
        target = lexical.resolve()
        if target == target.parent:
            raise ToolValidationError(path="$.path", message="expected a file path")
    else:
        target = checked_path(workspace, value, allow_root=allow_root)
    return ToolTarget("path", str(target), str(lexical) if lexical != target else None)


def read_target(
    workspace: Path, value: str, external_read_dirs: tuple[str, ...], *, allow_root: bool = False,
) -> ToolTarget:
    """Bind an absolute read path beneath a selected directory for policy checking."""
    if external_read_dirs and Path(value).is_absolute():
        lexical = Path(os.path.abspath(value))
        if any(lexical.is_relative_to(root) for root in external_read_dirs):
            resolved = lexical.resolve()
            if not any(resolved.is_relative_to(root) for root in external_read_dirs):
                raise ToolValidationError(path="$.path", message="path resolves outside the selected directories")
            return ToolTarget("path", str(resolved), str(lexical) if lexical != resolved else None)
    return workspace_target(workspace, value, allow_root=allow_root)


def bound_workspace_path(
    workspace: Path, value: str, use: ResolvedUse | None, *, allow_root: bool = False,
) -> Path:
    if use is not None:
        return Path(use.targets[0].value)
    return checked_path(workspace, value, allow_root=allow_root)


@contextmanager
def parent_descriptor(
    path: Path, *, create: bool = False, dir_fd: int | None = None,
) -> Iterator[int]:
    """Open checked ancestors without following links, optionally beneath a held directory."""
    if path.is_absolute() != (dir_fd is None) or ".." in path.parts:
        raise ValueError("expected a normalized absolute path or a relative path with dir_fd")
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    if dir_fd is None:
        parent = os.open(path.anchor, flags)
        components = path.parts[1:-1]
    else:
        parent = os.dup(dir_fd)
        components = path.parts[:-1]
    try:
        for component in components:
            try:
                following = os.open(component, flags, dir_fd=parent)
            except FileNotFoundError:
                if not create:
                    raise
                with suppress(FileExistsError):
                    os.mkdir(component, dir_fd=parent)
                following = os.open(component, flags, dir_fd=parent)
            os.close(parent)
            parent = following
        yield parent
    finally:
        os.close(parent)


def verify_parent_descriptor(path: Path, parent: int) -> None:
    expected = os.fstat(parent)
    current = os.stat(path.parent, follow_symlinks=False)
    if (current.st_dev, current.st_ino) != (expected.st_dev, expected.st_ino):
        raise PermissionError("file parent changed during the operation")


@contextmanager
def open_regular_file(path: Path) -> Iterator[BufferedReader]:
    """Open a bound read target without following a replacement symlink."""
    with parent_descriptor(path) as parent:
        fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
        with open(fd, "rb") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise FileNotFoundError(path)
            yield stream


def workspace_parent_descriptor(
    workspace: Path, path: Path, workspace_write_fd: int | None, *, create: bool = False,
) -> AbstractContextManager[int]:
    """Open a write target's parent beneath the workspace inode owning the lease."""
    if workspace_write_fd is None:
        return parent_descriptor(path, create=create)
    if not os.path.samestat(os.fstat(workspace_write_fd), workspace.stat(follow_symlinks=False)):
        raise PermissionError("workspace root changed after acquiring write ownership")
    return parent_descriptor(path.relative_to(workspace), create=create, dir_fd=workspace_write_fd)


type FileImage = tuple[str, int]


class FileMutationConflictError(OSError):
    """A native write cannot prove its expected file version."""


@dataclass(frozen=True, slots=True)
class FileSnapshot:
    info: os.stat_result
    image: FileImage
    data: bytes | None


def read_file_snapshot(parent: int, name: str, *, content_limit: int | None = None) -> FileSnapshot | None:
    """Capture the raw file digest and, if requested, bounded bytes from the same descriptor."""
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
    except FileNotFoundError:
        return None
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise FileMutationConflictError("write target is not a regular file")
        if content_limit is None:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
            data = None
        else:
            if info.st_size > content_limit:
                raise FileMutationConflictError(f"write target exceeds the {content_limit}-byte read limit")
            data = stream.read(content_limit + 1)
            if len(data) > content_limit:
                raise FileMutationConflictError(f"write target exceeds the {content_limit}-byte read limit")
            digest = hashlib.sha256(data).hexdigest()
        version = file_version(info)
        if (
            file_version(os.fstat(stream.fileno())) != version
            or file_version(os.stat(name, dir_fd=parent, follow_symlinks=False)) != version
        ):
            raise FileMutationConflictError("write target changed while reading its preimage")
    return FileSnapshot(info, (digest, stat.S_IMODE(info.st_mode)), data)


def check_preimage(
    path: Path, before: FileSnapshot | None, trusted: Mapping[str, FileImage] | None,
) -> None:
    if trusted is None:
        return
    expected = trusted.get(str(path))
    if before is not None and expected is None:
        raise FileMutationConflictError(f"preimage required for {path.name}; read the file or preview it first")
    if expected != (None if before is None else before.image):
        raise FileMutationConflictError(f"preimage changed for {path.name}; read or preview it again")


def file_change(path: str, before: FileImage | None, after: FileImage | None) -> dict[str, JsonValue]:
    return {
        "path": path,
        "before": None if before is None else {"sha256": before[0], "mode": before[1]},
        "after": None if after is None else {"sha256": after[0], "mode": after[1]},
    }


def verify_file_snapshot(path: Path, parent: int, before: FileSnapshot) -> None:
    verify_parent_descriptor(path, parent)
    current = os.stat(path.name, dir_fd=parent, follow_symlinks=False)
    if file_version(current) != file_version(before.info):
        raise FileMutationConflictError(f"file changed after reading its preimage: {path.name}")


@contextmanager
def _displace_file(path: Path, parent: int, before: FileSnapshot, backup: str | None = None) -> Iterator[None]:
    """Move a checked old file aside and retain it on an unresolved conflict."""
    verify_file_snapshot(path, parent, before)
    backup = backup or ".praxis-write-old-" + secrets.token_hex(12)
    rename_noreplace(parent, path.name, parent, backup)
    try:
        displaced = read_file_snapshot(parent, backup)
        if (
            displaced is None
            or file_version(displaced.info)[:-1] != file_version(before.info)[:-1]
            or displaced.image != before.image
        ):
            raise FileMutationConflictError(f"file changed during its installation: {path.name}")
        yield
        current = os.stat(backup, dir_fd=parent, follow_symlinks=False)
        if file_version(current) != file_version(displaced.info):
            raise FileMutationConflictError(f"displaced file changed during the operation: {path.name}")
        os.unlink(backup, dir_fd=parent)
    except BaseException as exc:
        try:
            rename_noreplace(parent, backup, parent, path.name)
        except OSError as restore_error:
            raise FileMutationConflictError(
                f"{exc}; displaced content retained at {path.with_name(backup)}"
            ) from restore_error
        raise


def delete_file(path: Path, parent: int, before: FileSnapshot) -> None:
    with _displace_file(path, parent, before):
        pass


def atomic_write_bytes(
    path: Path, data: bytes, *, mode: int | None = None, dir_fd: int | None = None,
    create_parents: bool = False, before: FileSnapshot | None = None, check_before: bool = False,
    operation: str | None = None, record_staged: Callable[[tuple[int, ...]], None] | None = None,
) -> FileImage:
    """Install a complete file within a single held parent directory."""
    parent = parent_descriptor(path, create=create_parents) if dir_fd is None else nullcontext(dir_fd)
    with parent as directory:
        temporary, backup = write_names(operation or secrets.token_hex(16))
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=directory)
        try:
            with os.fdopen(fd, "wb") as stream:
                if mode is not None:
                    os.fchmod(stream.fileno(), mode)
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
                info = os.fstat(stream.fileno())
                installed_mode = stat.S_IMODE(info.st_mode)
                if record_staged is not None:
                    record_staged(file_version(info))
            verify_parent_descriptor(path, directory)
            if not check_before:
                os.replace(temporary, path.name, src_dir_fd=directory, dst_dir_fd=directory)
            else:
                displaced = nullcontext() if before is None else _displace_file(path, directory, before, backup)
                with displaced:
                    verify_parent_descriptor(path, directory)
                    rename_noreplace(directory, temporary, directory, path.name)
        finally:
            with suppress(FileNotFoundError):
                os.unlink(temporary, dir_fd=directory)
    return hashlib.sha256(data).hexdigest(), installed_mode


def atomic_write_text(
    path: Path, content: str, *, dir_fd: int, before: FileSnapshot | None,
    operation: str | None = None, record_staged: Callable[[tuple[int, ...]], None] | None = None,
) -> FileImage:
    """Atomically install complete UTF-8 bytes against an observed file or absent target."""
    mode = before.image[1] if before is not None else None
    if mode is not None and mode & ~0o777:
        raise FileMutationConflictError("cannot preserve special permission bits on replacement")
    return atomic_write_bytes(
        path, content.encode("utf-8"), mode=mode, dir_fd=dir_fd, before=before, check_before=True,
        operation=operation, record_staged=record_staged,
    )
