"""Install the first-party browser companion into the host's private config tree."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import platform
import re
import shutil
import stat
import sys
import sysconfig
import tempfile
import unicodedata
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from http.client import HTTPException, HTTPMessage
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from typing import IO, BinaryIO, cast
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
from zipfile import BadZipFile, ZipFile

from praxis.adapters.config.paths import browser_plugin_dir

_RELEASES = "https://github.com/xiaoyinglei/praxis-agent-runtime/releases/download"
_RELEASE_HOSTS = {"github.com", "release-assets.githubusercontent.com", "objects.githubusercontent.com"}
_RELEASE_VERSION = re.compile(r"[0-9]+(?:\.[0-9]+)+(?:[a-z0-9.+-]*)")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_DOWNLOAD_LIMIT = 128 * 1024**2
_INSTALLED_LIMIT = 512 * 1024**2
_SITE_PACKAGES = "site-packages"
_MANIFEST = "manifest.json"
_PLUGIN_FILES = (
    "playwright/async_api/__init__.py",
    "playwright/driver/node",
    "playwright/driver/package/cli.js",
    "pyee/__init__.py",
    "greenlet/__init__.py",
    f"greenlet/_greenlet{sysconfig.get_config_var('EXT_SUFFIX')}",
    "typing_extensions.py",
    "node_modules/@playwright/mcp/cli.js",
    "node_modules/playwright/package.json",
    "node_modules/playwright-core/package.json",
)


class BrowserPluginError(ValueError):
    """The companion archive or its installed state cannot be used."""


@dataclass(frozen=True, slots=True)
class BrowserPluginStatus:
    installed: bool
    enabled: bool
    version: str | None = None
    dependency_path: Path | None = None


def browser_plugin_store() -> BrowserPluginStore:
    return BrowserPluginStore(browser_plugin_dir())


def browser_platform() -> str:
    arch = platform.machine()
    if arch == "aarch64":
        arch = "arm64"
    return f"{sys.platform}-{arch}"


def browser_python_tag() -> str:
    return f"cp{sys.version_info.major}{sys.version_info.minor}"


def browser_asset_name() -> str:
    return f"praxis-browser-{browser_platform()}-{browser_python_tag()}.zip"


def _read_object(path: Path) -> dict[str, object]:
    data: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("expected a JSON object")
    return cast(dict[str, object], data)


def _check_root(path: Path) -> None:
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise BrowserPluginError("browser plugin state directory must be private to the current user")


def _validate_package(folder: Path, *, expected_version: str | None = None) -> str:
    try:
        manifest = _read_object(folder / _MANIFEST)
    except (OSError, ValueError) as exc:
        raise BrowserPluginError("invalid or missing browser plugin manifest") from exc
    published_version = manifest.get("version")
    if (
        manifest.get("schema") != 1
        or manifest.get("name") != "browser"
        or not isinstance(published_version, str)
        or not _RELEASE_VERSION.fullmatch(published_version)
    ):
        raise BrowserPluginError("invalid browser plugin manifest")
    if expected_version is not None and published_version != expected_version:
        raise BrowserPluginError(f"browser plugin archive does not match Praxis {expected_version}")
    if manifest.get("platform") != browser_platform():
        raise BrowserPluginError(f"browser plugin archive is for a different platform; expected {browser_platform()}")
    if manifest.get("python") != browser_python_tag():
        raise BrowserPluginError(
            f"browser plugin archive is for a different Python ABI; expected {browser_python_tag()}"
        )
    dependencies = folder / _SITE_PACKAGES
    for member in _PLUGIN_FILES:
        if not (dependencies / member).is_file():
            raise BrowserPluginError(f"browser plugin dependency is missing: {member}")
    if not os.access(dependencies / "playwright/driver/node", os.X_OK):
        raise BrowserPluginError("browser plugin Playwright driver is not executable")
    return published_version


def _sync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _unpack(source: BinaryIO, target: Path) -> None:
    try:
        with ZipFile(source) as archive:
            members = archive.infolist()
            if sum(member.file_size for member in members) > _INSTALLED_LIMIT:
                raise BrowserPluginError("browser plugin archive exceeds the uncompressed size limit")
            normalized: dict[str, str] = {}
            for member in members:
                parts = member.orig_filename.split("/")
                mode = member.external_attr >> 16
                if (
                    any(part in ("", ".", "..") for part in parts)
                    or "\\" in member.orig_filename
                    or "\x00" in member.orig_filename
                    or not (parts == [_MANIFEST] or (parts[0] == _SITE_PACKAGES and len(parts) > 1))
                    or stat.S_IFMT(mode) not in (0, stat.S_IFREG)
                ):
                    raise BrowserPluginError(f"invalid browser plugin archive member: {member.filename!r}")
                for length in range(1, len(parts) + 1):
                    name = "/".join(parts[:length])
                    key = unicodedata.normalize("NFC", name).casefold()
                    if normalized.setdefault(key, name) != name:
                        raise BrowserPluginError(f"colliding browser plugin archive member: {member.filename!r}")
                destination = target.joinpath(*parts)
                destination.parent.mkdir(parents=True, exist_ok=True)
                if destination.exists():
                    raise BrowserPluginError(f"duplicate browser plugin archive member: {member.filename!r}")
                with archive.open(member) as incoming, destination.open("xb") as output:
                    shutil.copyfileobj(incoming, output)
                    if mode & stat.S_IXUSR:
                        os.fchmod(output.fileno(), 0o700)
                    output.flush()
                    os.fsync(output.fileno())
    except (BadZipFile, IsADirectoryError, FileExistsError, NotADirectoryError, RuntimeError) as exc:
        raise BrowserPluginError("invalid browser plugin ZIP archive") from exc


class _ReleaseRedirects(HTTPRedirectHandler):
    def redirect_request(
        self, req: Request, fp: IO[bytes], code: int, msg: str, headers: HTTPMessage, newurl: str,
    ) -> Request | None:
        url = urlsplit(newurl)
        if url.scheme != "https" or url.hostname not in _RELEASE_HOSTS or url.port not in (None, 443):
            raise BrowserPluginError("browser plugin release redirected outside GitHub HTTPS")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _retrieve(url: str, output: BinaryIO, limit: int) -> None:
    opener = build_opener(_ReleaseRedirects())
    with opener.open(Request(url, headers={"User-Agent": "Praxis browser plugin"}), timeout=30) as response:
        total = 0
        while chunk := response.read(1024**2):
            total += len(chunk)
            if total > limit:
                raise BrowserPluginError("browser plugin download exceeds the size limit")
            output.write(chunk)


def _release_checksum(data: bytes, name: str) -> str:
    fields = data.split()
    if len(fields) != 2 or fields[1].lstrip(b"*") != name.encode() or not re.fullmatch(rb"[0-9a-f]{64}", fields[0]):
        raise BrowserPluginError("invalid browser plugin release SHA-256 file")
    return fields[0].decode("ascii")


class BrowserPluginStore:
    """One atomic state record points at an immutable browser dependency directory."""

    def __init__(self, root: Path) -> None:
        self._root = root.absolute()
        self._state = self._root / "state.json"
        self._packages = self._root / "packages"

    def _read_state(self) -> tuple[str, bool] | None:
        try:
            _check_root(self._root)
            data = _read_object(self._state)
        except FileNotFoundError:
            return None
        except (OSError, ValueError) as exc:
            raise BrowserPluginError(f"invalid browser plugin state: {exc}") from exc
        digest, enabled = data.get("digest"), data.get("enabled")
        if not isinstance(digest, str) or not _SHA256.fullmatch(digest) or not isinstance(enabled, bool):
            raise BrowserPluginError("invalid browser plugin state")
        return digest, enabled

    def status(self) -> BrowserPluginStatus:
        state = self._read_state()
        if state is None:
            return BrowserPluginStatus(False, False)
        digest, enabled = state
        package = self._packages / digest
        return BrowserPluginStatus(True, enabled, _validate_package(package), package / _SITE_PACKAGES)

    def enabled_dependency_path(self) -> Path | None:
        """Fail closed for tool registration. The status command reports invalid state."""
        try:
            status = self.status()
        except (BrowserPluginError, OSError):
            return None
        return status.dependency_path if status.enabled else None

    @contextmanager
    def _exclusive(self) -> Iterator[None]:
        self._root.mkdir(mode=0o700, parents=True, exist_ok=True)
        _check_root(self._root)
        with (self._root / ".lock").open("a+b") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    def _activate(self, digest: str, enabled: bool) -> None:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self._root, delete=False) as handle:
            pending = Path(handle.name)
            try:
                json.dump({"digest": digest, "enabled": enabled}, handle)
                handle.flush()
                os.fsync(handle.fileno())
                os.replace(pending, self._state)
                _sync_directory(self._root)
            finally:
                pending.unlink(missing_ok=True)

    def _install(
        self, source: BinaryIO, *, expected_digest: str | None = None, published: str | None = None,
    ) -> BrowserPluginStatus:
        if os.fstat(source.fileno()).st_size > _DOWNLOAD_LIMIT:
            raise BrowserPluginError("browser plugin archive exceeds the size limit")
        checksum = hashlib.sha256()
        while chunk := source.read(1024**2):
            checksum.update(chunk)
        digest = checksum.hexdigest()
        if expected_digest is not None and digest != expected_digest:
            raise BrowserPluginError("browser plugin archive SHA-256 verification failed")
        source.seek(0)
        package = self._packages / digest
        self._packages.mkdir(mode=0o700, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".install-", dir=self._root) as staging:
            unpacked = Path(staging)
            _unpack(source, unpacked)
            bundle_version = _validate_package(unpacked, expected_version=published)
            with self._exclusive():
                if package.exists():
                    _validate_package(package, expected_version=published)
                else:
                    for directory, _, _ in os.walk(unpacked, topdown=False):
                        _sync_directory(Path(directory))
                    unpacked.rename(package)
                _sync_directory(self._packages)
                self._activate(digest, True)
                return BrowserPluginStatus(True, True, bundle_version, package / _SITE_PACKAGES)

    def install(self, archive: Path | None = None) -> BrowserPluginStatus:
        self._root.mkdir(mode=0o700, parents=True, exist_ok=True)
        _check_root(self._root)
        if archive is not None:
            with archive.open("rb") as source:
                return self._install(source)
        published = version("praxis-agent")
        if not _RELEASE_VERSION.fullmatch(published):
            raise BrowserPluginError(
                "unsupported Praxis release version; use 'agent plugin install browser --from PATH'"
            )
        name = browser_asset_name()
        url = f"{_RELEASES}/v{published}/{name}"
        sidecar = BytesIO()
        with tempfile.TemporaryFile(dir=self._root) as source:
            try:
                _retrieve(f"{url}.sha256", sidecar, 512)
                checksum = _release_checksum(sidecar.getvalue(), name)
                _retrieve(url, source, _DOWNLOAD_LIMIT)
            except (URLError, HTTPException, TimeoutError) as exc:
                raise BrowserPluginError(
                    f"browser companion for Praxis {published} ({browser_platform()}, {browser_python_tag()}) "
                    "could not be downloaded; use 'agent plugin install browser --from PATH' with the matching archive"
                ) from exc
            source.seek(0)
            return self._install(source, expected_digest=checksum, published=published)

    def _set_enabled(self, enabled: bool) -> BrowserPluginStatus:
        with self._exclusive():
            state = self._read_state()
            if state is None:
                raise BrowserPluginError("browser plugin is not installed; run 'agent plugin install browser'")
            digest, _ = state
            _validate_package(self._packages / digest)
            self._activate(digest, enabled)
            return self.status()

    def enable(self) -> BrowserPluginStatus:
        return self._set_enabled(True)

    def disable(self) -> BrowserPluginStatus:
        return self._set_enabled(False)
