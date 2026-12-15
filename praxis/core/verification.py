"""Trusted configuration for commands run on a fixed workspace candidate."""

from __future__ import annotations

import hashlib
import json
import os
import stat
from collections.abc import Mapping
from pathlib import Path

from praxis.protocol.delivery import MAX_VERIFICATION_CHECK_NAME, DeliveryUnavailableError

_MAX_CHECK_FILE_BYTES = 65536


def _check_configuration(workspace: Path) -> Mapping[str, object]:
    try:
        folder = workspace / ".praxis"
        parent = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            descriptor = os.open(
                "delivery_checks.json", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent,
            )
            with os.fdopen(descriptor, "rb") as stream:
                if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                    raise ValueError("verification configuration must be a regular file")
                data = stream.read(_MAX_CHECK_FILE_BYTES + 1)
        finally:
            os.close(parent)
        if len(data) > _MAX_CHECK_FILE_BYTES:
            raise ValueError("verification configuration is too large")
        checks = json.loads(data)
        values = checks.get("checks") if isinstance(checks, Mapping) else None
        if not isinstance(values, Mapping):
            raise ValueError("verification configuration requires a checks object")
        return values
    except (OSError, ValueError) as exc:
        raise DeliveryUnavailableError(f"cannot load verification check: {exc}") from exc


def _check_command(name: str, check: object) -> tuple[str, int]:
    if not isinstance(check, Mapping):
        raise ValueError(f"unknown configured verification check {name!r}")
    command, timeout = check.get("command"), check.get("timeout_seconds", 120)
    if not isinstance(command, str) or not command.strip() or len(command) > 16000 or "\x00" in command:
        raise ValueError(f"invalid command for check {name!r}")
    if type(timeout) is not int or not 1 <= timeout <= 600:
        raise ValueError(f"timeout for check {name!r} must be between 1 and 600 seconds")
    return command, timeout


def verification_checks(workspace: Path) -> tuple[str, ...]:
    """List usable check names without running them or exposing their commands."""
    names = []
    for name, check in _check_configuration(workspace).items():
        if not 1 <= len(name) <= MAX_VERIFICATION_CHECK_NAME:
            continue
        try:
            _check_command(name, check)
        except ValueError:
            continue
        names.append(name)
    return tuple(sorted(names))


def verification_check(workspace: Path, name: str) -> tuple[str, int, str]:
    """Return the exact command, timeout, and revision of a locally configured check."""
    try:
        command, timeout = _check_command(name, _check_configuration(workspace).get(name))
    except ValueError as exc:
        raise DeliveryUnavailableError(f"cannot load verification check: {exc}") from exc
    digest = hashlib.sha256(json.dumps((name, command, timeout), ensure_ascii=True).encode()).hexdigest()
    return command, timeout, digest
