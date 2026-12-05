"""Trusted configuration for commands run on a fixed workspace candidate."""

from __future__ import annotations

import hashlib
import json
import os
import stat
from collections.abc import Mapping
from pathlib import Path

from praxis.protocol.delivery import DeliveryUnavailableError

_MAX_CHECK_FILE_BYTES = 65536


def verification_check(workspace: Path, name: str) -> tuple[str, int, str]:
    """Return the exact command, timeout, and revision of a locally configured check."""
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
        check = values.get(name) if isinstance(values, Mapping) else None
        if not isinstance(check, Mapping):
            raise ValueError(f"unknown configured verification check {name!r}")
        command, timeout = check.get("command"), check.get("timeout_seconds", 120)
        if not isinstance(command, str) or not command.strip() or len(command) > 16000 or "\x00" in command:
            raise ValueError(f"invalid command for check {name!r}")
        if type(timeout) is not int or not 1 <= timeout <= 600:
            raise ValueError(f"timeout for check {name!r} must be between 1 and 600 seconds")
    except (OSError, ValueError) as exc:
        raise DeliveryUnavailableError(f"cannot load verification check: {exc}") from exc
    digest = hashlib.sha256(json.dumps((name, command, timeout), ensure_ascii=True).encode()).hexdigest()
    return command, timeout, digest
