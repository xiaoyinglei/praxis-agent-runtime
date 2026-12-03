"""User-selected Skill directories shared by all Praxis entrypoints."""

from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from praxis.protocol.floor import skill_sources_path
from praxis.protocol.skill_sources import skill_sources


def change_skill_source(value: Path, *, add: bool) -> None:
    if not value.is_absolute():
        raise ValueError("Choose an absolute Skill directory.")
    if add:
        try:
            value = value.resolve(strict=True)
        except (OSError, RuntimeError):
            raise ValueError("The selected Skill directory could not be opened.") from None
        if not value.is_dir() or value in (Path(value.anchor), Path.home().resolve()):
            raise ValueError("Choose a folder that contains your Skills.")

    target = skill_sources_path()
    root = target.parent
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd = os.open(root / ".skill-sources.lock", os.O_RDONLY | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        current = skill_sources()
        if (value in current) == add:
            return
        updated = (*current, value) if add else tuple(path for path in current if path != value)
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=root, delete=False) as output:
            temporary = Path(output.name)
            try:
                json.dump([str(path) for path in updated], output, ensure_ascii=False, indent=2)
                output.write("\n")
                output.flush()
                os.replace(temporary, target)
            finally:
                temporary.unlink(missing_ok=True)
