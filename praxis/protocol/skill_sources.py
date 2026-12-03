"""Read explicit user Skill sources for capability assembly."""

import json
from pathlib import Path

from praxis.protocol.floor import skill_sources_path


def skill_sources() -> tuple[Path, ...]:
    try:
        data = json.loads(skill_sources_path().read_text(encoding="utf-8"))
    except FileNotFoundError:
        return ()
    except (OSError, ValueError):
        raise ValueError("Cannot read user Skill sources.") from None
    if not isinstance(data, list) or any(
        not isinstance(value, str) or "\0" in value or not Path(value).is_absolute()
        for value in data
    ):
        raise ValueError("User Skill sources must be a list of absolute directories.")
    return tuple(dict.fromkeys(Path(value) for value in data))
