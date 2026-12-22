"""Read-only model catalog parsing and host path checks."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any, cast

import yaml


class ModelYamlValidationError(ValueError):
    """Model YAML is invalid or contains ambiguous duplicate keys."""


class _StrictSafeLoader(yaml.SafeLoader):  # type: ignore[misc]
    def construct_mapping(self, node: Any, deep: bool = False) -> dict[Any, Any]:
        if not isinstance(node, yaml.MappingNode):
            return cast(dict[Any, Any], super().construct_mapping(node, deep=deep))
        self.flatten_mapping(node)
        mapping: dict[Any, Any] = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            try:
                duplicate = key in mapping
            except TypeError as error:
                raise ModelYamlValidationError(
                    f"Model YAML mapping key at line {key_node.start_mark.line + 1} is not scalar"
                ) from error
            if duplicate:
                raise ModelYamlValidationError(
                    f"Model YAML contains duplicate mapping key {key!r} at line {key_node.start_mark.line + 1}"
                )
            mapping[key] = self.construct_object(value_node, deep=deep)
        return mapping


def load_model_yaml(payload: bytes | str) -> object:
    """Parse catalog and registry declarations with the same strict rules."""
    try:
        return yaml.load(payload, Loader=_StrictSafeLoader)
    except yaml.YAMLError as error:
        mark = getattr(error, "problem_mark", None)
        location = f" at line {mark.line + 1}, column {mark.column + 1}" if mark is not None else ""
        raise ModelYamlValidationError(f"Invalid model YAML{location}") from None


class UntrustedConfigPathError(ValueError):
    """A user-supplied config path escapes the workspace trust boundary."""


def discover_git_worktree(workspace: Path) -> Path:
    """Return the resolved Git top-level directory, or the workspace if absent."""

    resolved_workspace = workspace.expanduser().resolve()
    completed = subprocess.run(
        ["git", "-C", os.fspath(resolved_workspace), "rev-parse", "--show-toplevel"],
        check=False,
        capture_output=True,
        env={"LC_ALL": "C", "PATH": os.defpath},
        text=True,
    )
    if completed.returncode != 0:
        error_output = completed.stderr.strip()
        if "not a git repository" in error_output.lower():
            return resolved_workspace
        raise RuntimeError(f"Unable to discover Git worktree for {resolved_workspace}: {error_output}")
    top_level = completed.stdout.strip()
    return Path(top_level).resolve() if top_level else resolved_workspace


def validate_user_config_path(path: Path, *, workspace: Path, worktree: Path) -> Path:
    """Resolve an absolute target outside the explicit workspace and worktree."""

    resolved_workspace = workspace.expanduser().resolve()
    resolved_worktree = worktree.expanduser().resolve()
    if not path.is_absolute():
        raise UntrustedConfigPathError("Config path must be absolute")
    candidate = path.expanduser().resolve()
    if _is_within(candidate, resolved_workspace):
        raise UntrustedConfigPathError(f"Config path {path} resolves inside the explicit workspace")
    if _is_within(candidate, resolved_worktree):
        raise UntrustedConfigPathError(f"Config path {path} resolves inside the explicit Git worktree")
    return candidate


def _is_within(candidate: Path, root: Path) -> bool:
    try:
        candidate.relative_to(root)
    except ValueError:
        pass
    else:
        return True
    return _has_ancestor_identity(candidate, root)


def _has_ancestor_identity(candidate: Path, root: Path) -> bool:
    ancestor = _nearest_existing_ancestor(candidate)
    while ancestor is not None:
        try:
            if ancestor.samefile(root):
                return True
        except OSError:
            return False
        parent = ancestor.parent
        ancestor = None if parent == ancestor else parent
    return False


def _nearest_existing_ancestor(path: Path) -> Path | None:
    ancestor = path
    while True:
        try:
            ancestor.stat()
        except FileNotFoundError:
            parent = ancestor.parent
            if parent == ancestor:
                return None
            ancestor = parent
        except OSError:
            return None
        else:
            return ancestor
