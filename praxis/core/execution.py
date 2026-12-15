"""Resolve the workspace, thread and database that own a turn's flock."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from sqlite3 import Connection
from typing import TYPE_CHECKING, cast

from praxis.protocol.agents import CHILD_ASSEMBLY_KEY, ROOT_WORKSPACE_KEY, ChildAssembly, child_assembly_from_binding
from praxis.protocol.json import JsonValue
from praxis.protocol.workspaces import WorkspaceMode
from praxis.store.log import read_child_allocations_tx
from praxis.store.turns import get_turn_tx

if TYPE_CHECKING:
    from praxis.store.log import Store
    from praxis.store.turns import Turn


class ExecutionIdentityError(ValueError):
    """The persisted facts do not identify a safe execution workspace."""


@dataclass(frozen=True, slots=True)
class ExecutionLocation:
    workspace: Path
    thread_id: str
    db_path: Path
    child_assembly: ChildAssembly | None = None
    operator_tool: str | None = None


def _directory(value: JsonValue, field: str) -> Path:
    if not isinstance(value, str) or not Path(value).is_absolute():
        raise ValueError(f"{field} needs an absolute path")
    path = Path(value)
    if not path.is_dir():
        raise ValueError(f"{field} directory is unavailable: {path}")
    return path.resolve(strict=True)


def workspace_identity(path: Path) -> dict[str, JsonValue]:
    """Pin new turns to a directory, including those backed by an external database."""
    info = path.stat(follow_symlinks=False)
    return {"device": info.st_dev, "inode": info.st_ino}


def _check_identity(binding: Mapping[str, JsonValue], path: Path) -> None:
    if "workspace_identity" in binding and binding["workspace_identity"] != workspace_identity(path):
        raise ValueError("execution workspace has been replaced")


def standard_database_workspace(db_path: Path) -> Path | None:
    if db_path.name == "praxis.sqlite" and db_path.parent.name == ".praxis":
        return db_path.parent.parent
    return None


def has_child_binding(binding: Mapping[str, JsonValue]) -> bool:
    return CHILD_ASSEMBLY_KEY in binding or "parent_turn_id" in binding or "root_turn_id" in binding


def resolve_execution_location(store: Store, turn: Turn) -> ExecutionLocation:
    """Resolve identity from the turn and its own database.

    Historical allocation facts can supply a missing child binding. A present
    binding must be valid on its own and agree with any related allocation.
    Unbound legacy roots are recoverable only through the standard DB path.
    """
    return store.snapshot(lambda conn: resolve_execution_location_tx(conn, turn, store.db_path))


def resolve_execution_location_tx(conn: Connection, turn: Turn, db_path: Path) -> ExecutionLocation:
    """Resolve execution identity within the caller's read or write snapshot."""
    try:
        return _resolve(conn, turn, db_path.resolve(), frozenset())
    except (OSError, RuntimeError, ValueError) as exc:
        raise ExecutionIdentityError(f"cannot resolve execution identity for turn {turn.turn_id!r}: {exc}") from exc


def _resolve(conn: Connection, turn: Turn, db_path: Path, ancestors: frozenset[str]) -> ExecutionLocation:
    if turn.turn_id in ancestors:
        raise ValueError("cyclic child ancestry")
    binding = turn.binding
    allocations = read_child_allocations_tx(conn, turn.turn_id, turn.thread_id)
    is_child = has_child_binding(binding)
    if ROOT_WORKSPACE_KEY in binding and not is_child:
        allocations = [item for item in allocations if item.payload.get("child_root_turn_id") == turn.turn_id]
    if not is_child and not allocations:
        db_workspace = standard_database_workspace(db_path)
        if ROOT_WORKSPACE_KEY in binding:
            root = _directory(binding[ROOT_WORKSPACE_KEY], "root workspace")
            if root != Path(str(binding[ROOT_WORKSPACE_KEY])):
                raise ValueError("root workspace no longer resolves to its bound directory")
        elif db_workspace is not None:
            root = _directory(str(db_workspace), "legacy root workspace")
        else:
            raise ValueError(f"legacy custom database {db_path} has no verified root workspace")
        _check_identity(binding, root)
        operator = binding.get("operator_tool")
        if operator is not None and not isinstance(operator, str):
            raise ValueError("malformed operator turn binding")
        return ExecutionLocation(root, turn.thread_id, db_path, operator_tool=operator)

    assembly = child_assembly_from_binding(binding)
    if CHILD_ASSEMBLY_KEY in binding and assembly is None:
        raise ValueError("malformed child assembly binding")
    if len(allocations) > 1:
        raise ValueError("ambiguous child allocations")
    allocation = allocations[0] if allocations else None
    payload = allocation.payload if allocation is not None else {}
    parent_id = binding.get("parent_turn_id", payload.get("parent_turn_id"))
    if not isinstance(parent_id, str) or not parent_id:
        raise ValueError("missing parent turn")
    if binding.get("root_turn_id", turn.turn_id) != turn.turn_id:
        raise ValueError("child root turn does not match")
    parent = get_turn_tx(conn, parent_id)
    if parent is None or parent.thread_id == turn.thread_id:
        raise ValueError("parent turn is missing or in the child's thread")
    if allocation is not None and (
        allocation.thread_id != parent.thread_id
        or allocation.turn_id != parent.turn_id
        or payload.get("parent_turn_id") != parent_id
        or payload.get("child_thread_id") != turn.thread_id
        or payload.get("child_root_turn_id") != turn.turn_id
        or not isinstance(payload.get("allocation_id"), str)
        or not payload["allocation_id"]
    ):
        raise ValueError("child allocation disagrees with turn ancestry")

    if assembly is None:
        if allocation is None:
            raise ValueError("missing child assembly and verified historical allocation")
        raw_mode = payload.get("workspace_mode")
        if raw_mode not in ("read_only", "write"):
            raise ValueError("invalid historical child workspace mode")
        mode = cast("WorkspaceMode", raw_mode)
        child_workspace = _directory(payload.get("workspace"), "historical child workspace")
    else:
        mode = assembly.workspace_mode
        if not Path(assembly.parent_db_path).is_absolute() or Path(assembly.parent_db_path).resolve() != db_path:
            raise ValueError("child assembly refers to a different parent database")
        child_workspace = _directory(assembly.workspace, "child workspace")
        bound_parent = _directory(assembly.parent_workspace, "parent workspace")
        if child_workspace != Path(assembly.workspace) or bound_parent != Path(assembly.parent_workspace):
            raise ValueError("child assembly workspace path no longer resolves to its bound directory")
        if allocation is not None and (
            mode != payload.get("workspace_mode")
            or child_workspace != _directory(payload.get("workspace"), "allocated child workspace")
        ):
            raise ValueError("child assembly disagrees with the allocation workspace")

    _check_identity(binding, child_workspace)
    parent_location = _resolve(conn, parent, db_path, ancestors | {turn.turn_id})
    if assembly is not None and parent_location.workspace != Path(assembly.parent_workspace):
        raise ValueError("child assembly disagrees with the parent execution workspace")
    if (mode == "read_only") != (child_workspace == parent_location.workspace):
        raise ValueError(f"child and parent workspaces disagree with {mode!r} mode")
    assembly = ChildAssembly(
        workspace_mode=mode,
        workspace=str(child_workspace),
        parent_db_path=str(db_path),
        parent_workspace=str(parent_location.workspace),
    )
    return ExecutionLocation(child_workspace, turn.thread_id, db_path, assembly)
