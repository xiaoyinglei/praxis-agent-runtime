"""Bind each operator decision to one unresolved receipt and the observed pause."""

from __future__ import annotations

import hashlib
import os
import stat
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from praxis.atomic_fs import file_version, write_names
from praxis.core.compensation import text_result_entry, unknown_tool_results
from praxis.core.permission import decide
from praxis.protocol.items import Item, ItemKind
from praxis.protocol.json import JsonValue, canonical_json
from praxis.protocol.permission import PermissionContext
from praxis.protocol.tools import ResultStatus, Tool
from praxis.store.log import ItemEntry

RESOLUTION_PAUSES = frozenset({"outcome_unknown", "stop_hook_unresolved"})


@dataclass(frozen=True, slots=True)
class PendingResolution:
    resolution_id: str
    call_id: str
    tool_name: str
    window_seq: int | None
    dispatch_item_id: str | None
    actions: tuple[str, ...]
    path: str | None = None
    version: str | None = None
    hook: bool = False
    state: str = "unknown"
    receipt_seq: int | None = None


def _digest(value: object) -> str:
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def _version(path: Path) -> tuple[int, ...] | None:
    try:
        info = path.stat(follow_symlinks=False)
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("unexpected target type")
    return file_version(info)


def _file_version(
    workspace: Path, intent: Mapping[str, JsonValue], dispatch: str, staged: Item | None,
) -> tuple[str | None, str | None, str]:
    """Status uses metadata only. Restore must also verify both digests under the write lease."""
    invalid = (None, None, "inspect")
    target = Path(str(intent.get("path")))
    if ".." in target.parts or not target.is_relative_to(workspace) or target == workspace:
        return invalid
    try:
        if target.parent.resolve(strict=True) != target.parent:
            return invalid
        parent = target.parent.stat(follow_symlinks=False)
        directory = (parent.st_dev, parent.st_ino)
        relative = str(target.relative_to(workspace))
        if directory != intent.get("parent") or intent.get("v") != 1:
            return relative, None, "inspect"
        current = _version(target)
        state = "observed"
        temp, old = write_names(dispatch)
        backup = _version(target.with_name(old))
        pending = _version(target.with_name(temp))
        staged_version = staged.payload.get("version") if staged else None
        before = intent.get("before")
        original = before.get("version") if isinstance(before, Mapping) else None
        if backup is not None and current is None:
            if (not isinstance(original, tuple) or original[:-1] != backup[:-1]
                    or pending is None or pending != staged_version):
                return relative, None, "inspect"
            state = "half_installed"
        elif current and isinstance(staged_version, tuple) and staged_version[:-1] == current[:-1]:
            state = "installed"
        return relative, _digest((directory, current, backup, pending)), state
    except (OSError, RuntimeError, ValueError):
        return invalid


def pending_resolutions(
    items: Sequence[Item], hooks: Mapping[str, str], workspace: Path, database: Path,
) -> tuple[PendingResolution, ...]:
    pause = next((i for i in reversed(items) if i.kind == ItemKind.TURN_STATUS), None)
    if pause is None or pause.payload.get("to") != "paused":
        return ()
    db = os.stat(database)
    scope = (str(database.resolve()), db.st_dev, db.st_ino, pause.thread_id, pause.turn_id, pause.item_id, pause.seq)
    dispatches = {i.item_id: i for i in items if i.kind == ItemKind.TOOL_DISPATCH}
    prepared = {
        key: i
        for i in items
        if i.kind == ItemKind.WRITE_PREPARED and isinstance(key := i.payload.get("dispatch_id"), str)
    }
    pending: list[PendingResolution] = []
    confirm = ("confirm_ok", "confirm_failed")
    for call_id, receipts in unknown_tool_results(items).items():
        for window, item in receipts:
            raw = item.payload.get("dispatch_id")
            dispatch_id = raw if isinstance(raw, str) else None
            dispatch = dispatches.get(dispatch_id or "")
            intent = dispatch.payload.get("recovery") if dispatch else None
            name = item.payload.get("name")
            if not isinstance(name, str):
                continue
            actions: tuple[str, ...] = confirm
            path = version = None
            state = "unknown"
            if isinstance(intent, Mapping) and intent.get("kind") == "conditional_file":
                path, version, state = _file_version(
                    workspace, intent, dispatch_id or "", prepared.get(dispatch_id or ""),
                )
                actions = ("keep_current",) if version is not None else ()
                if state == "half_installed":
                    actions = ("restore_original",)
            key = _digest((scope, "tool", window, call_id, dispatch_id, item.item_id, item.seq, path, version, state))
            pending.append(
                PendingResolution(
                    key,
                    call_id,
                    name,
                    window,
                    dispatch_id,
                    actions,
                    path,
                    version,
                    state=state,
                    receipt_seq=item.seq,
                )
            )
    for invocation_id, name in hooks.items():
        key = _digest((scope, "hook", invocation_id, name))
        pending.append(PendingResolution(key, invocation_id, name, None, None, confirm, hook=True))
    return tuple(pending)


def resolve_entries(targets: Sequence[PendingResolution], requested: Mapping[str, str]) -> list[ItemEntry]:
    available = {target.resolution_id: target for target in targets}
    entries = []
    for token, action in requested.items():
        target = available.get(token)
        if target is None or action not in target.actions:
            raise ValueError("stale or invalid resolution, refresh the pending actions")
        success = action == "confirm_ok"
        evidence: dict[str, JsonValue] = {"resolution_id": token, "action": action, "reconciled": True}
        if target.hook:
            entries.append(ItemEntry(ItemKind.HOOK_INVOCATION, {
                **evidence, "invocation_id": target.call_id, "hook": target.tool_name, "event": "Stop",
                "phase": "settled", "status": "allowed" if success else "blocked", "source": "operator",
                "feedback": f"reconciled by user: {action}",
            }))
            continue
        if target.window_seq is None or target.dispatch_item_id is None or target.receipt_seq is None:
            raise ValueError("resolution requires a dispatched call with an unknown outcome")
        text = f"reconciled by user: {action}"
        if action in ("keep_current", "restore_original"):
            evidence["observed_state"] = target.state
            evidence["recheck_path"] = target.path
            evidence.update({"not_applied_by_recovery": True, "observed_version": target.version})
            text = "User kept the current file. This write was not retried. Re-read before proposing any further edit."
        if action == "restore_original":
            text = "User restored the displaced original. This write was not applied. Read again before editing."
        entries.append(
            text_result_entry(
                target.call_id,
                target.tool_name,
                ResultStatus.OK if success else ResultStatus.ERROR,
                text,
                evidence,
                declaration_seq=target.window_seq,
                dispatch_item_id=target.dispatch_item_id,
                resolves_seq=target.receipt_seq,
            )
        )
    return entries


def restore_original(
    observation: Sequence[Item], dispatch_id: str, tools: Mapping[str, Tool], workspace: Path,
    permissions: PermissionContext, fd: int,
) -> None:
    dispatch = next(i for i in observation if i.item_id == dispatch_id and i.kind == ItemKind.TOOL_DISPATCH)
    marker = next(
        i for i in observation if i.kind == ItemKind.WRITE_PREPARED and i.payload.get("dispatch_id") == dispatch_id
    )
    intent = dispatch.payload["recovery"]
    tool = tools.get(str(dispatch.payload["name"]))
    if (
        dispatch.payload.get("source") != "builtin" or not isinstance(intent, Mapping)
        or tool is None or tool.source != "builtin" or tool.restore_write is None
    ):
        raise ValueError("original write capability unavailable")
    relative = Path(str(intent["path"])).relative_to(workspace)
    use = tool.resolve_use({"path": str(relative)})
    if len(use.targets) != 1 or use.targets[0].value != intent["path"] or decide(tool, use, permissions).is_deny:
        raise ValueError("current permissions forbid restoring this file")
    try:
        tool.restore_write(intent, marker.payload, fd)
    except OSError as exc:
        raise ValueError("restore failed, inspect the original directory before retrying") from exc
