"""Checkpoint receipts attached to dispatched tool calls."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Literal, cast

from praxis.protocol.items import ItemKind
from praxis.protocol.json import JsonValue
from praxis.protocol.workspaces import (
    CheckpointChange,
    CheckpointError,
    CheckpointPreview,
    RewindIntent,
    WorkspaceCheckpoint,
    WorkspaceCheckpoints,
    WorkspaceFileVersion,
)
from praxis.store.log import ItemEntry, Store


def checkpoint_payload(checkpoint: WorkspaceCheckpoint) -> dict[str, JsonValue]:
    return {
        "checkpoint_id": checkpoint.checkpoint_id,
        "tree": checkpoint.tree,
        "trigger": checkpoint.trigger,
        "origin_id": checkpoint.origin_id,
        "protected": checkpoint.protected,
        "unsupported": checkpoint.unsupported,
    }


def read_checkpoint(value: JsonValue) -> WorkspaceCheckpoint | None:
    """Read optional evidence from historical items without repairing the log."""
    if not isinstance(value, Mapping):
        return None
    checkpoint_id, tree = value.get("checkpoint_id"), value.get("tree")
    trigger, origin_id = value.get("trigger"), value.get("origin_id")
    protected, unsupported = value.get("protected"), value.get("unsupported")
    if (
        not isinstance(checkpoint_id, str)
        or not isinstance(tree, str)
        or trigger not in ("pre_write", "rewind_anchor", "verification", "turn_review")
        or not isinstance(origin_id, str)
        or not isinstance(protected, tuple)
        or not isinstance(unsupported, tuple)
    ):
        return None
    return WorkspaceCheckpoint(
        checkpoint_id, tree, cast("Literal['pre_write', 'rewind_anchor', 'verification', 'turn_review']", trigger),
        origin_id,
        tuple(path for path in protected if isinstance(path, str)),
        tuple(path for path in unsupported if isinstance(path, str)),
    )


def preview_entry(workspace: Path, preview: CheckpointPreview) -> ItemEntry:
    targets = tuple(sorted({
        *(change.path for change in preview.changes),
        *preview.directories_created,
        *preview.directories_removed,
    }))
    return ItemEntry(ItemKind.CHECKPOINT_PREVIEW, {
        "workspace": str(workspace), "checkpoint_id": preview.checkpoint_id,
        "preview_id": preview.preview_id, "targets": targets,
    })


def _file_version(value: object) -> WorkspaceFileVersion | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ValueError("invalid file version")
    mode, blob, permissions = value["mode"], value["blob_id"], value["permissions"]
    if mode not in ("100644", "100755", "120000") or not isinstance(blob, str) or type(permissions) is not int:
        raise ValueError("invalid file version")
    return WorkspaceFileVersion(mode, blob, permissions)


def _paths(value: object) -> tuple[str, ...]:
    if not isinstance(value, tuple) or not all(isinstance(path, str) for path in value):
        raise ValueError("invalid path list")
    return value


def _rewind_intent(payload: Mapping[str, JsonValue]) -> RewindIntent | None:
    try:
        source = payload["preview"]
        if not isinstance(source, Mapping):
            return None
        operation_id, anchor = payload["dispatch_id"], payload["anchor_checkpoint_id"]
        preview_id, checkpoint_id = source["preview_id"], source["checkpoint_id"]
        target_tree, current_tree = source["target_tree"], source["current_tree"]
        if not all(isinstance(value, str) for value in (
            operation_id, anchor, preview_id, checkpoint_id, target_tree, current_tree,
        )):
            return None
        raw_changes = source["changes"]
        if not isinstance(raw_changes, tuple):
            return None
        changes = []
        for entry in raw_changes:
            if not isinstance(entry, Mapping) or not isinstance(path := entry.get("path"), str):
                return None
            changes.append(CheckpointChange(path, _file_version(entry["before"]), _file_version(entry["after"])))
        return RewindIntent(cast(str, operation_id), cast(str, anchor), CheckpointPreview(
            cast(str, preview_id), cast(str, checkpoint_id), cast(str, target_tree), cast(str, current_tree),
            tuple(changes), _paths(source["protected"]), _paths(source["unsupported"]), _paths(source["conflicts"]),
            _paths(source["directories_created"]), _paths(source["directories_removed"]),
        ))
    except (KeyError, TypeError, ValueError):
        return None


class RewindJournal:
    """Scope approved preview paths and interruption evidence to the owning thread."""

    def __init__(
        self, store: Store, thread_id: str, workspace: Path, checkpoints: WorkspaceCheckpoints,
    ) -> None:
        self.store = store
        self.thread_id = thread_id
        self.workspace = workspace
        self.checkpoints = checkpoints

    def targets(self, checkpoint_id: str, preview_id: str) -> tuple[Path, ...]:
        for item in reversed(self.store.read_items(self.thread_id)):
            payload = item.payload
            if (
                item.kind == ItemKind.CHECKPOINT_PREVIEW and payload.get("workspace") == str(self.workspace)
                and payload.get("checkpoint_id") == checkpoint_id and payload.get("preview_id") == preview_id
            ):
                relatives = tuple(Path(path) for path in _paths(payload["targets"]))
                if any(path.is_absolute() or not path.parts or ".." in path.parts for path in relatives):
                    raise CheckpointError("invalid recorded rewind targets")
                return tuple(self.workspace / path for path in relatives)
        raise CheckpointError("rewind requires a preview recorded in this thread")

    def owned_checkpoint(self, checkpoint_id: str) -> WorkspaceCheckpoint:
        for item in self.store.read_items(self.thread_id):
            if item.kind in (ItemKind.TOOL_DISPATCH, ItemKind.REWIND_INTENT, ItemKind.TURN_REVIEW):
                checkpoint = read_checkpoint(item.payload.get("checkpoint"))
                if checkpoint is not None and checkpoint.checkpoint_id == checkpoint_id:
                    return self.checkpoints.get(checkpoint_id)
        raise CheckpointError("checkpoint does not belong to this thread")

    def record(self, turn_id: str, intent: RewindIntent) -> None:
        anchor = self.checkpoints.get(intent.anchor_checkpoint_id)
        self.store.append_items(
            self.thread_id,
            turn_id,
            [
                ItemEntry(
                    ItemKind.REWIND_INTENT,
                    {
                        "workspace": str(self.workspace),
                        "dispatch_id": intent.operation_id,
                        "anchor_checkpoint_id": intent.anchor_checkpoint_id,
                        "checkpoint": checkpoint_payload(anchor),
                        "preview": cast("JsonValue", asdict(intent.preview)),
                    },
                )
            ],
        )

    def recover(self, dispatch_item_id: str) -> RewindIntent | None:
        entries = [
            item.payload
            for item in self.store.read_items(self.thread_id)
            if item.kind == ItemKind.REWIND_INTENT
            and item.payload.get("workspace") == str(self.workspace)
            and item.payload.get("dispatch_id") == dispatch_item_id
        ]
        return _rewind_intent(entries[0]) if len(entries) == 1 else None
