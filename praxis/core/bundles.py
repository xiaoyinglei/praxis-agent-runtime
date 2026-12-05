"""Durable bundle receipts for command candidates."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from praxis.core.checkpoints import read_checkpoint
from praxis.protocol.delivery import DeliveryConflictError
from praxis.protocol.items import ItemKind
from praxis.protocol.json import JsonValue
from praxis.protocol.tools import ToolSource
from praxis.protocol.workspaces import WorkspaceInspection
from praxis.store.artifacts import ArtifactStore
from praxis.store.log import ItemEntry, Store


class BundleJournal:
    def __init__(self, store: Store, thread_id: str, workspace: Path, artifacts: ArtifactStore) -> None:
        self.store = store
        self.thread_id = thread_id
        self.workspace = workspace
        self.artifacts = artifacts

    def command_dispatch(self, session_id: str) -> tuple[str, str] | None:
        dispatch_id = session_id.removeprefix("cmd_")
        for item in reversed(self.store.read_items(self.thread_id)):
            if item.item_id != dispatch_id:
                continue
            if (
                item.kind != ItemKind.TOOL_CALL or item.turn_id is None
                or item.payload.get("source") != ToolSource.BUILTIN
                or item.payload.get("tool_name") not in {"bash", "run_python"}
            ):
                break
            checkpoint = read_checkpoint(item.payload.get("checkpoint"))
            if checkpoint is not None:
                return item.turn_id, checkpoint.checkpoint_id
            break
        return None

    def record(
        self, turn_id: str, checkpoint_id: str, inspection: WorkspaceInspection, *, source_bundle: str | None = None,
        session_id: str | None = None,
    ) -> Mapping[str, JsonValue]:
        if inspection.bundle is None:
            raise DeliveryConflictError("no exact workspace bundle was captured")
        digest = self.artifacts.put(inspection.bundle)
        if digest != inspection.bundle_id:
            raise DeliveryConflictError("workspace bundle digest changed during capture")
        payload: dict[str, JsonValue] = {
            "workspace": str(self.workspace), "checkpoint_id": checkpoint_id,
            "session_id": session_id, "source_bundle": source_bundle, "bundle_id": digest,
            "bundle_artifact": f"artifact://{digest}", "bundle_paths": inspection.paths,
            "preimages": dict(inspection.preimages), "postimages": dict(inspection.postimages),
            "diff_preview": inspection.diff_preview, "diff_truncated": inspection.diff_truncated,
        }
        self.store.append_items(self.thread_id, turn_id, [ItemEntry(ItemKind.WORKSPACE_BUNDLE, payload)])
        return payload

    def command_receipt(self, session_id: str) -> Mapping[str, JsonValue] | None:
        return self._receipt("session_id", session_id)

    def load(self, bundle_id: str) -> tuple[bytes, Mapping[str, JsonValue]]:
        payload = self.receipt(bundle_id)
        bundle = self.artifacts.get(bundle_id)
        if bundle is None:
            raise DeliveryConflictError("workspace bundle is unavailable in this thread")
        return bundle, payload

    def receipt(self, bundle_id: str, *, selected: bool = False) -> Mapping[str, JsonValue]:
        for item in reversed(self.store.read_items(self.thread_id)):
            if (
                item.kind == ItemKind.WORKSPACE_BUNDLE and item.payload.get("workspace") == str(self.workspace)
                and item.payload.get("bundle_id") == bundle_id
                and (not selected or isinstance(item.payload.get("source_bundle"), str))
            ):
                return item.payload
        raise DeliveryConflictError("inspect a workspace bundle before applying or verifying it")

    def _receipt(self, key: str, value: str) -> Mapping[str, JsonValue] | None:
        return next((
            item.payload for item in reversed(self.store.read_items(self.thread_id))
            if item.kind == ItemKind.WORKSPACE_BUNDLE and item.payload.get("workspace") == str(self.workspace)
            and item.payload.get(key) == value
        ), None)
