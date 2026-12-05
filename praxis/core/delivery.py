"""Attribution and journal records for local delivery."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import cast

from praxis.protocol.agents import ROOT_WORKSPACE_KEY
from praxis.protocol.delivery import (
    APPLY_BUNDLE_TOOL,
    COMMIT_CHANGES_TOOL,
    DeliveryCandidate,
    DeliveryChange,
    DeliveryCommitIntent,
    DeliveryCommitResult,
    DeliveryConflict,
    DeliveryConflictError,
    DeliveryError,
    DeliveryFileVersion,
    DeliveryPreview,
    FileImage,
    LocalDelivery,
    file_changes,
    file_image,
)
from praxis.protocol.items import Item, ItemKind
from praxis.protocol.json import JsonValue
from praxis.protocol.tools import ResultStatus, ToolSource
from praxis.store.log import ItemEntry, Store
from praxis.store.turns import get_turn

_FILE_MUTATORS = ("write", "apply_patch", APPLY_BUNDLE_TOOL, "integrate_child_workspace")


def dispatch_results(items: Sequence[Item]) -> Iterator[tuple[Item, Item, Mapping[str, JsonValue]]]:
    dispatched: dict[str, Item] = {}
    for item in items:
        if item.kind == ItemKind.TOOL_CALL and item.payload.get("source") == ToolSource.BUILTIN.value:
            dispatched[item.item_id] = item
        elif item.kind == ItemKind.TOOL_RESULT:
            dispatch_id = item.payload.get("dispatch_item_id")
            dispatch = dispatched.get(dispatch_id) if isinstance(dispatch_id, str) else None
            metadata = item.payload.get("metadata")
            if dispatch is None or not isinstance(metadata, Mapping) or item.turn_id != dispatch.turn_id:
                continue
            keys = ("call_id", "tool_name", "window_seq")
            if any(item.payload.get(key) != dispatch.payload.get(key) for key in keys):
                continue
            yield dispatch, item, metadata


def workspace_preimages(items: Sequence[Item]) -> dict[str, FileImage]:
    """Fold observations from actual built-in dispatches in the active turn."""
    values: dict[str, FileImage] = {}
    for dispatch, result, metadata in dispatch_results(items):
        if dispatch.payload.get("tool_name") == "read" and result.payload.get("status") == ResultStatus.OK:
            evidence = metadata.get("file_preimage")
            if isinstance(evidence, Mapping) and isinstance(path := evidence.get("path"), str):
                if (image := file_image(evidence)) is not None:
                    values[path] = image
        if dispatch.payload.get("tool_name") in _FILE_MUTATORS:
            for path, _before, after in file_changes(metadata):
                if after is None:
                    values.pop(path, None)
                else:
                    values[path] = after
    return values


def _git_image(image: FileImage | None) -> DeliveryFileVersion | None:
    if image is None:
        return None
    return DeliveryFileVersion(image[0], "100755" if image[1] & 0o111 else "100644")


def _attributed_changes(items: Sequence[Item], workspace: Path) -> tuple[DeliveryChange, ...]:
    changes: dict[str, tuple[FileImage | None, FileImage | None]] = {}
    for dispatch, _result, metadata in dispatch_results(items):
        if dispatch.payload.get("tool_name") not in _FILE_MUTATORS:
            continue
        for path, before, after in file_changes(metadata):
            try:
                relative = Path(path).relative_to(workspace)
            except ValueError as exc:
                raise DeliveryConflictError("file evidence falls outside the delivery workspace") from exc
            if not relative.parts or ".." in relative.parts:
                raise DeliveryConflictError("invalid path in file evidence")
            name = relative.as_posix()
            first_before, prior_after = changes.get(name, (before, before))
            if prior_after != before:
                raise DeliveryConflictError(f"file changed between attributed edits: {name}")
            changes[name] = first_before, after
    return tuple(
        DeliveryChange(path, _git_image(before), _git_image(after))
        for path, (before, after) in sorted(changes.items())
        if _git_image(before) != _git_image(after)
    )


class DeliveryJournal:
    """Rebuild candidate file and ref ownership from the owning thread's facts."""

    def __init__(self, store: Store, thread_id: str, workspace: Path, adapter: LocalDelivery) -> None:
        self.store = store
        self.thread_id = thread_id
        self.workspace = workspace
        self.adapter = adapter

    def require_committed_ref(self, branch: str, commit_sha: str) -> str:
        """Authorize a publication draft only for this thread's latest recorded delivery of the branch."""
        for dispatch, result, facts in reversed(tuple(dispatch_results(self.store.read_items(self.thread_id)))):
            if (
                dispatch.payload.get("tool_name") == COMMIT_CHANGES_TOOL
                and result.payload.get("status") == ResultStatus.OK
                and facts.get("workspace") == str(self.workspace)
                and facts.get("target_ref") == f"refs/heads/{branch}"
            ):
                if facts.get("commit_sha") == commit_sha:
                    confirmed = self.recover(dispatch.item_id)
                    if (
                        confirmed is not None and confirmed.status == "committed"
                        and confirmed.observed_ref == commit_sha
                        and confirmed.intent.preview.target_ref == f"refs/heads/{branch}"
                    ):
                        return confirmed.intent.preview.repository_id
                break
        raise DeliveryConflictError("publication requires a committed delivery from this thread")

    def _candidate(self, source_turn_id: str, branch: str, message: str) -> DeliveryCandidate:
        turn = get_turn(self.store, source_turn_id)
        if (
            turn is None or turn.thread_id != self.thread_id
            or turn.binding.get(ROOT_WORKSPACE_KEY) != str(self.workspace)
            or (
                turn.binding.get("enable_delivery") is not True
                and turn.binding.get("operator_tool") != APPLY_BUNDLE_TOOL
            )
        ):
            raise DeliveryConflictError("delivery source must be an attributed turn in this workspace and thread")
        changes = _attributed_changes(self.store.read_turn_items(source_turn_id), self.workspace)
        if not changes:
            raise DeliveryConflictError("the source turn has no attributable file changes")
        owned_tip = None
        for dispatch, result, facts in dispatch_results(self.store.read_items(self.thread_id)):
            if (
                dispatch.payload.get("tool_name") == COMMIT_CHANGES_TOOL
                and result.payload.get("status") == ResultStatus.OK
                and facts.get("workspace") == str(self.workspace)
                and facts.get("target_ref") == f"refs/heads/{branch}"
                and isinstance(sha := facts.get("commit_sha"), str)
            ):
                owned_tip = sha
        return DeliveryCandidate(source_turn_id, changes, branch, message, owned_tip=owned_tip)

    def preview(self, source_turn_id: str, branch: str, message: str) -> DeliveryPreview:
        candidate = self._candidate(source_turn_id, branch, message)
        preview = self.adapter.preview(candidate)
        self.store.append_items(self.thread_id, source_turn_id, [ItemEntry(ItemKind.DELIVERY_PREVIEW, {
            "preview_id": preview.preview_id, "source_turn_id": source_turn_id,
            "workspace": str(self.workspace), "branch_name": branch, "message": message,
            "paths": preview.changed_paths,
            "preview": cast("JsonValue", asdict(preview)),
        })])
        return preview

    def source_targets(self, source_turn_id: str, branch: str, message: str) -> tuple[Path, ...]:
        return tuple(self.workspace / edit.path for edit in self._candidate(source_turn_id, branch, message).changes)

    def _approval(self, preview_id: str, branch: str, message: str) -> tuple[str, tuple[Path, ...]]:
        for item in reversed(self.store.read_items(self.thread_id)):
            payload = item.payload
            if item.kind != ItemKind.DELIVERY_PREVIEW or payload.get("preview_id") != preview_id:
                continue
            paths, source = payload.get("paths"), payload.get("source_turn_id")
            if (
                payload.get("workspace") != str(self.workspace) or payload.get("branch_name") != branch
                or payload.get("message") != message or not isinstance(source, str) or not isinstance(paths, tuple)
            ):
                break
            targets = tuple(self.workspace / path for path in paths if isinstance(path, str) and path)
            if len(targets) != len(paths) or not all(
                target.is_relative_to(self.workspace) and ".." not in target.parts for target in targets
            ):
                break
            return source, targets
        raise DeliveryConflictError("commit requires a matching delivery preview from this thread")

    def targets(self, preview_id: str, branch: str, message: str) -> tuple[Path, ...]:
        return self._approval(preview_id, branch, message)[1]

    def commit(
        self, descriptor: int, turn_id: str, dispatch_id: str, preview_id: str, branch: str, message: str,
    ) -> DeliveryCommitResult:
        source, _ = self._approval(preview_id, branch, message)
        candidate = self._candidate(source, branch, message)

        def record(intent: DeliveryCommitIntent) -> None:
            self.store.append_items(self.thread_id, turn_id, [ItemEntry(ItemKind.DELIVERY_COMMIT_INTENT, {
                "workspace": str(self.workspace), "dispatch_item_id": dispatch_id,
                "intent": cast("JsonValue", asdict(intent)),
            })])

        return self.adapter.commit(descriptor, candidate, preview_id, record_intent=record)

    def recorded_preview(self, preview_id: str) -> DeliveryPreview:
        for item in reversed(self.store.read_items(self.thread_id)):
            if item.kind == ItemKind.DELIVERY_PREVIEW and item.payload.get("preview_id") == preview_id:
                preview = read_delivery_preview(item.payload.get("preview"))
                if preview is not None and preview.workspace == str(self.workspace) and preview.tree is not None:
                    return preview
                break
        raise DeliveryConflictError("verification requires a usable preview recorded in this thread")

    def current_preview(self, preview: DeliveryPreview) -> DeliveryPreview:
        branch = preview.target_ref.removeprefix("refs/heads/")
        return self.adapter.preview(self._candidate(preview.source_turn_id, branch, preview.message))

    def current_preview_id(self, preview: DeliveryPreview) -> str:
        return self.current_preview(preview).preview_id

    def completion_commit(self, source_turn_id: str, branch: str) -> tuple[Item, DeliveryCommitResult] | None:
        """Reconcile a source Turn's last receipt with the live ref and current delivery candidate."""
        ref = f"refs/heads/{branch}"
        for dispatch, item, facts in reversed(tuple(dispatch_results(self.store.read_items(self.thread_id)))):
            if (
                dispatch.payload.get("tool_name") != COMMIT_CHANGES_TOOL
                or item.payload.get("status") != ResultStatus.OK
                or facts.get("workspace") != str(self.workspace) or facts.get("target_ref") != ref
            ):
                continue
            try:
                result = self.recover(dispatch.item_id)
                if (
                    result is None or result.status != "committed" or result.observed_ref != result.intent.commit_sha
                    or facts.get("commit_sha") != result.intent.commit_sha
                ):
                    return None
                preview = result.intent.preview
                if (
                    preview.source_turn_id != source_turn_id or preview.target_ref != ref
                    or facts.get("preview_id") != preview.preview_id
                    or dispatch.payload.get("arguments") != {
                        "preview_id": preview.preview_id, "branch_name": branch, "message": preview.message,
                    }
                ):
                    return None
                current = self.current_preview(preview)
            except (DeliveryError, OSError):
                return None
            # Committing advances the owned ref, while leaving the candidate's tree and preimages intact.
            if (
                not current.conflicts and current.expected_old_ref == result.intent.commit_sha
                and current.repository_id == preview.repository_id and current.base_sha == preview.base_sha
                and current.tree is not None and current.tree == preview.tree
                and current.changed_paths == preview.changed_paths and current.diff_sha256 == preview.diff_sha256
            ):
                return item, result
            return None
        return None

    def recover(self, dispatch_id: str) -> DeliveryCommitResult | None:
        for item in reversed(self.store.read_items(self.thread_id)):
            if (
                item.kind == ItemKind.DELIVERY_COMMIT_INTENT and item.payload.get("workspace") == str(self.workspace)
                and item.payload.get("dispatch_item_id") == dispatch_id
            ):
                intent = _read_intent(item.payload.get("intent"))
                return self.adapter.reconcile(intent) if intent is not None else None
        return None


def _read_intent(raw: JsonValue) -> DeliveryCommitIntent | None:
    if not isinstance(raw, Mapping) or not isinstance(sha := raw.get("commit_sha"), str):
        return None
    preview = read_delivery_preview(raw.get("preview"))
    return DeliveryCommitIntent(preview, sha) if preview is not None else None


def read_delivery_preview(values: JsonValue) -> DeliveryPreview | None:
    if not isinstance(values, Mapping) or not isinstance(conflicts := values.get("conflicts"), tuple):
        return None
    def required(name: str) -> str:
        value = values[name]
        if not isinstance(value, str):
            raise ValueError(f"invalid delivery field {name}")
        return value

    def optional(name: str) -> str | None:
        return None if values.get(name) is None else required(name)

    paths = values.get("changed_paths")
    if not isinstance(paths, tuple) or not all(isinstance(path, str) for path in paths):
        return None
    entries: list[DeliveryConflict] = []
    for conflict in conflicts:
        if (
            not isinstance(conflict, Mapping)
            or not isinstance(path := conflict.get("path"), str)
            or not isinstance(reason := conflict.get("reason"), str)
        ):
            return None
        entries.append(DeliveryConflict(path, reason))
    try:
        return DeliveryPreview(
            preview_id=required("preview_id"), source_turn_id=required("source_turn_id"),
            workspace=required("workspace"), repository_id=required("repository_id"), base_sha=required("base_sha"),
            index_digest=required("index_digest"), target_ref=required("target_ref"),
            expected_old_ref=optional("expected_old_ref"), tree=optional("tree"), message=required("message"),
            changed_paths=cast("tuple[str, ...]", paths), diff_excerpt=required("diff_excerpt"),
            diff_sha256=optional("diff_sha256"), conflicts=tuple(entries),
        )
    except (KeyError, ValueError):
        return None
