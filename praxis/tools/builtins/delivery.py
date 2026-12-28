"""Tool contracts for local workspace delivery."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Awaitable, Callable, Mapping
from contextlib import AbstractContextManager
from dataclasses import asdict
from pathlib import Path
from typing import cast

from praxis.protocol.channel_delivery import (
    OPEN_PULL_REQUEST_TOOL,
    PREVIEW_PUBLICATION_TOOL,
    PUSH_DELIVERY_TOOL,
    REPLY_TO_REVIEW_TOOL,
    SHA_PATTERN,
    PublicationIntent,
    PublicationKind,
    PublicationRequest,
)
from praxis.protocol.channels import ChannelConflictError, ChannelForbiddenError
from praxis.protocol.delivery import (
    APPLY_BUNDLE_TOOL,
    COMMIT_CHANGES_TOOL,
    INSPECT_BUNDLE_TOOL,
    MAX_VERIFICATION_CHECK_NAME,
    PREVIEW_CHANGES_TOOL,
    VERIFY_CHANGES_TOOL,
    DeliveryCommitResult,
    DeliveryConflictError,
    DeliveryError,
    DeliveryPreview,
)
from praxis.protocol.json import JsonValue
from praxis.protocol.messages import Missing
from praxis.protocol.permission import Decision, PermissionContext
from praxis.protocol.sandbox import ToolExecContext
from praxis.protocol.tools import (
    CancellationMode,
    ExecutionError,
    InterruptBehavior,
    ResolvedUse,
    ResultStatus,
    Tool,
    ToolDefinition,
    ToolEffect,
    ToolReturn,
    ToolTarget,
    json_schema_input,
)
from praxis.protocol.workspaces import (
    REWIND_TOOL,
    ApplyResult,
    CheckpointConflictError,
    CheckpointError,
    RewindIntent,
    RewindPathResult,
    WorkspaceAppliedFile,
    WorkspaceCheckpoints,
)
from praxis.tools.builtins.read_access import require_snapshot_access

_REWIND_EFFECTS = frozenset({ToolEffect.DESTRUCTIVE, ToolEffect.WRITE_WORKSPACE})
_REWIND_SCHEMA: dict[str, JsonValue] = {
    "type": "object",
    "properties": {
        "checkpoint_id": {"type": "string", "pattern": "^[0-9a-f]{40}$"},
        "preview_id": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
    },
    "required": ("checkpoint_id", "preview_id"),
    "additionalProperties": False,
}


def explicit_approval(_use: ResolvedUse, permissions: PermissionContext) -> Decision:
    """These operations require a fresh approval within their own declaration window."""
    return (
        Decision.deny("approval is disabled for this session")
        if permissions.mode == "never" else Decision.ask("explicit approval required for this operation")
    )


def _rewind_tool_result(
    status: ResultStatus,
    text: str,
    *,
    intent: RewindIntent | None = None,
    paths: tuple[RewindPathResult, ...] = (),
    error_code: str | None = None,
) -> ToolReturn:
    metadata: dict[str, JsonValue] = {"paths": tuple(cast("JsonValue", asdict(path)) for path in paths)}
    if intent is not None:
        metadata["anchor_checkpoint_id"] = intent.anchor_checkpoint_id
        metadata["preview_id"] = intent.preview.preview_id
    return ToolReturn(
        output=text if status == ResultStatus.OK else Missing.OUTPUT,
        error=ExecutionError(error_code or status.value, text, status) if status != ResultStatus.OK else None,
        evidence=metadata,
    )


def create_rewind_tool(
    checkpoints: WorkspaceCheckpoints,
    *,
    load_targets: Callable[[str, str], tuple[Path, ...]],
    record_intent: Callable[[str, RewindIntent], None],
    find_intent: Callable[[str], RewindIntent | None],
) -> Tool:
    validate = json_schema_input(_REWIND_SCHEMA)

    def resolve(arguments: Mapping[str, JsonValue]) -> ResolvedUse:
        try:
            targets = load_targets(cast(str, arguments["checkpoint_id"]), cast(str, arguments["preview_id"]))
        except CheckpointError as exc:
            raise ValueError(str(exc)) from exc
        return ResolvedUse(_REWIND_EFFECTS, tuple(ToolTarget(kind="path", value=str(path)) for path in targets))

    def run(arguments: Mapping[str, JsonValue], context: ToolExecContext) -> ToolReturn:
        turn_id, dispatch_id = context.turn_id, context.dispatch_id
        descriptor, use = context.workspace_write_fd, context.resolved_use
        if turn_id is None or dispatch_id is None or descriptor is None or use is None:
            raise ValueError("rewind requires an authorized workspace write dispatch")

        def authorize(paths: tuple[Path, ...]) -> None:
            targets = tuple(ToolTarget(kind="path", value=str(path)) for path in paths)
            if targets != use.targets:
                raise CheckpointConflictError("rewind targets no longer match the approved preview")

        try:
            result = checkpoints.restore(
                descriptor, cast(str, arguments["checkpoint_id"]), cast(str, arguments["preview_id"]),
                operation_id=dispatch_id, record_intent=lambda intent: record_intent(turn_id, intent),
                authorize=authorize,
            )
        except CheckpointConflictError as exc:
            return _rewind_tool_result(ResultStatus.ERROR, str(exc), error_code="rewind_conflict")
        except CheckpointError as exc:
            return _rewind_tool_result(ResultStatus.ERROR, str(exc), error_code="checkpoint_unavailable")
        states = {path.status for path in result.paths}
        if "unknown" in states:
            return _rewind_tool_result(
                ResultStatus.OUTCOME_UNKNOWN, result.reason or "Reconcile the uncertain rewind paths.",
                intent=result.intent, paths=result.paths,
            )
        if states - {"applied"} or result.reason is not None:
            return _rewind_tool_result(
                ResultStatus.ERROR, result.reason or "Rewind could not apply every previewed path.",
                intent=result.intent, paths=result.paths, error_code="rewind_conflict",
            )
        return _rewind_tool_result(
            ResultStatus.OK, f"Rewound {len(result.paths)} path(s).", intent=result.intent, paths=result.paths,
        )

    def recover(dispatch_item_id: str) -> ToolReturn | None:
        intent = find_intent(dispatch_item_id)
        if intent is None:
            return None
        try:
            paths = checkpoints.reconcile(intent)
        except (CheckpointError, OSError):
            return None
        return _rewind_tool_result(
            ResultStatus.OUTCOME_UNKNOWN, "Rewind interrupted. Review the path receipts before confirming the outcome.",
            intent=intent, paths=paths,
        )

    return Tool(
        definition=ToolDefinition(
            name=REWIND_TOOL,
            description="Restore workspace paths from a checkpoint using a recorded preview and explicit approval.",
            input_schema=_REWIND_SCHEMA,
        ),
        validate_input=validate, run=run, static_effects=_REWIND_EFFECTS, resolve_use=resolve,
        idempotent=False, concurrency_safe=False, cancellation_mode=CancellationMode.COOPERATIVE,
        interrupt_behavior=InterruptBehavior.FINISH_CURRENT, timeout_seconds=120.0, max_model_output_bytes=16_000,
        check_permission=explicit_approval, recover_result=recover,
    )


def _delivery_result(
    tool_name: str,
    status: ResultStatus,
    text: str,
    *,
    metadata: Mapping[str, JsonValue],
    code: str | None = None,
) -> ToolReturn:
    return ToolReturn(
        output=text if status == ResultStatus.OK else Missing.OUTPUT,
        error=ExecutionError(code or status.value, text, status) if status != ResultStatus.OK else None,
        evidence=metadata,
    )


def create_publication_tools(
    *,
    prepare: Callable[[PublicationRequest, str, str, ToolExecContext], Mapping[str, JsonValue]],
    intent_for: Callable[[str, PublicationKind], PublicationIntent],
    enqueue: Callable[[str, PublicationKind, ToolExecContext], Mapping[str, JsonValue]],
    recover: Callable[[str, PublicationKind], Mapping[str, JsonValue] | None],
) -> tuple[Tool, ...]:
    preview_schema: dict[str, JsonValue] = {
        "type": "object",
        "properties": {
            "request": cast(JsonValue, PublicationRequest.model_json_schema()),
            "branch": {"type": "string", "minLength": 8, "maxLength": 256},
            "commit_sha": {"type": "string", "pattern": SHA_PATTERN},
        },
        "required": ("request", "branch", "commit_sha"), "additionalProperties": False,
    }
    execute_schema: dict[str, JsonValue] = {
        "type": "object", "properties": {"preview_id": {"type": "string", "pattern": "^[0-9a-f]{64}$"}},
        "required": ("preview_id",), "additionalProperties": False,
    }
    read_effects = frozenset({ToolEffect.READ_WORKSPACE})
    publish_effects = _REWIND_EFFECTS | {ToolEffect.NETWORK}

    async def run_preview(values: Mapping[str, JsonValue], context: ToolExecContext) -> ToolReturn:
        try:
            request = PublicationRequest.model_validate(values["request"])
            report = prepare(request, cast(str, values["branch"]), cast(str, values["commit_sha"]), context)
        except (DeliveryError, OSError, ValueError) as exc:
            return _delivery_result(
                PREVIEW_PUBLICATION_TOOL, ResultStatus.ERROR, str(exc), metadata={}, code="publication_unavailable",
            )
        return _delivery_result(
            PREVIEW_PUBLICATION_TOOL, ResultStatus.OK, json.dumps(dict(report), ensure_ascii=True), metadata=report,
        )

    def operation(kind: PublicationKind, name: str, description: str) -> Tool:
        def resolve(values: Mapping[str, JsonValue]) -> ResolvedUse:
            operation_id = cast(str, values["preview_id"])
            try:
                intent = intent_for(operation_id, kind)
            except (DeliveryError, ChannelConflictError, ChannelForbiddenError) as exc:
                raise ValueError(str(exc)) from exc
            urls: tuple[ToolTarget, ...] = (
                ToolTarget("url", f"https://api.github.com/repos/{intent.target.repository}"),
            )
            if kind == "push":
                urls += (ToolTarget("url", intent.target.remote),)
            return ResolvedUse(publish_effects, (
                *urls, ToolTarget("git_ref", f"refs/heads/{intent.target.branch}"),
                ToolTarget("git_sha", intent.target.head_sha), ToolTarget("channel", intent.request.destination),
                ToolTarget("publication_preview", operation_id),
            ))

        async def run(values: Mapping[str, JsonValue], context: ToolExecContext) -> ToolReturn:
            try:
                report = enqueue(cast(str, values["preview_id"]), kind, context)
            except (DeliveryError, OSError, ValueError) as exc:
                return _delivery_result(
                    name, ResultStatus.ERROR, str(exc), metadata={}, code="publication_conflict",
                )
            return _delivery_result(
                name, ResultStatus.OK, f"Publication {report['operation_id']} is {report['state']}.", metadata=report,
            )

        def recover_result(dispatch_id: str) -> ToolReturn | None:
            report = recover(dispatch_id, kind)
            if report is None:
                return None
            return _delivery_result(
                name, ResultStatus.OK,
                f"Publication {report['operation_id']} is {report['state']}.",
                metadata={**report, "recovered_from_outbox": True},
            )

        return Tool(
            ToolDefinition(name, description, execute_schema),
            json_schema_input(execute_schema), run, publish_effects, resolve, idempotent=False,
            concurrency_safe=False, cancellation_mode=CancellationMode.COOPERATIVE,
            interrupt_behavior=InterruptBehavior.FINISH_CURRENT, timeout_seconds=30.0, max_model_output_bytes=1000,
            check_permission=explicit_approval, recover_result=recover_result,
        )

    return (
        Tool(
            ToolDefinition(
                PREVIEW_PUBLICATION_TOOL, "Pin a publication draft to an existing committed delivery.", preview_schema,
            ),
            json_schema_input(preview_schema), run_preview, read_effects,
            lambda _: ResolvedUse(read_effects, ()), idempotent=False, concurrency_safe=False,
            cancellation_mode=CancellationMode.COOPERATIVE, interrupt_behavior=InterruptBehavior.FINISH_CURRENT,
            timeout_seconds=30.0, max_model_output_bytes=52000,
        ),
        operation(
            "open_pr", OPEN_PULL_REQUEST_TOOL, "Queue an approved GitHub pull request for an exact Git delivery.",
        ),
        operation("push", PUSH_DELIVERY_TOOL, "Queue an approved push of an exact Git delivery."),
        operation("review_reply", REPLY_TO_REVIEW_TOOL, "Queue an approved reply on a verified review comment."),
    )


def file_change_payload(change: WorkspaceAppliedFile) -> dict[str, JsonValue]:
    def image(value: tuple[str, int] | None) -> JsonValue:
        return None if value is None else {"sha256": value[0], "mode": value[1]}

    return {"path": change.path, "before": image(change.before), "after": image(change.after)}


def create_bundle_tools(
    *,
    inspect: Callable[[str, tuple[str, ...] | None, ToolExecContext], Mapping[str, JsonValue]],
    targets: Callable[[str], tuple[Path, ...]],
    apply: Callable[[str, ToolExecContext], ApplyResult],
) -> tuple[Tool, Tool]:
    schema: dict[str, JsonValue] = {
        "type": "object",
        "properties": {"bundle_id": {"type": "string", "pattern": "^[0-9a-f]{64}$"}},
        "required": ("bundle_id",), "additionalProperties": False,
    }
    inspect_schema: dict[str, JsonValue] = {**schema, "properties": {
        "bundle_id": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
        "paths": {
            "type": "array", "maxItems": 1000,
            "items": {"type": "string", "minLength": 1, "maxLength": 4096},
        },
    }}
    reading = frozenset({ToolEffect.READ_WORKSPACE})

    def resolve_inspect(values: Mapping[str, JsonValue]) -> ResolvedUse:
        return ResolvedUse(reading, (ToolTarget("workspace_bundle", cast(str, values["bundle_id"])),))

    def resolve_apply(values: Mapping[str, JsonValue]) -> ResolvedUse:
        try:
            paths = targets(cast(str, values["bundle_id"]))
        except DeliveryError as exc:
            raise ValueError(str(exc)) from exc
        return ResolvedUse(_REWIND_EFFECTS, (
            ToolTarget("workspace_bundle", cast(str, values["bundle_id"])),
            *(ToolTarget("path", str(path)) for path in paths),
        ))

    async def run_inspect(values: Mapping[str, JsonValue], context: ToolExecContext) -> ToolReturn:
        try:
            paths = cast("tuple[str, ...] | None", values.get("paths"))
            report = inspect(cast(str, values["bundle_id"]), paths, context)
        except (CheckpointError, DeliveryError, OSError, ValueError) as exc:
            return _delivery_result(
                INSPECT_BUNDLE_TOOL, ResultStatus.ERROR, str(exc), metadata={}, code="bundle_invalid",
            )
        summary = "\n".join((
            f"Bundle ID {report['bundle_id']}",
            f"Selected paths: {', '.join(cast(tuple[str, ...], report['bundle_paths']))}",
            str(report.get("diff_preview") or ""),
        ))
        return _delivery_result(INSPECT_BUNDLE_TOOL, ResultStatus.OK, summary, metadata=report)

    async def run_apply(values: Mapping[str, JsonValue], context: ToolExecContext) -> ToolReturn:
        try:
            report = apply(cast(str, values["bundle_id"]), context)
        except (CheckpointError, DeliveryError, OSError, ValueError) as exc:
            return _delivery_result(
                APPLY_BUNDLE_TOOL, ResultStatus.ERROR, str(exc), metadata={}, code="bundle_conflict",
            )
        metadata: dict[str, JsonValue] = {
            "bundle_id": report.bundle_id, "applied": tuple(report.applied), "conflicts": tuple(report.conflicts),
            "retained": dict(report.retained),
            "file_changes": tuple(file_change_payload(change) for change in report.file_changes),
        }
        if report.conflicts:
            return _delivery_result(
                APPLY_BUNDLE_TOOL, ResultStatus.ERROR, f"Workspace conflict on {', '.join(report.conflicts)}.",
                metadata=metadata, code="bundle_conflict",
            )
        return _delivery_result(
            APPLY_BUNDLE_TOOL, ResultStatus.OK, f"Applied {len(report.applied)} selected paths.", metadata=metadata,
        )

    return (
        Tool(
            ToolDefinition(
                INSPECT_BUNDLE_TOOL, "Inspect a recorded workspace bundle or select its paths.", inspect_schema,
            ),
            json_schema_input(inspect_schema), run_inspect, reading, resolve_inspect, idempotent=False,
            concurrency_safe=False, cancellation_mode=CancellationMode.COOPERATIVE,
            interrupt_behavior=InterruptBehavior.FINISH_CURRENT, timeout_seconds=120, max_model_output_bytes=24000,
        ),
        Tool(
            ToolDefinition(APPLY_BUNDLE_TOOL, "Apply an inspected workspace bundle after explicit approval.", schema),
            json_schema_input(schema), run_apply, _REWIND_EFFECTS, resolve_apply, idempotent=False,
            concurrency_safe=False, cancellation_mode=CancellationMode.COOPERATIVE,
            interrupt_behavior=InterruptBehavior.FINISH_CURRENT, timeout_seconds=120, max_model_output_bytes=16000,
            check_permission=explicit_approval,
        ),
    )


def _commit_result(result: DeliveryCommitResult) -> ToolReturn:
    preview = result.intent.preview
    metadata: dict[str, JsonValue] = {
        "workspace": preview.workspace, "target_ref": preview.target_ref, "commit_sha": result.intent.commit_sha,
        "preview_id": preview.preview_id, "tree": preview.tree, "changed_paths": preview.changed_paths,
        "base_sha": preview.base_sha, "observed_ref": result.observed_ref,
    }
    if result.status == "committed":
        return _delivery_result(
            COMMIT_CHANGES_TOOL, ResultStatus.OK,
            f"Committed {result.intent.commit_sha} to {preview.target_ref}.", metadata=metadata,
        )
    status = ResultStatus.OUTCOME_UNKNOWN if result.status == "unknown" else ResultStatus.ERROR
    return _delivery_result(
        COMMIT_CHANGES_TOOL, status, result.reason or "The ref update is unconfirmed.",
        metadata=metadata, code="delivery_conflict" if status == ResultStatus.ERROR else None,
    )


def create_commit_tools(
    *,
    preview: Callable[[str, str, str], DeliveryPreview],
    source_targets: Callable[[str, str, str], tuple[Path, ...]],
    commit_targets: Callable[[str, str, str], tuple[Path, ...]],
    commit: Callable[[int, str, str, str, str, str], DeliveryCommitResult],
    recover: Callable[[str], DeliveryCommitResult | None],
) -> tuple[Tool, Tool]:
    def schema(identity: str, *, pattern: str | None = None) -> dict[str, JsonValue]:
        field: dict[str, JsonValue] = {"type": "string", "minLength": 1}
        if pattern is not None:
            field["pattern"] = pattern
        return {
            "type": "object",
            "properties": {
                identity: field,
                "branch_name": {"type": "string", "minLength": 1, "maxLength": 240},
                "message": {"type": "string", "minLength": 1, "maxLength": 4000},
            },
            "required": (identity, "branch_name", "message"), "additionalProperties": False,
        }

    read_effects = frozenset({ToolEffect.READ_WORKSPACE})

    def arguments(values: Mapping[str, JsonValue], identity: str) -> tuple[str, str, str]:
        return cast(str, values[identity]), cast(str, values["branch_name"]), cast(str, values["message"])

    def paths_for(
        transform: Callable[[str, str, str], tuple[Path, ...]], values: Mapping[str, JsonValue], identity: str,
    ) -> tuple[ToolTarget, ...]:
        try:
            paths = transform(*arguments(values, identity))
        except DeliveryError as exc:
            raise ValueError(str(exc)) from exc
        return tuple(ToolTarget("path", str(path)) for path in paths)

    def resolve_preview(values: Mapping[str, JsonValue]) -> ResolvedUse:
        return ResolvedUse(read_effects, paths_for(source_targets, values, "source_turn_id"))

    def run_preview(values: Mapping[str, JsonValue], context: ToolExecContext) -> ToolReturn:
        try:
            view = preview(*arguments(values, "source_turn_id"))
        except DeliveryError as exc:
            return _delivery_result(PREVIEW_CHANGES_TOOL, ResultStatus.ERROR, str(exc), metadata={}, code="delivery")
        fields = asdict(view)
        return _delivery_result(
            PREVIEW_CHANGES_TOOL, ResultStatus.OK, json.dumps(fields, ensure_ascii=True),
            metadata=cast("Mapping[str, JsonValue]", fields),
        )

    def resolve_commit(values: Mapping[str, JsonValue]) -> ResolvedUse:
        paths = paths_for(commit_targets, values, "preview_id")
        return ResolvedUse(_REWIND_EFFECTS, (*paths, ToolTarget("git_ref", f"refs/heads/{values['branch_name']}")))

    def run_commit(values: Mapping[str, JsonValue], context: ToolExecContext) -> ToolReturn:
        turn, dispatch, descriptor = context.turn_id, context.dispatch_id, context.workspace_write_fd
        if turn is None or dispatch is None or descriptor is None:
            raise ValueError("commit requires an authorized workspace write dispatch")
        try:
            return _commit_result(commit(descriptor, turn, dispatch, *arguments(values, "preview_id")))
        except DeliveryConflictError as exc:
            return _delivery_result(
                COMMIT_CHANGES_TOOL, ResultStatus.ERROR, str(exc), metadata={}, code="delivery_conflict",
            )
        except DeliveryError as exc:
            return _delivery_result(
                COMMIT_CHANGES_TOOL, ResultStatus.ERROR, str(exc), metadata={}, code="delivery_unavailable",
            )

    def recover_commit(dispatch_id: str) -> ToolReturn | None:
        try:
            result = recover(dispatch_id)
        except DeliveryError:
            return None
        return _commit_result(result) if result is not None else None

    preview_schema, commit_schema = schema("source_turn_id"), schema("preview_id", pattern="^[0-9a-f]{64}$")
    return (
        Tool(
            definition=ToolDefinition(
                name=PREVIEW_CHANGES_TOOL,
                description="Preview the attributable file changes from a turn on a dedicated praxis/ Git branch.",
                input_schema=preview_schema,
            ),
            validate_input=json_schema_input(preview_schema), run=run_preview, static_effects=read_effects,
            resolve_use=resolve_preview, idempotent=True, concurrency_safe=False,
            cancellation_mode=CancellationMode.COOPERATIVE, interrupt_behavior=InterruptBehavior.FINISH_CURRENT,
            timeout_seconds=120.0, max_model_output_bytes=16000,
        ),
        Tool(
            definition=ToolDefinition(
                name=COMMIT_CHANGES_TOOL,
                description="Commit exactly a recorded and approved delivery preview to its dedicated praxis/ Git ref.",
                input_schema=commit_schema,
            ),
            validate_input=json_schema_input(commit_schema), run=run_commit, static_effects=_REWIND_EFFECTS,
            resolve_use=resolve_commit, idempotent=False, concurrency_safe=False,
            cancellation_mode=CancellationMode.COOPERATIVE, interrupt_behavior=InterruptBehavior.FINISH_CURRENT,
            timeout_seconds=120.0, max_model_output_bytes=16000, check_permission=explicit_approval,
            recover_result=recover_commit,
        ),
    )


def create_verify_tool(
    workspace: Path,
    *,
    load_check: Callable[[str], tuple[str, int, str]],
    bundle_baseline: Callable[[str], str],
    snapshot_current: Callable[[ToolExecContext, str | None], tuple[str, str]],
    open_candidate: Callable[[str, str, str | None, Path], AbstractContextManager[tuple[Path, str, str | None]]],
    current_version: Callable[[str, str, str | None], str | None],
    run_candidate: Callable[[Path, str, int, ToolExecContext], Awaitable[ToolReturn]],
    save_log: Callable[[bytes], str],
) -> Tool:
    schema: dict[str, JsonValue] = {
        "type": "object",
        "properties": {
            "check": {"type": "string", "minLength": 1, "maxLength": MAX_VERIFICATION_CHECK_NAME},
            "preview_id": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
            "checkpoint_id": {"type": "string", "pattern": "^[0-9a-f]{40}$"},
            "bundle_id": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
            "current": {"const": True},
            "source_turn_id": {"type": "string", "minLength": 1, "maxLength": 120},
        },
        "required": ("check",),
        "oneOf": tuple({"required": (key,)} for key in ("preview_id", "checkpoint_id", "bundle_id", "current")),
        "dependentRequired": {"source_turn_id": ("current",)},
        "additionalProperties": False,
    }
    effects = frozenset({ToolEffect.READ_WORKSPACE, ToolEffect.EXECUTE_PROCESS})

    def configuration(values: Mapping[str, JsonValue]) -> tuple[str, int, ToolTarget]:
        name = cast(str, values["check"])
        command, timeout, digest = load_check(name)
        return command, timeout, ToolTarget("verification_check", f"{name}:{digest}")

    def selection(values: Mapping[str, JsonValue]) -> tuple[str, str, str | None, ToolTarget]:
        selector = next(key for key in ("preview_id", "checkpoint_id", "bundle_id", "current") if key in values)
        source = values.get("source_turn_id")
        if source is not None and selector != "current":
            raise DeliveryConflictError("source_turn_id requires a current workspace snapshot")
        version = cast(str, source or "") if selector == "current" else cast(str, values[selector])
        baseline = bundle_baseline(version) if selector == "bundle_id" else None
        target = ToolTarget("verification_version", f"{selector}:{version}:{baseline or ''}")
        return selector, version, baseline, target

    def resolve(values: Mapping[str, JsonValue]) -> ResolvedUse:
        try:
            _, _, check = configuration(values)
            _, _, _, candidate = selection(values)
        except DeliveryError as exc:
            raise ValueError(str(exc)) from exc
        return ResolvedUse(effects, (ToolTarget("path", str(workspace)), check, candidate), process_isolated=True)

    async def run(values: Mapping[str, JsonValue], context: ToolExecContext) -> ToolReturn:
        spec, permissions, use = context.sandbox, context.permissions, context.resolved_use
        if spec is None or permissions is None or use is None:
            raise ValueError("verification requires an authorized isolated process dispatch")
        try:
            command, timeout, check = configuration(values)
            selector, version, bound_baseline, candidate_target = selection(values)
            if check not in use.targets or candidate_target not in use.targets:
                raise DeliveryConflictError("verification command or candidate changed before execution")
            source_turn_id = None
            if selector == "current":
                version, source_turn_id = snapshot_current(context, version or None)
            opened = open_candidate(selector, version, bound_baseline, Path(spec.scratch_dir))
            with opened as (candidate, tree, baseline):
                require_snapshot_access(permissions, workspace, candidate)
                command_result = await run_candidate(candidate, command, timeout, context)
        except (CheckpointError, DeliveryError, OSError) as exc:
            return _delivery_result(
                VERIFY_CHANGES_TOOL, ResultStatus.ERROR, str(exc), metadata={}, code="verification_unavailable",
            )
        observed = current_version(selector, version, baseline)
        try:
            _, _, observed_check = configuration(values)
        except DeliveryError:
            observed_check = None
        metadata: dict[str, JsonValue] = {
            "check": values["check"],
            "check_revision": check.value,
            "observed_check_revision": observed_check.value if observed_check is not None else None,
            "version": version,
            "tree": tree,
            "observed_version": observed,
            "selector": selector,
            "exit_code": command_result.evidence.get("exit_code"),
        }
        if selector == "bundle_id":
            identity = hashlib.sha256(f"{baseline}:{version}".encode()).hexdigest()
            metadata.update(
                bundle_id=version, baseline_checkpoint_id=baseline,
                baseline_tree=tree, tree=None, input_digest=identity,
            )
        elif source_turn_id is not None:
            metadata.update(source_turn_id=source_turn_id, baseline_checkpoint_id=baseline)
        log = command_result.output.get("text") if isinstance(command_result.output, Mapping) else None
        message = log if isinstance(log, str) else command_result.error.message if command_result.error else ""
        try:
            metadata["log_digest"] = save_log(message.encode("utf-8"))
        except OSError:
            metadata["log_unavailable"] = True
        succeeded = command_result.status == ResultStatus.OK and metadata["exit_code"] == 0
        if observed != version or observed_check != check:
            return _delivery_result(
                VERIFY_CHANGES_TOOL, ResultStatus.ERROR,
                "Workspace or check configuration changed during verification.",
                metadata=metadata, code="verification_stale",
            )
        return _delivery_result(
            VERIFY_CHANGES_TOOL,
            ResultStatus.OK if succeeded else ResultStatus.ERROR,
            message or ("Verification passed." if succeeded else "Verification failed."),
            metadata=metadata,
            code=None if succeeded else "verification_failed",
        )

    return Tool(
        definition=ToolDefinition(
            VERIFY_CHANGES_TOOL,
            "Run a locally configured check in an isolated copy of the current workspace, a Git preview, "
            "a checkpoint, or an inspected bundle. Set current=true to verify this Turn's live files. "
            "Live verification requires all unprotected workspace entries to be representable in the snapshot.",
            schema,
        ),
        validate_input=json_schema_input(schema), run=run, static_effects=effects, resolve_use=resolve,
        idempotent=False, concurrency_safe=False, cancellation_mode=CancellationMode.MANAGED_PROCESS,
        interrupt_behavior=InterruptBehavior.CANCEL, timeout_seconds=615.0, max_model_output_bytes=30000,
        check_permission=explicit_approval,
    )
