"""Human operations for workspace checkpoints and local delivery."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

import typer

from praxis.interfaces.sdk import (
    CheckpointError,
    CIRequest,
    ConversationBusy,
    DeliveryError,
    ItemKind,
    PublicationRequest,
    ReviewRequest,
    Session,
    TurnResult,
    TurnStatus,
    open_channels,
    open_session_controls,
    read_channel_configuration,
)

checkpoint_app = typer.Typer(help="Inspect and rewind workspace checkpoints.", no_args_is_help=True)
delivery_app = typer.Typer(help="Preview, verify and publish attributable workspace changes.", no_args_is_help=True)
_WORKSPACE = typer.Option(None, "--workspace", help="Workspace directory (default: cwd).")
_THREAD = typer.Option("default", "--thread", help="Thread that owns the source evidence.")
_DATABASE = typer.Option(None, "--db-path", help="Session database (default: workspace database).")
_JSON = typer.Option(False, "--json", help="Print structured output.")
_PREVIEW_ID = typer.Option(..., "--preview-id", help="Identifier from the corresponding preview command.")
_BRANCH = typer.Option(..., "--branch", help="Dedicated Git branch under praxis/.")
_MESSAGE = typer.Option(..., "--message", help="Exact commit message included in the preview.")
_VERIFY_PREVIEW = typer.Option(None, "--preview-id", help="Git delivery preview to verify.")
_VERIFY_CHECKPOINT = typer.Option(None, "--checkpoint-id", help="Shadow checkpoint to verify.")
_VERIFY_BUNDLE = typer.Option(None, "--bundle-id", help="Inspected workspace bundle to verify.")
_COMMIT_SHA = typer.Option(..., "--sha", help="Commit SHA from this thread's delivery receipt.")
_WAIT_CHECKS = typer.Option(False, "--wait", help="Wait on the existing CI watch.")
_CHECKS_TIMEOUT = typer.Option(60.0, "--timeout", min=0.0, max=900.0, help="Seconds to wait for observation.")


@contextmanager
def _controls(workspace: Path | None, thread: str, db_path: Path | None) -> Iterator[Session]:
    try:
        session = open_session_controls(workspace or Path.cwd(), thread_id=thread, db_path=db_path)
        try:
            yield session
        finally:
            session.close()
    except (CheckpointError, ConversationBusy, DeliveryError, OSError, ValueError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from None


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=True, sort_keys=True)


def echo_verification(result: TurnResult) -> None:
    if result.verification == "not_requested":
        return
    typer.echo(f"  verification: {result.verification}  checks: {', '.join(result.verification_checks)}")
    if result.verification_version:
        typer.echo(f"  checked version: {result.verification_version}")
    if result.verification_proof_ids:
        typer.echo(f"  receipts: {', '.join(result.verification_proof_ids)}")


def _operation_status(session: Session, result: TurnResult, json_output: bool) -> int:
    requests = {
        item.seq: item.payload
        for item in session.items()
        if item.kind == ItemKind.APPROVAL_REQUEST and item.turn_id == result.turn_id
    }
    approvals: list[dict[str, Any]] = []
    for approval in result.pending_approvals:
        payload = requests.get(approval.request_seq, {})
        arguments = payload.get("input")
        targets = payload.get("targets")
        approvals.append(
            {
                **asdict(approval),
                "input": dict(arguments) if isinstance(arguments, Mapping) else {},
                "targets": [dict(target) for target in targets if isinstance(target, Mapping)]
                if isinstance(targets, tuple)
                else [],
            }
        )
    if json_output:
        typer.echo(_json({
            "turn_id": result.turn_id, "status": result.status.value, "reason": result.reason,
            "output": result.output, "approvals": approvals, "unknown_calls": result.unknown_calls,
            "verification": result.verification, "verification_version": result.verification_version,
            "verification_checks": result.verification_checks, "verification_proof_ids": result.verification_proof_ids,
        }))
    else:
        typer.echo(f"turn {result.turn_id} {result.status.value}")
        echo_verification(result)
        if result.output:
            typer.echo(result.output)
        for request in approvals:
            typer.echo(_json(request))
            typer.echo(f"praxis resume {result.turn_id} --allow {request['call_id']}")
        if result.unknown_calls:
            typer.echo(f"outcome unknown: {', '.join(result.unknown_calls)}")
        elif result.reason and result.status is TurnStatus.FAILED:
            typer.echo(result.reason, err=True)
    if result.status is TurnStatus.PAUSED:
        return 2
    return 0 if result.status is TurnStatus.COMPLETED else 1


@checkpoint_app.command("list")
def checkpoint_list(
    workspace: Path | None = _WORKSPACE,
    thread: str = _THREAD,
    db_path: Path | None = _DATABASE,
    json_output: bool = _JSON,
) -> None:
    """List checkpoints owned by a thread."""
    with _controls(workspace, thread, db_path) as session:
        checkpoints = session.checkpoints()
    if json_output:
        typer.echo(_json([asdict(checkpoint) for checkpoint in checkpoints]))
    else:
        for checkpoint in checkpoints:
            typer.echo(f"{checkpoint.checkpoint_id} {checkpoint.trigger}")


@checkpoint_app.command("preview")
def checkpoint_preview(
    checkpoint_id: str,
    workspace: Path | None = _WORKSPACE,
    thread: str = _THREAD,
    db_path: Path | None = _DATABASE,
    json_output: bool = _JSON,
) -> None:
    """Record the current path changes that a rewind would make."""
    with _controls(workspace, thread, db_path) as session:
        preview = asyncio.run(session.checkpoint_preview(checkpoint_id))
    if json_output:
        typer.echo(_json(asdict(preview)))
    else:
        typer.echo(f"preview {preview.preview_id}")
        for change in preview.changes:
            typer.echo(f"  {change.path}")
        for conflict in preview.conflicts:
            typer.echo(f"  conflict {conflict}")


@checkpoint_app.command("rewind")
def rewind(
    checkpoint_id: str,
    preview_id: str = _PREVIEW_ID,
    workspace: Path | None = _WORKSPACE,
    thread: str = _THREAD,
    db_path: Path | None = _DATABASE,
    json_output: bool = _JSON,
) -> None:
    """Request approval to rewind the previewed workspace paths."""
    with _controls(workspace, thread, db_path) as session:
        result = asyncio.run(session.rewind(checkpoint_id, expected_preview_id=preview_id))
        raise typer.Exit(_operation_status(session, result, json_output))


@delivery_app.command("preview")
def delivery_preview(
    source_turn_id: str,
    branch: str = _BRANCH,
    message: str = _MESSAGE,
    workspace: Path | None = _WORKSPACE,
    thread: str = _THREAD,
    db_path: Path | None = _DATABASE,
    json_output: bool = _JSON,
) -> None:
    """Preview changes recorded by one source turn."""
    with _controls(workspace, thread, db_path) as session:
        preview = asyncio.run(
            session.commit_preview(source_turn_id=source_turn_id, branch_name=branch, message=message)
        )
    if json_output:
        typer.echo(_json(asdict(preview)))
    else:
        typer.echo(f"preview {preview.preview_id} for {preview.target_ref}")
        for path in preview.changed_paths:
            typer.echo(f"  {path}")
        for conflict in preview.conflicts:
            typer.echo(f"  conflict {conflict.path} ({conflict.reason})")
        if preview.diff_excerpt:
            typer.echo(preview.diff_excerpt)


@delivery_app.command("commit")
def commit(
    branch: str = _BRANCH,
    message: str = _MESSAGE,
    preview_id: str = _PREVIEW_ID,
    workspace: Path | None = _WORKSPACE,
    thread: str = _THREAD,
    db_path: Path | None = _DATABASE,
    json_output: bool = _JSON,
) -> None:
    """Request approval for the exact preview and ref update."""
    with _controls(workspace, thread, db_path) as session:
        result = asyncio.run(session.commit(message=message, branch_name=branch, expected_preview_id=preview_id))
        raise typer.Exit(_operation_status(session, result, json_output))


@delivery_app.command("verify")
def verify(
    check: str = typer.Option(..., "--check", help="Check from .praxis/delivery_checks.json."),
    preview_id: str | None = _VERIFY_PREVIEW,
    checkpoint_id: str | None = _VERIFY_CHECKPOINT,
    bundle_id: str | None = _VERIFY_BUNDLE,
    current: bool = typer.Option(False, "--current", help="Verify a fresh snapshot of the live workspace."),
    source_turn: str | None = typer.Option(None, "--source-turn", help="Credit a live check to this model Turn."),
    workspace: Path | None = _WORKSPACE,
    thread: str = _THREAD,
    db_path: Path | None = _DATABASE,
    json_output: bool = _JSON,
) -> None:
    """Run a configured check in a disposable snapshot of the selected version."""
    if sum(value is not None for value in (preview_id, checkpoint_id, bundle_id)) + int(current) != 1:
        raise typer.BadParameter("Select one of --current, --preview-id, --checkpoint-id, or --bundle-id.")
    if source_turn is not None and not current:
        raise typer.BadParameter("--source-turn requires --current.")
    with _controls(workspace, thread, db_path) as session:
        result = asyncio.run(session.verify_changes(
            check, preview_id=preview_id, checkpoint_id=checkpoint_id, bundle_id=bundle_id,
            current=current, source_turn_id=source_turn,
        ))
        raise typer.Exit(_operation_status(session, result, json_output))


@delivery_app.command("publication-preview")
def publication_preview(
    config: Path,
    branch: str = _BRANCH,
    commit_sha: str = _COMMIT_SHA,
    workspace: Path | None = _WORKSPACE,
    thread: str = _THREAD,
    db_path: Path | None = _DATABASE,
    json_output: bool = _JSON,
) -> None:
    """Prepare a push or pull request for the exact local delivery commit."""
    with _controls(workspace, thread, db_path) as session:
        request = PublicationRequest.model_validate_json(read_channel_configuration(config))
        result = asyncio.run(session.publication_preview(request, branch=branch, commit_sha=commit_sha))
        raise typer.Exit(_operation_status(session, result, json_output))


@delivery_app.command("push")
def push_delivery(
    preview_id: str = _PREVIEW_ID,
    workspace: Path | None = _WORKSPACE,
    thread: str = _THREAD,
    db_path: Path | None = _DATABASE,
    json_output: bool = _JSON,
) -> None:
    """Request explicit approval for the selected push preview."""
    with _controls(workspace, thread, db_path) as session:
        result = asyncio.run(session.push_delivery(preview_id))
        raise typer.Exit(_operation_status(session, result, json_output))


@delivery_app.command("open-pr")
def open_pr(
    preview_id: str = _PREVIEW_ID,
    workspace: Path | None = _WORKSPACE,
    thread: str = _THREAD,
    db_path: Path | None = _DATABASE,
    json_output: bool = _JSON,
) -> None:
    """Request explicit approval for the selected pull request preview."""
    with _controls(workspace, thread, db_path) as session:
        result = asyncio.run(session.open_pull_request(preview_id))
        raise typer.Exit(_operation_status(session, result, json_output))


@delivery_app.command("checks")
def checks(
    config: Path,
    wait: bool = _WAIT_CHECKS,
    timeout: float = _CHECKS_TIMEOUT,
    workspace: Path | None = _WORKSPACE,
    db_path: Path | None = _DATABASE,
) -> None:
    """Read exact CI evidence from an existing watch without starting a new poll."""
    channels = open_channels(workspace or Path.cwd(), db_path=db_path)
    try:
        request = CIRequest.model_validate_json(read_channel_configuration(config))
        if wait:
            observation = asyncio.run(channels.ci.wait_checks(request, deadline=time.monotonic() + timeout))
        else:
            observation = channels.ci.checks(request)
        typer.echo(_json(observation.public()))
    except KeyboardInterrupt:
        raise typer.Exit(130) from None
    except (OSError, ValueError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from None
    finally:
        channels.close()


@delivery_app.command("review")
def review(
    config: Path,
    workspace: Path | None = _WORKSPACE,
    db_path: Path | None = _DATABASE,
) -> None:
    """Read a signed review receipt and its position in the current diff, if proved."""
    channels = open_channels(workspace or Path.cwd(), db_path=db_path)
    try:
        request = ReviewRequest.model_validate_json(read_channel_configuration(config))
        typer.echo(_json(channels.reviews.observe(request).model_dump(mode="json")))
    except (OSError, ValueError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from None
    finally:
        channels.close()


@delivery_app.command("reply-review")
def reply_review(
    preview_id: str = _PREVIEW_ID,
    workspace: Path | None = _WORKSPACE,
    thread: str = _THREAD,
    db_path: Path | None = _DATABASE,
    json_output: bool = _JSON,
) -> None:
    """Request explicit approval for the selected anchored reply."""
    with _controls(workspace, thread, db_path) as session:
        result = asyncio.run(session.reply_to_review(preview_id))
        raise typer.Exit(_operation_status(session, result, json_output))
