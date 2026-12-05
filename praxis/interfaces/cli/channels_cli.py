"""Configure provider sources and serve their signed webhook endpoint."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import typer
import uvicorn

from praxis.interfaces.channel_webhook import application
from praxis.interfaces.sdk import (
    ChannelConflictError,
    ChannelForbiddenError,
    ChannelRegistration,
    CIRequest,
    OutboxState,
    PublicationRequest,
    open_channels,
    read_channel_configuration,
)

app = typer.Typer(help="Manage authenticated GitHub and Feishu webhooks.", no_args_is_help=True)
sources = typer.Typer(help="Inspect, register or revoke a trusted source.", no_args_is_help=True)
outbox = typer.Typer(help="Inspect channel delivery and confirm an uncertain outcome.", no_args_is_help=True)
ci = typer.Typer(help="Observe CI for an exact GitHub pull request head.", no_args_is_help=True)
publication = typer.Typer(help="Prepare and approve exact GitHub publication effects.", no_args_is_help=True)
app.add_typer(sources, name="source")
app.add_typer(outbox, name="outbox")
app.add_typer(ci, name="ci")
app.add_typer(publication, name="publication")

_WORKSPACE = typer.Option(None, "--workspace", help="Workspace directory (default: cwd).")
_DB = typer.Option(None, "--db-path", help="Session database file (default: .praxis/praxis.sqlite).")


@ci.command("watch")
def watch_ci(config: Path, workspace: Path | None = _WORKSPACE, db_path: Path | None = _DB) -> None:
    """Register a finite observation using source_id, destination, principal, head_sha, and checks."""
    channels = open_channels(workspace or Path.cwd(), db_path=db_path)
    try:
        typer.echo(json.dumps(channels.ci.watch(CIRequest.model_validate_json(read_channel_configuration(config)))))
    except (ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from None
    finally:
        channels.close()


@ci.command("list")
def list_ci(workspace: Path | None = _WORKSPACE, db_path: Path | None = _DB) -> None:
    """Read the last committed evidence for each selected head without network requests."""
    channels = open_channels(workspace or Path.cwd(), db_path=db_path)
    try:
        typer.echo(json.dumps(channels.ci.list()))
    finally:
        channels.close()


@publication.command("prepare")
def prepare_publication(config: Path, workspace: Path | None = _WORKSPACE, db_path: Path | None = _DB) -> None:
    """Pin the current Git target for push, open_pr, or review_reply. Preparation does no remote I/O."""
    channels = open_channels(workspace or Path.cwd(), db_path=db_path)
    try:
        request = PublicationRequest.model_validate_json(read_channel_configuration(config))
        result = channels.publication.prepare(request)
        typer.echo(json.dumps(result))
    except (ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from None
    finally:
        channels.close()


@publication.command("approve")
def approve_publication(operation_id: str, workspace: Path | None = _WORKSPACE, db_path: Path | None = _DB) -> None:
    """Approve the displayed operation for the host to dispatch.

    GitHub creates pull requests by branch. Praxis checks the remote branch's SHA before
    creating it and leaves an inconsistent acknowledgment for read-only reconciliation.
    """
    channels = open_channels(workspace or Path.cwd(), db_path=db_path)
    try:
        typer.echo(json.dumps(channels.publication.approve(operation_id)))
    except (ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from None
    finally:
        channels.close()


@publication.command("list")
def list_publication(workspace: Path | None = _WORKSPACE, db_path: Path | None = _DB) -> None:
    """List prepared and approved publication operations without remote I/O."""
    channels = open_channels(workspace or Path.cwd(), db_path=db_path)
    try:
        typer.echo(json.dumps(channels.publication.list()))
    finally:
        channels.close()


@outbox.command("list")
def list_outbox(
    state: OutboxState | None = None,
    limit: int = typer.Option(100, min=1, max=500),
    workspace: Path | None = _WORKSPACE,
    db_path: Path | None = _DB,
) -> None:
    """List durable outcomes without sending or querying a provider."""
    channels = open_channels(workspace or Path.cwd(), db_path=db_path)
    try:
        typer.echo(json.dumps(channels.outbox.list(state=state, limit=limit)))
    finally:
        channels.close()


@outbox.command("confirm")
def confirm_outbox(
    operation_id: str,
    outcome: Literal["sent", "unsent"],
    remote_id: str | None = typer.Option(None),
    workspace: Path | None = _WORKSPACE,
    db_path: Path | None = _DB,
) -> None:
    """Record a separately verified outcome for an uncertain operation."""
    if (outcome == "sent") != (remote_id is not None):
        raise typer.BadParameter("a sent outcome requires --remote-id")
    channels = open_channels(workspace or Path.cwd(), db_path=db_path)
    try:
        channels.outbox.confirm(operation_id, remote_id=remote_id)
        typer.echo(json.dumps({"operation_id": operation_id, "confirmed": outcome}))
    except (ChannelConflictError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from None
    finally:
        channels.close()


@sources.command("register")
def register(config: Path, workspace: Path | None = _WORKSPACE, db_path: Path | None = _DB) -> None:
    """Register JSON containing source, routes with grants, and an execution ceiling.

    GitHub notifications require a token for the configured outbound principal.
    The host verifies the token's identity through GitHub's authenticated user API.
    """
    channels = open_channels(workspace or Path.cwd(), db_path=db_path)
    try:
        current = channels.register(ChannelRegistration.model_validate_json(read_channel_configuration(config)))
        typer.echo(json.dumps({
            "source_id": current.registration.source.source_id, "revision": current.revision,
            "enabled": current.enabled,
        }))
    except (OSError, ValueError, ChannelForbiddenError) as exc:
        raise typer.BadParameter(str(exc)) from None
    finally:
        channels.close()


@sources.command("list")
def list_sources(workspace: Path | None = _WORKSPACE, db_path: Path | None = _DB) -> None:
    """List registered source revisions and their routing configuration."""
    channels = open_channels(workspace or Path.cwd(), db_path=db_path)
    try:
        typer.echo(json.dumps([
            {"source_id": source.registration.source.source_id, "revision": source.revision,
             "enabled": source.enabled, "config": source.registration.model_dump(mode="json")}
            for source in channels.list_sources()
        ]))
    finally:
        channels.close()


@sources.command("revoke")
def revoke(source_id: str, workspace: Path | None = _WORKSPACE, db_path: Path | None = _DB) -> None:
    """Revoke a source and invalidate work from its previous revision."""
    channels = open_channels(workspace or Path.cwd(), db_path=db_path)
    try:
        revision = channels.revoke(source_id)
        typer.echo(json.dumps({"source_id": source_id, "revision": revision, "enabled": False}))
    except ChannelForbiddenError as exc:
        raise typer.BadParameter(str(exc)) from None
    finally:
        channels.close()


@app.command()
def serve(
    workspace: Path | None = _WORKSPACE,
    db_path: Path | None = _DB,
    port: int = typer.Option(8766, min=1, max=65535),
) -> None:
    """Serve POST /events/SOURCE_ID on loopback. Run the host separately to consume jobs.

    To steer, send /steer TURN_ID TEXT as an authorized principal on the
    audience of an active turn that originated from that source.
    """
    channels = open_channels(workspace or Path.cwd(), db_path=db_path)
    try:
        uvicorn.run(application(channels), host="127.0.0.1", port=port, access_log=False)
    finally:
        channels.close()
