"""Human commands for the detached Praxis worker."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import NoReturn

import click
import typer

from praxis.interfaces.host_process import HostPaths, host_status, launch_host, stop_host
from praxis.interfaces.sdk import HostJob

app = typer.Typer(help="Start, inspect or stop a detached worker for a session database.", no_args_is_help=True)

_WORKSPACE = typer.Option(None, "--workspace", help="Workspace directory (default: cwd).")
_DB = typer.Option(None, "--db-path", readable=False, help="Session database file (default: .praxis/praxis.sqlite).")
_MODEL = typer.Option(None, "--model", help="Registered model ID for this worker.")
_SCRIPTED = typer.Option(None, "--scripted", help="Scripted responses file for this worker.")
_SCRIPTED_DELAY = typer.Option(0.0, "--scripted-delay", min=0, max=60,
                               help="Delay each scripted model response, in seconds.")
_MEMORY = typer.Option(False, "--enable-memory", help="Generate workspace memory in the detached worker.")


def _report_failure(operation: str, result: Mapping[str, object]) -> NoReturn:
    cause = result.get("error_code") or "unknown failure"
    detail = result.get("message")
    suffix = f" ({detail})" if detail else ""
    typer.echo(f"error: worker {operation} failed: {cause}{suffix}. Inspect with praxis host status.", err=True)
    raise typer.Exit(1)


@app.command()
def start(
    workspace: Path | None = _WORKSPACE,
    db_path: Path | None = _DB,
    model: str | None = _MODEL,
    scripted: Path | None = _SCRIPTED,
    scripted_delay: float = _SCRIPTED_DELAY,
    enable_memory: bool = _MEMORY,
    tool_mode: str = typer.Option("auto", "--tool-mode", click_type=click.Choice(["auto", "full"])),
) -> None:
    """Start the worker and report its readiness."""
    if model is not None and scripted is not None:
        raise typer.BadParameter("Choose one of --model and --scripted.")
    if not math.isfinite(scripted_delay) or (scripted_delay and scripted is None):
        raise typer.BadParameter("--scripted-delay requires --scripted and a finite number.")
    root = workspace or Path.cwd()
    try:
        result = launch_host(
            HostPaths.resolve(root, db_path), root, model=model, scripted=scripted, scripted_delay=scripted_delay,
            enable_memory=enable_memory, tool_mode=tool_mode,
        )
    except OSError as exc:
        result = {"outcome": "error", "error_code": "launch_failed", "message": str(exc)}
    typer.echo(json.dumps(result))
    if result["outcome"] == "error":
        _report_failure("start", result)


@app.command("status")
def status_command(workspace: Path | None = _WORKSPACE, db_path: Path | None = _DB) -> None:
    """Report worker liveness and its last recorded exit."""
    typer.echo(json.dumps(host_status(HostPaths.resolve(workspace or Path.cwd(), db_path))))


@app.command()
def stop(workspace: Path | None = _WORKSPACE, db_path: Path | None = _DB) -> None:
    """Stop admitting jobs and wait for bounded worker cleanup."""
    result = stop_host(HostPaths.resolve(workspace or Path.cwd(), db_path))
    typer.echo(json.dumps(result))
    if result.get("error_code") in ("stop_timeout", "shutdown_timeout", "generation_changed"):
        _report_failure("stop", result)


def require_running_host(workspace: Path, db_path: Path) -> None:
    if host_status(HostPaths.resolve(workspace, db_path))["state"] != "running":
        typer.echo("error: no running worker; start it with praxis host start", err=True)
        raise typer.Exit(1)


def print_queued(job: HostJob) -> None:
    typer.echo(json.dumps({
        "job_id": job.job_id, "thread_id": job.thread_id, "turn_id": job.turn_id, "state": job.state,
    }))
