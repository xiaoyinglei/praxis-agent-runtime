"""Install and manage Praxis's first-party optional browser capability."""

from __future__ import annotations

import os
import sys
from collections.abc import Callable
from pathlib import Path

import click
import typer

from praxis.interfaces.sdk import BrowserPluginError, BrowserPluginStatus, browser_plugin_store

app = typer.Typer(help="Manage optional first-party plugins.", no_args_is_help=True)
# Playwright's stable Chrome channel resolves these exact system paths.
_CHROME_PATHS = {
    "darwin": Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
    "linux": Path("/opt/google/chrome/chrome"),
}
_PLUGIN = typer.Argument(click_type=click.Choice(["browser"]))
_STATUS_PLUGIN = typer.Argument("browser", click_type=click.Choice(["browser"]))
_ARCHIVE = typer.Option(
    None, "--from", exists=True, file_okay=True, dir_okay=False, readable=True,
    help="Install a trusted local Praxis browser companion ZIP.",
)


def _report(operation: Callable[[], BrowserPluginStatus]) -> None:
    try:
        result = operation()
    except (BrowserPluginError, OSError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from None
    if not result.installed:
        typer.echo("browser: not installed")
        return
    state = "enabled" if result.enabled else "disabled"
    typer.echo(f"browser: {state} ({result.version})")


@app.command()
def install(plugin: str = _PLUGIN, archive: Path | None = _ARCHIVE) -> None:
    """Install and enable browser from the matching Praxis release or a local archive."""
    _report(lambda: browser_plugin_store().install(archive))


@app.command()
def status(plugin: str = _STATUS_PLUGIN) -> None:
    """Show whether browser is installed and enabled for this user."""
    _report(lambda: browser_plugin_store().status())
    chrome = _CHROME_PATHS.get(sys.platform)
    if chrome is None:
        typer.echo("Google Chrome: system path check unavailable on this platform")
    elif chrome.is_file() and os.access(chrome, os.X_OK):
        typer.echo(f"Google Chrome: available at {chrome}")
    else:
        typer.echo(f"Install Google Chrome at {chrome} to use the browser plugin.")


@app.command()
def enable(plugin: str = _PLUGIN) -> None:
    """Enable an installed browser plugin."""
    _report(lambda: browser_plugin_store().enable())


@app.command()
def disable(plugin: str = _PLUGIN) -> None:
    """Disable browser. Active plugin sessions close on their next check."""
    _report(lambda: browser_plugin_store().disable())
