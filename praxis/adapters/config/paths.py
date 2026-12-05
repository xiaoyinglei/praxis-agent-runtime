"""Paths for optional capabilities managed in the host configuration tree."""

from pathlib import Path

from praxis.protocol.floor import host_config_dir


def browser_plugin_dir() -> Path:
    return host_config_dir().absolute() / "plugins" / "browser"
