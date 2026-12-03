"""Browser companion publication and activation through the host-wide store."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import stat
import subprocess
import sys
import sysconfig
from pathlib import Path
from zipfile import ZipFile, ZipInfo

import pytest

from praxis.adapters.browser_plugin import install

_REQUIRED = (
    "playwright/async_api/__init__.py",
    "playwright/driver/node",
    "playwright/driver/package/cli.js",
    "pyee/__init__.py",
    "greenlet/__init__.py",
    f"greenlet/_greenlet{sysconfig.get_config_var('EXT_SUFFIX')}",
    "typing_extensions.py",
    "node_modules/@playwright/mcp/cli.js",
    "node_modules/playwright/package.json",
    "node_modules/playwright-core/package.json",
)


def _archive(
    path: Path,
    *,
    override: dict[str, object] | None = None,
    extra_file: str | None = None,
    omit: str | None = None,
) -> Path:
    architecture = {"aarch64": "arm64"}.get(platform.machine(), platform.machine())
    manifest = {
        "schema": 1,
        "name": "browser",
        "version": "0.1.1",
        "platform": f"{sys.platform}-{architecture}",
        "python": f"cp{sys.version_info.major}{sys.version_info.minor}",
        **(override or {}),
    }
    with ZipFile(path, "w") as archive:
        archive.writestr("manifest.json", json.dumps(manifest))
        for name in _REQUIRED:
            if name != omit:
                member = ZipInfo(f"site-packages/{name}")
                member.create_system = 3
                permissions = 0o755 if name == "playwright/driver/node" else 0o644
                member.external_attr = (stat.S_IFREG | permissions) << 16
                archive.writestr(member, "fixture")
        if extra_file is not None:
            archive.writestr(extra_file, "escape")
    return path


def test_install_disable_and_enable_are_visible_to_a_second_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PRAXIS_CONFIG_DIR", str(tmp_path / "config"))
    store = install.browser_plugin_store()
    assert store.status() == install.BrowserPluginStatus(False, False)
    assert store.enabled_dependency_path() is None

    local = _archive(tmp_path / "browser.zip")
    installed = store.install(local)
    assert installed.installed and installed.enabled and installed.version == "0.1.1"
    assert installed.dependency_path is not None
    assert os.access(installed.dependency_path / "playwright/driver/node", os.X_OK)

    assert not store.disable().enabled
    command = [
        sys.executable,
        "-c",
        "from praxis.adapters.browser_plugin.install import browser_plugin_store; "
        "print(browser_plugin_store().enabled_dependency_path())",
    ]
    assert subprocess.check_output(command, text=True).strip() == "None"
    assert store.enable() == installed
    assert subprocess.check_output(command, text=True).strip() == str(installed.dependency_path)
    assert store.install(local) == installed
    assert len(list((tmp_path / "config/plugins/browser/packages").iterdir())) == 1


@pytest.mark.parametrize(
    ("override", "extra_file", "omit", "message"),
    [
        ({"platform": "darwin-wrong"}, None, None, "platform"),
        ({"python": "cp311"}, None, None, "Python"),
        ({}, "site-packages/../../escaped", None, "member"),
        ({}, "site-packages/PLAYWRIGHT/duplicate", None, "member"),
        ({}, None, "node_modules/@playwright/mcp/cli.js", "missing"),
    ],
)
def test_invalid_update_preserves_existing_payload_and_activation(
    tmp_path: Path,
    override: dict[str, object],
    extra_file: str | None,
    omit: str | None,
    message: str,
) -> None:
    store = install.BrowserPluginStore(tmp_path / "state")
    previous = store.install(_archive(tmp_path / "valid.zip"))
    invalid = _archive(tmp_path / "invalid.zip", override=override, extra_file=extra_file, omit=omit)
    with pytest.raises(install.BrowserPluginError, match=message):
        store.install(invalid)
    assert store.status() == previous
    assert not (tmp_path / "state/escaped").exists()


def test_download_requires_fixed_release_assets_and_rejects_wrong_checksum(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    incoming = _archive(tmp_path / "browser.zip")
    checksum = hashlib.sha256(incoming.read_bytes()).hexdigest()
    urls: list[str] = []
    expected = "0" * 64

    def retrieve(url, output, limit):
        urls.append(url)
        if url.endswith(".sha256"):
            output.write(f"{expected}  {install.browser_asset_name()}\n".encode())
        else:
            output.write(incoming.read_bytes())

    monkeypatch.setattr(install, "_retrieve", retrieve)
    monkeypatch.setattr(install, "version", lambda _name: "0.1.1")
    store = install.BrowserPluginStore(tmp_path / "state")
    with pytest.raises(install.BrowserPluginError, match="SHA-256"):
        store.install()
    assert store.enabled_dependency_path() is None
    base_url = "https://github.com/xiaoyinglei/praxis-agent-runtime/releases/download/v0.1.1/"
    assert urls == [base_url + install.browser_asset_name() + ".sha256", base_url + install.browser_asset_name()]
    expected = checksum
    assert store.install().enabled


def test_broken_state_fails_closed_without_silently_hiding_status_error(tmp_path: Path) -> None:
    state = tmp_path / "state"
    store = install.BrowserPluginStore(state)
    store.install(_archive(tmp_path / "browser.zip"))
    (state / "state.json").write_text('{"digest":"../../outside","enabled":true}', encoding="utf-8")
    assert store.enabled_dependency_path() is None
    with pytest.raises(install.BrowserPluginError, match="state"):
        store.status()


def test_plugin_cli_reports_public_lifecycle_and_install_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    from praxis.interfaces.cli import app

    monkeypatch.setenv("PRAXIS_CONFIG_DIR", str(tmp_path / "config"))
    cli = CliRunner()
    result = cli.invoke(app, ["plugin", "status", "browser"])
    assert result.exit_code == 0, result.output
    assert "browser: not installed" in result.output
    result = cli.invoke(app, ["plugin", "enable", "browser"])
    assert result.exit_code == 1, result.output
    assert "browser plugin is not installed" in result.output
    result = cli.invoke(app, ["plugin", "install", "other"])
    assert result.exit_code == 3, result.output
    artifact = _archive(tmp_path / "browser.zip")
    result = cli.invoke(app, ["plugin", "install", "browser", "--from", str(artifact)])
    assert result.exit_code == 0, result.output
    assert "browser: enabled (0.1.1)" in result.output
    result = cli.invoke(app, ["plugin", "disable", "browser"])
    assert result.exit_code == 0, result.output
    assert "browser: disabled (0.1.1)" in result.output


def test_status_reports_system_chrome_without_launching_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from typer.testing import CliRunner

    from praxis.interfaces.cli import app, plugin_cli

    monkeypatch.setenv("PRAXIS_CONFIG_DIR", str(tmp_path / "config"))
    chrome = tmp_path / "Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    monkeypatch.setitem(plugin_cli._CHROME_PATHS, sys.platform, chrome)
    cli = CliRunner()

    result = cli.invoke(app, ["plugin", "status", "browser"])
    assert result.exit_code == 0, result.output
    assert f"Install Google Chrome at {chrome}" in result.output

    chrome.parent.mkdir(parents=True)
    chrome.write_text("this file would fail to launch")
    chrome.chmod(0o700)
    result = cli.invoke(app, ["plugin", "status", "browser"])
    assert result.exit_code == 0, result.output
    assert f"Google Chrome: available at {chrome}" in result.output
