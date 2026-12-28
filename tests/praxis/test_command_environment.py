"""Verify the child environment and script execution through the shell."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from praxis.adapters.sandbox.base import probe_backend
from praxis.adapters.sandbox.compile import compile_sandbox, finalize_sandbox
from praxis.protocol.permission import PermissionContext
from praxis.protocol.policy import PermissionPolicy
from praxis.protocol.sandbox import SandboxSpec, ToolExecContext
from praxis.protocol.tools import (
    ResolvedUse,
    ToolEffect,
    ToolTarget,
)
from praxis.tools.builtins.child_env import child_env
from praxis.tools.builtins.command import create_bash_tool

_AVAILABLE = probe_backend()
_SECRET_VAR = "PRAXIS_TEST_SECRET"


def run(tool: Any, arguments: Mapping[str, Any], *, spec: SandboxSpec | None = None) -> Any:
    return asyncio.run(tool.run(arguments, ToolExecContext(sandbox=spec)))


def sandbox_spec(workspace: Path) -> SandboxSpec:
    context = PermissionContext(
        workspace=str(workspace),
        policy=PermissionPolicy(),
        mode="bypass",
    )
    use = ResolvedUse(
        effects=frozenset({ToolEffect.READ_WORKSPACE, ToolEffect.EXECUTE_PROCESS}),
        targets=(ToolTarget(kind="path", value=str(workspace)),),
    )
    return compile_sandbox(context, use, workspace)


def test_child_env_is_allowlist_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(_SECRET_VAR, "leak-me")
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    env = child_env(scratch, tmp_path)
    assert set(env) == {
        "PATH",
        "HOME",
        "TMPDIR",
        "TEMP",
        "TMP",
        "GIT_CONFIG_GLOBAL",
        "GIT_CONFIG_NOSYSTEM",
        "LC_ALL",
    }
    assert _SECRET_VAR not in env
    assert env["HOME"] == os.path.realpath(scratch)
    assert env["TMPDIR"] == os.path.realpath(scratch)
    assert env["TEMP"] == os.path.realpath(scratch)
    assert env["TMP"] == os.path.realpath(scratch)
    assert env["GIT_CONFIG_GLOBAL"] == "/dev/null"
    assert env["GIT_CONFIG_NOSYSTEM"] == "1"
    assert env["LC_ALL"] == "C"
    assert os.environ["PATH"] not in env["PATH"].split(os.pathsep)
    assert env["PATH"].split(os.pathsep) == [
        os.path.join(os.path.realpath(tmp_path), ".venv", "bin"),
        os.path.join(os.path.realpath(tmp_path), "node_modules", ".bin"),
        "/opt/homebrew/bin",
        "/usr/local/bin",
        "/usr/bin",
        "/bin",
        "/usr/sbin",
        "/sbin",
        "/Library/Developer/CommandLineTools/usr/bin",
    ]


def test_direct_path_has_no_host_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(_SECRET_VAR, "leak-me")
    bash = run(create_bash_tool(tmp_path), {"command": f"printenv {_SECRET_VAR}"})
    assert bash.evidence["exit_code"] != 0
    assert "leak-me" not in bash.output["text"]
    python = run(
        create_bash_tool(tmp_path),
        {"command": f"python3 -c \"import os; print(os.environ.get({_SECRET_VAR!r}))\""},
    )
    assert python.output["text"].strip() == "None"


@pytest.mark.skipif(not _AVAILABLE.available, reason="no sandbox backend")
def test_sandboxed_commands_cannot_read_host_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(_SECRET_VAR, "leak-me")
    workspace = tmp_path / "ws"
    workspace.mkdir()
    spec = sandbox_spec(workspace)
    try:
        bash = run(
            create_bash_tool(workspace),
            {"command": f"printenv {_SECRET_VAR}"},
            spec=spec,
        )
        assert bash.evidence["exit_code"] != 0
        assert "leak-me" not in bash.output["text"]
        python = run(
            create_bash_tool(workspace),
            {"command": f"python3 -c \"import os; print(os.environ.get({_SECRET_VAR!r}))\""},
            spec=spec,
        )
        assert python.evidence["exit_code"] == 0
        assert python.output["text"].strip() == "None"
    finally:
        finalize_sandbox(spec, workspace)


@pytest.mark.skipif(not _AVAILABLE.available, reason="no sandbox backend")
def test_sandboxed_minimal_path_keeps_toolchain(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    spec = sandbox_spec(workspace)
    try:
        result = run(
            create_bash_tool(workspace),
            {"command": "python3 --version && git --version"},
            spec=spec,
        )
        assert result.evidence["exit_code"] == 0, result.output["text"]
        assert "Python 3" in result.output["text"]
        assert "git version" in result.output["text"]
    finally:
        finalize_sandbox(spec, workspace)


@pytest.mark.skipif(not _AVAILABLE.available, reason="no sandbox backend")
def test_script_uses_workspace_toolchain_under_real_sandbox(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    project_bin = workspace / ".venv" / "bin"
    project_bin.mkdir(parents=True)
    shim = project_bin / "python3"
    shim.write_text("#!/bin/sh\necho project-python\nexec /usr/bin/python3 \"$@\"\n")
    shim.chmod(0o755)
    (workspace / "show.py").write_text("print('script ran')\n")
    spec = sandbox_spec(workspace)
    try:
        result = run(create_bash_tool(workspace), {"command": "python3 show.py"}, spec=spec)
        assert result.evidence["exit_code"] == 0, result.output["text"]
        assert result.output["text"].splitlines() == ["project-python", "script ran"]
    finally:
        finalize_sandbox(spec, workspace)


@pytest.mark.skipif(not _AVAILABLE.available, reason="no sandbox backend")
def test_sandboxed_git_cannot_read_host_global_config(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    spec = sandbox_spec(workspace)
    try:
        result = run(
            create_bash_tool(workspace),
            {
                "command": (
                    "echo GIT_CONFIG_GLOBAL=$GIT_CONFIG_GLOBAL; "
                    "git config --global --list"
                )
            },
            spec=spec,
        )
        text = result.output["text"]
        lines = [line for line in text.splitlines() if line]
        assert "GIT_CONFIG_GLOBAL=/dev/null" in lines
        # HOME=scratch already prevents reading the host ~/.gitconfig; the
        # GIT_CONFIG_* keys are defense in depth for any HOME override. The
        # host's global config has user.name etc., so an empty --list proves
        # no host config leaked.
        assert not any(
            line.startswith(("user.", "color.", "core.", "init.")) for line in lines
        )
    finally:
        finalize_sandbox(spec, workspace)
