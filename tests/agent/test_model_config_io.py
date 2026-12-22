"""Behavior tests for read-only catalog path checks."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from praxis.adapters.config import catalog_io as model_config_io
from praxis.adapters.config.catalog_io import UntrustedConfigPathError, discover_git_worktree, validate_user_config_path


def _make_git_worktree(tmp_path: Path) -> Path:
    worktree = tmp_path / "project"
    worktree.mkdir()
    subprocess.run(
        ["git", "init", "-q", str(worktree)],
        check=True,
        capture_output=True,
        text=True,
    )
    return worktree


def _alternate_case_samefile(path: Path) -> Path:
    alternate = path.with_name(path.name.swapcase())
    if alternate.name == path.name or not alternate.exists() or not alternate.samefile(path):
        pytest.skip("filesystem is case-sensitive")
    return alternate



class TestDiscoverGitWorktree:
    def test_returns_resolved_workspace_when_not_in_git_repository(
        self, tmp_path: Path
    ) -> None:
        workspace = tmp_path / "ordinary"
        workspace.mkdir()

        assert discover_git_worktree(workspace) == workspace.resolve()

    def test_returns_git_top_level_for_nested_workspace(self, tmp_path: Path) -> None:
        worktree = _make_git_worktree(tmp_path)
        workspace = worktree / "apps" / "praxis"
        workspace.mkdir(parents=True)

        assert discover_git_worktree(workspace) == worktree.resolve()

    def test_raises_for_git_failure_other_than_not_a_repository(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        workspace = tmp_path / "ordinary"
        workspace.mkdir()

        def inaccessible_git(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
            return subprocess.CompletedProcess(
                args=["git"],
                returncode=128,
                stdout="",
                stderr="fatal: cannot access current directory: Permission denied",
            )

        monkeypatch.setattr(model_config_io.subprocess, "run", inaccessible_git)

        with pytest.raises(RuntimeError, match="cannot access current directory"):
            discover_git_worktree(workspace)

    def test_forces_c_locale_for_git_error_classification(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        workspace = tmp_path / "ordinary"
        workspace.mkdir()
        captured: dict[str, object] = {}

        def not_a_repository(*_args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
            captured.update(kwargs)
            return subprocess.CompletedProcess(
                args=["git"],
                returncode=128,
                stdout="",
                stderr="fatal: not a git repository",
            )

        monkeypatch.setattr(model_config_io.subprocess, "run", not_a_repository)

        assert discover_git_worktree(workspace) == workspace.resolve()
        environment = captured.get("env")
        assert isinstance(environment, dict)
        assert environment["LC_ALL"] == "C"


class TestValidateUserConfigPath:
    def test_allows_absolute_external_path(self, tmp_path: Path) -> None:
        workspace = tmp_path / "workspace"
        workspace.mkdir()
        external = tmp_path / "external" / "models.json"

        assert (
            validate_user_config_path(
                external,
                workspace=workspace,
                worktree=workspace,
            )
            == external.resolve()
        )

    def test_rejects_relative_path(self, tmp_path: Path) -> None:
        workspace = tmp_path / "workspace"
        workspace.mkdir()

        with pytest.raises(UntrustedConfigPathError, match="absolute"):
            validate_user_config_path(
                Path(".praxis/models.json"),
                workspace=workspace,
                worktree=workspace,
            )

    def test_rejects_tilde_path_before_expansion(self, tmp_path: Path) -> None:
        workspace = tmp_path / "workspace"
        workspace.mkdir()

        with pytest.raises(UntrustedConfigPathError, match="absolute"):
            validate_user_config_path(
                Path("~/models.json"),
                workspace=workspace,
                worktree=workspace,
            )

    def test_rejects_direct_workspace_path(self, tmp_path: Path) -> None:
        workspace = tmp_path / "workspace"
        workspace.mkdir()
        direct = workspace / ".praxis" / "models.json"

        with pytest.raises(UntrustedConfigPathError, match="workspace"):
            validate_user_config_path(
                direct,
                workspace=workspace,
                worktree=workspace,
            )

    def test_rejects_path_in_worktree_outside_nested_workspace(
        self, tmp_path: Path
    ) -> None:
        worktree = _make_git_worktree(tmp_path)
        workspace = worktree / "apps" / "praxis"
        workspace.mkdir(parents=True)
        shared = worktree / ".praxis" / "models.json"

        with pytest.raises(UntrustedConfigPathError, match="worktree"):
            validate_user_config_path(
                shared,
                workspace=workspace,
                worktree=worktree,
            )

    def test_rejects_symlink_resolving_into_workspace(self, tmp_path: Path) -> None:
        workspace = tmp_path / "workspace"
        workspace.mkdir()
        target = workspace / ".praxis" / "models.json"
        target.parent.mkdir()
        target.write_bytes(b"{}")
        alias = tmp_path / "workspace-link.json"
        alias.symlink_to(target)

        with pytest.raises(UntrustedConfigPathError, match="workspace"):
            validate_user_config_path(
                alias,
                workspace=workspace,
                worktree=workspace,
            )

    def test_rejects_symlink_resolving_elsewhere_in_worktree(self, tmp_path: Path) -> None:
        worktree = _make_git_worktree(tmp_path)
        workspace = worktree / "apps" / "praxis"
        workspace.mkdir(parents=True)
        target = worktree / ".praxis" / "models.json"
        target.parent.mkdir()
        target.write_bytes(b"{}")
        alias = workspace / "models-link.json"
        alias.symlink_to(target)

        with pytest.raises(UntrustedConfigPathError, match="worktree"):
            validate_user_config_path(
                alias,
                workspace=workspace,
                worktree=worktree,
            )

    def test_allows_symlink_resolving_outside_worktree(self, tmp_path: Path) -> None:
        workspace = tmp_path / "workspace"
        workspace.mkdir()
        external = tmp_path / "external" / "models.json"
        external.parent.mkdir()
        external.write_bytes(b"{}")
        alias = workspace / "models-link.json"
        alias.symlink_to(external)

        assert (
            validate_user_config_path(
                alias,
                workspace=workspace,
                worktree=workspace,
            )
            == external.resolve()
        )

    def test_rejects_case_variant_of_existing_workspace_target(
        self, tmp_path: Path
    ) -> None:
        workspace = tmp_path / "workspace"
        workspace.mkdir()
        target = workspace / "models.json"
        target.write_bytes(b"{}")
        alternate_workspace = _alternate_case_samefile(workspace)

        with pytest.raises(UntrustedConfigPathError, match="workspace"):
            validate_user_config_path(
                alternate_workspace / target.name,
                workspace=workspace,
                worktree=workspace,
            )

    def test_rejects_case_variant_of_uncreated_worktree_target(
        self, tmp_path: Path
    ) -> None:
        worktree = _make_git_worktree(tmp_path)
        workspace = worktree / "apps" / "praxis"
        workspace.mkdir(parents=True)
        alternate_worktree = _alternate_case_samefile(worktree)

        with pytest.raises(UntrustedConfigPathError, match="worktree"):
            validate_user_config_path(
                alternate_worktree / "new-config" / "models.json",
                workspace=workspace,
                worktree=worktree,
            )
