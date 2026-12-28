from __future__ import annotations

import ast
import configparser
import re
import subprocess
import tomllib
import zipfile
from pathlib import Path

import yaml

ROOT = Path(__file__).parents[2]
CI_WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"
PYPROJECT = ROOT / "pyproject.toml"


def _build_wheel(output_dir: Path) -> Path:
    subprocess.run(
        ["uv", "build", "--wheel", "--out-dir", str(output_dir)],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    wheels = sorted(output_dir.glob("*.whl"))
    assert len(wheels) == 1, f"expected exactly one wheel, found: {wheels}"
    return wheels[0]


def _wheel_members(wheel: Path) -> set[str]:
    with zipfile.ZipFile(wheel) as archive:
        return set(archive.namelist())


def _entry_point(wheel: Path, command: str) -> str:
    with zipfile.ZipFile(wheel) as archive:
        metadata_files = [name for name in archive.namelist() if name.endswith(".dist-info/entry_points.txt")]
        assert len(metadata_files) == 1, f"expected one entry_points.txt, found: {metadata_files}"
        parser = configparser.ConfigParser(interpolation=None)
        parser.read_string(archive.read(metadata_files[0]).decode("utf-8"))
    return parser["console_scripts"][command]


def test_production_code_has_no_retired_runtime_dependencies() -> None:
    assert not (ROOT / "agent_runtime").exists()
    for directory in ("praxis", "rag", "scripts", "praxis-workbench-preview/runtime"):
        for path in (ROOT / directory).rglob("*.py"):
            tree = ast.parse(path.read_bytes(), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    modules = [node.module or ""]
                elif isinstance(node, ast.Import):
                    modules = [alias.name for alias in node.names]
                else:
                    continue
                assert all(name.split(".")[0] != "agent_runtime" for name in modules), f"{path}:{node.lineno}"


def test_wheel_contains_runtime_and_excludes_legacy_agent(tmp_path: Path) -> None:
    wheel = _build_wheel(tmp_path)
    names = _wheel_members(wheel)
    legacy_agent_prefix = "rag/" + "agent/"

    assert "praxis/interfaces/cli/__main__.py" in names
    assert "praxis/core/discover_tools.return.schema.json" in names
    assert "praxis/tools/builtins/inspect_data_file.return.schema.json" in names
    assert "praxis/tools/builtins/program_worker.py" in names
    assert not any(name.startswith("agent_runtime/") for name in names)
    assert not any(name.startswith(legacy_agent_prefix) for name in names)
    assert _entry_point(wheel, "agent") == "praxis.interfaces.cli:app"


def test_ci_keeps_native_linux_and_macos_checks_required() -> None:
    config = yaml.safe_load(CI_WORKFLOW.read_text(encoding="utf-8"))
    jobs = config["jobs"]

    assert {"linux", "macos"} <= jobs.keys(), "CI must exercise both supported OS backends"
    assert jobs["linux"]["runs-on"] == "ubuntu-24.04"
    assert jobs["macos"]["runs-on"] == "macos-15"
    for name in ("linux", "macos"):
        job = jobs[name]
        assert not job.get("continue-on-error", False)
        assert "if" not in job, f"{name} must run for every PR, including shared protocol changes"
        assert all(not step.get("continue-on-error", False) for step in job["steps"])


def test_macos_ci_runs_real_sandbox_command_file_and_terminal_regressions() -> None:
    config = yaml.safe_load(CI_WORKFLOW.read_text(encoding="utf-8"))
    job = config["jobs"].get("macos")
    assert job is not None, "macOS must have a native regression job"
    workflow = "\n".join(step.get("run", "") for step in job["steps"])
    commands = re.sub(r"\s+", " ", workflow.replace("\\\n", " "))

    assert "test -x /usr/bin/sandbox-exec" in commands
    assert "/usr/bin/sandbox-exec -p" in commands
    assert "uv sync --locked" in commands
    assert "--all-extras" not in commands, "native regressions must not duplicate the heavy RAG/MLX install"
    assert "uv run pytest -q" in commands
    assert "uv run pytest -q tests/praxis praxis-workbench-preview/runtime" in commands
    assert "zsh praxis-workbench-preview/test-native.sh" in commands
    assert "swiftc -typecheck" in commands
    assert "-framework SwiftUI" in commands and "-framework AppKit" in commands
    assert "praxis-workbench-preview/Native/*.swift" in commands
    assert "-framework WebKit" not in commands


def test_linux_ci_runs_full_gates_then_smokes_installed_distributions() -> None:
    config = yaml.safe_load(CI_WORKFLOW.read_text(encoding="utf-8"))
    # Inspect executable step bodies rather than YAML formatting. Shell line
    # continuations and indentation do not change the installation contract.
    workflow = "\n".join(step.get("run", "") for step in config["jobs"]["linux"]["steps"])
    commands = re.sub(r"\s+", " ", workflow.replace("\\\n", " "))
    ordered_commands = [
        "uv sync --locked --all-extras",
        "uv run --all-extras ruff check .",
        "uv run --all-extras mypy",
        "uv run --all-extras lint-imports",
        "uv run --all-extras python scripts/sync_model_catalog.py --check",
        "uv run --all-extras python scripts/check_anti_patterns.py --praxis-only",
        "uv run --all-extras pytest -q",
        "bash scripts/agent_install_smoke.sh",
    ]

    cursor = -1
    for command in ordered_commands:
        cursor = commands.find(command, cursor + 1)
        assert cursor >= 0, f"missing or out-of-order CI command: {command}"

    assert "--chromium" in workflow
    smoke = (ROOT / "scripts/agent_install_smoke.sh").read_text(encoding="utf-8")
    assert 'uv build --python 3.12 --out-dir "$out/dist"' in smoke
    assert "uv export --locked --all-extras --no-dev --no-hashes --no-emit-project" in smoke
    assert "[[ ${#wheel[@]} -eq 1 && ${#sdist[@]} -eq 1 ]]" in smoke
    assert 'cd "$work/$profile/workspace"' in smoke
    assert 'uv venv --no-project --python 3.12 "$venv"' in smoke
    assert 'uv pip install --python "$python" --constraint "$out/constraints.txt" "$requirement"' in smoke
    assert '"$venv/bin/agent" --help' in smoke
    assert '"$venv/bin/agent" run --help' in smoke
    assert '"$venv/bin/rag" --help' in smoke
    assert 'verify wheel "${wheel[0]}" "${wheel[0]}"' in smoke
    assert 'verify sdist "${sdist[0]}" "${sdist[0]}"' in smoke
    assert 'verify rag "${wheel[0]}" "${wheel[0]}[rag]"' in smoke


def test_mypy_allows_the_platform_only_mlx_dependency_to_be_absent() -> None:
    config = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    ignored_modules = {
        module
        for override in config["tool"]["mypy"]["overrides"]
        if override.get("ignore_missing_imports") is True
        for module in override["module"]
    }

    assert {"mlx", "mlx.*"} <= ignored_modules


def test_distribution_has_no_langgraph_runtime_dependency() -> None:
    config = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    dependencies = tuple(config["project"]["dependencies"])
    lock = (ROOT / "uv.lock").read_text(encoding="utf-8")

    assert all("langgraph" not in dependency.lower() for dependency in dependencies)
    assert 'name = "langgraph"' not in lock
    assert 'name = "langgraph-checkpoint"' not in lock


def test_workbench_native_app_sources_and_runtime_packaging() -> None:
    app = ROOT / "praxis-workbench-preview"
    project = (app / "PraxisWorkbench.xcodeproj/project.pbxproj").read_text(encoding="utf-8")
    sources = [app / "App.swift", app / "RuntimeProcess.swift", *(app / "Native").glob("*.swift")]
    assert "com.apple.product-type.application" in project
    assert len(sources) > 2
    for source in sources:
        assert source.name in project
        assert "import WebKit" not in source.read_text(encoding="utf-8")
    build = (app / "build.sh").read_text(encoding="utf-8")
    assert "stage-runtime.sh" in project and "stage-runtime.sh" in build
    assert "Native/*.swift" in build and "Tests/" not in build
    assert not (app / "web").exists()
