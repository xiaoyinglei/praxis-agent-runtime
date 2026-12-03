from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import zipfile
from pathlib import Path

import yaml

from agent_runtime.core.llm_registry import ModelRegistry


def test_built_wheel_loads_complete_public_catalog_outside_repo(
    tmp_path: Path,
) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    dist_dir = tmp_path / "dist"
    dist_dir.mkdir()
    subprocess.run(
        ["uv", "build", "--wheel", "--out-dir", str(dist_dir)],
        cwd=repo_root,
        check=True,
        capture_output=True,
        text=True,
    )
    (wheel,) = sorted(dist_dir.glob("*.whl"))
    run_dir = tmp_path / "outside-repo"
    run_dir.mkdir()
    public_config = yaml.safe_load((repo_root / "configs/agent-models.yaml").read_text(encoding="utf-8"))
    snapshot = yaml.safe_load((repo_root / "configs/model-catalog.yaml").read_text(encoding="utf-8"))
    expected_runtime_config = ModelRegistry._load_yaml_file(repo_root / "configs/agent-models.yaml").model_dump(
        mode="json"
    )
    decoy_yaml = textwrap.dedent(
        """
        models:
          decoy/model:
            capability: chat
            provider: decoy
            protocol: openai_compatible
        defaults:
          primary_model: decoy/model
        """
    )
    decoy_dir = run_dir / "configs"
    decoy_dir.mkdir()
    for name in ("models.yaml", "agent-models.yaml"):
        (decoy_dir / name).write_text(decoy_yaml, encoding="utf-8")
    env = os.environ.copy()
    env.pop("RAG_AGENT_MODELS", None)
    env.pop("RAG_AGENT_MODELS_PATH", None)
    env["PRAXIS_MODEL_REGISTRY_PATH"] = str((tmp_path / "isolated-user-config" / "models.yaml").resolve())
    unpacked = tmp_path / "site-packages"
    with zipfile.ZipFile(wheel) as archive:
        archive.extractall(unpacked)
        assert "praxis/interfaces/cli/__main__.py" in archive.namelist()
        assert not any(
            name == "agent_runtime/agent.py" or name.startswith("agent_runtime/harness/") for name in archive.namelist()
        )
    (unpacked / "configs").mkdir()
    (unpacked / "configs/agent-models.yaml").write_text(decoy_yaml, encoding="utf-8")
    env["PYTHONPATH"] = str(unpacked)
    env["PRAXIS_TEST_EDITABLE_ROOT"] = str(repo_root)
    script = textwrap.dedent(
        """
        import json
        import os
        import sys
        from importlib.resources import files
        from importlib.util import find_spec
        from pathlib import Path

        editable_root = Path(os.environ["PRAXIS_TEST_EDITABLE_ROOT"]).resolve()
        sys.path[:] = [entry for entry in sys.path if Path(entry).resolve() != editable_root]

        import agent_runtime.core.llm_registry as registry_module
        import praxis

        model_registry = registry_module.ModelRegistry.from_env(str(Path("missing.env").resolve()))
        assert find_spec("agent_runtime.agent") is None
        assert find_spec("agent_runtime.harness") is None
        resources = files("agent_runtime").joinpath("_data")
        print(json.dumps({
            "praxis_file": praxis.__file__,
            "registry_file": registry_module.__file__,
            "runtime_config": registry_module.ModelRegistry._load_config().model_dump(mode="json"),
            "aliases": [model_registry.get_model_definition(name).model_id for name in model_registry.model_ids],
            "default": model_registry.default_model,
            "snapshot_loaded": resources.joinpath("model-catalog.yaml").is_file(),
        }))
        """
    )
    installed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=run_dir,
        env=env,
        capture_output=True,
        text=True,
    )
    assert installed.returncode == 0, installed.stdout + installed.stderr
    payload = json.loads(installed.stdout)
    assert Path(payload["praxis_file"]).is_relative_to(unpacked)
    assert Path(payload["registry_file"]).is_relative_to(unpacked)
    assert payload["runtime_config"] == expected_runtime_config
    assert payload["snapshot_loaded"]
    assert set(payload["aliases"]) == {
        model_id for model_id, model in snapshot["models"].items() if model["integration"] == "chat_completions"
    }
    assert payload["default"] == public_config["defaults"]["primary_model"]
