import asyncio
import os
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import yaml
from bridge import Bridge

from praxis.interfaces.sdk import ConnectionEntry, ModelConfigStore, ModelEntry, ModelSpec


@pytest.fixture
def source(tmp_path, monkeypatch):
    root = tmp_path / "workspace"
    root.mkdir()
    host = tmp_path / "host"
    host.mkdir()
    monkeypatch.setenv("PRAXIS_CONFIG_DIR", str(host))
    monkeypatch.delenv("PRAXIS_MODEL_REGISTRY_PATH", raising=False)
    monkeypatch.delenv("RAG_AGENT_MODELS_PATH", raising=False)
    monkeypatch.delenv("RAG_AGENT_MODELS", raising=False)
    (host / "models.yaml").write_text(
        """version: 2
revision: 1
default_model: chosen-personal
connections:
  personal-gateway:
    provider: openai_compatible
    provider_name: personal-gateway
    protocol: openai_compatible
    base_url: https://models.example.test/compatible/v1
    api_key_env: PERSONAL_TEST_KEY
models:
  chosen-personal:
    connection: personal-gateway
    remote_model_id: actual-remote-model
    context_window_tokens: 100000
    max_output_tokens: 4096
    supports_tools: true
""",
        encoding="utf-8",
    )
    store = ModelConfigStore()
    ollama = ConnectionEntry("my-ollama", "ollama", "http://127.0.0.1:11434", location="local")
    store.upsert_connection(ollama)
    store.upsert_model(ModelEntry(ModelSpec("registered-ollama"), ollama, 0))
    cloud = ConnectionEntry("my-cloud", "openai-compatible", "https://unavailable.example.test/v1", "MISSING_KEY")
    store.upsert_connection(cloud)
    store.upsert_model(ModelEntry(ModelSpec("registered-unavailable"), cloud, 0))
    store.close()
    bridge = Bridge(None)
    yield bridge, root, host
    bridge.temporary_config.cleanup()


def test_model_picker_reads_live_registries_and_reports_missing_credentials_without_exposing_values(source):
    bridge, root, _ = source
    with patch(
        "bridge.resolve_model_credential",
        side_effect=lambda name, endpoint: "opaque-value" if name == "PERSONAL_TEST_KEY" else None,
    ):
        rows = asyncio.run(bridge.handle({"op": "models", "workspace": str(root)}))
    by_id = {row["id"]: row for row in rows}
    assert by_id["chosen-personal"]["source"] == "personal"
    assert by_id["chosen-personal"]["available"]
    assert by_id["chosen-personal"]["is_default"]
    assert by_id["registered-ollama"]["available"]
    assert not by_id["registered-unavailable"]["available"]
    assert "deepseek-flash" in by_id and "kimi-k3" in by_id
    assert "opaque-value" not in str(rows) and "PERSONAL_TEST_KEY" not in str(rows)


def test_pick_uses_personal_alias_exact_connection_and_remote_model_without_registering_it(source):
    bridge, root, host = source
    original = (host / "models.yaml").read_bytes()

    def inspect_model(spec, credential, **kwargs):
        assert credential == "opaque-value"
        assert spec.model_id == "chosen-personal"
        assert spec.wire_model_id == "actual-remote-model"
        assert spec.base_url == "https://models.example.test/compatible/v1"
        assert spec.api_key_env == "PERSONAL_TEST_KEY"
        assert spec.max_output_tokens == 4096
        return "bound-client"

    with (
        patch("bridge.resolve_model_credential", return_value="opaque-value"),
        patch("bridge.model_from_spec", side_effect=inspect_model) as bind,
        patch("bridge.build_session", return_value="session") as build,
    ):
        assert bridge.model_session(root, "chosen", "ask", None, "chosen-personal", None) == "session"
    bind.assert_called_once()
    assert build.call_args.args == (root, "bound-client")
    assert not {"config_store", "model_api_key", "model"}.intersection(build.call_args.kwargs)
    assert (host / "models.yaml").read_bytes() == original
    store = ModelConfigStore()
    try:
        assert {m.spec.model_id for m in store.list_models()} == {"registered-ollama", "registered-unavailable"}
    finally:
        store.close()


def test_no_silent_provider_fallback_for_registered_direct_alias(source):
    bridge, root, _ = source
    store = ModelConfigStore()
    try:
        store.upsert_model(
            ModelEntry(ModelSpec("deepseek-flash"), store.get("registered-unavailable").connection, 0)
        )
    finally:
        store.close()
    with (
        patch("bridge.resolve_model_credential", return_value=None),
        patch.object(bridge, "direct_config") as direct,
    ):
        with pytest.raises(ValueError, match="凭据"):
            bridge.model_session(root, "chosen", "ask", None, "deepseek-flash", None)
        direct.assert_not_called()


def test_missing_optional_flash_reviewer_does_not_block_the_selected_model(source):
    bridge, root, _ = source
    with (
        patch("bridge.resolve_model_credential", return_value="opaque-value"),
        patch.object(bridge, "direct_config", side_effect=ValueError("No Flash credential")),
        patch("bridge.model_from_spec") as bind,
        patch("bridge.build_session") as open_selected,
    ):
        bridge.model_session(
            root, "chosen", "on-request", None, "chosen-personal", None, review_model="deepseek-flash"
        )
    assert bind.call_args.args[0].model_id == "chosen-personal"
    assert open_selected.call_args.args[1] is bind.return_value
    assert open_selected.call_args.kwargs["approval_reviewer"] is None


def test_workspace_or_installation_dotenv_supplies_only_the_selected_credentials(source, monkeypatch, tmp_path):
    bridge, root, _ = source
    installation = tmp_path / "installation-config"
    installation.mkdir()
    (installation / ".env").write_text("PERSONAL_TEST_KEY='installation-secret'\nOTHER_VALUE=unrelated\n")
    monkeypatch.setenv("PRAXIS_WORKBENCH_MODEL_CONFIG_ROOT", str(installation))
    monkeypatch.delenv("PERSONAL_TEST_KEY", raising=False)
    (root / ".env").write_text("PERSONAL_TEST_KEY='workspace-secret'\n")

    with (
        patch("bridge.resolve_model_credential", return_value=None),
        patch("bridge.model_from_spec") as bind,
        patch("bridge.build_session"),
    ):
        bridge.model_session(root, "chosen", "ask", None, "chosen-personal", None)
        assert bind.call_args.args[1] == "workspace-secret"
        (root / ".env").unlink()
        bridge.model_session(root, "chosen", "ask", None, "chosen-personal", None)
        assert bind.call_args.args[1] == "installation-secret"
        with patch("bridge.resolve_model_credential", return_value="stored-secret"):
            bridge.model_session(root, "chosen", "ask", None, "chosen-personal", None)
            assert bind.call_args.args[1] == "stored-secret"
    assert "PERSONAL_TEST_KEY" not in os.environ


def test_dotenv_is_not_forwarded_to_a_conflicting_endpoint_or_sourced_from_a_symlink(source, tmp_path):
    bridge, root, _ = source
    foreign = tmp_path / "unselected.env"
    foreign.write_text("PERSONAL_TEST_KEY='foreign-secret'\n")
    (root / ".env").symlink_to(foreign)
    with patch("bridge.resolve_model_credential", return_value=None):
        with pytest.raises(ValueError, match="凭据"):
            bridge.model_session(root, "chosen", "ask", None, "chosen-personal", None)
    (root / ".env").unlink()
    (root / ".env").write_text("PERSONAL_TEST_KEY='workspace-secret'\n")
    store = ModelConfigStore()
    try:
        foreign_connection = ConnectionEntry(
            "other", "openai-compatible", "https://other.example.test/v1", "PERSONAL_TEST_KEY"
        )
        store.upsert_connection(foreign_connection)
        store.upsert_model(ModelEntry(ModelSpec("other-registered"), foreign_connection, 0))
    finally:
        store.close()
    with patch("bridge.resolve_model_credential", return_value=None):
        for model in ("chosen-personal", "other-registered"):
            with pytest.raises(ValueError, match="凭据"):
                bridge.model_session(root, "chosen", "ask", None, model, None)


def test_explicit_dotenv_directory_survives_workspace_selection(source, tmp_path):
    bridge, root, _ = source
    directory = tmp_path / "old-config"
    directory.mkdir()
    (directory / ".env").write_text("PERSONAL_TEST_KEY=local-fixture\n")
    asyncio.run(bridge.handle({"op": "model-dotenv-select", "path": str(directory)}))
    with patch("bridge.resolve_model_credential", return_value=None):
        fresh = Bridge(None)
        info = asyncio.run(fresh.handle({"op": "model-dotenv-status", "workspace": str(root)}))
        assert info["selected_path"] == str(directory.resolve() / ".env")
        assert fresh.select_model(root, "chosen-personal")[1] == "local-fixture"
        with (
            patch("settings.model_adapter_for", return_value="adapter") as adapter,
            patch("settings.probe_model", return_value=SimpleNamespace(ok=True, detail=None, steps=["mock"])),
        ):
            tested = asyncio.run(fresh.handle({
                "op": "model-check-existing", "workspace": str(root), "model": "chosen-personal",
            }))
        assert adapter.call_args.args[0].base_url == "https://models.example.test/compatible/v1"
        assert adapter.call_args.args[1] == "local-fixture"
        assert tested == {"ok": True, "detail": "", "steps": ["mock"]}
        assert "local-fixture" not in str(fresh.model_rows(root))
        asyncio.run(fresh.handle({"op": "model-dotenv-clear"}))
        with pytest.raises(ValueError, match="凭据"):
            fresh.select_model(root, "chosen-personal")


def test_resume_reuses_historical_alias_and_refuses_a_changed_wire_model(source):
    bridge, root, _ = source
    turn = SimpleNamespace(binding={"model_alias": "chosen-personal", "model": "actual-remote-model"})
    controls = SimpleNamespace(status=lambda _: turn)
    with (
        patch("bridge.resolve_model_credential", return_value="opaque-value"),
        patch.object(bridge, "controls", return_value=nullcontext(controls)),
        patch("bridge.model_from_spec") as bind,
        patch("bridge.build_session") as session,
    ):
        bridge.model_session(root, "chosen", "ask", "historical", "a-selected-next-model", None)
        assert bind.call_args.args[0].model_id == "chosen-personal"
        assert session.call_args.args[1] is bind.return_value
        assert session.call_args.kwargs["resume_turn_id"] == "historical"
        session.reset_mock()
        bind.reset_mock()
        turn.binding["model"] = "different-remote-model"
        with pytest.raises(ValueError, match="供应商模型已变更"):
            bridge.model_session(root, "chosen", "ask", "historical", "a-selected-next-model", None)
        session.assert_not_called()
        turn.binding.update(model="actual-remote-model", model_endpoint_digest="different")
        with pytest.raises(ValueError, match="服务地址"):
            bridge.model_session(root, "chosen", "ask", "historical", "a-selected-next-model", None)
        session.assert_not_called()
        bind.assert_not_called()


@pytest.mark.parametrize("version", [1, 2])
def test_cli_import_matches_desktop_and_preserves_registered_default(source, monkeypatch, version):
    from typer.testing import CliRunner

    from praxis.interfaces.cli import app

    bridge, root, host = source
    monkeypatch.chdir(root)
    path = host / "models.yaml"
    data = yaml.safe_load(path.read_text())
    row = data["models"]["chosen-personal"]
    if version == 1:
        data["version"] = 1
        row.update(data.pop("connections")[row.pop("connection")])
    row.update(input_cost_per_1m=1.2345675, output_cost_per_1m=5, cache_read_cost_per_1m=0.2, cache_write_cost_per_1m=0)
    path.write_text(yaml.safe_dump(data))
    original = path.read_bytes()
    expected = bridge.model_catalog(root)[0]["chosen-personal"].entry
    assert expected.spec.cost.input_per_1m == 1234568
    runner = CliRunner()
    assert "chosen-personal" in runner.invoke(app, ["models", "catalog"]).stdout
    assert runner.invoke(app, ["models", "set-default", "registered-ollama"]).exit_code == 0
    args = ["models", "import", "chosen-personal"]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, (result.output, result.exception)
    assert runner.invoke(app, args).exit_code != 0
    selected, default = bridge.model_catalog(root)
    assert default == "registered-ollama"
    assert selected["chosen-personal"].source == "praxis"
    assert selected["chosen-personal"].entry.spec == expected.spec
    assert path.read_bytes() == original


@pytest.mark.parametrize("invalid", [
    "models: []\n",
    "models: {}\nmodels: {}\n",
    "models:\n  unsafe:\n    provider: ollama\n    context_window_tokens: 8192\n"
    "    defaults:\n      provider_options:\n        api_key: secret-value\n",
])
def test_bad_personal_catalog_cannot_change_registered_models(source, monkeypatch, invalid):
    from typer.testing import CliRunner

    from praxis.interfaces.cli import app

    bridge, root, host = source
    monkeypatch.chdir(root)
    (host / "models.yaml").write_text(invalid)
    result = CliRunner().invoke(app, ["models", "catalog"])
    assert result.exit_code != 0
    assert "secret-value" not in result.output
    entries, _ = bridge.model_catalog(root)
    assert "registered-ollama" in entries and "unsafe" not in entries
