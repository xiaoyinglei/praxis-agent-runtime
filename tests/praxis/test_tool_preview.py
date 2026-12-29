"""Offline CLI/SDK inspection must describe the real first request without starting it."""

import asyncio
import json
from dataclasses import asdict

import pytest
from typer.testing import CliRunner

import praxis
from praxis import composition
from praxis.adapters.models.base import to_openai_tools
from praxis.interfaces import sdk
from praxis.interfaces.cli import app
from tests.praxis.test_tool_discovery import RESP_DONE, Capture


@pytest.mark.parametrize(
    "mode,delivery,memory,program",
    [
        ("auto", False, False, False),
        ("full", False, True, False),
        ("auto", True, False, False),
        ("auto", True, False, True),
        ("full", True, True, True),
    ],
)
def test_preview_matches_first_model_request_and_never_opens_a_store(
    tmp_path, monkeypatch, mode, delivery, memory, program,
):
    def forbidden(*args, **kwargs):
        pytest.fail("preview must not open a database, probe the host or connect to a server")

    options = praxis.SessionOptions(
        tool_mode=mode, enable_delivery=delivery, enable_memory=memory, enable_program=program,
    )
    with monkeypatch.context() as guards:
        for dependency in (
            "Store",
            "probe_backend",
            "sweep",
            "_adapter_and_spec_from_registry",
            "connect_mcp_servers",
            "_host_hook_setup",
            "configured_approval_reviewer",
        ):
            guards.setattr(composition, dependency, forbidden)
        preview = asyncio.run(praxis.preview_tools(tmp_path, options=options))
        assert not (tmp_path / ".praxis").exists()
    assert preview.scope == "offline_initial"
    assert preview.tool_mode == mode
    assert preview.permission_mode == praxis.PermissionPolicy().approval
    assert ("read_memory" in preview.published) is memory
    assert ("preview_changes" in preview.published) is delivery
    assert "push_delivery" not in preview.published
    model = Capture(RESP_DONE)
    session = sdk.open_session(tmp_path, model, options=options)
    try:
        asyncio.run(session.submit("ready"))
        (first,) = model.sent
        assert tuple(tool.name for tool in first.tools) == preview.published
        wire = json.dumps(to_openai_tools(first.tools), ensure_ascii=False, separators=(",", ":")).encode()
        assert len(wire) == preview.openai_tool_bytes
        assert {row.name for row in preview.tools} == set(session.tools) | ({"discover_tools"} & set(preview.published))
        assert {row.name for row in preview.tools if row.published} == set(preview.published)
        assert all(row.revision for row in preview.tools if row.published)
    finally:
        asyncio.run(session.aclose())


def test_preview_respects_policy_before_search_and_does_not_execute_configured_checks(tmp_path):
    config = tmp_path / ".praxis"
    config.mkdir()
    (config / "delivery_checks.json").write_text(json.dumps({"checks": {"safe": {"command": "touch unexpected"}}}))
    policy = sdk.PermissionPolicy(tools=(sdk.ToolRule(pattern="web_search", decision="deny"),))
    query = "select:web_search,read,inspect_data_file"
    preview = asyncio.run(praxis.preview_tools(tmp_path, policy=policy, query=query, mode="ask"))
    assert preview.permission_mode == "ask"
    assert "verify_changes" in preview.published
    assert not (tmp_path / "unexpected").exists()
    assert {p.name for p in config.iterdir()} == {"delivery_checks.json"}
    assert "touch unexpected" not in repr(preview)
    rows = {entry.name: entry for entry in preview.tools}
    assert rows["read"].published and rows["read"].source == "builtin"
    assert rows["web_search"].reason == "policy_denied" and not rows["web_search"].published
    assert rows["inspect_data_file"].reason == "on_demand"
    assert preview.search.already_available == ("read",)
    assert preview.search.next_request == ("inspect_data_file",)
    assert preview.search.unmatched == ("web_search",)


def test_preview_cli_matches_sdk_and_redacts_unprobed_mcp_config(tmp_path, monkeypatch):
    root = tmp_path / "workspace"
    root.mkdir()
    path = tmp_path / "servers.yaml"
    path.write_text("""servers:
  - name: example
    enabled: true
    transport: http
    url: https://secret.invalid/mcp
    headers: {X-Token: sensitive}
    bearer_token_env_var: MISSING_ENV
  - name: local
    enabled: false
    command: "touch marker"
""")
    path.chmod(0o600)
    monkeypatch.setenv("PRAXIS_MCP_CONFIG", str(path))
    query = "查询CSV文件"
    result = CliRunner().invoke(app, ["tools", "preview", "--workspace", str(root), "--query", query, "--json"])
    assert result.exit_code == 0, (result.output, result.exception)
    data = json.loads(result.output)
    assert data == json.loads(json.dumps(asdict(asyncio.run(praxis.preview_tools(root, query=query)))))
    assert data["mcp_servers"] == [
        {"name": "example", "transport": "http", "state": "not_probed"},
        {"name": "local", "transport": "stdio", "state": "disabled"},
    ]
    assert all(word not in result.output for word in ("sensitive", "secret.invalid", "MISSING_ENV", "touch marker"))
    assert data["search"]["next_request"] == ["inspect_data_file"]
    assert list(root.iterdir()) == []


def test_preview_cli_text_and_pagination_use_discovery_limits(tmp_path):
    runner = CliRunner()
    command = ["tools", "preview", "--workspace", str(tmp_path)]
    text = runner.invoke(app, [*command, "--tool-mode", "full"])
    assert text.exit_code == 0 and "inspect_data_file" in text.output and "published" in text.output
    first = runner.invoke(app, [*command, "--query", "*", "--limit", "1", "--json"])
    assert first.exit_code == 0
    page = json.loads(first.output)["search"]
    assert page["next_offset"] == 1
    second = asyncio.run(praxis.preview_tools(tmp_path, query="*", offset=1, limit=1))
    assert list(second.search.next_request) != page["next_request"]
    for args in (["--query", "*", "--limit", "6"], ["--query", " "], ["--offset", "1"]):
        assert runner.invoke(app, [*command, *args]).exit_code == 3
    with pytest.raises(ValueError):
        asyncio.run(praxis.preview_tools(tmp_path, query="*", limit=True))
    assert not (tmp_path / ".praxis").exists()


@pytest.mark.parametrize(
    ("names", "reason"),
    [
        (("alpha", "alpha"), "duplicate MCP server"),
        (("read-files", "read_files"), "collide after normalization"),
        (("---",), "normalize to a non-empty value"),
    ],
)
def test_preview_rejects_the_same_conflicting_mcp_names_as_the_connected_session(tmp_path, monkeypatch, names, reason):
    from praxis.adapters.mcp.config import load_mcp_configs

    root = tmp_path / "workspace"
    root.mkdir()
    config = tmp_path / "mcp_servers.yaml"
    config.write_text(
        json.dumps(
            {
                "servers": [
                    {"name": name, "command": "example", "enabled": True, "allow_all_tools": True} for name in names
                ]
            }
        )
    )
    config.chmod(0o600)
    monkeypatch.setenv("PRAXIS_MCP_CONFIG", str(config))
    with pytest.raises(ValueError, match=reason):
        load_mcp_configs(root)
    with pytest.raises(ValueError, match=reason):
        asyncio.run(praxis.preview_tools(root))
    assert list(root.iterdir()) == []
