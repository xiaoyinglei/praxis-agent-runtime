"""Public options and the persisted result use the same execution path as the CLI."""

import asyncio
import inspect
from pathlib import Path
from typing import get_args, get_type_hints

import pytest
from typer.testing import CliRunner

import praxis
from praxis.interfaces import sdk
from praxis.interfaces.cli import app


def test_public_controls_describe_only_supported_operations(tmp_path: Path) -> None:
    controls_type, = get_args(get_type_hints(praxis.open_controls)["return"])
    assert controls_type is praxis.SessionControls
    for name in ("submit", "submit_draft", "adapter", "drive_owned", "set_permission_mode"):
        assert not hasattr(controls_type, name)
    for name in ("result", "record_approval", "request_cancel", "steer", "commit_preview", "commit", "resume"):
        assert hasattr(controls_type, name)

    with praxis.open_controls(tmp_path) as controls:
        assert isinstance(controls, praxis.Session)
        assert controls.thread_id == "default"
        assert controls.items() == []
        for name, method in vars(controls_type).items():
            if name.startswith("_") or not inspect.isfunction(method):
                continue
            implementation = getattr(type(controls), name)
            assert inspect.iscoroutinefunction(implementation) == inspect.iscoroutinefunction(method)
            signature = inspect.signature(implementation)
            for param in inspect.signature(method).parameters.values():
                assert signature.parameters[param.name].kind == param.kind
        # A type annotation cannot enforce authority when the caller bypasses it.
        with pytest.raises(ValueError, match="control"):
            asyncio.run(controls.submit("do not execute"))
        assert controls.turns() == []


def test_sdk_budget_survives_reopen_and_cli_extension(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real = sdk.build_session

    def scripted(workspace, adapter=None, **kwargs):
        return real(workspace, adapter or sdk.ScriptedAdapter([]), **kwargs)

    monkeypatch.setattr(sdk, "build_session", scripted)
    options = praxis.SessionOptions(budget=praxis.Limits(steps=0))

    async def submit():
        async with praxis.open_session(tmp_path, options=options) as session:
            return await session.submit("Hello")

    live = asyncio.run(submit())
    assert live.budget_dimension == "steps"
    with praxis.open_controls(tmp_path, turn_id=live.turn_id) as controls:
        assert controls.result(live.turn_id) == live
    runner = CliRunner()
    status = runner.invoke(app, ["status", live.turn_id, "--workspace", str(tmp_path)])
    assert status.exit_code == 0 and "--extend-steps" in status.output, status.output
    script = tmp_path / "answer.json"
    script.write_text('[{"content":"Hello back"}]')
    result = runner.invoke(app, [
        "resume", live.turn_id, "--workspace", str(tmp_path), "--scripted", str(script), "--extend-steps", "1",
    ])
    assert result.exit_code == 0 and "Hello back" in result.output, result.output
    with praxis.open_controls(tmp_path, turn_id=live.turn_id) as controls:
        done = controls.result(live.turn_id)
        assert done.status == "completed" and done.budget_dimension is None
        assert done.verification == "not_requested" and not done.verification_proof_ids
        assert not done.children_summary and not done.pending_resolutions
        assert done.output == "Hello back"


@pytest.mark.parametrize("invalid", [True, -1, 1.5])
def test_invalid_budget_is_rejected_before_open(invalid) -> None:
    with pytest.raises(ValueError, match="steps"):
        praxis.SessionOptions(budget=praxis.Limits(steps=invalid))


@pytest.mark.parametrize("mode", ["auto", "full"])
def test_public_sdk_tool_mode_survives_resume(tmp_path: Path, monkeypatch, mode: str) -> None:
    real = sdk.build_session

    def scripted(workspace, adapter=None, **kwargs):
        return real(workspace, adapter or sdk.ScriptedAdapter([]), **kwargs)

    monkeypatch.setattr(sdk, "build_session", scripted)
    options = praxis.SessionOptions(budget=praxis.Limits(steps=0), tool_mode=mode)

    async def check():
        async with praxis.open_session(tmp_path, options=options) as session:
            paused = await session.submit("test")
            assert session.status(paused.turn_id).binding["enable_subagents"] is True
        async with praxis.open_session(tmp_path, resume_turn_id=paused.turn_id) as reopened:
            assert reopened.tool_mode == mode
            assert "spawn_subagent" in reopened._tools
            assert not reopened.resume_requires_reassembly(paused.turn_id)

    asyncio.run(check())


def test_invalid_tool_mode_rejected_before_submission() -> None:
    with pytest.raises(ValueError, match="tool_mode"):
        praxis.SessionOptions(tool_mode="invalid")
    for command in (["run", "test"], ["chat"], ["host", "start"]):
        result = CliRunner().invoke(app, [*command, "--tool-mode", "invalid"])
        assert result.exit_code != 0 and "--tool-mode" in result.output


def test_legacy_builder_name_remains_an_alias() -> None:
    assert sdk.open_session is sdk.build_session
    assert praxis.open_session is not sdk.build_session


def test_connected_session_passes_one_options_value_to_the_builder(tmp_path: Path, monkeypatch) -> None:
    options = praxis.SessionOptions(
        budget=praxis.Limits(steps=0), tool_mode="full", enable_program=True, enable_delivery=True,
    )
    seen = []
    build = sdk.build_session

    def observe(*args, **kwargs):
        seen.append(kwargs)
        return build(*args, **kwargs)

    async def check():
        session, _ = await sdk.open_connected_session(
            tmp_path, adapter=sdk.ScriptedAdapter([]), thread_id="test", options=options,
        )
        try:
            assert len(seen) == 1 and seen[0].get("options") is options
            assert not set(options.__dataclass_fields__).intersection(seen[0])
            paused = await session.submit("inspect")
            binding = session.status(paused.turn_id).binding
            assert binding["enable_program"] and binding["enable_delivery"]
            assert binding["budget"]["steps"] == 0 and binding["tool_mode"] == "full"
            assert options.budget == praxis.Limits(steps=0)
        finally:
            await session.aclose()

    monkeypatch.setattr(sdk, "build_session", observe)
    asyncio.run(check())


def test_builder_has_one_source_for_session_options(tmp_path: Path) -> None:
    parameters = inspect.signature(sdk.build_session).parameters
    assert not set(praxis.SessionOptions.__dataclass_fields__).intersection(parameters)
    assert "max_steps" not in parameters
    assert not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in parameters.values())
    options = praxis.SessionOptions(budget=praxis.Limits(steps=3))
    with pytest.raises(TypeError, match="max_steps"):
        sdk.build_session(tmp_path, sdk.ScriptedAdapter([]), options=options, max_steps=1)
    assert not (tmp_path / ".praxis").exists()


def test_public_session_signature_keeps_model_and_options_explicit() -> None:
    parameters = inspect.signature(praxis.open_session).parameters
    assert tuple(parameters) == (
        "workspace", "thread_id", "model", "scripted", "db_path", "policy", "mode", "resume_turn_id", "options",
    )
    assert parameters["workspace"].default == "."
    for name, parameter in parameters.items():
        if name != "workspace":
            assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
            assert parameter.default is None


def test_explicitly_disabled_reviewer_does_not_consult_host_defaults(tmp_path: Path, monkeypatch) -> None:
    from praxis import composition

    def unexpected_lookup(*args, **kwargs):
        pytest.fail("the caller explicitly disabled automatic review")

    monkeypatch.setattr(composition, "configured_approval_reviewer", unexpected_lookup)
    session = sdk.build_session(tmp_path, sdk.ScriptedAdapter([]), approval_reviewer=None)
    session.close()


def test_invalid_host_hooks_fail_before_workspace_recovery(tmp_path: Path, monkeypatch) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    config = tmp_path / "hooks.json"
    config.write_text("{", encoding="utf-8")
    monkeypatch.setenv("PRAXIS_HOOKS_CONFIG", str(config))

    with pytest.raises(ValueError, match="valid JSON"):
        sdk.build_session(workspace, sdk.ScriptedAdapter([]))
    assert not (workspace / ".praxis").exists()


def test_root_builder_cannot_set_child_authority_or_resource_ownership() -> None:
    parameters = inspect.signature(sdk.build_session).parameters
    assert not {
        "_child_spawn", "parent_tools", "child_workspace_mode", "ceilings",
        "run_sweep", "consume_memory", "config_store", "model_api_key", "unit_costs",
    }.intersection(parameters)
