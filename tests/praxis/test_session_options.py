"""Public options and the persisted result use the same execution path as the CLI."""

import asyncio
from pathlib import Path

import pytest
from typer.testing import CliRunner

import praxis
from praxis.interfaces import sdk
from praxis.interfaces.cli import app


def test_sdk_budget_survives_reopen_and_cli_extension(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real = sdk.open_session

    def scripted(workspace, adapter=None, **kwargs):
        return real(workspace, adapter or sdk.ScriptedAdapter([]), **kwargs)

    monkeypatch.setattr(sdk, "open_session", scripted)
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
    real = sdk.open_session

    def scripted(workspace, adapter=None, **kwargs):
        return real(workspace, adapter or sdk.ScriptedAdapter([]), **kwargs)

    monkeypatch.setattr(sdk, "open_session", scripted)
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
