"""Public result views and the resume actions they offer must agree."""

import asyncio
import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

import praxis
from praxis.core.resolutions import PendingResolution
from praxis.interfaces import chat, sdk
from praxis.interfaces.cli import app
from praxis.protocol.models import CostMicros


def script(workspace: Path, *calls: praxis.ToolCall) -> Path:
    responses = [{"content": "", "tool_calls": [call.to_dict()]} for call in calls]
    path = workspace / "responses.json"
    path.write_text(json.dumps([*responses, {"content": "done"}]))
    return path


def test_unknown_name_is_diagnostic_only_on_all_result_views(workspace: Path) -> None:
    path = script(workspace, praxis.ToolCall("c9", "missing_tool", {}))

    async def run():
        async with praxis.open_session(workspace, scripted=path) as session:
            live = await session.submit("inspect")
            assert live == session.result(live.turn_id)
            return live

    result = asyncio.run(run())
    assert result.status == "completed"
    assert result.unknown_tool_calls == ("c9",)
    assert not result.unknown_calls and not result.pending_resolutions and not result.resume_actions
    with praxis.open_controls(workspace, turn_id=result.turn_id) as controls:
        assert controls.result(result.turn_id) == result
        assert not any(i.kind == "tool_dispatch" for i in controls.items())


def test_cli_missing_tool_does_not_suggest_reconciling_a_side_effect(workspace: Path) -> None:
    path = script(workspace, praxis.ToolCall("c9", "missing_tool", {}))
    runner = CliRunner()
    run = runner.invoke(app, ["run", "inspect", "--workspace", str(workspace), "--scripted", str(path),
                              "--max-steps", "1"])
    assert run.exit_code == 2, run.output
    with praxis.open_controls(workspace) as controls:
        turn, = controls.turns()
        result = controls.result(turn.turn_id)
        assert result.resume_actions == (praxis.ResumeAction.EXTEND_BUDGET,)
    status = runner.invoke(app, ["status", turn.turn_id, "--workspace", str(workspace)])
    assert status.exit_code == 0
    for output in (run.output, status.output):
        assert "--extend-steps" in output
        assert "--reconcile" not in output and "--resolve" not in output


def test_pricing_retry_cannot_spend_without_a_price_or_extend_the_budget(workspace: Path) -> None:
    path = script(workspace)

    async def run():
        options = praxis.SessionOptions(budget=praxis.Limits(cost_micros=100))
        async with praxis.open_session(workspace, scripted=path, options=options) as session:
            paused = await session.submit("inspect")
            assert paused.reason == "pricing_unavailable"
            assert paused.resume_actions == (praxis.ResumeAction.RETRY,)
            retried = await session.resume(paused.turn_id)
            assert retried == paused == session.result(paused.turn_id)
            blocked = {"budget_extension", "model_response", "model_budget_claim", "model_budget_dispatch"}
            assert not any(i.kind in blocked for i in session.items())
        client = sdk.bind_model(
            sdk.ScriptedAdapter(sdk.load_scripted_responses(path)),
            unit_costs=CostMicros(input_per_1m=1, output_per_1m=1),
        )
        priced = sdk.build_session(workspace, client, resume_turn_id=paused.turn_id)
        try:
            done = await priced.resume(paused.turn_id)
            assert done.status == "completed" and done.output == "done"
            assert done == priced.result(done.turn_id)
            assert len([i for i in priced.items() if i.kind == "model_response"]) == 1
            assert not any(i.kind == "budget_extension" for i in priced.items())
        finally:
            await priced.aclose()

    asyncio.run(run())


def test_only_current_approval_can_be_offered(workspace: Path) -> None:
    path = script(workspace, praxis.ToolCall("w", "write", {"path": "answer", "content": "ok"}))
    policy = sdk.PermissionPolicy(tools=(sdk.ToolRule(pattern="write", decision="ask"),))

    async def run():
        async with praxis.open_session(workspace, scripted=path, policy=policy) as session:
            paused = await session.submit("write")
            assert paused.resume_actions == (praxis.ResumeAction.APPROVE,)
            request, = paused.pending_approvals
            session.record_approval(paused.turn_id, request.request_seq, "deny")
            decided = session.result(paused.turn_id)
            assert not decided.pending_approvals and praxis.ResumeAction.APPROVE not in decided.resume_actions
            assert not (workspace / "answer").exists()

    asyncio.run(run())


def test_unrecognized_pause_does_not_advertise_retry() -> None:
    result = praxis.TurnResult("turn", praxis.TurnStatus.PAUSED, "", "future_pause")
    assert not result.resume_actions


def test_resolution_instructions_identify_the_receipt_even_when_call_ids_repeat() -> None:
    first = PendingResolution("token1", "same", "write", 1, "d1", ("keep_current",))
    second = PendingResolution("token2", "same", "write", 3, "d2", ("restore_original",))
    result = praxis.TurnResult(
        "turn", praxis.TurnStatus.PAUSED, "", "outcome_unknown",
        unknown_calls=("same",), pending_resolutions=(first, second),
    )
    assert result.resume_actions == (praxis.ResumeAction.RECONCILE,)
    text = "\n".join(chat.resolution_instructions(result, command="/resume"))
    assert "/resume turn --resolve token1=keep_current" in text
    assert "/resume turn --resolve token2=restore_original" in text
    assert "--reconcile" not in text


def test_inspection_only_receipt_has_no_executable_action() -> None:
    inspect = PendingResolution("token", "write", "write", 1, "d1", (), state="inspect")
    result = praxis.TurnResult(
        "turn", praxis.TurnStatus.PAUSED, "", "outcome_unknown",
        unknown_calls=("write",), pending_resolutions=(inspect,),
    )
    assert not result.resume_actions
    text = "\n".join(chat.resolution_instructions(result, command="/resume"))
    assert "inspect" in text and "/resume" not in text


def test_host_pricing_retry_validates_the_pause_and_keeps_the_cost_limit(workspace: Path) -> None:
    async def run():
        options = praxis.SessionOptions(budget=praxis.Limits(cost_micros=100))
        async with praxis.open_session(workspace, scripted=script(workspace), options=options) as session:
            pause = await session.submit("inspect")
            jobs = sdk.HostJobs(session)
            seq = session.status_seq(pause.turn_id)
            job = jobs.enqueue_resume("pricing", pause.turn_id, status_seq=seq)
            assert (await jobs.run(job.job_id)).state == "finished"
            assert session.result(pause.turn_id) == pause
            assert session.status_seq(pause.turn_id) > seq
            assert not any(i.kind in {"model_budget_dispatch", "budget_extension"} for i in session.items())

    asyncio.run(run())


def test_cli_explains_how_to_retry_missing_pricing(workspace: Path) -> None:
    path = script(workspace)
    runner = CliRunner()
    run = runner.invoke(app, ["run", "inspect", "--workspace", str(workspace), "--scripted", str(path),
                              "--max-cost-micros", "20"])
    assert run.exit_code == 2, run.output
    with praxis.open_controls(workspace) as controls:
        turn, = controls.turns()
    status = runner.invoke(app, ["status", turn.turn_id, "--workspace", str(workspace)])
    for output in (run.output, status.output):
        assert "model pricing" in output and f"agent resume {turn.turn_id}" in output
        assert "--extend-" not in output


def test_cli_status_repeats_the_live_approval_command_only_until_decided(workspace: Path) -> None:
    path = script(workspace, praxis.ToolCall("w", "write", {"path": "answer", "content": "ok"}))
    policy = sdk.PermissionPolicy(tools=(sdk.ToolRule(pattern="write", decision="ask"),))
    (workspace / ".praxis").mkdir(exist_ok=True)
    (workspace / ".praxis" / "permissions.json").write_text(policy.model_dump_json())
    runner = CliRunner()
    live = runner.invoke(app, [
        "run", "write", "--workspace", str(workspace), "--scripted", str(path),
    ])
    assert live.exit_code == 2, live.output
    with praxis.open_controls(workspace) as controls:
        turn, = controls.turns()
        request, = controls.result(turn.turn_id).pending_approvals
        status = ["status", turn.turn_id, "--workspace", str(workspace)]
        command = f"agent resume {turn.turn_id} --allow w"
        detail = runner.invoke(app, status)
        assert detail.exit_code == 0 and command in live.output and command in detail.output
        controls.record_approval(turn.turn_id, request.request_seq, "deny")
        decided = runner.invoke(app, status)
        assert decided.exit_code == 0 and command not in decided.output


@pytest.mark.parametrize("failure", [RuntimeError, asyncio.CancelledError])
def test_post_commit_failure_interrupts_without_losing_or_reapplying_the_extension(workspace, failure) -> None:
    def refresh():
        raise failure()

    async def run():
        options = praxis.SessionOptions(budget=praxis.Limits(steps=0))
        async with praxis.open_session(workspace, scripted=script(workspace), options=options) as session:
            paused = await session.submit("inspect")
            with session.claim_execution(paused.turn_id) as owner, pytest.raises(failure):
                await session.resume_owned(
                    paused.turn_id, owner, extend={"steps": 1}, prepare_admission=lambda conn, turn: None,
                    refresh_admitted_permissions=refresh,
                )
            interrupted = session.result(paused.turn_id)
            assert interrupted.status == "interrupted"
            assert interrupted.resume_actions == (praxis.ResumeAction.CONFIRM,)
            status = CliRunner().invoke(app, ["status", paused.turn_id, "--workspace", str(workspace)])
            assert f"agent resume {paused.turn_id} --confirm" in status.output
            assert not any(i.kind == "model_budget_dispatch" for i in session.items())
            done = await session.resume(paused.turn_id, confirm=True)
            assert done.output == "done" and done.turn_id == paused.turn_id
            assert len([i for i in session.items() if i.kind == "budget_extension"]) == 1

    asyncio.run(run())
