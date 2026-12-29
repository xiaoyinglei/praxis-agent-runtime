"""A paused Turn keeps its model and capabilities across clients."""

import asyncio
import json
from contextlib import closing
from pathlib import Path

import pytest
from typer.testing import CliRunner

import praxis
from praxis.core.events import EventBus
from praxis.core.session import borrow_session_model
from praxis.core.statemachine import transition
from praxis.interfaces import host, sdk
from praxis.interfaces.cli import app
from praxis.protocol.agents import AGENT_TOOL_NAMES
from praxis.protocol.items import ItemKind
from praxis.store.turns import create_turn


def register(alias: str, remote: str, *, port: int = 11434, default: bool = False) -> None:
    connection = sdk.ConnectionEntry(f"local-{port}", "ollama", f"http://127.0.0.1:{port}")
    spec = sdk.ModelSpec(model_id=alias, provider="ollama", remote_model_id=remote)
    with closing(sdk.ModelConfigStore()) as config:
        config.upsert_connection(connection)
        config.upsert_model(sdk.ModelEntry(spec, connection, revision=0))
        if default:
            config.set_default_model(alias, expected_revision=config.revision)


async def pause(workspace: Path, **kwargs) -> str:
    options = praxis.SessionOptions(budget=praxis.Limits(steps=0), **kwargs.pop("settings", {}))
    async with praxis.open_session(workspace, options=options, **kwargs) as session:
        result = await session.submit("inspect")
        assert result.reason == "budget_exhausted"
        return result.turn_id


def test_reuse_rejects_a_different_model_before_transition(workspace: Path) -> None:
    register("A", "wire-A")
    register("B", "wire-B", default=True)

    async def check():
        turn_id = await pause(workspace, model="A")
        async with praxis.open_session(workspace) as other:
            before = other.items()
            with pytest.raises(ValueError, match="model.*resume_turn_id"):
                await other.resume(turn_id, extend={"steps": 0})
            assert other.resume_requires_reassembly(turn_id)
            assert other.items() == before
            assert other.status(turn_id).status == "paused"
        async with praxis.open_session(workspace, resume_turn_id=turn_id) as restored:
            assert restored.model_alias == "A"
            assert not restored.resume_requires_reassembly(turn_id)

    asyncio.run(check())


@pytest.mark.parametrize("entry", ["submit", "drive_owned"])
def test_adoption_cannot_skip_the_model_check(workspace: Path, entry: str) -> None:
    register("A", "wire-A")
    with closing(
        sdk.build_session(
            workspace, model="A", thread_id="root", options=praxis.SessionOptions(budget=praxis.Limits(steps=0))
        )
    ) as owner:
        with closing(sdk.build_session(workspace, sdk.ScriptedAdapter([]), thread_id="root")) as other:
            with owner.claim_execution() as claim:
                create_turn(owner.store, turn_id="admitted", thread_id="root", binding=owner.submission_binding(claim))
            before = owner.items()
            with pytest.raises(ValueError, match="model.*resume_turn_id"):
                if entry == "submit":
                    asyncio.run(other.submit("must not append", turn_id="admitted"))
                else:
                    with other.claim_execution("admitted") as claim:
                        asyncio.run(other.drive_owned("admitted", claim))
            assert owner.items() == before
            assert owner.status("admitted").status == "running"


@pytest.mark.parametrize(("alias", "remote", "port"), [
    ("B", "wire-A", 11434), ("A", "wire-C", 11434), ("A", "wire-A", 11435),
])
def test_reopen_rejects_changed_model_or_endpoint(workspace: Path, alias: str, remote: str, port: int) -> None:
    register("A", "wire-A")
    turn_id = asyncio.run(pause(workspace, model="A"))
    register(alias, remote, port=port)

    async def check():
        async with praxis.open_session(workspace, resume_turn_id=turn_id, model=alias):
            pytest.fail("a changed destination must be rejected while assembling the session")

    with pytest.raises(ValueError, match="model"):
        asyncio.run(check())
    with praxis.open_controls(workspace) as controls:
        assert controls.status(turn_id).status == "paused"
        assert not any(i.kind in {"budget_extension", "model_response"} for i in controls.items())


@pytest.mark.parametrize("enabled", [True, False])
def test_chat_reassembles_program_capability_in_both_directions(workspace: Path, enabled: bool) -> None:
    script = workspace / "answer.json"
    script.write_text('[{"content":"done"}]')
    turn_id = asyncio.run(pause(workspace, scripted=script, settings={"enable_program": enabled}))
    args = ["chat", "--workspace", str(workspace), "--scripted", str(script)]
    if not enabled:
        args.append("--enable-program")
    chat = CliRunner().invoke(app, args, input=f"/resume {turn_id} --extend-steps 1\n/exit\n")
    assert chat.exit_code == 0, chat.output
    with praxis.open_controls(workspace) as controls:
        assert controls.result(turn_id).output == "done", chat.output
        response, = (i for i in controls.items() if i.kind == "model_response")
        assert ("code_execution" in response.payload["request"]["tool_versions"]) == enabled


def test_configured_wire_id_is_distinct_from_the_legacy_unknown_marker(workspace: Path) -> None:
    register("custom", "unknown")
    turn_id = asyncio.run(pause(workspace, model="custom"))
    with closing(sdk.build_session(workspace, resume_turn_id=turn_id)) as session:
        assert not session.resume_requires_reassembly(turn_id)
    register("custom", "another-model")
    with pytest.raises(ValueError, match="model"), closing(sdk.build_session(workspace, resume_turn_id=turn_id)):
        pytest.fail("the registered wire ID must be matched literally")


@pytest.mark.parametrize("entry", ["host", "chat"])
@pytest.mark.parametrize("has_alias", [False, True])
def test_recorded_model_precedes_the_client_default_with_legacy_fallback(
    workspace: Path, entry: str, has_alias: bool,
) -> None:
    register("A", "wire-A")
    register("B", "wire-B", default=True)
    # Force a reassembly even on a client with the right model. No model request is affordable.
    binding = {"model": "wire-A", "tool_mode": "auto", "budget": {"steps": 0}}
    if has_alias:
        binding["model_alias"] = "A"
    selected = "B" if has_alias else "A"
    with closing(sdk.open_session_controls(workspace, thread_id="default")) as controls:
        store = controls.store
        store.ensure_thread("default")
        create_turn(store, turn_id="original", thread_id="default", binding=binding)
        transition(store, EventBus(), "original", praxis.TurnStatus.INTERRUPTED, reason="executor_stopped")
        if entry == "host":
            ledger = sdk.HostJobs(controls)
            job = ledger.enqueue_resume(
                "continue", "original", status_seq=controls.status_seq("original"), confirm=True
            )
            asyncio.run(host._run_job(ledger, store.db_path, job, selected, None, 0, lambda: False))
            assert ledger.get("continue").state == "finished"
        else:
            chat = CliRunner().invoke(
                app, ["chat", "--workspace", str(workspace), "--model", selected, "--tool-mode", "full"],
                input="/resume original --confirm\n/exit\n",
            )
            assert chat.exit_code == 0, chat.output
        assert controls.result("original").reason == "budget_exhausted"
        assert not any(item.kind == "model_budget_dispatch" for item in controls.items())


def test_direct_resume_rejects_capability_drift_without_consuming_budget(workspace: Path) -> None:
    script = workspace / "answer.json"
    script.write_text('[{"content":"done"}]')

    async def check():
        turn_id = await pause(workspace, scripted=script)
        enabled = praxis.SessionOptions(enable_program=True)
        async with praxis.open_session(workspace, scripted=script, options=enabled) as session:
            before = session.items()
            with pytest.raises(ValueError, match="enable_program.*resume_turn_id"):
                await session.resume(turn_id, extend={"steps": 1})
            assert session.items() == before
        async with praxis.open_session(workspace, scripted=script, resume_turn_id=turn_id) as restored:
            result = await restored.resume(turn_id, extend={"steps": 1})
            assert result.output == "done" and result.turn_id == turn_id

    asyncio.run(check())


def test_resume_limits_worker_tools_to_the_original_turn_without_changing_the_session(workspace: Path) -> None:
    path = workspace / "answers.json"
    path.write_text(json.dumps([
        {"content": "", "tool_calls": [praxis.ToolCall("unavailable", "spawn_subagent", {}).to_dict()]},
        {"content": "resumed"}, {"content": "fresh"},
    ]))

    async def exercise():
        first = sdk.build_session(
            workspace,
            sdk.ScriptedAdapter([]),
            thread_id="default",
            enable_subagents=False,
            options=praxis.SessionOptions(budget=praxis.Limits(steps=0)),
        )
        try:
            paused = await first.submit("start without workers")
            assert first.status(paused.turn_id).binding["enable_subagents"] is False
        finally:
            await first.aclose()

        async with praxis.open_session(workspace, scripted=path) as session:
            assert "spawn_subagent" in session.tools
            done = await session.resume(paused.turn_id, extend={"steps": 3})
            assert done.output == "resumed" and done.unknown_tool_calls == ("unavailable",)
            assert not any(item.kind in ("tool_dispatch", "child_allocation") for item in session.items())
            fresh = await session.submit("new input")
            assert fresh.output == "fresh"
            for item in session.items():
                if item.kind == "model_response":
                    workers = AGENT_TOOL_NAMES.intersection(item.payload["request"]["tool_versions"])
                    assert workers == (AGENT_TOOL_NAMES if item.turn_id == fresh.turn_id else set())

    asyncio.run(exercise())


def test_resume_rejects_missing_worker_support_before_admission(workspace: Path) -> None:
    path = workspace / "answers.json"
    path.write_text('[{"content":"should not run"}]')
    turn_id = asyncio.run(pause(workspace, scripted=path))
    with closing(sdk.build_session(workspace, sdk.ScriptedAdapter([]), thread_id="default",
                                   enable_subagents=False)) as session:
        before = session.items()
        with pytest.raises(ValueError, match="enable_subagents.*resume_turn_id"):
            asyncio.run(session.resume(turn_id, extend={"steps": 1}))
        assert session.items() == before


def test_injected_adapter_can_declare_its_spec_without_an_empty_request(workspace: Path) -> None:
    from praxis.protocol.models import CostMicros

    class NonemptyAdapter(sdk.ScriptedAdapter):
        spec = sdk.ModelSpec(
            model_id="fixture", remote_model_id="scripted", provider="scripted",
            context_window_tokens=64_000, max_output_tokens=640, cost=CostMicros(input_per_1m=12, output_per_1m=30),
        )

        def build_request(self, messages, tools, settings):
            if not messages:
                raise ValueError("messages are required")
            return super().build_request(messages, tools, settings)

    async def check():
        session = sdk.build_session(
            workspace, NonemptyAdapter([]), options=praxis.SessionOptions(budget=praxis.Limits(steps=0))
        )
        try:
            result = await session.submit("inspect")
            binding = session.status(result.turn_id).binding
            assert (binding["model"], binding["model_alias"]) == ("scripted", "fixture")
            borrowed = borrow_session_model(session)
            assert borrowed.owner is None
            assert borrowed.unit_costs == NonemptyAdapter.spec.cost
            assert borrowed.context_window_tokens == 64_000
            assert borrowed.max_output_tokens == borrowed.summary_max_output_tokens == 640
        finally:
            await session.aclose()

    asyncio.run(check())


def test_one_execution_uses_one_validated_turn_record(workspace: Path, monkeypatch) -> None:
    """Building the budget and entering the loop must not reload the same immutable binding."""
    from praxis.core import session as sessions
    from praxis.core import turn as turns

    reads = []
    get_turn = sessions.get_turn

    def observe(store, turn_id):
        reads.append(turn_id)
        return get_turn(store, turn_id)

    monkeypatch.setattr(sessions, "get_turn", observe)
    if hasattr(turns, "get_turn"):
        monkeypatch.setattr(turns, "get_turn", observe)

    async def check():
        script = workspace / "answer.json"
        script.write_text('[{"content":"first"},{"content":"second"}]')
        async with praxis.open_session(workspace, scripted=script) as session:
            first = await session.submit("one")
            second = await session.submit("two")
            assert (first.output, second.output) == ("first", "second")
            assert reads == [first.turn_id, second.turn_id]

    asyncio.run(check())


def test_resume_publishes_current_tools_and_applies_the_extension_once(workspace: Path) -> None:
    async def check():
        script = workspace / "resume.json"
        script.write_text('[{"content":"resumed"}]')
        options = praxis.SessionOptions(budget=praxis.Limits(steps=0), tool_mode="full")
        async with praxis.open_session(workspace, scripted=script, options=options) as session:
            paused = await session.submit("inspect")
            assert paused.reason == "budget_exhausted"
            session.replace_capability_tools((session.tools["read"],), ())
            resumed = await session.resume(paused.turn_id, extend={"steps": 1})
            assert resumed.output == "resumed" and resumed.turn_id == paused.turn_id
            assert session.turn_budget_limits(paused.turn_id).steps == 0
            items = session.items()
            extensions = [i.payload for i in items if i.kind == ItemKind.BUDGET_EXTENSION]
            assert extensions == [{"limits_delta": {"steps": 1}}]
            response, = [i.payload for i in items if i.kind == ItemKind.MODEL_RESPONSE]
            published = response["request"]["tool_versions"]
            assert "read" not in published and "list_files" in published

    asyncio.run(check())


def test_session_reuses_the_client_but_not_the_dispatch(workspace: Path, monkeypatch) -> None:
    from praxis.core import session as sessions

    executions = []
    run_turn = sessions.run_turn

    async def observe(execution, **kwargs):
        executions.append(execution)
        return await run_turn(execution, **kwargs)

    monkeypatch.setattr(sessions, "run_turn", observe)

    async def check():
        script = workspace / "answers.json"
        script.write_text('[{"content":"first"},{"content":"second"}]')
        options = praxis.SessionOptions(budget=praxis.Limits(steps=1))
        async with praxis.open_session(workspace, scripted=script, options=options) as session:
            first = await session.submit("one")
            operation = await session.inspect_workspace_bundle("missing")
            session.set_permission_mode("ask")
            session.replace_capability_tools((session.tools["read"],), ())
            second = await session.submit("two")
            assert (first.output, second.output) == ("first", "second")
            assert operation.status is praxis.TurnStatus.FAILED
            assert operation == session.result(operation.turn_id)

            before, action, after = executions
            assert before.model is after.model
            assert before.dispatch.turn_id == first.turn_id and after.dispatch.turn_id == second.turn_id
            assert before.dispatch.budget is not after.dispatch.budget
            assert before.dispatch.permissions.mode == "on-request" and after.dispatch.permissions.mode == "ask"
            assert "read" in before.dispatch.tools and "read" not in after.dispatch.tools
            assert tuple(action.dispatch.tools) == (session.status(operation.turn_id).binding["operator_tool"],)
            assert not hasattr(action, "model")

    asyncio.run(check())
