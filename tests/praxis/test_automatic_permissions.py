"""Contracts shared by SDK, CLI and the desktop workbench."""

import asyncio
from pathlib import Path

import pytest

from praxis.core.permission import decide
from praxis.protocol.permission import HookDecision, PermissionContext, SandboxAvailability
from praxis.protocol.policy import NetworkPolicy, NetworkRule, PermissionPolicy
from praxis.protocol.session import SessionOptions
from praxis.tools.builtins.command import create_bash_tool


def _decision(workspace: Path, args: dict, *, network=None, mode="on-request", hooks=()):
    tool = create_bash_tool(workspace)
    use = tool.resolve_use(tool.validate_input(args))
    ctx = PermissionContext(
        workspace=str(workspace), policy=PermissionPolicy(network=network or NetworkPolicy()),
        sandbox=SandboxAvailability(backend="seatbelt", available=True),
        mode=mode, hook_decisions=hooks,
    )
    return decide(tool, use, ctx)


@pytest.mark.parametrize("command", ["python3 -V", "printf local && git status --short"])
def test_network_deny_still_allows_an_offline_sandbox(workspace: Path, command: str):
    assert _decision(workspace, {"command": command}, network=NetworkPolicy(decision="deny")).is_allow


def test_manual_still_pauses_an_offline_process(workspace: Path):
    assert _decision(workspace, {"command": "true"}, mode="ask").is_ask


def test_explicit_network_scope_obeys_policy(workspace: Path):
    args = {"command": "curl https://example.com", "network_domains": ["example.com"]}
    decision = _decision(workspace, args)
    assert decision.is_ask and decision.reviewable
    assert _decision(workspace, args, network=NetworkPolicy(decision="deny")).is_deny
    assert _decision(workspace, args, network=NetworkPolicy(decision="allow")).is_allow
    decision = _decision(
        workspace, args,
        network=NetworkPolicy(rules=(NetworkRule(domain="example.com", decision="ask"),)),
    )
    assert decision.is_ask and not decision.reviewable


def test_human_hook_overrides_reviewable_network_request(workspace: Path):
    args = {"command": "curl https://example.com", "network_domains": ["example.com"]}
    decision = _decision(workspace, args, hooks=(HookDecision(source="work", verdict="ask"),))
    assert decision.is_ask and not decision.reviewable


def test_scoped_network_cannot_be_detached(workspace: Path):
    tool = create_bash_tool(workspace)
    args = tool.validate_input({"command": "true", "network_domains": ["example.com"], "yield_time_seconds": 1})
    with pytest.raises(ValueError, match="foreground"):
        tool.resolve_use(args)


@pytest.mark.parametrize("verdict,executed", [
    ("allow", True), ("deny", False), ("human", False),
    ("human-first", False), ("switch", False), ("cancel", False), ("restart", False), ("steer", False),
])
def test_sdk_review_is_bound_and_resumes_the_same_turn(workspace: Path, verdict, executed):
    from praxis.core.approval_review import ApprovalReviewResult
    from praxis.core.budget import fold_turn_facts
    from praxis.interfaces.sdk import ScriptedAdapter, open_session
    from praxis.protocol.items import ItemKind
    from praxis.protocol.messages import ToolCall
    from praxis.protocol.models import ModelResponse, Usage
    from praxis.protocol.tools import (
        CancellationMode,
        InterruptBehavior,
        ResolvedUse,
        Tool,
        ToolDefinition,
        ToolEffect,
        ToolReturn,
        ToolTarget,
    )

    url = "https://example.com/text"
    calls = []
    review_reached = asyncio.Event()

    async def run(args, ctx):
        calls.append(args["url"])
        return ToolReturn(output="")

    class Reviewer:
        async def review(self, request):
            assert request.user_request == "Read the linked public page."
            assert request.arguments["url"] == url
            assert request.targets == (ToolTarget(kind="url", value=url),)
            review_reached.set()
            if verdict in ("human-first", "switch", "cancel", "restart", "steer"):
                if verdict == "steer":
                    await asyncio.sleep(0.15)
                    return ApprovalReviewResult("allow", "Earlier authorization", "reviewer")
                await asyncio.sleep(30)
                pytest.fail("superseded reviewer should be cancelled")
            return ApprovalReviewResult(verdict, "test rationale", "reviewer", Usage(5, 3))

    tool = Tool(
        definition=ToolDefinition("web_fetch", "test transport", {"type": "object"}),
        validate_input=lambda args: args,
        resolve_use=lambda args: ResolvedUse(
            frozenset({ToolEffect.NETWORK}), (ToolTarget(kind="url", value=args["url"]),)
        ),
        run=run,
        static_effects=frozenset({ToolEffect.NETWORK}),
        idempotent=True, concurrency_safe=False, cancellation_mode=CancellationMode.COOPERATIVE,
        interrupt_behavior=InterruptBehavior.CANCEL, timeout_seconds=2, max_model_output_bytes=1000,
    )
    async def run_scenario():
        session = open_session(
            workspace,
            ScriptedAdapter(
                [
                    ModelResponse("", (ToolCall("fetch", "web_fetch", {"url": url}),), Usage(1, 1), "tool_calls"),
                    ModelResponse("finished", (), Usage(1, 1), "stop"),
                ]
            ),
            tools=(tool,),
            approval_reviewer=Reviewer(),
        )
        try:
            task = asyncio.create_task(session.submit("Read the linked public page."))
            await asyncio.wait_for(review_reached.wait(), timeout=4)
            request, = [item for item in session.items() if item.kind == ItemKind.APPROVAL_REQUEST]
            turn_id = request.turn_id
            if verdict == "human-first":
                session.record_approval(turn_id, request.seq, "deny")
            elif verdict == "switch":
                session.set_permission_mode("ask", at_next_dispatch=True)
            elif verdict == "cancel":
                session.request_cancel(turn_id)
            elif verdict == "steer":
                session.steer("Do not fetch it after all.", expected_turn_id=turn_id)
            if verdict == "restart":
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
                thread_id = session.thread_id
                await session.aclose()
                session = open_session(workspace, ScriptedAdapter([]), thread_id=thread_id,
                                       tools=(tool,), approval_reviewer=Reviewer())
                result = await session.resume(turn_id)
            else:
                result = await asyncio.wait_for(task, timeout=4)
            return result, request, session.items()
        finally:
            await session.aclose()

    result, request, items = asyncio.run(run_scenario())
    reviews = [item for item in items if item.kind == ItemKind.APPROVAL_REVIEW]
    assert [(item.payload["phase"], item.payload["request_seq"]) for item in reviews] == [
        ("started", request.seq), ("finished", request.seq),
    ]
    if verdict in ("allow", "deny", "human"):
        assert reviews[-1].payload["usage"]["input_tokens"] == 5
        assert fold_turn_facts(items, unit_costs=None).tokens == (10 if verdict == "human" else 12)
    decisions = [item for item in items if item.kind == ItemKind.APPROVAL_DECISION]
    if verdict in ("human", "switch", "cancel", "restart", "steer"):
        assert not decisions
        assert result.status == ("cancelled" if verdict == "cancel" else "paused")
        if verdict == "switch":
            next_request, = result.pending_approvals
            assert next_request.request_seq > request.seq
            assert next_request.call_id == request.payload["call_id"]
        if verdict == "restart":
            assert reviews[-1].payload["verdict"] == "human"
    else:
        decision, = decisions
        assert decision.payload["request_seq"] == request.seq
        assert decision.payload["source"] == ("user" if verdict == "human-first" else "model")
        assert decision.turn_id == request.turn_id == result.turn_id
        assert result.status == "completed"
    assert calls == ([url] if executed else [])


@pytest.mark.parametrize(("web_budget", "attempts", "legacy"), [(None, 18, False), (320, 258, False), (None, 1, True)])
def test_automatic_reviews_do_not_have_a_count_cutoff(workspace: Path, web_budget, attempts, legacy):
    from praxis.core.approval_review import ApprovalReviewResult
    from praxis.interfaces.sdk import ScriptedAdapter, open_session
    from praxis.protocol.budget import Limits
    from praxis.protocol.items import ItemKind
    from praxis.protocol.messages import ToolCall
    from praxis.protocol.models import ModelResponse, Usage
    from praxis.protocol.tools import (
        CancellationMode,
        InterruptBehavior,
        ResolvedUse,
        Tool,
        ToolDefinition,
        ToolEffect,
        ToolReturn,
        ToolTarget,
    )
    from praxis.store.log import ItemEntry

    urls = [f"https://source-{number}.example.com/" for number in range(attempts)]
    visited = []
    checked = []

    async def fetch(args, ctx):
        visited.append(args["url"])
        return ToolReturn(output="")

    class Reviewer:
        async def review(self, request):
            checked.append(request.arguments["url"])
            return ApprovalReviewResult("allow", "Public source requested by the user.", "test-reviewer")

    effects = frozenset({ToolEffect.NETWORK})
    tool = Tool(
        definition=ToolDefinition("web_fetch", "test transport", {"type": "object"}),
        validate_input=lambda args: args,
        resolve_use=lambda args: ResolvedUse(effects, (ToolTarget("url", args["url"]),)),
        run=fetch, static_effects=effects, idempotent=True, concurrency_safe=False,
        cancellation_mode=CancellationMode.COOPERATIVE, interrupt_behavior=InterruptBehavior.CANCEL,
        timeout_seconds=2, max_model_output_bytes=1000,
    )

    async def scenario():
        calls = [ToolCall(f"fetch-{index}", "web_fetch", {"url": url}) for index, url in enumerate(urls)]
        batch = 8 if attempts > 100 else 1
        responses = [ModelResponse("", tuple(calls[index:index + batch]), Usage(1, 1), "tool_calls")
                     for index in range(0, len(calls), batch)]
        responses.append(ModelResponse("done", (), Usage(1, 1), "stop"))
        adapter = ScriptedAdapter(responses)
        session = open_session(
            workspace,
            adapter,
            tools=(tool,),
            options=SessionOptions(budget=Limits(web_requests=web_budget)),
            approval_reviewer=None if legacy else Reviewer(),
        )
        try:
            result = await session.submit("Read the public sources.")
            if legacy:
                old, = result.pending_approvals
                session.store.append_items(session.thread_id, result.turn_id, [
                    ItemEntry(ItemKind.APPROVAL_REVIEW, {
                        "phase": "finished", "verdict": "human", "request_seq": old.request_seq,
                        "reason": "Automatic review limit reached for this turn.", "review_limit": 8,
                    }),
                ])
                thread_id = session.thread_id
                await session.aclose()
                session = open_session(workspace, adapter, thread_id=thread_id, tools=(tool,),
                                       resume_turn_id=result.turn_id, approval_reviewer=Reviewer())
                result = await session.resume(result.turn_id)
            return result, session.items()
        finally:
            await session.aclose()

    result, items = asyncio.run(scenario())
    assert result.status == "completed", (result.reason, len(checked), len(visited))
    assert checked == visited == urls
    approvals = [item for item in items if item.kind == ItemKind.APPROVAL_DECISION]
    assert [item.payload["source"] for item in approvals] == ["model"] * attempts
