from __future__ import annotations

import asyncio
import json
from dataclasses import replace

import httpx
import pytest

from praxis.adapters.models.openai_compat import OpenAICompatAdapter
from praxis.adapters.models.scripted import ScriptedAdapter
from praxis.core.approval_review import ApprovalReviewRequest, ModelApprovalReviewer
from praxis.core.budget import BudgetTracker
from praxis.protocol.budget import Limits
from praxis.protocol.messages import ToolCall
from praxis.protocol.models import CostMicros, ModelResponse, ModelSpec, Usage, WireRequest
from praxis.protocol.retry import ModelDispatchRefusedError
from praxis.protocol.tools import ToolTarget
from praxis.store.log import Store
from tests.praxis.conftest import make_turn


def _request() -> ApprovalReviewRequest:
    return ApprovalReviewRequest(
        user_request="Compare the JSON API schema against the local client.",
        tool_name="bash",
        arguments={"command": "curl https://docs.example.org/schema.json"},
        effects=("execute_process", "network"),
        targets=(ToolTarget("network", "docs.example.org"),),
        reason="network destination needs approval",
    )


def _response(content: str, *, finish: str = "stop") -> ModelResponse:
    return ModelResponse(content, (), Usage(91, 10, cached_input_tokens=5), finish)


@pytest.mark.parametrize("decision", ["allow", "deny", "human"])
def test_reviewer_uses_a_bounded_tool_free_model_request(decision: str) -> None:
    adapter = ScriptedAdapter([_response(json.dumps({"decision": decision, "reason": "Scope judgment."}))])
    request = _request()
    result = asyncio.run(ModelApprovalReviewer(adapter).review(request))

    assert (result.decision, result.reason, result.model, result.usage) == (
        decision, "Scope judgment.", "scripted", Usage(91, 10, cached_input_tokens=5)
    )
    wire = adapter.last_request
    assert wire is not None
    assert wire.tools == ()
    assert wire.max_output_tokens <= 192
    assert wire.temperature == 0
    system, user = wire.messages
    assert (system.role, user.role) == ("system", "user")
    assert request.user_request not in system.content
    assert json.loads(user.content) == {
        "user_request": request.user_request,
        "proposed_action": {
            "input": {"command": request.arguments["command"]},
            "effects": list(request.effects),
            "targets": [{"kind": "network", "value": "docs.example.org"}],
            "name": request.tool_name,
        },
        "policy_reason": request.reason,
    }


@pytest.mark.parametrize(
    "response",
    [
        _response('```json\n{"decision":"allow","reason":"yes"}\n```'),
        _response('{"decision":"allow","decision":"deny","reason":"yes"}'),
        _response('{"decision":"allow","reason":"yes","other":0}'),
        _response('{"decision":"Allow","reason":"yes"}'),
        _response('{"decision":"allow","reason":123}'),
        _response('{"decision":"allow","reason":"   "}'),
        _response('{"decision":"allow","reason":"yes"}', finish="length"),
        replace(_response('{"decision":"allow","reason":"yes"}'), tool_calls=(ToolCall("c", "shell", {}),)),
    ],
)
def test_invalid_model_output_is_forwarded_for_human_review(response: ModelResponse) -> None:
    result = asyncio.run(ModelApprovalReviewer(ScriptedAdapter([response])).review(_request()))
    assert result.decision == "human"
    assert result.usage == response.usage


def test_unbounded_or_missing_authorization_does_not_call_the_model() -> None:
    adapter = ScriptedAdapter([])
    reviewer = ModelApprovalReviewer(adapter)
    for request in (replace(_request(), user_request=" "), replace(_request(), arguments={"text": "汉" * 20000})):
        assert asyncio.run(reviewer.review(request)).decision == "human"
        assert adapter.last_request is None


def test_request_freezes_arguments_for_review() -> None:
    args = {"command": {"words": ["before"]}}
    request = replace(_request(), arguments=args)
    args["command"]["words"][0] = "after"
    adapter = ScriptedAdapter([_response('{"decision":"human","reason":"Uncertain."}')])
    asyncio.run(ModelApprovalReviewer(adapter).review(request))

    assert adapter.last_request is not None
    assert json.loads(adapter.last_request.messages[-1].content)["proposed_action"]["input"] == {
        "command": {"words": ["before"]},
    }


def test_timeout_and_provider_error_fall_back_without_exposing_exception_text() -> None:
    class FailingAdapter(ScriptedAdapter):
        async def complete(self, req: WireRequest) -> ModelResponse:
            raise RuntimeError("secret transport error")

    timeout_adapter = ScriptedAdapter([], delay_seconds=20)
    reviewers = (
        ModelApprovalReviewer(timeout_adapter, timeout_seconds=0.001),
        ModelApprovalReviewer(FailingAdapter([])),
    )
    for reviewer in reviewers:
        result = asyncio.run(reviewer.review(_request()))
        assert result.decision == "human"
        assert "secret" not in result.reason
        assert result.usage is None


def test_model_review_propagates_cancel() -> None:
    async def cancel_review() -> None:
        adapter = ScriptedAdapter([], delay_seconds=20)
        task = asyncio.create_task(ModelApprovalReviewer(adapter).review(_request()))
        await asyncio.sleep(0)
        assert adapter.last_request is not None
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(cancel_review())


@pytest.mark.parametrize("cost_limit", [220, 300])
def test_approval_budget_reserves_and_charges_reviewer_prices(store: Store, cost_limit: int) -> None:
    turn = make_turn(store, status="paused")
    model_prices = CostMicros(input_per_1m=1_000_000, output_per_1m=1_000_000)
    review_prices = CostMicros(input_per_1m=3_000_000, output_per_1m=2_000_000, cache_read_per_1m=1_000_000)
    budget = BudgetTracker(
        store=store, thread_id=turn.thread_id, turn_id=turn.turn_id, root_limits=Limits(cost_micros=cost_limit, steps=0),
        unit_costs=model_prices, approval_review=True, review_unit_costs=review_prices,
    )
    response = _response('{"decision":"human","reason":"Scope judgment."}')
    adapter = ScriptedAdapter([response])
    reviewer = ModelApprovalReviewer(adapter, unit_costs=review_prices)
    claims: list[str | None] = []

    def reserve(wire: WireRequest) -> None:
        claims.append(budget.start_model(wire))

    if cost_limit == 220:
        with pytest.raises(ModelDispatchRefusedError, match="budget_exhausted"):
            asyncio.run(reviewer.review(_request(), before_dispatch=reserve))
        assert claims == []
        assert budget.refresh().used.tokens == 0
        return
    result = asyncio.run(reviewer.review(_request(), before_dispatch=reserve))
    assert result.usage == response.usage
    claim_id, = claims
    assert claim_id is not None
    budget.settle_model(claim_id, response.usage, ())
    used = budget.refresh().used
    assert (used.tokens, used.cost_micros, used.steps) == (101, 283, 0)


def test_direct_deepseek_adapter_preserves_review_wire_and_reports_usage() -> None:
    requests: list[httpx.Request] = []

    def transport(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        chunk = {
            "id": "review-1",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "deepseek-flash",
            "choices": [{
                "index": 0,
                "finish_reason": "stop",
                "delta": {"content": '{"decision":"allow","reason":"The public schema was requested."}'},
            }],
            "usage": {
                "prompt_tokens": 90, "completion_tokens": 12, "total_tokens": 102, "prompt_cache_hit_tokens": 32,
            },
        }
        return httpx.Response(
            200, headers={"Content-Type": "text/event-stream"},
            content=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n",
        )

    async def review() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
            adapter = OpenAICompatAdapter(
                ModelSpec(
                    model_id="review-flash",
                    remote_model_id="deepseek-flash",
                    base_url="https://api.deepseek.com/v1",
                    provider_options={"response_format": {"type": "json_object"}},
                ),
                api_key="test-key",
                http_client=client,
            )
            result = await ModelApprovalReviewer(adapter).review(_request())
            assert (result.decision, result.model) == ("allow", "deepseek-flash")
            assert result.usage == Usage(90, 12, cached_input_tokens=32, cache_reported=True)

    asyncio.run(review())
    assert len(requests) == 1
    assert str(requests[0].url) == "https://api.deepseek.com/v1/chat/completions"
    body = json.loads(requests[0].content)
    assert body["model"] == "deepseek-flash"
    assert body["thinking"] == {"type": "disabled"}
    assert body["response_format"] == {"type": "json_object"}
    assert (body["max_tokens"], body["temperature"]) == (192, 0)
    assert "tools" not in body
