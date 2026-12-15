"""Offline checks against counts measured on the authorized DeepSeek endpoint."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from pathlib import Path

import httpx
import pytest
from openai import BadRequestError

from praxis.adapters.models.openai_compat import OpenAICompatAdapter
from praxis.adapters.models.tokenization import measure_request
from praxis.composition import _measure_budget_input
from praxis.core.budget import BudgetTracker
from praxis.core.context import to_messages
from praxis.protocol.budget import Limits
from praxis.protocol.items import Item, ItemKind
from praxis.protocol.models import ModelMessage, ModelSettings, ModelSpec
from praxis.protocol.retry import ModelDispatchRefusedError, ModelRequestStaleError
from praxis.protocol.tools import ToolDefinition
from praxis.store.log import Store
from praxis.store.turns import create_turn
from praxis.tools.builtins.filesystem import create_read_tool

_ENDPOINT = "https://api.deepseek.com/v1"
_SPEC = ModelSpec(
    model_id="deepseek-flash",
    provider="openai-compatible",
    base_url=_ENDPOINT,
    provider_options={"thinking": {"type": "enabled"}, "reasoning_effort": "high"},
)


@pytest.mark.parametrize("case,expected", [("english", 34), ("chinese", 402), ("tools", 538), ("multiturn", 54)])
def test_direct_deepseek_matches_measured_prompt_tokens(case: str, expected: int) -> None:
    messages: list[ModelMessage]
    tools: list[ToolDefinition] = []
    if case == "english":
        messages = [ModelMessage("user", "Reply with OK.")]
    elif case == "chinese":
        messages = [
            ModelMessage("system", "你是工程助手。"),
            ModelMessage("user", "请统计以下文本中的自然段。" + "这是一个有关编程与预算计量的示例。\n" * 40),
        ]
    elif case == "tools":
        messages = [
            ModelMessage("system", "You are a terse workspace agent. Use tools when asked."),
            ModelMessage("user", "Output the numbers 1 to 20, one per line, with no explanation."),
        ]
        # Freeze the measured endpoint request even when today's tool documentation changes.
        fixture = Path(__file__).parent / "fixtures" / "deepseek_read_2d0c1d30.json"
        tools = [ToolDefinition(**json.loads(fixture.read_text(encoding="utf-8")))]
    else:
        messages = [
            ModelMessage("system", "Be succinct"),
            ModelMessage("user", "Names of primary colours?"),
            ModelMessage("assistant", "Red, blue, yellow."),
            ModelMessage("user", "Which colours does a display use?"),
        ]
    adapter = OpenAICompatAdapter(_SPEC, api_key="test-only")
    request = adapter.build_request(messages, tools, ModelSettings(max_output_tokens=24))
    measured = measure_request(request)
    assert (measured.count, measured.source) == (expected, "prompt_template")


def test_deepseek_replays_only_its_own_persisted_reasoning_with_tools(tmp_path: Path) -> None:
    direct = OpenAICompatAdapter(_SPEC, api_key="test-only")
    unrelated = OpenAICompatAdapter(replace(_SPEC, base_url="https://other.invalid/v1"), api_key="test-only")
    tools = (create_read_tool(tmp_path).definition,)
    options = ModelSettings()
    scope = direct.build_request((ModelMessage("user", "read"),), tools, options).reasoning_scope

    def response(seq: int, source: str | None, reasoning: str) -> Item:
        return Item(
            item_id=f"item-{seq}", thread_id="test", turn_id="turn", seq=seq, kind="model_response",
            payload={"content": "done", "reasoning": reasoning, "reasoning_scope": source},
            created_at=0,
        )

    messages = [
        ModelMessage("user", "read"),
        *to_messages([response(1, scope, "own reason"), response(2, "other", "foreign reason")]),
        ModelMessage("user", "continue"),
    ]
    own = json.loads(direct.build_request(messages, tools, options).serialized_json)["messages"]
    assert own[1]["reasoning_content"] == "own reason"
    assert own[2]["reasoning_content"] == ""
    for adapter, definitions in ((direct, ()), (unrelated, tools)):
        body = json.loads(adapter.build_request(messages, definitions, options).serialized_json)
        assert all("reasoning_content" not in message for message in body["messages"])


def test_deepseek_budget_claim_uses_full_prompt_before_dispatch(tmp_path: Path, store: Store) -> None:
    adapter = OpenAICompatAdapter(_SPEC, api_key="test-only")
    request = adapter.build_request(
        [ModelMessage("system", "You are a terse workspace agent. Use tools when asked."),
         ModelMessage("user", "Output the numbers 1 to 20, one per line, with no explanation.")],
        [create_read_tool(tmp_path).definition], ModelSettings(max_output_tokens=24),
    )
    store.ensure_thread("budget-thread")
    create_turn(store, turn_id="budget-turn", thread_id="budget-thread", binding={})
    # First limit L where L - floor(L / 10) covers the live prompt and output.
    measured = measure_request(request)
    assert measured.source == "prompt_template"
    needed = measured.count + 24
    first_allowed = needed + (needed - 1) // 9
    below = BudgetTracker(
        store=store, thread_id="budget-thread", turn_id="budget-turn", root_limits=Limits(tokens=first_allowed - 1),
        unit_costs=None, measure_input=_measure_budget_input,
    )
    with pytest.raises(ModelDispatchRefusedError, match="budget"):
        below.start_model(request)
    assert not any(item.kind == ItemKind.MODEL_BUDGET_DISPATCH for item in store.read_turn_items("budget-turn"))
    allowed = BudgetTracker(
        store=store, thread_id="budget-thread", turn_id="budget-turn", root_limits=Limits(tokens=first_allowed),
        unit_costs=None, measure_input=_measure_budget_input,
    )
    assert allowed.start_model(request) is not None
    claim, = (item for item in store.read_turn_items("budget-turn") if item.kind == ItemKind.MODEL_BUDGET_CLAIM)
    assert (claim.payload["input_tokens"], claim.payload["tokens"], claim.payload["source"]) == (
        measured.count, needed, "prompt_template",
    )


def test_deepseek_sends_the_same_frozen_prompt_it_counted() -> None:
    sent = []

    def capture(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(400, json={"error": {"message": "fixture received the request"}})

    async def run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(capture)) as client:
            adapter = OpenAICompatAdapter(_SPEC, api_key="test-only", http_client=client)
            request = adapter.build_request([ModelMessage("user", "Reply with OK.")], (), ModelSettings())
            assert isinstance(request.provider_options, dict)
            request.provider_options["thinking"] = {"type": "disabled"}
            with pytest.raises(BadRequestError):
                await adapter.complete(request)

    asyncio.run(run())
    assert len(sent) == 1 and sent[0]["thinking"] == {"type": "enabled"}


def test_rejects_dispatch_of_deepseek_history_through_an_unrelated_adapter(tmp_path: Path) -> None:
    def unexpected(_request: httpx.Request) -> httpx.Response:
        pytest.fail("A DeepSeek request was sent through another adapter")

    async def run() -> None:
        adapter = OpenAICompatAdapter(_SPEC, api_key="test-only")
        request = adapter.build_request(
            [ModelMessage("user", "read")], [create_read_tool(tmp_path).definition], ModelSettings(),
        )
        async with httpx.AsyncClient(transport=httpx.MockTransport(unexpected)) as client:
            other = OpenAICompatAdapter(
                replace(_SPEC, base_url="https://other.invalid/v1"), api_key="test-only", http_client=client,
            )
            with pytest.raises(ModelRequestStaleError, match="different model adapter"):
                await other.complete(request)

    asyncio.run(run())
